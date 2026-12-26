use crate::detector::{draw_m4_annotations, BoundingBox};
use crate::state::{AnalyzedCar, HistoryEntry};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use image::codecs::jpeg::JpegEncoder;
use image::RgbImage;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use uuid::Uuid;

pub fn ensure_dirs(captures_dir: &Path, dataset_dir: &Path) -> Result<()> {
    fs::create_dir_all(captures_dir)?;
    fs::create_dir_all(dataset_dir.join("bmw_m4"))?;
    fs::create_dir_all(dataset_dir.join("other_cars"))?;
    Ok(())
}

pub fn save_history(
    captures_dir: &Path,
    img: &RgbImage,
    source_name: &str,
    verdict: &str,
    is_bmw_m4: bool,
    confidence: f32,
    detections: &[AnalyzedCar],
    total_ms: f32,
) -> Result<HistoryEntry> {
    let now = Utc::now();
    let short_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let tag = if is_bmw_m4 { "bmw_m4" } else { "other" };
    let base = format!("{}_{}_{}", now.format("%Y%m%d_%H%M%S"), tag, short_id);
    let img_filename = format!("{base}.jpg");
    let meta_filename = format!("{base}.json");

    let mut boxes: Vec<(BoundingBox, String, f32)> = detections
        .iter()
        .map(|d| {
            // Color tier & badge % both reflect BMW M4 probability (<=50 red, <=75 yellow, >75 green).
            let bmw_pct = d.classification.probability * 100.0;
            let lbl = format!("{} {:.0}%", d.classification.verdict, bmw_pct);
            (d.bbox.clone(), lbl, bmw_pct)
        })
        .collect();
    // Draw non-M4/background boxes first so the primary BMW M4 label sits cleanly on top.
    boxes.reverse();

    let annotated = draw_m4_annotations(img, &boxes);
    let mut jpeg_buf = Vec::new();
    let mut cursor = Cursor::new(&mut jpeg_buf);
    JpegEncoder::new_with_quality(&mut cursor, 90)
        .encode_image(&annotated)
        .context("Failed to encode history JPEG")?;

    fs::write(captures_dir.join(&img_filename), &jpeg_buf)?;

    let (bmw_top5_sim, other_top5_sim, margin) = detections
        .first()
        .map(|d| {
            (
                d.classification.bmw_top5_sim,
                d.classification.other_top5_sim,
                d.classification.margin,
            )
        })
        .unwrap_or((0.0, 0.0, 0.0));

    let entry = HistoryEntry {
        id: short_id,
        filename: img_filename,
        timestamp: now,
        source_name: source_name.to_string(),
        verdict: verdict.to_string(),
        is_bmw_m4,
        confidence,
        bmw_top5_sim,
        other_top5_sim,
        margin,
        car_count: detections.len(),
        total_ms: (total_ms * 100.0).round() / 100.0,
    };

    fs::write(
        captures_dir.join(&meta_filename),
        serde_json::to_string_pretty(&entry)?,
    )?;
    Ok(entry)
}

pub fn list_history(captures_dir: &Path) -> Vec<HistoryEntry> {
    let Ok(entries) = fs::read_dir(captures_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(item) = serde_json::from_str::<HistoryEntry>(&raw) {
                    if captures_dir.join(&item.filename).exists() {
                        out.push(item);
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    out
}

pub fn delete_history(captures_dir: &Path, filename: &str) -> Result<()> {
    if filename.contains("..") || filename.contains('/') || filename.contains('\\') {
        return Err(anyhow!("Nama file tidak valid"));
    }
    if !filename.ends_with(".jpg") {
        return Err(anyhow!("Ekstensi file harus .jpg"));
    }
    let img_path = captures_dir.join(filename);
    if !img_path.exists() {
        return Err(anyhow!("File tidak ditemukan"));
    }
    fs::remove_file(&img_path)?;
    let meta_path = captures_dir.join(format!("{}.json", filename.trim_end_matches(".jpg")));
    if meta_path.exists() {
        let _ = fs::remove_file(meta_path);
    }
    Ok(())
}

pub fn history_to_csv(items: &[HistoryEntry]) -> String {
    let mut out = String::from("id,timestamp,source_name,verdict,confidence,bmw_top5_sim,other_top5_sim,margin,car_count,total_ms,filename\n");
    for it in items {
        out.push_str(&format!(
            "{},{},{},{},{:.3},{:.3},{:.3},{:.4},{},{:.2},{}\n",
            it.id,
            it.timestamp.to_rfc3339(),
            csv_escape(&it.source_name),
            csv_escape(&it.verdict),
            it.confidence,
            it.bmw_top5_sim,
            it.other_top5_sim,
            it.margin,
            it.car_count,
            it.total_ms,
            csv_escape(&it.filename),
        ));
    }
    out
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
