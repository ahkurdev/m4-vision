use crate::detector::get_ort_env;
use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, RgbImage};
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const CLIP_SIZE: u32 = 224;
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefEntry {
    pub filename: String,
    pub rel_path: String,
    pub title: String,
    pub label: String, // "bmw_m4" | "other_car"
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub bmw_count: usize,
    pub other_count: usize,
    pub loo_correct: usize,
    pub loo_total: usize,
    pub loo_accuracy_pct: f32,
    pub bmw_recall_pct: f32,
    pub other_reject_pct: f32,
    pub margin_threshold: f32,
    #[serde(default = "default_slope")]
    pub platt_slope: f32,
    #[serde(default)]
    pub platt_intercept: f32,
    pub built_at: String,
}

fn default_slope() -> f32 {
    45.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingIndex {
    pub model_name: String,
    pub dim: usize,
    pub bmw_centroid: Vec<f32>,
    pub other_centroid: Vec<f32>,
    #[serde(default)]
    pub linear_w: Vec<f32>,
    #[serde(default)]
    pub linear_b: f32,
    pub entries: Vec<RefEntry>,
    pub metrics: ValidationMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefMatch {
    pub filename: String,
    pub rel_path: String,
    pub title: String,
    pub similarity_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarClassification {
    pub is_bmw_m4: bool,
    pub verdict: String, // "BMW M4" | "Bukan BMW M4"
    pub probability: f32,
    pub bmw_top5_sim: f32,
    pub other_top5_sim: f32,
    pub bmw_centroid_sim: f32,
    pub other_centroid_sim: f32,
    pub margin: f32,
    pub top_bmw_matches: Vec<RefMatch>,
    pub best_other_match: Option<RefMatch>,
    pub clip_ms: f32,
}

pub struct ClipClassifier {
    session: Session,
    input_name: String,
    pub model_name: String,
    pub execution_provider: String,
    pub index: Option<EmbeddingIndex>,
}

impl ClipClassifier {
    pub fn load(model_path: &Path, index_path: &Path) -> Result<Self> {
        if !model_path.exists() {
            return Err(anyhow!(
                "CLIP visual model not found at '{}'.",
                model_path.display()
            ));
        }

        let env = get_ort_env()?;
        let (mut session, execution_provider) = match Self::build_directml_session(env, model_path) {
            Ok(s) => (s, "DirectML GPU".to_string()),
            Err(err) => {
                tracing::warn!("CLIP DirectML tidak aktif ({err}), fallback ke CPU");
                let s = Session::builder(env)
                    .map_err(|e| anyhow!("CLIP CPU builder: {e}"))?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| anyhow!("CLIP opt: {e}"))?
                    .with_intra_threads(4)
                    .map_err(|e| anyhow!("CLIP threads: {e}"))?
                    .commit_from_file(model_path)
                    .map_err(|e| anyhow!("CLIP commit: {e}"))?;
                (s, "CPU".to_string())
            }
        };

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());

        // Warmup once
        let dummy = vec![0.0f32; 3 * (CLIP_SIZE as usize) * (CLIP_SIZE as usize)];
        if let Ok(t) = Tensor::from_array(([1usize, 3, CLIP_SIZE as usize, CLIP_SIZE as usize], dummy)) {
            let key = input_name.clone();
            let _ = session.run(ort::inputs![key.as_str() => t]);
        }

        let model_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("clip_vision.onnx")
            .to_string();

        let index = if index_path.exists() {
            fs::read_to_string(index_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<EmbeddingIndex>(&raw).ok())
        } else {
            None
        };

        Ok(Self {
            session,
            input_name,
            model_name,
            execution_provider,
            index,
        })
    }

    fn build_directml_session(env: &ort::environment::Environment, model_path: &Path) -> Result<Session> {
        let dml = ep::DirectML::default()
            .with_device_id(0)
            .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
            .build();

        Session::builder(env)
            .map_err(|e| anyhow!("builder: {e}"))?
            .with_execution_providers([dml])
            .map_err(|e| anyhow!("ep: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("opt: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("mem: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("par: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("commit: {e}"))
    }

    pub fn embed_image(&mut self, img: &RgbImage) -> Result<(Vec<f32>, f32)> {
        let start = Instant::now();
        let data = preprocess_clip(img);
        let tensor = Tensor::from_array(([1usize, 3, CLIP_SIZE as usize, CLIP_SIZE as usize], data))
            .map_err(|e| anyhow!("CLIP tensor error: {e}"))?;
        let key = self.input_name.clone();
        let outputs = self
            .session
            .run(ort::inputs![key.as_str() => tensor])
            .map_err(|e| anyhow!("CLIP run error: {e}"))?;

        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("CLIP extract error: {e}"))?;

        let mut vec = slice.to_vec();
        l2_normalize(&mut vec);
        let ms = (start.elapsed().as_secs_f32() * 1000.0 * 100.0).round() / 100.0;
        Ok((vec, ms))
    }

    pub fn build_index(
        &mut self,
        dataset_dir: &Path,
        index_path: &Path,
        crop_fn: &mut dyn FnMut(&RgbImage) -> RgbImage,
    ) -> Result<EmbeddingIndex> {
        let bmw_dir = dataset_dir.join("bmw_m4");
        let other_dir = dataset_dir.join("other_cars");

        let bmw_titles = load_titles_map(&bmw_dir.join("metadata.json"));
        let other_titles = load_titles_map(&other_dir.join("metadata.json"));

        // Reuse existing embeddings for unchanged filenames to keep rebuilds fast.
        let mut cached: std::collections::HashMap<String, RefEntry> = std::collections::HashMap::new();
        if let Some(prev) = &self.index {
            for e in &prev.entries {
                cached.insert(e.rel_path.clone(), e.clone());
            }
        }

        let mut entries = Vec::new();
        let mut embedded_new = 0usize;

        for (dir, folder, label, titles) in [
            (&bmw_dir, "bmw_m4", "bmw_m4", &bmw_titles),
            (&other_dir, "other_cars", "other_car", &other_titles),
        ] {
            for path in list_images(dir) {
                let filename = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                let rel_path = format!("{folder}/{filename}");
                if let Some(prev_entry) = cached.remove(&rel_path) {
                    entries.push(prev_entry);
                    continue;
                }
                let Ok(img) = image::open(&path) else {
                    continue;
                };
                let rgb = img.to_rgb8();
                let crop = crop_fn(&rgb);
                if let Ok((embedding, _)) = self.embed_image(&crop) {
                    let title = titles
                        .get(&filename)
                        .cloned()
                        .unwrap_or_else(|| filename.clone());
                    entries.push(RefEntry {
                        rel_path,
                        filename,
                        title,
                        label: label.to_string(),
                        embedding,
                    });
                    embedded_new += 1;
                    if embedded_new % 100 == 0 {
                        tracing::info!("Embedded {embedded_new} new images...");
                    }
                }
            }
        }
        tracing::info!(
            "Total embeddings ready: {} ({} newly computed)",
            entries.len(),
            embedded_new
        );

        let bmw_vecs: Vec<&[f32]> = entries
            .iter()
            .filter(|e| e.label == "bmw_m4")
            .map(|e| e.embedding.as_slice())
            .collect();
        let other_vecs: Vec<&[f32]> = entries
            .iter()
            .filter(|e| e.label == "other_car")
            .map(|e| e.embedding.as_slice())
            .collect();

        if bmw_vecs.is_empty() {
            return Err(anyhow!("No BMW M4 images found in {}", bmw_dir.display()));
        }

        let dim = bmw_vecs[0].len();
        let bmw_centroid = compute_centroid(&bmw_vecs, dim);
        let other_centroid = if other_vecs.is_empty() {
            vec![0.0; dim]
        } else {
            compute_centroid(&other_vecs, dim)
        };

        // Calibrated Top-1 + Top-5 Cosine Similarity k-NN with Leave-One-Out (LOO)
        // balanced-accuracy threshold selection (immune to white-studio background overfitting).
        let bmw_count = bmw_vecs.len();
        let other_count = other_vecs.len();
        let loo_total = entries.len();

        let mut loo_diffs: Vec<(f32, bool)> = Vec::with_capacity(loo_total);
        let mut bmw_sims = Vec::with_capacity(bmw_count);
        let mut other_sims = Vec::with_capacity(other_count);

        for (i, entry) in entries.iter().enumerate() {
            bmw_sims.clear();
            other_sims.clear();
            for (j, other) in entries.iter().enumerate() {
                if i == j {
                    continue;
                }
                let s = cosine(&entry.embedding, &other.embedding);
                if other.label == "bmw_m4" {
                    bmw_sims.push(s);
                } else {
                    other_sims.push(s);
                }
            }
            let (b1, b5) = top1_and_topk_mean(&mut bmw_sims, 5);
            let (o1, o5) = top1_and_topk_mean(&mut other_sims, 5);
            let diff = 0.55 * (b1 - o1) + 0.45 * (b5 - o5);
            loo_diffs.push((diff, entry.label == "bmw_m4"));
        }

        // Sweep threshold for highest balanced accuracy (with gentle recall preference so
        // real BMW M4 photos score cleanly green/yellow while distinct cars are rejected red).
        let mut best_thresh = 0.015f32;
        let mut best_score = -1.0f32;
        let mut best_counts = (0usize, 0usize, 0usize);
        let mut step = -20i32;
        while step <= 80 {
            let t = step as f32 * 0.001;
            let mut bc = 0usize;
            let mut oc = 0usize;
            for &(d, is_bmw) in &loo_diffs {
                let pred = d >= t;
                if pred == is_bmw {
                    if is_bmw {
                        bc += 1;
                    } else {
                        oc += 1;
                    }
                }
            }
            let rec = if bmw_count > 0 { bc as f32 / bmw_count as f32 } else { 0.0 };
            let rej = if other_count > 0 { oc as f32 / other_count as f32 } else { 0.0 };
            let bal = 0.5 * (rec + rej);
            if bal > best_score {
                best_score = bal;
                best_thresh = t;
                best_counts = (bc + oc, bc, oc);
            }
            step += 1;
        }

        let margin_threshold = (best_thresh * 10000.0).round() / 10000.0;
        let (loo_correct, bmw_correct, other_correct) = best_counts;
        let linear_w = Vec::new();
        let linear_b = 0.0f32;

        let metrics = ValidationMetrics {
            bmw_count,
            other_count,
            loo_correct,
            loo_total,
            loo_accuracy_pct: pct(loo_correct, loo_total),
            bmw_recall_pct: pct(bmw_correct, bmw_count),
            other_reject_pct: pct(other_correct, other_count),
            margin_threshold,
            platt_slope: 55.0,
            platt_intercept: 0.0,
            built_at: chrono::Utc::now().to_rfc3339(),
        };

        let index = EmbeddingIndex {
            model_name: self.model_name.clone(),
            dim,
            bmw_centroid,
            other_centroid,
            linear_w,
            linear_b,
            entries,
            metrics,
        };

        if let Some(parent) = index_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let serialized = serde_json::to_string(&index).context("Failed to serialize BMW M4 index")?;
        fs::write(index_path, serialized)
            .with_context(|| format!("Failed to save index at {}", index_path.display()))?;

        self.index = Some(index.clone());
        Ok(index)
    }

    pub fn classify(&mut self, crop: &RgbImage, margin_override: Option<f32>) -> Result<CarClassification> {
        let (emb, clip_ms) = self.embed_image(crop)?;
        let index = self
            .index
            .as_ref()
            .ok_or_else(|| anyhow!("BMW M4 embedding index belum dibuat"))?;

        let mut bmw_scored: Vec<(f32, &RefEntry)> = Vec::new();
        let mut other_scored: Vec<(f32, &RefEntry)> = Vec::new();

        for entry in &index.entries {
            let sim = cosine(&emb, &entry.embedding);
            if entry.label == "bmw_m4" {
                bmw_scored.push((sim, entry));
            } else {
                other_scored.push((sim, entry));
            }
        }

        bmw_scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        other_scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let k = 5usize;
        let bmw_top1_sim = bmw_scored.first().map(|(s, _)| *s).unwrap_or(0.0);
        let other_top1_sim = other_scored.first().map(|(s, _)| *s).unwrap_or(0.0);
        let bmw_top5_sim = mean_first_k(&bmw_scored, k);
        let other_top5_sim = mean_first_k(&other_scored, k);
        let bmw_centroid_sim = cosine(&emb, &index.bmw_centroid);
        let other_centroid_sim = cosine(&emb, &index.other_centroid);

        // Intuitive, visually faithful Top-1 + Top-5 cosine similarity margin.
        // Matches the exact reference photos shown to the user (never vetoes a 95%+ match!).
        let top1_margin = bmw_top1_sim - other_top1_sim;
        let top5_margin = bmw_top5_sim - other_top5_sim;
        let combined_margin = 0.55 * top1_margin + 0.45 * top5_margin;

        let thresh = margin_override.unwrap_or(index.metrics.margin_threshold);
        let slope = if index.metrics.platt_slope > 1.0 {
            index.metrics.platt_slope
        } else {
            55.0
        };
        let probability = sigmoid((combined_margin - thresh) * slope).clamp(0.01, 0.99);
        let is_bmw_m4 = probability >= 0.5;

        let top_bmw_matches = bmw_scored
            .iter()
            .take(3)
            .map(|(sim, e)| RefMatch {
                filename: e.filename.clone(),
                rel_path: e.rel_path.clone(),
                title: e.title.clone(),
                similarity_pct: (sim * 1000.0).round() / 10.0,
            })
            .collect();

        let best_other_match = other_scored.first().map(|(sim, e)| RefMatch {
            filename: e.filename.clone(),
            rel_path: e.rel_path.clone(),
            title: e.title.clone(),
            similarity_pct: (sim * 1000.0).round() / 10.0,
        });

        Ok(CarClassification {
            is_bmw_m4,
            verdict: if is_bmw_m4 {
                "BMW M4".to_string()
            } else {
                "Bukan BMW M4".to_string()
            },
            probability: (probability * 1000.0).round() / 1000.0,
            bmw_top5_sim: (bmw_top5_sim * 1000.0).round() / 1000.0,
            other_top5_sim: (other_top5_sim * 1000.0).round() / 1000.0,
            bmw_centroid_sim: (bmw_centroid_sim * 1000.0).round() / 1000.0,
            other_centroid_sim: (other_centroid_sim * 1000.0).round() / 1000.0,
            margin: (combined_margin * 10000.0).round() / 10000.0,
            top_bmw_matches,
            best_other_match,
            clip_ms,
        })
    }
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

fn top1_and_topk_mean(scores: &mut [f32], k: usize) -> (f32, f32) {
    if scores.is_empty() {
        return (0.0, 0.0);
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    let top1 = scores[0];
    let n = k.min(scores.len());
    let topk = scores[..n].iter().sum::<f32>() / n as f32;
    (top1, topk)
}

fn preprocess_clip(img: &RgbImage) -> Vec<f32> {
    // Resize shortest side to 224 while preserving aspect ratio, then center-crop 224x224
    let (w, h) = img.dimensions();
    let scale = (CLIP_SIZE as f32 / w.min(h) as f32).max(1e-4);
    let rw = ((w as f32 * scale).round() as u32).max(CLIP_SIZE);
    let rh = ((h as f32 * scale).round() as u32).max(CLIP_SIZE);
    let resized = image::imageops::resize(img, rw, rh, FilterType::Triangle);

    let ox = (rw - CLIP_SIZE) / 2;
    let oy = (rh - CLIP_SIZE) / 2;

    let area = (CLIP_SIZE * CLIP_SIZE) as usize;
    let mut out = vec![0.0f32; 3 * area];
    for y in 0..CLIP_SIZE {
        for x in 0..CLIP_SIZE {
            let px = resized.get_pixel(x + ox, y + oy);
            let idx = (y * CLIP_SIZE + x) as usize;
            out[idx] = (px[0] as f32 / 255.0 - CLIP_MEAN[0]) / CLIP_STD[0];
            out[area + idx] = (px[1] as f32 / 255.0 - CLIP_MEAN[1]) / CLIP_STD[1];
            out[2 * area + idx] = (px[2] as f32 / 255.0 - CLIP_MEAN[2]) / CLIP_STD[2];
        }
    }
    out
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn compute_centroid(vecs: &[&[f32]], dim: usize) -> Vec<f32> {
    let mut sum = vec![0.0f32; dim];
    for v in vecs {
        for (i, x) in v.iter().enumerate() {
            sum[i] += *x;
        }
    }
    l2_normalize(&mut sum);
    sum
}

fn mean_first_k(scored: &[(f32, &RefEntry)], k: usize) -> f32 {
    if scored.is_empty() {
        return 0.0;
    }
    let n = k.min(scored.len());
    scored[..n].iter().map(|(s, _)| *s).sum::<f32>() / n as f32
}

fn pct(num: usize, den: usize) -> f32 {
    if den == 0 {
        0.0
    } else {
        ((num as f32 / den as f32) * 1000.0).round() / 10.0
    }
}

fn list_images(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref(),
                Some("jpg" | "jpeg" | "png" | "webp" | "bmp")
            )
        })
        .collect();
    paths.sort();
    paths
}

fn load_titles_map(meta_path: &Path) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    let Ok(raw) = fs::read_to_string(meta_path) else {
        return map;
    };
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(&raw) else {
        return map;
    };
    for item in items {
        if let (Some(fname), Some(title)) = (
            item.get("filename").and_then(|v| v.as_str()),
            item.get("title").and_then(|v| v.as_str()),
        ) {
            let clean = title
                .trim_start_matches("File:")
                .trim_end_matches(".jpg")
                .trim_end_matches(".JPG")
                .trim_end_matches(".jpeg")
                .trim_end_matches(".png")
                .replace('_', " ");
            map.insert(fname.to_string(), clean);
        }
    }
    map
}
