use crate::detector::{BoundingBox, DetectParams};
use crate::state::{update_stats, AnalyzeResponse, AnalyzedCar, AppState, SystemInfo};
use crate::storage;
use axum::{
    extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use image::{imageops, RgbImage};
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use uuid::Uuid;

pub fn build_router(state: AppState, static_dir: PathBuf) -> Router {
    let captures_dir = state.captures_dir.clone();
    let dataset_dir = state.dataset_dir.clone();

    Router::new()
        .route("/api/status", get(get_status))
        .route("/api/analyze", post(analyze_image))
        .route("/api/dataset", get(get_dataset))
        .route("/api/dataset/upload", post(upload_dataset_bmw))
        .route("/api/dataset/test", post(test_dataset_image))
        .route("/api/index/rebuild", post(rebuild_index))
        .route("/api/history", get(get_history))
        .route("/api/history/{filename}", delete(remove_history))
        .route("/api/history/export", get(export_history_csv))
        .route("/api/stats/reset", post(reset_stats))
        .nest_service("/captures", ServeDir::new(captures_dir))
        .nest_service("/dataset-files", ServeDir::new(dataset_dir))
        .fallback_service(ServeDir::new(static_dir))
        .layer(DefaultBodyLimit::max(24 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn count_images(dir: &std::path::Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            matches!(
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref(),
                Some("jpg" | "jpeg" | "png" | "webp" | "bmp")
            )
        })
        .count()
}

async fn get_status(State(state): State<AppState>) -> impl IntoResponse {
    let (yolo_loaded, yolo_model, yolo_provider) = state
        .detector
        .lock()
        .ok()
        .and_then(|g| {
            g.as_ref()
                .map(|d| (true, d.model_name.clone(), d.execution_provider.clone()))
        })
        .unwrap_or((false, "none".to_string(), "none".to_string()));

    let (clip_loaded, clip_model, clip_provider, index_ready, index_metrics) = state
        .classifier
        .lock()
        .ok()
        .and_then(|g| {
            g.as_ref().map(|c| {
                (
                    true,
                    c.model_name.clone(),
                    c.execution_provider.clone(),
                    c.index.is_some(),
                    c.index.as_ref().map(|i| i.metrics.clone()),
                )
            })
        })
        .unwrap_or((false, "none".to_string(), "none".to_string(), false, None));

    let info = SystemInfo {
        yolo_loaded,
        yolo_model,
        yolo_provider,
        clip_loaded,
        clip_model,
        clip_provider,
        index_ready,
        index_metrics,
        bmw_dataset_count: count_images(&state.dataset_dir.join("bmw_m4")),
        other_dataset_count: count_images(&state.dataset_dir.join("other_cars")),
    };

    let stats = state.stats.read().await.clone();
    Json(serde_json::json!({
        "system": info,
        "stats": stats,
        "uptime_secs": (chrono::Utc::now() - state.started_at).num_seconds().max(0),
    }))
}

#[derive(Debug, Deserialize)]
struct AnalyzeQuery {
    #[serde(default)]
    save: bool,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    allow_fallback: Option<bool>,
}

async fn analyze_image(
    State(state): State<AppState>,
    Query(query): Query<AnalyzeQuery>,
    body: axum::body::Bytes,
) -> Response {
    if body.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "File gambar kosong" })),
        )
            .into_response();
    }

    let dyn_img = match image::load_from_memory(&body) {
        Ok(i) => i,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("Gagal membaca gambar: {e}") })),
            )
                .into_response();
        }
    };
    let rgb = dyn_img.to_rgb8();
    let source_name = query.name.unwrap_or_else(|| "upload.jpg".to_string());
    let allow_fallback = query.allow_fallback.unwrap_or(true);

    match run_pipeline(&state, rgb, &source_name, query.save, allow_fallback).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn run_pipeline(
    state: &AppState,
    rgb: RgbImage,
    source_name: &str,
    save_history: bool,
    allow_fallback: bool,
) -> anyhow::Result<AnalyzeResponse> {
    let detector_arc = state.detector.clone();
    let classifier_arc = state.classifier.clone();
    let classes_arc = state.classes.clone();
    let rgb_work = rgb.clone();

    let (w, h) = (rgb.width(), rgb.height());
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<AnalyzedCar>, bool, f32, f32, f32)> {
        let total_start = Instant::now();

        // Stage 1: YOLO detects car/truck/bus bounding boxes
        let params = DetectParams {
            confidence_threshold: 0.30,
            iou_threshold: 0.45,
            max_detections: 10,
            // COCO class IDs: 2 = car, 5 = bus, 7 = truck
            filter_classes: vec![2, 5, 7],
            alarm_classes: vec![],
            use_indonesian_labels: true,
        };

        let mut car_boxes: Vec<(BoundingBox, String, f32, bool)> = Vec::new();
        let mut yolo_ms = 0.0f32;
        if let Ok(mut det_guard) = detector_arc.lock() {
            if let Some(det) = det_guard.as_mut() {
                let yres = det.detect(&rgb_work, &classes_arc, &params)?;
                yolo_ms = yres.timing.total_ms;
                for d in yres.detections {
                    // Focus mainly on foreground cars; ignore tiny background specks (<5% area)
                    let bw = (d.bbox.x2 - d.bbox.x1).max(0.0);
                    let bh = (d.bbox.y2 - d.bbox.y1).max(0.0);
                    let area_ratio = (bw * bh) / ((w * h).max(1) as f32);
                    if area_ratio >= 0.05 {
                        car_boxes.push((d.bbox, d.label, d.confidence, false));
                    }
                }
            }
        }

        // If no car bbox found, optionally check full frame with CLIP for tight closeups
        let had_yolo_car = !car_boxes.is_empty();
        if car_boxes.is_empty() && allow_fallback {
            car_boxes.push((
                BoundingBox {
                    x1: 0.0,
                    y1: 0.0,
                    x2: w as f32,
                    y2: h as f32,
                },
                "mobil".to_string(),
                1.0,
                true,
            ));
        }

        // Stage 2: CLIP ViT-B/32 visual verification against 100 BMW M4 + negative cars
        let mut analyzed = Vec::new();
        let mut clip_ms_total = 0.0f32;

        {
            let mut cls_guard = classifier_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("Classifier lock poisoned"))?;
            let cls = cls_guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("CLIP visual model belum dimuat"))?;

            for (bbox, label, yolo_conf, is_fallback) in car_boxes {
                let crop = if is_fallback {
                    rgb_work.clone()
                } else {
                    crop_with_padding(&rgb_work, &bbox, 0.06)
                };
                let c = cls.classify(&crop, None)?;
                clip_ms_total += c.clip_ms;

                // If it was a full-frame fallback (no YOLO car detected), reject random non-car photos
                // unless visual similarity to BMW M4 is genuinely strong.
                if is_fallback && c.bmw_top5_sim < 0.72 {
                    continue;
                }

                analyzed.push(AnalyzedCar {
                    bbox,
                    yolo_label: label,
                    yolo_confidence: yolo_conf,
                    is_fallback_fullframe: is_fallback,
                    classification: c,
                });
            }
        }

        // Sort largest (foreground subject) car first so tiny background cars never hijack the verdict.
        analyzed.sort_by(|a, b| {
            let area_a = (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1);
            let area_b = (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1);
            area_b.total_cmp(&area_a)
        });
        let has_car = had_yolo_car || !analyzed.is_empty();
        let total_ms = (total_start.elapsed().as_secs_f32() * 1000.0 * 100.0).round() / 100.0;
        Ok((analyzed, has_car, yolo_ms, (clip_ms_total * 100.0).round() / 100.0, total_ms))
    })
    .await??;

    let (detections, has_car, yolo_ms, clip_ms, total_ms) = res;
    let primary = detections.first().map(|d| d.classification.clone());
    let is_bmw_m4 = primary.as_ref().map(|p| p.is_bmw_m4).unwrap_or(false);
    let verdict = if !has_car {
        "Tidak Ada Mobil".to_string()
    } else if is_bmw_m4 {
        "BMW M4".to_string()
    } else {
        "Bukan BMW M4".to_string()
    };

    let confidence = primary
        .as_ref()
        .map(|p| if is_bmw_m4 { p.probability } else { 1.0 - p.probability })
        .unwrap_or(0.0);

    {
        let mut stats = state.stats.write().await;
        update_stats(&mut stats, &verdict, total_ms);
    }

    let saved_history = if save_history && !detections.is_empty() {
        storage::save_history(
            &state.captures_dir,
            &rgb,
            source_name,
            &verdict,
            is_bmw_m4,
            confidence,
            &detections,
            total_ms,
        )
        .ok()
    } else {
        None
    };

    Ok(AnalyzeResponse {
        frame_width: w,
        frame_height: h,
        has_car,
        is_bmw_m4,
        verdict,
        confidence: (confidence * 1000.0).round() / 1000.0,
        detections,
        primary,
        yolo_ms,
        clip_ms,
        total_ms,
        saved_history,
    })
}

fn crop_with_padding(img: &RgbImage, bbox: &BoundingBox, pad_frac: f32) -> RgbImage {
    let (iw, ih) = img.dimensions();
    let bw = (bbox.x2 - bbox.x1).max(1.0);
    let bh = (bbox.y2 - bbox.y1).max(1.0);
    let px = bw * pad_frac;
    let py = bh * pad_frac;

    let x1 = (bbox.x1 - px).floor().clamp(0.0, (iw - 1) as f32) as u32;
    let y1 = (bbox.y1 - py).floor().clamp(0.0, (ih - 1) as f32) as u32;
    let x2 = (bbox.x2 + px).ceil().clamp((x1 + 1) as f32, iw as f32) as u32;
    let y2 = (bbox.y2 + py).ceil().clamp((y1 + 1) as f32, ih as f32) as u32;

    imageops::crop_imm(img, x1, y1, (x2 - x1).max(1), (y2 - y1).max(1)).to_image()
}

async fn get_dataset(State(state): State<AppState>) -> impl IntoResponse {
    let ds = state.dataset_dir.clone();
    let data = tokio::task::spawn_blocking(move || {
        let load_split = |folder: &str| -> Vec<serde_json::Value> {
            let dir = ds.join(folder);
            let meta_map = load_meta_titles(&dir.join("metadata.json"));
            let Ok(entries) = fs::read_dir(&dir) else {
                return Vec::new();
            };
            let mut items: Vec<serde_json::Value> = entries
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let ext = p.extension()?.to_str()?.to_ascii_lowercase();
                    if !matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp" | "bmp") {
                        return None;
                    }
                    let fname = p.file_name()?.to_str()?.to_string();
                    let title = meta_map.get(&fname).cloned().unwrap_or_else(|| fname.clone());
                    Some(serde_json::json!({
                        "filename": fname,
                        "rel_path": format!("{folder}/{fname}"),
                        "url": format!("/dataset-files/{folder}/{fname}"),
                        "title": title,
                    }))
                })
                .collect();
            items.sort_by(|a, b| {
                a.get("filename")
                    .and_then(|v| v.as_str())
                    .cmp(&b.get("filename").and_then(|v| v.as_str()))
            });
            items
        };

        let bmw = load_split("bmw_m4");
        let other = load_split("other_cars");
        serde_json::json!({
            "bmw_m4": bmw,
            "other_cars": other,
        })
    })
    .await
    .unwrap_or_else(|_| serde_json::json!({ "bmw_m4": [], "other_cars": [] }));

    Json(data)
}

fn load_meta_titles(path: &std::path::Path) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return map;
    };
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(&raw) else {
        return map;
    };
    for it in items {
        if let (Some(f), Some(t)) = (
            it.get("filename").and_then(|v| v.as_str()),
            it.get("title").and_then(|v| v.as_str()),
        ) {
            let clean = t
                .trim_start_matches("File:")
                .trim_end_matches(".jpg")
                .trim_end_matches(".JPG")
                .trim_end_matches(".jpeg")
                .trim_end_matches(".png")
                .replace('_', " ");
            map.insert(f.to_string(), clean);
        }
    }
    map
}

#[derive(Debug, Deserialize)]
struct TestDatasetReq {
    rel_path: String,
    #[serde(default)]
    save: bool,
}

async fn test_dataset_image(
    State(state): State<AppState>,
    Json(req): Json<TestDatasetReq>,
) -> Response {
    let norm = req.rel_path.replace('\\', "/");
    if norm.contains("..")
        || norm.starts_with('/')
        || (!norm.starts_with("bmw_m4/") && !norm.starts_with("other_cars/"))
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Path dataset tidak valid" })),
        )
            .into_response();
    }

    let full = state.dataset_dir.join(&norm);
    let Ok(bytes) = fs::read(&full) else {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "File dataset tidak ditemukan" })),
        )
            .into_response();
    };
    let Ok(img) = image::load_from_memory(&bytes) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Gagal decode gambar dataset" })),
        )
            .into_response();
    };

    match run_pipeline(&state, img.to_rgb8(), &norm, req.save, true).await {
        Ok(mut resp) => {
            let mut v = serde_json::to_value(&mut resp).unwrap_or_default();
            if let Some(obj) = v.as_object_mut() {
                obj.insert(
                    "image_url".to_string(),
                    serde_json::Value::String(format!("/dataset-files/{norm}")),
                );
            }
            (StatusCode::OK, Json(v)).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn upload_dataset_bmw(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let out_dir = state.dataset_dir.join("bmw_m4");
    let _ = fs::create_dir_all(&out_dir);
    let mut saved = Vec::new();

    while let Ok(Some(field)) = multipart.next_field().await {
        let Ok(data) = field.bytes().await else {
            continue;
        };
        let Ok(img) = image::load_from_memory(&data) else {
            continue;
        };
        let id = Uuid::new_v4().simple().to_string()[..6].to_string();
        let fname = format!("bmw_m4_user_{id}.jpg");
        if img.to_rgb8().save(out_dir.join(&fname)).is_ok() {
            saved.push(fname);
        }
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({ "saved": saved, "count": saved.len() })),
    )
        .into_response()
}

async fn rebuild_index(State(state): State<AppState>) -> Response {
    let detector_arc = state.detector.clone();
    let classifier_arc = state.classifier.clone();
    let classes_arc = state.classes.clone();
    let ds = state.dataset_dir.clone();
    let idx_path = state.index_path.clone();

    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<crate::classifier::ValidationMetrics> {
        let params = DetectParams {
            confidence_threshold: 0.30,
            iou_threshold: 0.45,
            max_detections: 3,
            filter_classes: vec![2, 5, 7],
            alarm_classes: vec![],
            use_indonesian_labels: true,
        };

        let mut crop_fn = |rgb: &RgbImage| -> RgbImage {
            if let Ok(mut dg) = detector_arc.lock() {
                if let Some(det) = dg.as_mut() {
                    if let Ok(r) = det.detect(rgb, &classes_arc, &params) {
                        if let Some(best) = r.detections.into_iter().max_by(|a, b| {
                            let area_a = (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1);
                            let area_b = (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1);
                            area_a.total_cmp(&area_b)
                        }) {
                            return crop_with_padding(rgb, &best.bbox, 0.06);
                        }
                    }
                }
            }
            rgb.clone()
        };

        let mut cg = classifier_arc
            .lock()
            .map_err(|_| anyhow::anyhow!("Classifier lock poisoned"))?;
        let cls = cg
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("CLIP visual model belum dimuat"))?;
        let built = cls.build_index(&ds, &idx_path, &mut crop_fn)?;
        Ok(built.metrics)
    })
    .await;

    match res {
        Ok(Ok(metrics)) => (StatusCode::OK, Json(serde_json::json!({ "metrics": metrics }))).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn get_history(State(state): State<AppState>) -> impl IntoResponse {
    Json(storage::list_history(&state.captures_dir))
}

async fn remove_history(
    State(state): State<AppState>,
    AxumPath(filename): AxumPath<String>,
) -> Response {
    match storage::delete_history(&state.captures_dir, &filename) {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({ "deleted": filename }))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn export_history_csv(State(state): State<AppState>) -> impl IntoResponse {
    let items = storage::list_history(&state.captures_dir);
    let csv = storage::history_to_csv(&items);
    (
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"bmw_m4_history.csv\"",
            ),
        ],
        csv,
    )
}

async fn reset_stats(State(state): State<AppState>) -> impl IntoResponse {
    let mut stats = state.stats.write().await;
    *stats = Default::default();
    Json(stats.clone())
}
