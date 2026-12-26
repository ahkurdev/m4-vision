mod api;
mod classes;
mod classifier;
mod detector;
mod state;
mod storage;

use anyhow::Result;
use chrono::Utc;
use classes::ClassRegistry;
use classifier::ClipClassifier;
use detector::{DetectParams, YoloDetector};
use image::RgbImage;
use state::{AppState, SessionStats};
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::RwLock;
use tracing_subscriber::EnvFilter;

fn detect_project_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("dataset/coco_classes.json").exists() && cwd.join("static/index.html").exists() {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            if ancestor.join("dataset/coco_classes.json").exists()
                && ancestor.join("static/index.html").exists()
            {
                return ancestor.to_path_buf();
            }
        }
    }
    cwd
}

fn wait_before_exit() {
    if cfg!(windows) {
        print!("\nTekan Enter untuk menutup jendela...");
        let _ = io::stdout().flush();
        let mut buf = String::new();
        let _ = io::stdin().read_line(&mut buf);
    }
}

fn parse_port_host() -> (String, u16) {
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--host" if i + 1 < raw.len() => {
                host = raw[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < raw.len() => {
                if let Ok(p) = raw[i + 1].parse() {
                    port = p;
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    (host, port)
}

fn pick_yolo_model(models_dir: &Path) -> PathBuf {
    for candidate in ["yolov8s.onnx", "yolov8m.onnx", "yolov8n.onnx", "yolov8l.onnx"] {
        let p = models_dir.join(candidate);
        if p.exists() {
            return p;
        }
    }
    models_dir.join("yolov8s.onnx")
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("\n[ERROR] {err:#}");
        wait_before_exit();
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn")),
        )
        .init();

    let root = detect_project_root();
    let (host, port) = parse_port_host();

    let models_dir = root.join("models");
    let dataset_dir = root.join("dataset");
    let static_dir = root.join("static");
    let captures_dir = root.join("captures");
    let index_path = models_dir.join("bmw_m4_index.json");
    let clip_path = models_dir.join("clip_vision.onnx");
    let yolo_path = pick_yolo_model(&models_dir);
    let classes_path = dataset_dir.join("coco_classes.json");

    storage::ensure_dirs(&captures_dir, &dataset_dir)?;
    let classes = Arc::new(ClassRegistry::load(&classes_path)?);

    let mut detector_opt = match YoloDetector::load(&yolo_path, 640, 4) {
        Ok(det) => {
            tracing::info!(
                "YOLO car detector loaded: {} ({})",
                det.model_name,
                det.execution_provider
            );
            Some(det)
        }
        Err(e) => {
            tracing::warn!("YOLO belum dimuat: {e}");
            None
        }
    };

    let classifier_opt = match ClipClassifier::load(&clip_path, &index_path) {
        Ok(mut cls) => {
            tracing::info!(
                "CLIP visual encoder loaded: {} ({})",
                cls.model_name,
                cls.execution_provider
            );
            // Auto-build embedding index if missing and BMW M4 dataset exists.
            if cls.index.is_none() && dataset_dir.join("bmw_m4").exists() {
                tracing::info!("Building BMW M4 embedding index from dataset/bmw_m4 + dataset/other_cars...");
                let params = DetectParams {
                    confidence_threshold: 0.30,
                    iou_threshold: 0.45,
                    max_detections: 3,
                    filter_classes: vec![2, 5, 7],
                    alarm_classes: vec![],
                    use_indonesian_labels: true,
                };
                let mut crop_fn = |rgb: &RgbImage| -> RgbImage {
                    if let Some(det) = detector_opt.as_mut() {
                        if let Ok(r) = det.detect(rgb, &classes, &params) {
                            if let Some(best) = r.detections.into_iter().max_by(|a, b| {
                                let aa = (a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1);
                                let ab = (b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1);
                                aa.total_cmp(&ab)
                            }) {
                                let (iw, ih) = rgb.dimensions();
                                let bw = (best.bbox.x2 - best.bbox.x1).max(1.0);
                                let bh = (best.bbox.y2 - best.bbox.y1).max(1.0);
                                let x1 = (best.bbox.x1 - bw * 0.06).floor().clamp(0.0, (iw - 1) as f32) as u32;
                                let y1 = (best.bbox.y1 - bh * 0.06).floor().clamp(0.0, (ih - 1) as f32) as u32;
                                let x2 = (best.bbox.x2 + bw * 0.06).ceil().clamp((x1 + 1) as f32, iw as f32) as u32;
                                let y2 = (best.bbox.y2 + bh * 0.06).ceil().clamp((y1 + 1) as f32, ih as f32) as u32;
                                return image::imageops::crop_imm(rgb, x1, y1, (x2 - x1).max(1), (y2 - y1).max(1)).to_image();
                            }
                        }
                    }
                    rgb.clone()
                };
                match cls.build_index(&dataset_dir, &index_path, &mut crop_fn) {
                    Ok(idx) => {
                        tracing::info!(
                            "BMW M4 index built! BMW={} Other={} LOO Acc={:.1}% (Recall={:.1}%, Reject={:.1}%)",
                            idx.metrics.bmw_count,
                            idx.metrics.other_count,
                            idx.metrics.loo_accuracy_pct,
                            idx.metrics.bmw_recall_pct,
                            idx.metrics.other_reject_pct
                        );
                    }
                    Err(e) => tracing::warn!("Gagal membangun index BMW M4: {e}"),
                }
            }
            Some(cls)
        }
        Err(e) => {
            tracing::warn!("CLIP visual encoder belum dimuat: {e}");
            None
        }
    };

    let state = AppState {
        detector: Arc::new(Mutex::new(detector_opt)),
        classifier: Arc::new(Mutex::new(classifier_opt)),
        classes,
        stats: Arc::new(RwLock::new(SessionStats::default())),
        captures_dir,
        dataset_dir,
        index_path,
        started_at: Utc::now(),
    };

    let app = api::build_router(state, static_dir);
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    println!();
    println!("============================================");
    println!("  M4 Vision - BMW M4 Object Detection");
    println!("  Dashboard : http://{addr}");
    println!("  Mode      : Upload Gambar (Tanpa Kamera)");
    println!("  Pipeline  : YOLOv8 + CLIP ViT-B/32");
    println!("  (Biarkan jendela ini tetap terbuka)");
    println!("============================================");
    println!();

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
