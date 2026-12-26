use crate::classifier::{CarClassification, ClipClassifier, ValidationMetrics};
use crate::classes::ClassRegistry;
use crate::detector::{BoundingBox, YoloDetector};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzedCar {
    pub bbox: BoundingBox,
    pub yolo_label: String,
    pub yolo_confidence: f32,
    pub is_fallback_fullframe: bool,
    pub classification: CarClassification,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzeResponse {
    pub frame_width: u32,
    pub frame_height: u32,
    pub has_car: bool,
    pub is_bmw_m4: bool,
    pub verdict: String, // "BMW M4" | "Bukan BMW M4" | "Tidak Ada Mobil"
    pub confidence: f32,
    pub detections: Vec<AnalyzedCar>,
    pub primary: Option<CarClassification>,
    pub yolo_ms: f32,
    pub clip_ms: f32,
    pub total_ms: f32,
    pub saved_history: Option<HistoryEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: String,
    pub filename: String,
    pub timestamp: DateTime<Utc>,
    pub source_name: String,
    pub verdict: String,
    pub is_bmw_m4: bool,
    pub confidence: f32,
    pub bmw_top5_sim: f32,
    pub other_top5_sim: f32,
    pub margin: f32,
    pub car_count: usize,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionStats {
    pub total_analyzed: u64,
    pub bmw_m4_hits: u64,
    pub non_bmw_hits: u64,
    pub no_car_hits: u64,
    pub avg_total_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub yolo_loaded: bool,
    pub yolo_model: String,
    pub yolo_provider: String,
    pub clip_loaded: bool,
    pub clip_model: String,
    pub clip_provider: String,
    pub index_ready: bool,
    pub index_metrics: Option<ValidationMetrics>,
    pub bmw_dataset_count: usize,
    pub other_dataset_count: usize,
}

#[derive(Clone)]
pub struct AppState {
    pub detector: Arc<Mutex<Option<YoloDetector>>>,
    pub classifier: Arc<Mutex<Option<ClipClassifier>>>,
    pub classes: Arc<ClassRegistry>,
    pub stats: Arc<RwLock<SessionStats>>,
    pub captures_dir: PathBuf,
    pub dataset_dir: PathBuf,
    pub index_path: PathBuf,
    pub started_at: DateTime<Utc>,
}

pub fn update_stats(stats: &mut SessionStats, verdict: &str, total_ms: f32) {
    stats.total_analyzed += 1;
    match verdict {
        "BMW M4" => stats.bmw_m4_hits += 1,
        "Bukan BMW M4" => stats.non_bmw_hits += 1,
        _ => stats.no_car_hits += 1,
    }
    if stats.total_analyzed == 1 {
        stats.avg_total_ms = total_ms;
    } else {
        stats.avg_total_ms = stats.avg_total_ms * 0.8 + total_ms * 0.2;
    }
}
