use crate::classes::ClassRegistry;
use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, Rgb, RgbImage};
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

pub fn get_ort_env() -> Result<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env);
    ORT_ENV
        .get()
        .ok_or_else(|| anyhow!("Failed to store ONNX Runtime environment"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub class_id: usize,
    pub label: String,
    pub label_en: String,
    pub label_id: String,
    pub confidence: f32,
    pub bbox: BoundingBox,
    pub color: [u8; 3],
    pub is_alarm: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingBreakdown {
    pub preprocess_ms: f32,
    pub inference_ms: f32,
    pub postprocess_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    pub frame_width: u32,
    pub frame_height: u32,
    pub detections: Vec<Detection>,
    pub counts: BTreeMap<String, usize>,
    pub total_objects: usize,
    pub alarm_triggered: bool,
    pub alarm_labels: Vec<String>,
    pub timing: TimingBreakdown,
}

#[derive(Debug, Clone)]
pub struct DetectParams {
    pub confidence_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: usize,
    pub filter_classes: Vec<usize>,
    pub alarm_classes: Vec<usize>,
    pub use_indonesian_labels: bool,
}

pub struct YoloDetector {
    session: Session,
    input_size: usize,
    pub model_name: String,
    pub input_name: String,
    pub execution_provider: String,
}

impl YoloDetector {
    pub fn load(model_path: &Path, input_size: usize, intra_threads: usize) -> Result<Self> {
        if !model_path.exists() {
            return Err(anyhow!(
                "Model file not found at '{}'. Run scripts/download_model.ps1 to download yolov8m.onnx.",
                model_path.display()
            ));
        }

        let env = get_ort_env()?;

        let (mut session, execution_provider) = match Self::build_directml_session(env, model_path) {
            Ok(s) => (s, "DirectML GPU".to_string()),
            Err(dml_err) => {
                tracing::warn!("DirectML GPU tidak aktif ({dml_err}), fallback ke CPU");
                let s = Self::build_cpu_session(env, model_path, intra_threads)?;
                (s, "CPU".to_string())
            }
        };

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "images".to_string());

        // Warm up session once so first live camera frame has no shader-compile stall.
        let dummy = vec![0.0f32; 3 * input_size * input_size];
        if let Ok(t) = Tensor::from_array(([1usize, 3, input_size, input_size], dummy)) {
            let key = input_name.clone();
            if let Err(err) = session.run(ort::inputs![key.as_str() => t]) {
                tracing::warn!("Warmup inference failed on {execution_provider}: {err}");
            }
        }

        let model_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model.onnx")
            .to_string();

        Ok(Self {
            session,
            input_size,
            model_name,
            input_name,
            execution_provider,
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
            .map_err(|e| anyhow!("with_execution_providers(DirectML): {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("opt_level: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("memory_pattern: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("parallel_exec: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("commit: {e}"))
    }

    fn build_cpu_session(
        env: &ort::environment::Environment,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<Session> {
        Session::builder(env)
            .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| anyhow!("Failed to set intra-op thread count: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load ONNX model '{}': {e}", model_path.display()))
    }

    pub fn detect(
        &mut self,
        img: &RgbImage,
        classes: &ClassRegistry,
        params: &DetectParams,
    ) -> Result<DetectionResult> {
        let total_start = Instant::now();
        let orig_w = img.width();
        let orig_h = img.height();

        // 1. Preprocess: letterbox resize to square input_size x input_size, RGB NCHW [0..1]
        let pre_start = Instant::now();
        let (input_data, scale, pad_x, pad_y) = letterbox_to_nchw(img, self.input_size as u32);
        let input_tensor = Tensor::from_array((
            [1usize, 3, self.input_size, self.input_size],
            input_data,
        ))
        .context("Failed to build input tensor")?;
        let preprocess_ms = pre_start.elapsed().as_secs_f32() * 1000.0;

        // 2. Inference via ONNX Runtime
        let inf_start = Instant::now();
        let input_key = self.input_name.clone();
        let outputs = self
            .session
            .run(ort::inputs![input_key.as_str() => input_tensor])
            .context("ONNX Runtime inference failed")?;
        let inference_ms = inf_start.elapsed().as_secs_f32() * 1000.0;

        // 3. Postprocess: parse [1, 4+C, N] or [1, N, 4+C], rescale boxes, NMS
        let post_start = Instant::now();
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("Failed to extract f32 output tensor")?;

        let mut candidates = parse_yolo_output(
            shape,
            data,
            orig_w as f32,
            orig_h as f32,
            scale,
            pad_x,
            pad_y,
            params,
        )?;

        let kept = non_max_suppression(&mut candidates, params.iou_threshold, params.max_detections);

        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut alarm_labels: Vec<String> = Vec::new();
        let mut detections: Vec<Detection> = Vec::with_capacity(kept.len());

        for cand in kept {
            let label_en = classes.name_en(cand.class_id);
            let label_id = classes.name_id(cand.class_id);
            let label = if params.use_indonesian_labels {
                label_id.clone()
            } else {
                label_en.clone()
            };
            let is_alarm = params.alarm_classes.contains(&cand.class_id);

            *counts.entry(label.clone()).or_insert(0) += 1;
            if is_alarm && !alarm_labels.contains(&label) {
                alarm_labels.push(label.clone());
            }

            detections.push(Detection {
                class_id: cand.class_id,
                label,
                label_en,
                label_id,
                confidence: (cand.confidence * 1000.0).round() / 1000.0,
                bbox: BoundingBox {
                    x1: cand.x1,
                    y1: cand.y1,
                    x2: cand.x2,
                    y2: cand.y2,
                },
                color: classes.color_rgb(cand.class_id),
                is_alarm,
            });
        }

        let postprocess_ms = post_start.elapsed().as_secs_f32() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f32() * 1000.0;

        Ok(DetectionResult {
            frame_width: orig_w,
            frame_height: orig_h,
            total_objects: detections.len(),
            alarm_triggered: !alarm_labels.is_empty(),
            alarm_labels,
            detections,
            counts,
            timing: TimingBreakdown {
                preprocess_ms: round2(preprocess_ms),
                inference_ms: round2(inference_ms),
                postprocess_ms: round2(postprocess_ms),
                total_ms: round2(total_ms),
            },
        })
    }
}

fn round2(val: f32) -> f32 {
    (val * 100.0).round() / 100.0
}

fn letterbox_to_nchw(img: &RgbImage, target: u32) -> (Vec<f32>, f32, f32, f32) {
    let (w, h) = img.dimensions();
    let scale = (target as f32 / w as f32).min(target as f32 / h as f32);
    let new_w = ((w as f32 * scale).round() as u32).clamp(1, target);
    let new_h = ((h as f32 * scale).round() as u32).clamp(1, target);
    let pad_x = (target - new_w) as f32 / 2.0;
    let pad_y = (target - new_h) as f32 / 2.0;
    let offset_x = pad_x.floor() as u32;
    let offset_y = pad_y.floor() as u32;

    // Bilinear resize preserves fine edges (e.g. mouse scroll wheel vs flat remote) at ~1.4ms cost.
    let resized = image::imageops::resize(img, new_w, new_h, FilterType::Triangle);

    let area = (target * target) as usize;
    let pad_val = 114.0f32 / 255.0f32;
    let mut tensor = vec![pad_val; 3 * area];

    let target_usize = target as usize;
    for y in 0..new_h {
        let dst_y = (y + offset_y) as usize;
        for x in 0..new_w {
            let dst_x = (x + offset_x) as usize;
            let px = resized.get_pixel(x, y);
            let idx = dst_y * target_usize + dst_x;
            tensor[idx] = px[0] as f32 / 255.0;
            tensor[area + idx] = px[1] as f32 / 255.0;
            tensor[2 * area + idx] = px[2] as f32 / 255.0;
        }
    }

    (tensor, scale, offset_x as f32, offset_y as f32)
}

#[derive(Debug, Clone)]
struct RawCandidate {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    confidence: f32,
    class_id: usize,
}

#[allow(clippy::too_many_arguments)]
fn parse_yolo_output(
    shape: &[i64],
    data: &[f32],
    orig_w: f32,
    orig_h: f32,
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    params: &DetectParams,
) -> Result<Vec<RawCandidate>> {
    if shape.len() != 3 || shape[0] != 1 {
        return Err(anyhow!(
            "Unsupported YOLO output tensor shape {:?}; expected [1, 4+C, N] or [1, N, 4+C]",
            shape
        ));
    }

    let dim1 = shape[1] as usize;
    let dim2 = shape[2] as usize;
    // Standard YOLOv8/v11 output is [1, 84, 8400]; transposed variant is [1, 8400, 84]
    let channels_first = dim1 < dim2;
    let (num_attrs, num_anchors) = if channels_first {
        (dim1, dim2)
    } else {
        (dim2, dim1)
    };

    if num_attrs <= 4 {
        return Err(anyhow!(
            "Unexpected attribute count {} in YOLO output tensor {:?}",
            num_attrs,
            shape
        ));
    }

    let num_classes = num_attrs - 4;
    let filter_active = !params.filter_classes.is_empty();
    let mut candidates = Vec::new();

    for anchor in 0..num_anchors {
        let mut best_score = 0.0f32;
        let mut best_class = 0usize;

        for class_id in 0..num_classes {
            if filter_active && !params.filter_classes.contains(&class_id) {
                continue;
            }
            let attr_idx = 4 + class_id;
            let score = if channels_first {
                data[attr_idx * num_anchors + anchor]
            } else {
                data[anchor * num_attrs + attr_idx]
            };
            if score > best_score {
                best_score = score;
                best_class = class_id;
            }
        }

        if best_score < params.confidence_threshold {
            continue;
        }

        let (cx, cy, w, h) = if channels_first {
            (
                data[anchor],
                data[num_anchors + anchor],
                data[2 * num_anchors + anchor],
                data[3 * num_anchors + anchor],
            )
        } else {
            let base = anchor * num_attrs;
            (data[base], data[base + 1], data[base + 2], data[base + 3])
        };

        let x1 = ((cx - w / 2.0 - pad_x) / scale).clamp(0.0, orig_w);
        let y1 = ((cy - h / 2.0 - pad_y) / scale).clamp(0.0, orig_h);
        let x2 = ((cx + w / 2.0 - pad_x) / scale).clamp(0.0, orig_w);
        let y2 = ((cy + h / 2.0 - pad_y) / scale).clamp(0.0, orig_h);

        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        candidates.push(RawCandidate {
            x1,
            y1,
            x2,
            y2,
            confidence: best_score,
            class_id: best_class,
        });
    }

    Ok(candidates)
}

fn non_max_suppression(
    candidates: &mut [RawCandidate],
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<RawCandidate> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut kept: Vec<RawCandidate> = Vec::new();
    for cand in candidates.iter() {
        let mut suppressed = false;
        for existing in &kept {
            if existing.class_id == cand.class_id && compute_iou(existing, cand) > iou_threshold {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push(cand.clone());
            if kept.len() >= max_detections {
                break;
            }
        }
    }
    kept
}

fn compute_iou(a: &RawCandidate, b: &RawCandidate) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);

    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub fn score_tier_colors(pct: f32) -> (Rgb<u8>, Rgb<u8>) {
    if pct <= 50.0 {
        (Rgb([220, 38, 38]), Rgb([255, 255, 255])) // red, white text
    } else if pct <= 75.0 {
        (Rgb([234, 179, 8]), Rgb([17, 19, 21])) // yellow, dark text
    } else {
        (Rgb([22, 163, 74]), Rgb([255, 255, 255])) // green, white text
    }
}

pub fn draw_m4_annotations(img: &RgbImage, items: &[(BoundingBox, String, f32)]) -> RgbImage {
    let mut canvas = img.clone();
    let (w, h) = canvas.dimensions();
    let thickness = ((w.min(h) / 220).max(3)).min(6) as i32;
    let font_scale = ((w / 420).max(1)).min(3);

    for (bbox, _, pct) in items {
        let (color, _) = score_tier_colors(*pct);
        let x1 = bbox.x1.round().clamp(0.0, (w - 1) as f32) as i32;
        let y1 = bbox.y1.round().clamp(0.0, (h - 1) as f32) as i32;
        let x2 = bbox.x2.round().clamp(0.0, (w - 1) as f32) as i32;
        let y2 = bbox.y2.round().clamp(0.0, (h - 1) as f32) as i32;
        draw_rect_outline(&mut canvas, x1, y1, x2, y2, thickness, color);
    }

    for (bbox, label, pct) in items {
        let (color, text_color) = score_tier_colors(*pct);
        let x1 = bbox.x1.round().clamp(0.0, (w - 1) as f32) as i32;
        let y1 = bbox.y1.round().clamp(0.0, (h - 1) as f32) as i32;

        let tag_text = label.to_ascii_uppercase();
        let char_w = (6 * font_scale) as i32;
        let text_w = tag_text.len() as i32 * char_w + 10;
        let text_h = (7 * font_scale) as i32 + 10;
        let tag_y1 = if y1 >= text_h { y1 - text_h } else { y1.max(0) };

        draw_filled_rect(&mut canvas, x1, tag_y1, x1 + text_w, tag_y1 + text_h, color);
        draw_bitmap_text(
            &mut canvas,
            x1 + 5,
            tag_y1 + 5,
            &tag_text,
            font_scale,
            text_color,
        );
    }

    canvas
}

/// Draw bounding boxes, filled label tags, and bitmap text onto an RGB frame (pure Rust).
#[allow(dead_code)]
pub fn draw_annotations(img: &RgbImage, detections: &[Detection]) -> RgbImage {
    let mut canvas = img.clone();
    let (w, h) = canvas.dimensions();
    let thickness = ((w.min(h) / 240).max(2)).min(5) as i32;
    let font_scale = ((w / 420).max(1)).min(3);

    // Pass 1: draw all box outlines first so later boxes never paint over earlier labels.
    for det in detections {
        let color = if det.is_alarm {
            Rgb([220, 38, 38])
        } else {
            Rgb(det.color)
        };
        let x1 = det.bbox.x1.round().clamp(0.0, (w - 1) as f32) as i32;
        let y1 = det.bbox.y1.round().clamp(0.0, (h - 1) as f32) as i32;
        let x2 = det.bbox.x2.round().clamp(0.0, (w - 1) as f32) as i32;
        let y2 = det.bbox.y2.round().clamp(0.0, (h - 1) as f32) as i32;

        draw_rect_outline(&mut canvas, x1, y1, x2, y2, thickness, color);
    }

    // Pass 2: draw all filled label tags and bitmap text on top.
    for det in detections {
        let color = if det.is_alarm {
            Rgb([220, 38, 38])
        } else {
            Rgb(det.color)
        };
        let x1 = det.bbox.x1.round().clamp(0.0, (w - 1) as f32) as i32;
        let y1 = det.bbox.y1.round().clamp(0.0, (h - 1) as f32) as i32;

        let tag_text = format!(
            "{} {:.0}%",
            det.label.to_ascii_uppercase(),
            det.confidence * 100.0
        );
        let char_w = (6 * font_scale) as i32;
        let text_w = tag_text.len() as i32 * char_w + 8;
        let text_h = (7 * font_scale) as i32 + 8;

        let tag_y1 = if y1 >= text_h { y1 - text_h } else { y1 };
        draw_filled_rect(&mut canvas, x1, tag_y1, x1 + text_w, tag_y1 + text_h, color);
        draw_bitmap_text(
            &mut canvas,
            x1 + 4,
            tag_y1 + 4,
            &tag_text,
            font_scale,
            Rgb([255, 255, 255]),
        );
    }

    canvas
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    thickness: i32,
    color: Rgb<u8>,
) {
    draw_filled_rect(img, x1, y1, x2, y1 + thickness, color);
    draw_filled_rect(img, x1, y2 - thickness, x2, y2, color);
    draw_filled_rect(img, x1, y1, x1 + thickness, y2, color);
    draw_filled_rect(img, x2 - thickness, y1, x2, y2, color);
}

fn draw_filled_rect(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let sx = x1.max(0).min(w);
    let ex = x2.max(0).min(w);
    let sy = y1.max(0).min(h);
    let ey = y2.max(0).min(h);
    for y in sy..ey {
        for x in sx..ex {
            img.put_pixel(x as u32, y as u32, color);
        }
    }
}

fn draw_bitmap_text(
    img: &mut RgbImage,
    x: i32,
    y: i32,
    text: &str,
    scale: u32,
    color: Rgb<u8>,
) {
    let s = scale as i32;
    let mut cursor_x = x;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, row_bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (row_bits >> (4 - rx)) & 1 == 1 {
                    let px = cursor_x + rx as i32 * s;
                    let py = y + ry as i32 * s;
                    draw_filled_rect(img, px, py, px + s, py + s, color);
                }
            }
        }
        cursor_x += 6 * s;
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '-' | '_' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        _ => [0b00000; 7],
    }
}
