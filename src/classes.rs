use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassEntry {
    pub id: usize,
    pub en: String,
    pub id_label: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ClassFile {
    pub classes: Vec<ClassEntry>,
}

#[derive(Debug, Clone)]
pub struct ClassRegistry {
    pub entries: Vec<ClassEntry>,
}

impl ClassRegistry {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read class map at {}", path.display()))?;
        let parsed: ClassFile = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse JSON class map at {}", path.display()))?;
        Ok(Self {
            entries: parsed.classes,
        })
    }

    pub fn name_en(&self, class_id: usize) -> String {
        self.entries
            .iter()
            .find(|c| c.id == class_id)
            .map(|c| c.en.clone())
            .unwrap_or_else(|| format!("class_{class_id}"))
    }

    pub fn name_id(&self, class_id: usize) -> String {
        self.entries
            .iter()
            .find(|c| c.id == class_id)
            .map(|c| c.id_label.clone())
            .unwrap_or_else(|| format!("kelas_{class_id}"))
    }

    pub fn color_rgb(&self, class_id: usize) -> [u8; 3] {
        const PALETTE: [[u8; 3]; 12] = [
            [234, 88, 12],  // amber-orange
            [14, 165, 233], // sky
            [22, 163, 74],  // green
            [225, 29, 72],  // rose
            [202, 138, 4],  // ochre
            [13, 148, 136], // teal
            [239, 68, 68],  // red
            [2, 132, 199],  // steel blue
            [101, 163, 13], // olive
            [217, 119, 6],  // rust amber
            [79, 70, 229],  // indigo
            [190, 24, 93],  // crimson
        ];
        PALETTE[class_id % PALETTE.len()]
    }
}
