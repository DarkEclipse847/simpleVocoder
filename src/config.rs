use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Frozen simpleTTS feature contract, version 1.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_size: usize,
    pub mel_channels: usize,
    pub floor_db: f64,
    pub scale_db: f64,
}
impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 22050,
            n_fft: 1024,
            hop_size: 256,
            mel_channels: 80,
            floor_db: -80.,
            scale_db: 80.,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub dilations: Vec<usize>,
}
impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            dilations: vec![1, 2, 4, 8, 1, 2, 4, 8],
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TrainConfig {
    pub manifest: PathBuf,
    pub output_dir: PathBuf,
    pub audio: AudioConfig,
    pub model: ModelConfig,
    pub epochs: usize,
    pub steps_per_epoch: usize,
    pub validation_steps: usize,
    pub batch_size: usize,
    pub segment_samples: usize,
    pub mel_start: usize,
    pub gan_start: Option<usize>,
    pub sample_interval: usize,
    pub learning_rate: f64,
    pub gradient_clip: f64,
    pub seed: u64,
}
impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            manifest: "train_data/ruslan.jsonl".into(),
            output_dir: "runs/vocoder".into(),
            audio: AudioConfig::default(),
            model: ModelConfig::default(),
            epochs: 100,
            steps_per_epoch: 1000,
            validation_steps: 8,
            batch_size: 4,
            segment_samples: 8192,
            mel_start: 1000,
            gan_start: None,
            sample_interval: 1,
            learning_rate: 0.0003,
            gradient_clip: 1.,
            seed: 42,
        }
    }
}
impl TrainConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Self = serde_json::from_str(
            &fs::read_to_string(path).with_context(|| format!("Reading {}", path.display()))?,
        )?;
        config.validate()?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.audio == AudioConfig::default(),
            "This version requires the exact simpleTTS v1 audio contract"
        );
        ensure!(
            self.model.hidden_size > 0
                && !self.model.dilations.is_empty()
                && self.model.dilations.len() <= 64
                && self
                    .model
                    .dilations
                    .iter()
                    .all(|value| (1..=128).contains(value)),
            "Model sizes must be positive"
        );
        ensure!(
            self.epochs > 0
                && self.steps_per_epoch > 0
                && self.validation_steps > 0
                && self.batch_size > 0
                && self.segment_samples > 0,
            "Training counts must be positive"
        );
        ensure!(
            (2048..=1048576).contains(&self.segment_samples)
                && self.sample_interval > 0
                && self.gan_start.is_none_or(|step| step >= self.mel_start),
            "Invalid segment length, sample interval or loss schedule"
        );
        ensure!(
            self.learning_rate.is_finite()
                && self.learning_rate > 0.
                && self.gradient_clip.is_finite()
                && self.gradient_clip > 0.,
            "Learning rate and gradient clip must be positive and finite"
        );
        Ok(())
    }
}
