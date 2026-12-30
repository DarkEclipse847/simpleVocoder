use crate::config::AudioConfig;
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};
use ndarray::Array2;
use std::{fs::OpenOptions, path::Path};
const CONTRACT: &str = "simpleTTS-v1";
pub fn load_mel(path: &Path, audio: &AudioConfig, assume: bool) -> Result<Array2<f64>> {
    let bytes = std::fs::read(path)?;
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes)?;
    match header
        .metadata()
        .as_ref()
        .and_then(|meta| meta.get("feature_contract"))
    {
        Some(value) => ensure!(value == CONTRACT, "Incompatible feature contract"),
        None => ensure!(
            assume,
            "Missing feature provenance; verify simpleTTS v1 and pass --assume-tts-v1"
        ),
    }
    let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)?;
    let tensor = tensors
        .get("mel_db")
        .ok_or_else(|| anyhow::anyhow!("Missing mel_db tensor; expected raw dB, not dB/80"))?;
    let (bins, frames) = tensor.dims2()?;
    ensure!(
        bins == audio.mel_channels && frames > 0 && tensor.dtype() == DType::F32,
        "Expected F32 mel_db [80, frames]"
    );
    let data = tensor.flatten_all()?.to_vec1::<f32>()?;
    ensure!(
        data.iter().all(|v| v.is_finite() && *v >= -80.001),
        "Invalid mel dB"
    );
    Ok(Array2::from_shape_vec(
        (bins, frames),
        data.into_iter().map(f64::from).collect(),
    )?)
}
pub fn save_mel(mel: &Array2<f64>, output: &Path) -> Result<()> {
    ensure!(!output.exists(), "Output already exists");
    let tensor = Tensor::from_vec(
        mel.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        mel.dim(),
        &Device::Cpu,
    )?;
    let metadata =
        std::collections::HashMap::from([("feature_contract".to_string(), CONTRACT.to_string())]);
    let bytes = safetensors::serialize([("mel_db", &tensor)], Some(metadata))?;
    use std::io::Write;
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?
        .write_all(&bytes)?;
    Ok(())
}
pub fn save_wav(samples: &[f32], rate: u32, output: &Path) -> Result<()> {
    ensure!(
        !samples.is_empty() && samples.iter().all(|v| v.is_finite()),
        "Empty or non-finite waveform"
    );
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)?;
    for &sample in samples {
        writer.write_sample((sample.clamp(-1., 1.) * 32767.).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
