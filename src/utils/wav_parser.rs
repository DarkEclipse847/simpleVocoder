use crate::config::AudioConfig;
use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader};
use ndarray::Array2;
use non_empty_slice::NonEmptySlice;
use spectrograms::{
    LogParams, MelDbSpectrogram, MelParams, SpectrogramParams, StftParams, WindowType,
};
use std::{num::NonZeroUsize, path::Path};

/// Mono normalized waveform. Reject other channel layouts rather than interleave them.
pub fn wav_to_raw_data(path: &Path) -> Result<(Vec<f64>, u32)> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let spec = reader.spec();
    ensure!(spec.channels == 1, "{} must be mono", path.display());
    let samples = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .map(|v| v.map(f64::from))
            .collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            ensure!(
                spec.bits_per_sample > 0 && spec.bits_per_sample <= 32,
                "Unsupported PCM bit depth"
            );
            let scale = 2f64.powi(spec.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|v| v.map(|s| s as f64 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    ensure!(
        !samples.is_empty() && samples.iter().all(|v| v.abs() <= 1.),
        "Empty, out-of-range or non-finite audio: {}",
        path.display()
    );
    Ok((samples, spec.sample_rate))
}

/// Unpadded [mel_bins, frames], in dB. Features remain CPU-side until batching.
pub fn raw_data_to_spectrogram(
    raw_data: &[f64],
    sample_rate: u32,
    config: &AudioConfig,
) -> Result<(Array2<f64>, usize)> {
    ensure!(
        sample_rate == config.sample_rate,
        "Expected {} Hz, got {} Hz; resample the dataset before training",
        config.sample_rate,
        sample_rate
    );
    ensure!(!raw_data.is_empty(), "Empty waveform");
    let nz = |value| NonZeroUsize::new(value).context("Feature sizes must be positive");
    let stft = StftParams::new(
        nz(config.n_fft)?,
        nz(config.hop_size)?,
        WindowType::Hanning,
        true,
    )?;
    let spectrum = SpectrogramParams::new(stft, sample_rate as f64)?;
    let mel = MelParams::new(nz(config.mel_channels)?, 0.0, sample_rate as f64 / 2.0)?;
    let log = LogParams::new(config.floor_db)?;
    let input = NonEmptySlice::try_from_slice(raw_data).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let data = MelDbSpectrogram::compute(input, &spectrum, &mel, Some(&log))?;
    let frames = data.n_frames().get();
    let values: Vec<f64> = data.data().iter().copied().collect();
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Non-finite spectrogram"
    );
    Ok((
        Array2::from_shape_vec((config.mel_channels, frames), values)?,
        frames,
    ))
}

pub fn wav_duration(path: &Path) -> Result<f32> {
    let reader = WavReader::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let duration = reader.duration() as f32 / reader.spec().sample_rate as f32;
    ensure!(
        duration.is_finite() && duration > 0.0,
        "Invalid duration for {}",
        path.display()
    );
    Ok(duration)
}
