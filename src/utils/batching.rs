use super::{
    models::Recording,
    spectral::HOP,
    wav_parser::{raw_data_to_spectrogram, wav_to_raw_data},
};
use crate::{config::TrainConfig, nn::models::Vocoder};
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use rand::Rng;

pub fn load_batch(
    records: &[&Recording],
    config: &TrainConfig,
    rng: &mut impl Rng,
    device: &Device,
    model: &Vocoder,
) -> Result<(Tensor, Tensor)> {
    let length = config.segment_samples;
    let margin = config.model.dilations.iter().sum::<usize>() + 2;
    let mut generated = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..config.batch_size {
        let record = records[rng.gen_range(0..records.len())];
        let (wave, rate) = wav_to_raw_data(&record.audio_filepath)?;
        ensure!(
            wave.len() >= length,
            "{} shorter than segment_samples",
            record.id
        );
        let (mel, frames) = raw_data_to_spectrogram(&wave, rate, &config.audio)?;
        let offset = rng.gen_range(0..=(wave.len() - length) / HOP);
        let start = offset.saturating_sub(margin);
        let end = (offset + length.div_ceil(HOP) + margin + 1).min(frames);
        let context = mel.slice(ndarray::s![.., start..end]);
        let input = Tensor::from_vec(
            context.iter().map(|value| *value as f32).collect(),
            (1, 80, end - start),
            device,
        )?;
        let left = (offset - start) * HOP;
        let prediction = model.forward(&input, left + length)?;
        generated.push(prediction.narrow(1, left, length)?);
        targets.extend(
            wave[offset * HOP..offset * HOP + length]
                .iter()
                .map(|value| *value as f32),
        );
    }
    Ok((
        Tensor::cat(&generated, 0)?,
        Tensor::from_vec(targets, (config.batch_size, length), device)?,
    ))
}
