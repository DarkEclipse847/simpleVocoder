use crate::utils::spectral::analyze;
use candle_core::{Result, Tensor};

pub fn power(wave: &Tensor, size: usize) -> Result<Tensor> {
    let spectrum = analyze(wave, size)?;
    let bins = size / 2 + 1;
    spectrum.narrow(2, 0, bins)?.sqr()? + spectrum.narrow(2, bins, bins)?.sqr()?
}

fn mel_db(power: &Tensor) -> Result<Tensor> {
    let (batch, frames, bins) = power.dims3()?;
    let step = 6.4f64.ln() / 27.;
    let edge = |index: usize| {
        let mel = (15. + 11.025f64.ln() / step) * index as f64 / 81.;
        if mel < 15. {
            mel * 200. / 3.
        } else {
            1000. * ((mel - 15.) * step).exp()
        }
    };
    let mut weights = Vec::with_capacity(bins * 80);
    for bin in 0..bins {
        let frequency = bin as f64 * 22050. / 1024.;
        for channel in 0..80 {
            let (left, center, right) = (edge(channel), edge(channel + 1), edge(channel + 2));
            weights.push(
                ((frequency - left) / (center - left))
                    .min((right - frequency) / (right - center))
                    .max(0.) as f32,
            );
        }
    }
    let bank = Tensor::from_vec(weights, (bins, 80), power.device())?;
    power
        .reshape((batch * frames, bins))?
        .matmul(&bank)?
        .maximum(1e-8f32)?
        .log()?
        .affine(10. / std::f64::consts::LN_10, 0.)
}

pub fn reconstruction(fake: &Tensor, real: &Tensor, with_mel: bool) -> Result<(Tensor, String)> {
    let mut convergence = fake.sum_all()?.zeros_like()?;
    let mut log_loss = convergence.clone();
    let mut mel = convergence.clone();
    for size in [512, 1024, 2048] {
        let predicted = power(fake, size)?;
        let target = power(real, size)?;
        if size == 1024 && with_mel {
            mel = (mel_db(&predicted)? - mel_db(&target)?)?
                .abs()?
                .mean_all()?;
        }
        let predicted = predicted.affine(1., 1e-8)?.sqrt()?;
        let target = target.affine(1., 1e-8)?.sqrt()?;
        let rms = |values: &Tensor| values.sqr()?.mean((1, 2))?.affine(1., 1e-12)?.sqrt();
        let difference = rms(&(&predicted - &target)?)?.affine(1., -1e-6)?;
        convergence =
            (convergence + (difference / rms(&target)?.maximum(0.01f32)?)?.mean_all()?)?;
        log_loss = (log_loss + (predicted.log()? - target.log()?)?.abs()?.mean_all()?)?;
    }
    let convergence = convergence.affine(1. / 3., 0.)?;
    let log_loss = log_loss.affine(1. / 3., 0.)?;
    let metrics = format!(
        "sc={:.4} log={:.4} mel_db={:.3}",
        convergence.to_scalar::<f32>()?,
        log_loss.to_scalar::<f32>()?,
        mel.to_scalar::<f32>()?
    );
    Ok((((convergence + log_loss)? + mel.affine(0.1, 0.)?)?, metrics))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::AudioConfig, utils::wav_parser::raw_data_to_spectrogram};
    use candle_core::{DType, Device, Var};

    #[test]
    fn mel_matches_extractor() -> anyhow::Result<()> {
        let raw: Vec<_> = (0..4099)
            .map(|index| ((index * 7919 % 997) as f64 / 500. - 1.) * 0.5)
            .collect();
        let (reference, frames) = raw_data_to_spectrogram(&raw, 22050, &AudioConfig::default())?;
        let input = Tensor::new(raw.as_slice(), &Device::Cpu)?
            .to_dtype(DType::F32)?
            .unsqueeze(0)?;
        let predicted = mel_db(&power(&input, 1024)?)?.t()?.contiguous()?;
        let expected = Tensor::from_vec(
            reference.iter().map(|value| *value as f32).collect(),
            (80, frames),
            &Device::Cpu,
        )?;
        let delta = (predicted - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(delta < 0.005, "{delta} dB");
        Ok(())
    }
    #[test]
    fn silent_gradients() -> Result<()> {
        let silence = Var::zeros((1, 2048), DType::F32, &Device::Cpu)?;
        let loss = reconstruction(&silence, &silence.detach(), true)?.0;
        assert!(loss.to_scalar::<f32>()?.abs() < 1e-5);
        let gradients = loss.backward()?;
        assert!(
            gradients
                .get(&silence)
                .unwrap()
                .abs()?
                .sum_all()?
                .to_scalar::<f32>()?
                .is_finite()
        );
        Ok(())
    }
}
