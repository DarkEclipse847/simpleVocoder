use crate::{
    config::ModelConfig,
    utils::spectral::{FFT, synthesize},
};
use candle_core::{Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};

pub struct Vocoder {
    input: Linear,
    blocks: Vec<(usize, Linear)>,
    head: Linear,
}

impl Vocoder {
    pub fn new(channels: usize, config: &ModelConfig, builder: VarBuilder) -> Result<Self> {
        let width = config.hidden_size;
        let mut blocks = Vec::new();
        for (index, &delay) in config.dilations.iter().enumerate() {
            blocks.push((
                delay,
                linear(width * 3, width, builder.pp(format!("block{index}")))?,
            ));
        }
        Ok(Self {
            input: linear(channels, width, builder.pp("input"))?,
            blocks,
            head: linear(width, FFT + 2, builder.pp("head"))?,
        })
    }

    pub fn forward(&self, mel: &Tensor, samples: usize) -> Result<Tensor> {
        let (batch, _, frames) = mel.dims3()?;
        let mut hidden = self
            .input
            .forward(&mel.transpose(1, 2)?.contiguous()?.affine(1. / 80., 0.)?)?;
        for (delay, layer) in &self.blocks {
            let padded = hidden.pad_with_zeros(1, *delay, *delay)?;
            let neighbors = Tensor::cat(
                &[
                    padded.narrow(1, 0, frames)?,
                    hidden.clone(),
                    padded.narrow(1, 2 * delay, frames)?,
                ],
                2,
            )?;
            hidden = (hidden + layer.forward(&neighbors)?.tanh()?.affine(0.35, 0.)?)?;
        }
        let spectrum = self
            .head
            .forward(&hidden)?
            .reshape((batch, frames, FFT + 2))?;
        synthesize(&spectrum, samples)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{
        discriminators::Critics, losses::reconstruction, optimizer::TrainingOptimizer,
        training::initialize,
    };
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn context_and_updates() -> anyhow::Result<()> {
        let device = &Device::Cpu;
        let variables = VarMap::new();
        let model = Vocoder::new(
            80,
            &ModelConfig {
                hidden_size: 8,
                dilations: vec![1, 2],
            },
            VarBuilder::from_varmap(&variables, DType::F32, device),
        )?;
        initialize(&variables, 1)?;
        let mel = Tensor::from_vec(
            (0..80 * 32).map(|index| -(index as f32 % 71.)).collect(),
            (1, 80, 32),
            device,
        )?;
        let full = model.forward(&mel, 8101)?;
        let context = mel.narrow(2, 5, 20)?;
        let generate = || {
            model
                .forward(&context, 5 * 256 + 2049)?
                .narrow(1, 5 * 256, 2049)
        };
        let fake = generate()?;
        assert!(
            (&fake - full.narrow(1, 10 * 256, 2049)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?
                < 1e-6
        );
        let real = Tensor::from_vec(
            (0..2049)
                .map(|index| (index as f32 * 0.1).sin() * 0.1)
                .collect(),
            (1, 2049),
            device,
        )?;
        let loss = reconstruction(&fake, &real, true)?.0;
        let gradients = loss.backward()?;
        for (name, var) in variables.data().lock().unwrap().iter() {
            let norm = gradients
                .get(var)
                .unwrap()
                .abs()?
                .sum_all()?
                .to_scalar::<f32>()?;
            assert!(norm.is_finite() && norm > 0., "{name}");
        }
        let critic_vars = VarMap::new();
        let critics = Critics::new(VarBuilder::from_varmap(&critic_vars, DType::F32, device))?;
        initialize(&critic_vars, 2)?;
        let discriminator = critics.discriminator_loss(&fake, &real)?;
        let gradients = discriminator.backward()?;
        assert!(
            variables
                .all_vars()
                .iter()
                .all(|var| gradients.get(var).is_none())
        );
        let mut critic_optimizer = TrainingOptimizer::new(&critic_vars, 0.001, 1.)?;
        assert!(critic_optimizer.backward_step(&discriminator)? > 0.);
        assert_eq!(fake.to_vec2::<f32>()?, generate()?.to_vec2::<f32>()?);
        let snapshot = || {
            critic_vars
                .data()
                .lock()
                .unwrap()
                .iter()
                .map(|(name, var)| Ok((name.clone(), var.flatten_all()?.to_vec1::<f32>()?)))
                .collect::<Result<std::collections::BTreeMap<_, _>>>()
        };
        let before = snapshot()?;
        let mut optimizer = TrainingOptimizer::new(&variables, 0.001, 1.)?;
        let (adv, matching) = critics.generator_loss(&fake, &real)?;
        assert!(optimizer.backward_step(&(adv + matching)?)? > 0.);
        assert_eq!(before, snapshot()?);
        for _ in 0..4 {
            optimizer.backward_step(&reconstruction(&generate()?, &real, true)?.0)?;
        }
        let after = reconstruction(&generate()?, &real, true)?
            .0
            .to_scalar::<f32>()?;
        assert!(after < loss.to_scalar::<f32>()?);
        Ok(())
    }
}
