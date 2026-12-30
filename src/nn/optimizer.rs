use anyhow::{Context, Result, ensure};
use candle_core::{Tensor, Var};
use candle_nn::VarMap;
use std::{collections::HashMap, path::Path};

struct Parameter {
    name: String,
    value: Var,
    first: Tensor,
    second: Tensor,
}

/// AdamW with named moments so checkpoints can resume independent of HashMap order.
pub struct TrainingOptimizer {
    parameters: Vec<Parameter>,
    pub step: usize,
    learning_rate: f64,
    clip: f64,
}

impl TrainingOptimizer {
    pub fn new(variables: &VarMap, learning_rate: f64, clip: f64) -> Result<Self> {
        let map = variables.data().lock().unwrap();
        let mut names: Vec<_> = map.keys().cloned().collect();
        names.sort();
        let parameters = names
            .into_iter()
            .map(|name| {
                let value = map[&name].clone();
                Ok(Parameter {
                    name,
                    first: value.zeros_like()?,
                    second: value.zeros_like()?,
                    value,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            parameters,
            step: 0,
            learning_rate,
            clip,
        })
    }

    pub fn backward_step(&mut self, loss: &Tensor) -> Result<f64> {
        ensure!(
            loss.to_scalar::<f32>()?.is_finite(),
            "Non-finite loss; update aborted"
        );
        let grads = loss.backward()?;
        let mut squared_norm = 0f64;
        for parameter in &self.parameters {
            if let Some(grad) = grads.get(&parameter.value) {
                squared_norm += grad.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            }
        }
        let norm = squared_norm.sqrt();
        ensure!(norm.is_finite(), "Non-finite gradients; update aborted");
        let scale = (self.clip / (norm + 1e-12)).min(1.0);
        self.step += 1;
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        for p in &mut self.parameters {
            if let Some(grad) = grads.get(&p.value) {
                let grad = grad.affine(scale, 0.0)?;
                p.first = (p.first.affine(beta1, 0.0)? + grad.affine(1.0 - beta1, 0.0)?)?.detach();
                p.second = (p.second.affine(beta2, 0.0)?
                    + grad.sqr()?.affine(1.0 - beta2, 0.0)?)?
                .detach();
                let first = p
                    .first
                    .affine(1.0 / (1.0 - beta1.powf(self.step as f64)), 0.0)?;
                let second = p
                    .second
                    .affine(1.0 / (1.0 - beta2.powf(self.step as f64)), 0.0)?
                    .sqrt()?
                    .affine(1.0, 1e-8)?;
                let update = (first / second)?.affine(self.learning_rate, 0.0)?;
                let next = (p.value.affine(1.0 - self.learning_rate * 0.01, 0.0)? - update)?;
                p.value.set(&next)?;
            }
        }
        Ok(norm)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut tensors = HashMap::new();
        for p in &self.parameters {
            tensors.insert(format!("first.{}", p.name), p.first.clone());
            tensors.insert(format!("second.{}", p.name), p.second.clone());
        }
        candle_core::safetensors::save(&tensors, path)?;
        Ok(())
    }

    pub fn load(&mut self, path: &Path, step: usize) -> Result<()> {
        let device = self
            .parameters
            .first()
            .context("No model parameters")?
            .value
            .device();
        let tensors = candle_core::safetensors::load(path, device)?;
        for p in &mut self.parameters {
            let first = tensors
                .get(&format!("first.{}", p.name))
                .context("Missing optimizer first moment")?;
            let second = tensors
                .get(&format!("second.{}", p.name))
                .context("Missing optimizer second moment")?;
            ensure!(
                first.dims() == p.value.dims() && second.dims() == p.value.dims(),
                "Optimizer shape mismatch"
            );
            p.first = first.clone();
            p.second = second.clone();
        }
        self.step = step;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::{Init, VarBuilder};

    #[test]
    fn resumed_adam_matches_uninterrupted_updates() -> Result<()> {
        let device = Device::Cpu;
        let variables = VarMap::new();
        let builder = VarBuilder::from_varmap(&variables, DType::F32, &device);
        let weight = builder.get_with_hints(2, "weight", Init::Const(1.0))?;
        let mut optimizer = TrainingOptimizer::new(&variables, 0.01, 1.0)?;
        optimizer.backward_step(&weight.sqr()?.sum_all()?)?;
        let saved_weight = weight.detach().copy()?;
        let directory = std::env::temp_dir().join(format!(
            "simpletts-adam-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir(&directory)?;
        let path = directory.join("optimizer.safetensors");
        optimizer.save(&path)?;
        optimizer.backward_step(&weight.sqr()?.sum_all()?)?;
        let expected = weight.to_vec1::<f32>()?;
        variables.data().lock().unwrap()["weight"].set(&saved_weight)?;
        let mut restored = TrainingOptimizer::new(&variables, 0.01, 1.0)?;
        restored.load(&path, 1)?;
        restored.backward_step(&weight.sqr()?.sum_all()?)?;
        assert_eq!(expected, weight.to_vec1::<f32>()?);
        std::fs::remove_dir_all(directory)?;
        Ok(())
    }
}
