use candle_core::{CpuStorage, CustomOp1, Layout, Result, Shape, Tensor};
use rustfft::{FftPlanner, num_complex::Complex32};

pub const FFT: usize = 1024;
pub const HOP: usize = 256;

#[derive(Clone, Copy)]
struct Transform {
    size: usize,
    samples: usize,
    frames: usize,
    synthesis: bool,
    adjoint: bool,
}

pub fn analyze(wave: &Tensor, size: usize) -> Result<Tensor> {
    let (_, samples) = wave.dims2()?;
    if !matches!(size, 512 | 1024 | 2048) || samples == 0 {
        candle_core::bail!("Invalid analysis shape")
    }
    wave.contiguous()?.apply_op1(Transform {
        size,
        samples,
        frames: samples / (size / 4) + 1,
        synthesis: false,
        adjoint: false,
    })
}

pub fn synthesize(spectrum: &Tensor, samples: usize) -> Result<Tensor> {
    let (_, frames, width) = spectrum.dims3()?;
    if width != FFT + 2 || samples == 0 || samples >= frames * HOP {
        candle_core::bail!("Invalid spectrum or requested length")
    }
    spectrum.contiguous()?.apply_op1(Transform {
        size: FFT,
        samples,
        frames,
        synthesis: true,
        adjoint: false,
    })
}

impl CustomOp1 for Transform {
    fn name(&self) -> &'static str {
        "centered-stft"
    }
    fn bwd(&self, _: &Tensor, _: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        Ok(Some(grad.contiguous()?.apply_op1(Self {
            adjoint: !self.adjoint,
            ..*self
        })?))
    }
    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let (start, end) = layout
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::Msg("Expected contiguous FFT input".into()))?;
        let input = &storage.as_slice::<f32>()?[start..end];
        let batch = layout.dims()[0];
        let Self {
            size,
            samples,
            frames,
            synthesis,
            adjoint,
        } = *self;
        let inverse = synthesis != adjoint;
        let half = size / 2;
        let bins = half + 1;
        let hop = size / 4;
        let window: Vec<_> = (0..size)
            .map(|index| {
                (0.5 - 0.5 * (std::f64::consts::TAU * index as f64 / (size - 1) as f64).cos())
                    as f32
            })
            .collect();
        let mut scale = vec![1.; samples];
        if synthesis {
            scale.fill(0.);
            for frame in 0..frames {
                for (index, weight) in window.iter().enumerate() {
                    if let Some(value) = scale.get_mut((frame * hop + index).wrapping_sub(half)) {
                        *value += weight * weight;
                    }
                }
            }
            for value in &mut scale {
                if *value <= 1e-8 {
                    candle_core::bail!("Uncovered synthesis sample")
                }
                *value = 1. / (*value * size as f32);
            }
        }
        let shape = if inverse {
            Shape::from((batch, samples))
        } else {
            Shape::from((batch, frames, 2 * bins))
        };
        let mut output = vec![0.; shape.elem_count()];
        let mut planner = FftPlanner::new();
        let fft = if inverse {
            planner.plan_fft_inverse(size)
        } else {
            planner.plan_fft_forward(size)
        };
        let mut buffer = vec![Complex32::default(); size];
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        for item in 0..batch {
            for frame in 0..frames {
                let base = (item * frames + frame) * 2 * bins;
                let position = |index: usize| (frame * hop + index).wrapping_sub(half);
                if inverse {
                    buffer[0] = Complex32::new(input[base], 0.);
                    buffer[half] = Complex32::new(input[base + half], 0.);
                    for bin in 1..half {
                        let value = Complex32::new(input[base + bin], input[base + bins + bin])
                            * if adjoint { 0.5 } else { 1. };
                        buffer[bin] = value;
                        buffer[size - bin] = value.conj();
                    }
                } else {
                    for index in 0..size {
                        let sample = position(index);
                        buffer[index] = Complex32::new(
                            if sample < samples {
                                input[item * samples + sample] * window[index] * scale[sample]
                            } else {
                                0.
                            },
                            0.,
                        );
                    }
                }
                fft.process_with_scratch(&mut buffer, &mut scratch);
                if inverse {
                    for index in 0..size {
                        let sample = position(index);
                        if sample < samples {
                            output[item * samples + sample] +=
                                buffer[index].re * window[index] * scale[sample];
                        }
                    }
                } else {
                    for bin in 0..bins {
                        let interior = bin != 0 && bin != half;
                        let factor = if adjoint && interior { 2. } else { 1. };
                        output[base + bin] = buffer[bin].re * factor;
                        if interior {
                            output[base + bins + bin] = buffer[bin].im * factor;
                        }
                    }
                }
            }
        }
        Ok((CpuStorage::F32(output), shape))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};
    #[test]
    fn round_trip() -> Result<()> {
        for length in [1, 255, 256, 257, 2049, 2299] {
            let mut data = vec![0f32; 4 * length];
            for index in 0..length {
                data[index] = if index == 0 || index == length - 1 {
                    1.
                } else {
                    0.
                };
                data[length + index] = (index as f32 * 0.17).sin();
                data[2 * length + index] = rand::random::<f32>() - 0.5;
            }
            let wave = Tensor::from_vec(data, (4, length), &Device::Cpu)?;
            let restored = synthesize(&analyze(&wave, FFT)?, length)?;
            assert!((wave - restored)?.abs()?.max_all()?.to_scalar::<f32>()? < 2e-6);
        }
        Ok(())
    }
    #[test]
    fn finite_differences() -> Result<()> {
        let device = &Device::Cpu;
        let data = vec![0.3f32; 2052];
        let spectrum = Var::from_vec(data.clone(), (1, 2, 1026), device)?;
        for analysis in [false, true] {
            let objective = |input: &Tensor| -> Result<Tensor> {
                let wave = synthesize(input, 411)?;
                if analysis {
                    analyze(&wave, 512)?.sqr()?.sum_all()
                } else {
                    wave.narrow(1, 19, 1)?.sum_all()
                }
            };
            let grad = objective(&spectrum)?.backward()?;
            let values = grad
                .get(&spectrum)
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?;
            for index in [0, 7, 512, 513, 520, 1025] {
                let eval = |delta: f32| -> Result<f32> {
                    let mut perturbed = data.clone();
                    perturbed[index] += delta;
                    objective(&Tensor::from_vec(perturbed, (1, 2, 1026), device)?)?.to_scalar()
                };
                let numerical = (eval(0.1)? - eval(-0.1)?) / 0.2;
                assert!(
                    (values[index] - numerical).abs() < if analysis { 0.0002 } else { 1e-6 },
                    "{index}: {} vs {numerical}",
                    values[index]
                );
            }
        }
        Ok(())
    }
}
