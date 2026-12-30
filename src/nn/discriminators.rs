use super::losses::power;
use candle_core::{Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};

enum Domain {
    Period(usize),
    Spectrum(usize),
}
struct Critic {
    domain: Domain,
    first: Linear,
    second: Linear,
    score: Linear,
}
pub struct Critics(Vec<Critic>);

impl Critic {
    fn features(&self, wave: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, length) = wave.dims2()?;
        let patches = match self.domain {
            Domain::Period(period) => {
                let groups = length / (16 * period);
                wave.narrow(1, 0, groups * 16 * period)?
                    .reshape((batch, groups, 16, period))?
                    .transpose(2, 3)?
                    .contiguous()?
                    .reshape(((), 16))?
            }
            Domain::Spectrum(size) => power(wave, size)?
                .narrow(2, 0, size / 2)?
                .affine(1., 1e-6)?
                .log()?
                .affine(0.1, 0.)?
                .reshape(((), 16))?,
        };
        let first = self.first.forward(&patches)?.silu()?;
        let second = self.second.forward(&first)?.silu()?;
        let score = self.score.forward(&second)?;
        Ok((first, second, score))
    }
}
impl Critics {
    pub fn new(builder: VarBuilder) -> Result<Self> {
        let domains = [2, 3, 5, 7, 11]
            .map(Domain::Period)
            .into_iter()
            .chain([512, 1024, 2048].map(Domain::Spectrum));
        let mut critics = Vec::new();
        for (index, domain) in domains.enumerate() {
            let path = builder.pp(index);
            critics.push(Critic {
                domain,
                first: linear(16, 32, path.pp("first"))?,
                second: linear(32, 16, path.pp("second"))?,
                score: linear(16, 1, path.pp("score"))?,
            });
        }
        Ok(Self(critics))
    }
    pub fn discriminator_loss(&self, fake: &Tensor, real: &Tensor) -> Result<Tensor> {
        let mut terms = Vec::new();
        for critic in &self.0 {
            let predicted = critic.features(&fake.detach())?.2;
            let target = critic.features(real)?.2;
            terms
                .push((predicted.sqr()?.mean_all()? + target.affine(1., -1.)?.sqr()?.mean_all()?)?);
        }
        Tensor::stack(&terms, 0)?.mean_all()
    }
    pub fn generator_loss(&self, fake: &Tensor, real: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut adversarial = Vec::new();
        let mut matching = Vec::new();
        for critic in &self.0 {
            let (early, late, score) = critic.features(fake)?;
            let (ref_early, ref_late, _) = critic.features(real)?;
            adversarial.push(score.affine(1., -1.)?.sqr()?.mean_all()?);
            matching.push((early - ref_early.detach())?.abs()?.mean_all()?);
            matching.push((late - ref_late.detach())?.abs()?.mean_all()?);
        }
        Ok((
            Tensor::stack(&adversarial, 0)?.mean_all()?,
            Tensor::stack(&matching, 0)?.mean_all()?,
        ))
    }
}
