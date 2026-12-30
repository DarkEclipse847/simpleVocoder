use super::{discriminators::Critics, losses::reconstruction};
use super::{models::Vocoder, optimizer::TrainingOptimizer};
use crate::{
    config::TrainConfig,
    utils::{
        audio,
        batching::load_batch,
        models::{Recording, Split},
        text_parser::read_manifest,
    },
};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize)]
struct State {
    format_version: usize,
    architecture: String,
    fingerprint: String,
    objective: serde_json::Value,
    phase: String,
    critic_step: usize,
    epoch: usize,
    step: usize,
    config: TrainConfig,
    recordings: Vec<Recording>,
}

const ARCH: &str = "simpleTTS-v1-complex-tcn-1024-256-v2";

fn objective() -> serde_json::Value {
    serde_json::json!({"version":1,"synthesis":[1024,256,1024],"window":"symmetric-hann","loss_fft":[512,1024,2048],"hop_divisor":4,"convergence":1,"log":1,"mel_db":0.1,"lsgan":0.1,"matching":2,"power_eps":1e-8,"rms_floor":0.01})
}
fn phase(config: &TrainConfig, step: usize) -> String {
    if config.gan_start.is_some_and(|start| step >= start) {
        "gan"
    } else if step >= config.mel_start {
        "mel"
    } else {
        "stft"
    }
    .into()
}
fn load_state(path: &Path) -> Result<State> {
    let bytes = fs::read(path.join("state.json"))?;
    let header: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(
        header["format_version"] == 2 && header["architecture"] == ARCH,
        "Incompatible checkpoint: GRU and other architectures are unsupported"
    );
    let state: State = serde_json::from_slice(&bytes)?;
    state.config.validate()?;
    ensure!(
        state.objective == objective()
            && state.phase == phase(&state.config, state.step)
            && state.epoch.checked_mul(state.config.steps_per_epoch) == Some(state.step)
            && state.critic_step
                == state
                    .step
                    .saturating_sub(state.config.gan_start.unwrap_or(usize::MAX)),
        "Inconsistent checkpoint schedule or objective"
    );
    Ok(state)
}
fn fingerprint(records: &[Recording]) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    let bar = progress(
        records.len(),
        "Hashing WAVs".into(),
        "Checking dataset fingerprint...",
    )?;
    let interval = records.len().div_ceil(20);
    for record in records {
        digest.update(serde_json::to_vec(record)?);
        let mut content = Sha256::new();
        std::io::copy(&mut fs::File::open(&record.audio_filepath)?, &mut content)?;
        digest.update(content.finalize());
        bar.inc(1);
        if bar.is_hidden()
            && (bar.position().is_multiple_of(interval as u64)
                || bar.position() == records.len() as u64)
        {
            print_progress(&bar);
        }
    }
    bar.finish();
    Ok(format!("sha256-v1:{:x}", digest.finalize()))
}

pub fn initialize(vars: &VarMap, seed: u64) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let map = vars.data().lock().unwrap();
    let mut names: Vec<_> = map.keys().collect();
    names.sort();
    for name in names {
        let var = &map[name];
        let bound = (3. / var.dims().last().copied().unwrap_or(1) as f32).sqrt();
        let values = (0..var.elem_count())
            .map(|_| {
                if name.ends_with("bias") {
                    0.
                } else {
                    rng.gen_range(-bound..bound)
                }
            })
            .collect::<Vec<_>>();
        var.set(&Tensor::from_vec(values, var.shape(), var.device())?)?;
    }
    Ok(())
}
fn progress(steps: usize, label: String, initial: &'static str) -> Result<ProgressBar> {
    let bar = ProgressBar::new(steps as u64);
    bar.set_style(ProgressStyle::with_template(
        "{prefix} [{bar:25.cyan/blue}] {pos}/{len} {percent}% elapsed={elapsed_precise} ETA={eta_precise}\n{msg}",
    )?);
    bar.set_prefix(label);
    bar.set_message(initial);
    bar.enable_steady_tick(Duration::from_millis(250));
    Ok(bar)
}
fn log_step(bar: &ProgressBar, message: String) {
    bar.set_message(message);
    bar.inc(1);
    if bar.is_hidden() {
        print_progress(bar);
    }
}

fn print_progress(bar: &ProgressBar) {
    println!(
        "{} {}/{} ({:.1}%) {:.2}/s elapsed={} ETA={} {}",
        bar.prefix(),
        bar.position(),
        bar.length().unwrap_or(0),
        100. * bar.position() as f64 / bar.length().unwrap_or(1) as f64,
        bar.per_sec(),
        indicatif::FormattedDuration(bar.elapsed()),
        indicatif::FormattedDuration(bar.eta()),
        bar.message().replace('\n', " | ")
    );
}

pub fn training_loop(config: &TrainConfig, resume: Option<&Path>, device: &Device) -> Result<()> {
    config.validate()?;
    let total_steps = config
        .epochs
        .checked_mul(config.steps_per_epoch)
        .context("Total update count overflow")?;
    println!("Reading manifest {}", config.manifest.display());
    let recordings = read_manifest(&config.manifest)?;
    let previous = resume.map(load_state).transpose()?;
    println!("Hashing manifest and WAV content for checkpoint provenance...");
    let fingerprint = fingerprint(&recordings)?;
    let train = recordings
        .iter()
        .filter(|r| r.split == Split::Train)
        .collect::<Vec<_>>();
    let validation = recordings
        .iter()
        .filter(|r| r.split == Split::Validation)
        .collect::<Vec<_>>();
    let mut vars = VarMap::new();
    let model = Vocoder::new(
        80,
        &config.model,
        VarBuilder::from_varmap(&vars, DType::F32, device),
    )?;
    initialize(&vars, config.seed)?;
    let mut optimizer = TrainingOptimizer::new(&vars, config.learning_rate, config.gradient_clip)?;
    let mut critic_vars = VarMap::new();
    let critics = Critics::new(VarBuilder::from_varmap(&critic_vars, DType::F32, device))?;
    initialize(&critic_vars, config.seed.wrapping_add(1))?;
    let mut critic_optimizer =
        TrainingOptimizer::new(&critic_vars, config.learning_rate, config.gradient_clip)?;
    println!("lr={} objective={}", config.learning_rate, objective());
    let first = if let (Some(path), Some(state)) = (resume, previous) {
        ensure!(state.fingerprint == fingerprint, "Dataset content changed");
        critic_vars.load(path.join("critics.safetensors"))?;
        critic_optimizer.load(
            &path.join("critic_optimizer.safetensors"),
            state.critic_step,
        )?;
        let mut old = state.config;
        old.epochs = config.epochs;
        old.output_dir = config.output_dir.clone();
        ensure!(
            old == *config && state.recordings == recordings,
            "Resume config or dataset changed; only epochs/output_dir may change"
        );
        vars.load(path.join("model.safetensors"))?;
        optimizer.load(&path.join("optimizer.safetensors"), state.step)?;
        state.epoch
    } else {
        ensure!(
            !config.output_dir.exists() || fs::read_dir(&config.output_dir)?.next().is_none(),
            "Output directory is not empty; use --resume or a new directory"
        );
        0
    };
    ensure!(
        first < config.epochs,
        "Checkpoint already reached requested epoch count"
    );
    fs::create_dir_all(&config.output_dir)?;
    println!(
        "{} train, {} validation recordings; device={device:?}. Each epoch is {} sampled updates, not a full dataset pass.",
        train.len(),
        validation.len(),
        config.steps_per_epoch
    );
    let initial_step = optimizer.step;
    println!(
        "Updates: {initial_step}/{total_steps} | batch={} segment={} samples | hidden={} blocks={} | mel starts at {} | GAN starts at {} | output={}",
        config.batch_size,
        config.segment_samples,
        config.model.hidden_size,
        config.model.dilations.len(),
        config.mel_start,
        config
            .gan_start
            .map_or_else(|| "disabled".into(), |step| step.to_string()),
        config.output_dir.display()
    );
    let session = Instant::now();
    for epoch in first..config.epochs {
        let started = Instant::now();
        let mut loss_sum = 0.;
        let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(epoch as u64));
        let label = format!("Epoch {}/{}", epoch + 1, config.epochs);
        println!("{label}: {} training batches", config.steps_per_epoch);
        let bar = progress(config.steps_per_epoch, label, "Loading first batch...")?;
        for index in 1..=config.steps_per_epoch {
            let (fake, real) = load_batch(&train, config, &mut rng, device, &model)?;
            let stage = phase(config, optimizer.step);
            let (mut loss, mut metrics) = reconstruction(&fake, &real, stage != "stft")?;
            if stage == "gan" {
                let discriminator = critics.discriminator_loss(&fake, &real)?;
                let critic_norm = critic_optimizer.backward_step(&discriminator)?;
                let (adversarial, matching) = critics.generator_loss(&fake, &real)?;
                metrics.push_str(&format!(
                    " D={:.4} D_grad={critic_norm:.3} G={:.4} FM={:.4}",
                    discriminator.to_scalar::<f32>()?,
                    adversarial.to_scalar::<f32>()?,
                    matching.to_scalar::<f32>()?
                ));
                loss = ((loss + adversarial.affine(0.1, 0.)?)? + matching.affine(2., 0.)?)?;
            }
            let peak = fake.abs()?.max_all()?.to_scalar::<f32>()?;
            let clipping = fake
                .abs()?
                .gt(1f32)?
                .to_dtype(DType::F32)?
                .mean_all()?
                .to_scalar::<f32>()?;
            let norm = optimizer.backward_step(&loss)?;
            let current = loss.to_scalar::<f32>()? as f64;
            loss_sum += current;
            let step = optimizer.step;
            let remaining = session.elapsed().as_secs_f64() * (total_steps - step) as f64
                / (step - initial_step) as f64;
            let eta = indicatif::FormattedDuration(Duration::from_secs_f64(remaining));
            log_step(
                &bar,
                format!(
                    "step={step}/{total_steps} ({:.1}%) overall_ETA={eta} phase={stage} lr={} loss={current:.5} mean={:.5} {metrics} gradient={norm:.3} peak={peak:.3} clipped={:.3}%",
                    100. * step as f64 / total_steps as f64,
                    config.learning_rate,
                    loss_sum / index as f64,
                    clipping * 100.
                ),
            );
        }
        bar.finish();
        let train_loss = loss_sum / config.steps_per_epoch as f64;
        let updates_per_second = config.steps_per_epoch as f64 / started.elapsed().as_secs_f64();
        let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(1_000_000));
        let mut total = 0.;
        println!("Epoch {}: validating...", epoch + 1);
        let bar = progress(
            config.validation_steps,
            "Validation".into(),
            "Loading first batch...",
        )?;
        let mut preview = None;
        for index in 0..config.validation_steps {
            let (fake, real) = load_batch(&validation, config, &mut rng, device, &model)?;
            let (loss, metrics) = reconstruction(&fake, &real, true)?;
            total += loss.to_scalar::<f32>()? as f64;
            if index == 0 && (epoch + 1).is_multiple_of(config.sample_interval) {
                preview = Some((
                    fake.get(0)?.to_vec1::<f32>()?,
                    real.get(0)?.to_vec1::<f32>()?,
                ));
            }
            log_step(
                &bar,
                format!(
                    "mean reconstruction={:.4} | {metrics}",
                    total / (index + 1) as f64
                ),
            );
        }
        bar.finish();
        let score = total / config.validation_steps as f64;
        ensure!(score.is_finite(), "Non-finite validation loss");
        let target = config.output_dir.join(format!("epoch_{:04}", epoch + 1));
        let temporary = config
            .output_dir
            .join(format!(".epoch_{:04}.tmp", epoch + 1));
        ensure!(
            !target.exists() && !temporary.exists(),
            "Checkpoint destination already exists"
        );
        fs::create_dir(&temporary)?;
        vars.save(temporary.join("model.safetensors"))?;
        optimizer.save(&temporary.join("optimizer.safetensors"))?;
        critic_vars.save(temporary.join("critics.safetensors"))?;
        critic_optimizer.save(&temporary.join("critic_optimizer.safetensors"))?;
        if let Some((fake, real)) = preview {
            audio::save_wav(&fake, 22050, &temporary.join("generated.wav"))?;
            audio::save_wav(&real, 22050, &temporary.join("reference.wav"))?;
        }
        let state = State {
            format_version: 2,
            architecture: ARCH.into(),
            fingerprint: fingerprint.clone(),
            objective: objective(),
            phase: phase(config, optimizer.step),
            critic_step: critic_optimizer.step,
            epoch: epoch + 1,
            step: optimizer.step,
            config: config.clone(),
            recordings: recordings.clone(),
        };
        fs::write(
            temporary.join("state.json"),
            serde_json::to_string_pretty(&state)?,
        )?;
        fs::write(
            temporary.join("metrics.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "train_loss": train_loss,
                "updates_per_second": updates_per_second,
                "step": optimizer.step,
                "validation_score": score,
                "epoch_seconds": started.elapsed().as_secs_f64()
            }))?,
        )?;
        load_state(&temporary)?;
        fs::rename(&temporary, &target)?;
        println!(
            "Saved {} | train loss={train_loss:.4} | validation reconstruction={score:.4} | {updates_per_second:.2} updates/s | elapsed={:.1}s",
            target.display(),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

pub struct GenerationOptions {
    pub samples: Option<usize>,
    pub assume_tts_v1: bool,
}
pub fn generate(
    checkpoint: &Path,
    input: &Path,
    output: &Path,
    options: GenerationOptions,
    device: &Device,
) -> Result<()> {
    ensure!(!output.exists(), "Output already exists");
    let state = load_state(checkpoint)?;
    let cfg = &state.config;
    let mel = audio::load_mel(input, &cfg.audio, options.assume_tts_v1)?;
    // Centered STFT gives floor(N/hop)+1 frames: exact length is not in mel_db.
    let default_samples = (mel.ncols() - 1)
        .checked_mul(cfg.audio.hop_size)
        .context("Output length overflow")?;
    let samples = options.samples.unwrap_or(default_samples);
    ensure!(
        samples > 0 && samples <= default_samples.saturating_add(cfg.audio.hop_size - 1),
        "Invalid sample count for this centered spectrogram"
    );
    let mut vars = VarMap::new();
    let model = Vocoder::new(
        80,
        &cfg.model,
        VarBuilder::from_varmap(&vars, DType::F32, device),
    )?;
    vars.load(checkpoint.join("model.safetensors"))?;
    let input = Tensor::from_vec(
        mel.iter().map(|value| *value as f32).collect(),
        (1, 80, mel.ncols()),
        device,
    )?;
    let wave = model
        .forward(&input, samples)?
        .squeeze(0)?
        .to_vec1::<f32>()?;
    audio::save_wav(&wave, cfg.audio.sample_rate, output)?;
    println!(
        "Saved {} ({:.3}s); generated speech quality depends on training",
        output.display(),
        samples as f64 / cfg.audio.sample_rate as f64
    );
    Ok(())
}
