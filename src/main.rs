use anyhow::Result;
use candle_core::Device;
use clap::Parser;
use simple_vocoder::{
    config::TrainConfig,
    nn::training,
    utils::{audio, text_parser, wav_parser},
};
use std::{fs, io::Write, process::ExitCode};
mod cli;
use cli::{Cli, Command};
fn main() -> ExitCode {
    let device = Device::Cpu;
    match run(Cli::parse(), &device) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
fn run(cli: Cli, device: &Device) -> Result<()> {
    match cli.command {
        Command::PrepareRuslan {
            audio_dir,
            tts_state,
            output,
        } => text_parser::prepare_ruslan(&audio_dir, &tts_state, &output),
        Command::Train {
            config,
            resume,
            epochs,
            output_dir,
        } => {
            let mut config = TrainConfig::load(&config)?;
            if let Some(epochs) = epochs {
                config.epochs = epochs;
            }
            if let Some(output) = output_dir {
                config.output_dir = output;
            }
            training::training_loop(&config, resume.as_deref(), device)
        }
        Command::Generate {
            checkpoint,
            input,
            output,
            samples,
            assume_tts_v1,
        } => training::generate(
            &checkpoint,
            &input,
            &output,
            training::GenerationOptions {
                samples,
                assume_tts_v1,
            },
            device,
        ),
        Command::ExtractMel { input, output } => {
            let cfg = TrainConfig::default();
            let (wave, rate) = wav_parser::wav_to_raw_data(&input)?;
            let (mel, frames) = wav_parser::raw_data_to_spectrogram(&wave, rate, &cfg.audio)?;
            audio::save_mel(&mel, &output)?;
            println!(
                "Saved mel_db [80, {frames}] to {}; original samples={}",
                output.display(),
                wave.len()
            );
            Ok(())
        }
        Command::InitConfig { output } => {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)?;
            file.write_all(serde_json::to_string_pretty(&TrainConfig::default())?.as_bytes())?;
            Ok(())
        }
    }
}
