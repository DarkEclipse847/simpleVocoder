use clap::{Parser, Subcommand};
use std::path::PathBuf;
#[derive(Parser)]
#[command(
    version,
    about = "Rust/Candle speech vocoder for simpleTTS mel_db (complex iSTFT)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}
#[derive(Subcommand)]
pub enum Command {
    /// Import the exact train/validation recording IDs from a TTS checkpoint.
    PrepareRuslan {
        #[arg(long, default_value = "../simpleTTS/train_data/ruslan_dataset/data")]
        audio_dir: PathBuf,
        #[arg(long)]
        tts_state: PathBuf,
        #[arg(long, default_value = "train_data/ruslan.jsonl")]
        output: PathBuf,
    },
    /// Train on randomly sampled waveform segments, save after each epoch.
    Train {
        #[arg(short, long)]
        config: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        epochs: Option<usize>,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Generate mono 22050 Hz WAV from a simpleTTS mel_db safetensors file.
    Generate {
        #[arg(short, long)]
        checkpoint: PathBuf,
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Exact waveform length if known; otherwise (frames-1)*256.
        #[arg(long)]
        samples: Option<usize>,
        #[arg(
            long,
            help = "Confirm simpleTTS v1 provenance for an untagged mel file"
        )]
        assume_tts_v1: bool,
    },
    /// Extract ground-truth mel_db to isolate vocoder quality from TTS errors.
    ExtractMel {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Write default training configuration without overwriting existing files.
    InitConfig { output: PathBuf },
}
#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    #[test]
    fn cli_is_consistent() {
        Cli::command().debug_assert();
    }
}
