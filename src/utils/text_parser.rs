use super::models::{Recording, Split};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashSet, fs, io::Write, path::Path};

/// Paths in JSONL are relative to the manifest, not the shell working directory.
pub fn read_manifest(path: &Path) -> Result<Vec<Recording>> {
    let mut ids = HashSet::new();
    let mut paths = HashSet::new();
    let mut records = Vec::new();
    for (line, text) in fs::read_to_string(path)?.lines().enumerate() {
        if text.trim().is_empty() {
            continue;
        }
        let mut item: Recording =
            serde_json::from_str(text).with_context(|| format!("Manifest line {}", line + 1))?;
        ensure!(
            !item.id.is_empty() && !item.speaker_id.is_empty() && ids.insert(item.id.clone()),
            "Empty or duplicate recording ID / empty speaker ID"
        );
        if item.audio_filepath.is_relative() {
            item.audio_filepath = path
                .parent()
                .unwrap_or(Path::new("."))
                .join(&item.audio_filepath);
        }
        item.audio_filepath = item
            .audio_filepath
            .canonicalize()
            .with_context(|| format!("Missing WAV {}", item.audio_filepath.display()))?;
        ensure!(
            paths.insert(item.audio_filepath.clone()),
            "Duplicate WAV across manifest entries"
        );
        records.push(item);
    }
    for split in [Split::Train, Split::Validation] {
        ensure!(
            records.iter().any(|r| r.split == split),
            "Manifest needs train and validation recordings"
        );
    }
    Ok(records)
}

/// Preserve the existing TTS split. TextGrid/text are not needed by a vocoder.
pub fn prepare_ruslan(audio_dir: &Path, tts_state: &Path, output: &Path) -> Result<()> {
    #[derive(Deserialize)]
    struct State {
        train_ids: Vec<String>,
        validation_ids: Vec<String>,
    }
    let state: State = serde_json::from_str(&fs::read_to_string(tts_state)?)?;
    ensure!(
        !state.train_ids.is_empty() && !state.validation_ids.is_empty(),
        "Empty TTS split"
    );
    let root = audio_dir.canonicalize()?;
    let mut ids = HashSet::new();
    let mut content = String::new();
    for (split, list) in [
        (Split::Train, state.train_ids),
        (Split::Validation, state.validation_ids),
    ] {
        for id in list {
            ensure!(
                Path::new(&id).components().count() == 1
                    && id != "."
                    && id != ".."
                    && ids.insert(id.clone()),
                "Invalid or repeated recording ID"
            );
            let audio_filepath = root.join(format!("{id}.wav"));
            ensure!(
                audio_filepath.is_file(),
                "Missing {}",
                audio_filepath.display()
            );
            let record = Recording {
                id,
                audio_filepath,
                speaker_id: "ruslan".into(),
                split,
            };
            content.push_str(&serde_json::to_string(&record)?);
            content.push('\n');
        }
    }
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(content.as_bytes())?;
    println!("Wrote {} recordings to {}", ids.len(), output.display());
    Ok(())
}
