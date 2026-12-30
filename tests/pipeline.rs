use simple_vocoder::utils::audio::save_wav;
use std::{fs, process::Command};

#[test]
fn cli_roundtrip() -> anyhow::Result<()> {
    let root = std::env::temp_dir().join(format!("vocoder-{}", rand::random::<u64>()));
    fs::create_dir(&root)?;
    let run = |args: &[&str], success: bool| -> anyhow::Result<()> {
        let output = Command::new(env!("CARGO_BIN_EXE_simpleVocoder"))
            .current_dir(&root)
            .env("RAYON_NUM_THREADS", "2")
            .args(args)
            .output()?;
        assert_eq!(
            output.status.success(),
            success,
            "{:?}: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    };
    let mut manifest = String::new();
    for (split, frequency) in [("train", 0.15), ("validation", 0.2)] {
        let name = format!("{split}.wav");
        let samples: Vec<_> = (0..2307)
            .map(|index| (index as f32 * frequency).sin() * 0.1)
            .collect();
        save_wav(&samples, 22050, &root.join(&name))?;
        manifest.push_str(&format!(
            "{}\n",
            serde_json::json!({"id":split,"speaker_id":"test","split":split,"audio_filepath":name})
        ));
    }
    fs::write(root.join("data.jsonl"), manifest)?;
    fs::write(root.join("config.json"),serde_json::json!({"manifest":"data.jsonl","output_dir":"run","model":{"hidden_size":4,"dilations":[1]},"epochs":1,"steps_per_epoch":1,"validation_steps":1,"batch_size":2,"segment_samples":2049}).to_string())?;
    run(&["train", "-c", "config.json"], true)?;
    let extract = [
        "extract-mel",
        "-i",
        "validation.wav",
        "-o",
        "mel.safetensors",
    ];
    run(&extract, true)?;
    run(&extract, false)?;
    let generate = [
        "generate",
        "-c",
        "run/epoch_0001",
        "-i",
        "mel.safetensors",
        "-o",
        "output.wav",
        "--samples",
        "2307",
    ];
    run(&generate, true)?;
    run(&generate, false)?;
    let reader = hound::WavReader::open(root.join("output.wav"))?;
    assert_eq!(reader.duration(), 2307);
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.spec().sample_rate, 22050);
    drop(reader);
    fs::write(root.join("state.json"), r#"{"format_version":1}"#)?;
    run(
        &[
            "generate",
            "-c",
            ".",
            "-i",
            "mel.safetensors",
            "-o",
            "old.wav",
        ],
        false,
    )?;
    fs::remove_dir_all(root)?;
    Ok(())
}
