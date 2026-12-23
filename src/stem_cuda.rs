use std::path::{Path, PathBuf};
use std::process::Command;

/// Configuration for local GTX 1070 CUDA bass stem extraction via htdemucs.
#[derive(Debug, Clone)]
pub struct StemCudaConfig {
    pub worker_script: PathBuf,
    pub python_bin: String,
    pub model: String,
    pub device: String,
    pub two_stems: String,
    pub api_endpoint: Option<String>,
}

impl Default for StemCudaConfig {
    fn default() -> Self {
        Self {
            worker_script: PathBuf::from("/mnt/nvme/local_ai_stack/bin/stem_cuda_worker.py"),
            python_bin: "python3".to_string(),
            model: "htdemucs".to_string(),
            device: "cuda".to_string(),
            two_stems: "bass".to_string(),
            api_endpoint: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StemExtractResult {
    pub bass_wav: PathBuf,
    pub backend: String,
    pub model: String,
    pub device: String,
}

/// Checks whether the local Python CUDA worker script or `demucs` CLI is present.
pub fn check_cuda_worker_status(cfg: &StemCudaConfig) -> Result<String, String> {
    if cfg.worker_script.exists() {
        let probe = Command::new(&cfg.python_bin)
            .arg(&cfg.worker_script)
            .arg("--probe")
            .output();
        match probe {
            Ok(out) if out.status.success() => {
                return Ok(String::from_utf8_lossy(&out.stdout).trim().to_string());
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Err(format!("CUDA worker probe failed: {} {}", stdout, err));
            }
            Err(e) => {
                return Err(format!("Failed to spawn {}: {}", cfg.python_bin, e));
            }
        }
    }

    Err(format!(
        "CUDA worker script not found at {}",
        cfg.worker_script.display()
    ))
}

/// Resolves the expected `bass.wav` output path for a given input track and output dir.
pub fn expected_bass_wav_path(input_track: &Path, out_dir: &Path, model: &str) -> PathBuf {
    let stem = input_track
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("track");
    let direct = out_dir.join(format!("{}_bass.wav", stem));
    if direct.exists() {
        return direct;
    }
    let demucs_nested = out_dir.join(model).join(stem).join("bass.wav");
    if demucs_nested.exists() {
        return demucs_nested;
    }
    direct
}

/// Invokes the local GTX 1070 CUDA `htdemucs` worker (or `demucs` CLI fallback)
/// to isolate a clean `bass.wav` stem from a full mix.
pub fn extract_bass_stem(
    input_track: &Path,
    out_dir: &Path,
    cfg: &StemCudaConfig,
) -> Result<StemExtractResult, String> {
    if !input_track.exists() {
        return Err(format!(
            "Input audio file does not exist: {}",
            input_track.display()
        ));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create output dir {}: {}", out_dir.display(), e))?;

    if cfg.worker_script.exists() {
        let out = Command::new(&cfg.python_bin)
            .arg(&cfg.worker_script)
            .arg("--input")
            .arg(input_track)
            .arg("--out-dir")
            .arg(out_dir)
            .arg("--model")
            .arg(&cfg.model)
            .arg("--device")
            .arg(&cfg.device)
            .arg("--stem")
            .arg(&cfg.two_stems)
            .output()
            .map_err(|e| format!("Failed to launch CUDA stem worker: {}", e))?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            return Err(format!(
                "CUDA stem worker exited with {}: {} {}",
                out.status,
                stdout.trim(),
                stderr.trim()
            ));
        }

        let bass_wav = expected_bass_wav_path(input_track, out_dir, &cfg.model);
        if !bass_wav.exists() {
            return Err(format!(
                "CUDA stem worker succeeded but bass.wav not found at {}",
                bass_wav.display()
            ));
        }

        return Ok(StemExtractResult {
            bass_wav,
            backend: cfg.worker_script.display().to_string(),
            model: cfg.model.clone(),
            device: cfg.device.clone(),
        });
    }

    // Direct `demucs` CLI fallback if worker script is absent
    let out = Command::new("demucs")
        .arg("--two-stems")
        .arg(&cfg.two_stems)
        .arg("-n")
        .arg(&cfg.model)
        .arg("-d")
        .arg(&cfg.device)
        .arg("-o")
        .arg(out_dir)
        .arg(input_track)
        .output()
        .map_err(|e| format!("Failed to invoke `demucs` CLI: {}", e))?;

    if !out.status.success() {
        return Err(format!(
            "`demucs` exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    let bass_wav = expected_bass_wav_path(input_track, out_dir, &cfg.model);
    if !bass_wav.exists() {
        return Err(format!(
            "`demucs` succeeded but bass.wav not found at {}",
            bass_wav.display()
        ));
    }

    Ok(StemExtractResult {
        bass_wav,
        backend: "demucs-cli".to_string(),
        model: cfg.model.clone(),
        device: cfg.device.clone(),
    })
}
