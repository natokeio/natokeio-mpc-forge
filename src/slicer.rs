use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

/// Stereo interleaved or planar audio buffer in normalized f32 [-1.0, 1.0].
#[derive(Debug, Clone)]
pub struct StereoBuffer {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl StereoBuffer {
    pub fn len(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_mono(&self) -> Vec<f32> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(0.5 * (self.left[i] + self.right[i]));
        }
        out
    }
}

/// Detected pitch result from the YIN bass pitch estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct PitchEstimate {
    pub freq_hz: f64,
    pub midi_note: u8,
    pub note_name: String,
    pub cents_offset: f64,
    pub confidence: f64,
}

/// Configuration for bar-synced bass slicing & DSP conditioning.
#[derive(Debug, Clone)]
pub struct SliceConfig {
    pub bpm: f64,
    pub bars_per_slice: f64,
    pub sub_mono_hz: f64,
    pub enable_sub_mono: bool,
    pub tanh_drive: f32,
    pub fade_ms: f64,
    pub zero_cross_window_ms: f64,
    pub query_filter: Option<String>,
    pub max_slices: usize,
}

impl Default for SliceConfig {
    fn default() -> Self {
        Self {
            bpm: 120.0,
            bars_per_slice: 1.0,
            sub_mono_hz: 120.0,
            enable_sub_mono: true,
            tanh_drive: 0.0,
            fade_ms: 3.0,
            zero_cross_window_ms: 10.0,
            query_filter: None,
            max_slices: 16,
        }
    }
}

/// Metadata for a single exported bass slice.
#[derive(Debug, Clone)]
pub struct BassSlice {
    pub index: usize,
    pub file_path: PathBuf,
    pub sample_name: String,
    pub start_frame: usize,
    pub end_frame: usize,
    pub num_frames: usize,
    pub bars: f64,
    pub rms_db: f64,
    pub sub_energy_ratio: f64,
    pub pitch: PitchEstimate,
}

/// Read any PCM (16/24/32-bit int) or 32-bit float WAV into a normalized StereoBuffer.
pub fn read_wav(path: &Path) -> Result<StereoBuffer, String> {
    let mut reader = WavReader::open(path)
        .map_err(|e| format!("Failed to open WAV {}: {}", path.display(), e))?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    if ch == 0 || ch > 2 {
        return Err(format!("Unsupported channel count {} in {}", ch, path.display()));
    }

    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?,
        (SampleFormat::Int, 16) => {
            let scale = 1.0 / 32768.0_f32;
            reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 * scale).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?
        }
        (SampleFormat::Int, 24) => {
            let scale = 1.0 / 8388608.0_f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?
        }
        (SampleFormat::Int, 32) => {
            let scale = 1.0 / 2147483648.0_f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?
        }
        (fmt, bits) => {
            return Err(format!("Unsupported WAV format {:?} {}-bit", fmt, bits));
        }
    };

    let frames = raw.len() / ch;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    if ch == 1 {
        for &s in &raw {
            left.push(s);
            right.push(s);
        }
    } else {
        for frame in raw.chunks_exact(2) {
            left.push(frame[0]);
            right.push(frame[1]);
        }
    }

    Ok(StereoBuffer {
        sample_rate: spec.sample_rate,
        left,
        right,
    })
}

/// Write a StereoBuffer as clean 24-bit PCM stereo WAV (Akai MPC X native standard).
pub fn write_wav_24bit(path: &Path, buf: &StereoBuffer) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
    }
    let spec = WavSpec {
        channels: 2,
        sample_rate: buf.sample_rate,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .map_err(|e| format!("Failed to create WAV {}: {}", path.display(), e))?;
    let max_i24 = 8388607.0_f32;
    let n = buf.len();
    for i in 0..n {
        let l = (buf.left[i].clamp(-1.0, 1.0) * max_i24).round() as i32;
        let r = (buf.right[i].clamp(-1.0, 1.0) * max_i24).round() as i32;
        writer.write_sample(l).map_err(|e| e.to_string())?;
        writer.write_sample(r).map_err(|e| e.to_string())?;
    }
    writer.finalize().map_err(|e| e.to_string())
}

/// Direct Form II Transposed 2nd-order Biquad filter.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn butterworth_lowpass(sample_rate: f64, cutoff_hz: f64) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butterworth_highpass(sample_rate: f64, cutoff_hz: f64) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 4th-order Linkwitz-Riley (24 dB/oct) sub-mono crossover below `cutoff_hz` (default 120 Hz).
/// Sums low band (< cutoff) to pure mono while preserving stereo image above cutoff.
/// Returns the sub-band energy ratio (0.0..=1.0).
pub fn apply_linkwitz_riley_sub_mono(buf: &mut StereoBuffer, cutoff_hz: f64) -> f64 {
    let sr = buf.sample_rate as f64;
    let mut lp_l1 = Biquad::butterworth_lowpass(sr, cutoff_hz);
    let mut lp_l2 = Biquad::butterworth_lowpass(sr, cutoff_hz);
    let mut lp_r1 = Biquad::butterworth_lowpass(sr, cutoff_hz);
    let mut lp_r2 = Biquad::butterworth_lowpass(sr, cutoff_hz);

    let mut hp_l1 = Biquad::butterworth_highpass(sr, cutoff_hz);
    let mut hp_l2 = Biquad::butterworth_highpass(sr, cutoff_hz);
    let mut hp_r1 = Biquad::butterworth_highpass(sr, cutoff_hz);
    let mut hp_r2 = Biquad::butterworth_highpass(sr, cutoff_hz);

    let mut sub_energy = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let n = buf.len();

    for i in 0..n {
        let xl = buf.left[i] as f64;
        let xr = buf.right[i] as f64;

        let lo_l = lp_l2.process(lp_l1.process(xl));
        let lo_r = lp_r2.process(lp_r1.process(xr));
        let lo_mono = 0.5 * (lo_l + lo_r);

        let hi_l = hp_l2.process(hp_l1.process(xl));
        let hi_r = hp_r2.process(hp_r1.process(xr));

        // LR4 crossover: LP + HP sums flat in magnitude
        let out_l = lo_mono + hi_l;
        let out_r = lo_mono + hi_r;

        sub_energy += lo_mono * lo_mono;
        total_energy += 0.5 * (out_l * out_l + out_r * out_r);

        buf.left[i] = out_l as f32;
        buf.right[i] = out_r as f32;
    }

    if total_energy > 1e-12 {
        (sub_energy / total_energy).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Optional normalized `tanh` analog-style saturation drive (`drive` in `0.0..=1.0`).
pub fn apply_tanh_saturation(buf: &mut StereoBuffer, drive: f32) {
    let d = drive.clamp(0.0, 1.0);
    if d <= 1e-6 {
        return;
    }
    let gain = 1.0 + d * 4.0;
    let inv_norm = 1.0 / gain.tanh();
    let n = buf.len();
    for i in 0..n {
        buf.left[i] = (buf.left[i] * gain).tanh() * inv_norm;
        buf.right[i] = (buf.right[i] * gain).tanh() * inv_norm;
    }
}

/// Finds the nearest zero-crossing frame to `target` within `±window_frames`.
pub fn find_nearest_zero_crossing(mono: &[f32], target: usize, window_frames: usize) -> usize {
    if mono.is_empty() {
        return 0;
    }
    let clamped = target.min(mono.len() - 1);
    let start = clamped.saturating_sub(window_frames);
    let end = (clamped + window_frames).min(mono.len() - 1);

    let mut best_idx = clamped;
    let mut best_dist = usize::MAX;

    for i in start..end {
        let a = mono[i];
        let b = mono[i + 1];
        if (a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0) {
            let cand = if a.abs() <= b.abs() { i } else { i + 1 };
            let dist = cand.abs_diff(clamped);
            if dist < best_dist {
                best_dist = dist;
                best_idx = cand;
            }
        }
    }
    best_idx
}

/// Applies raised-cosine (Hann half-window) micro-fades to slice edges (default 3.0 ms)
/// to guarantee zero click discontinuities.
pub fn apply_raised_cosine_micro_fades(buf: &mut StereoBuffer, fade_ms: f64) {
    let n = buf.len();
    if n < 4 || fade_ms <= 0.0 {
        return;
    }
    let fade_frames = ((fade_ms * 0.001 * buf.sample_rate as f64).round() as usize).min(n / 2);
    if fade_frames < 2 {
        return;
    }
    let denom = (fade_frames - 1) as f64;
    for i in 0..fade_frames {
        let g = (0.5 * (1.0 - (PI * i as f64 / denom).cos())) as f32;
        buf.left[i] *= g;
        buf.right[i] *= g;

        let tail = n - 1 - i;
        buf.left[tail] *= g;
        buf.right[tail] *= g;
    }
}

/// YIN fundamental frequency estimator tuned for bass frequencies (27.5 Hz .. 330 Hz).
/// Uses cumulative mean normalized difference function + parabolic interpolation.
pub fn detect_bass_pitch_yin(mono: &[f32], sample_rate: u32) -> PitchEstimate {
    let sr = sample_rate as f64;
    let min_freq = 27.5_f64; // A0
    let max_freq = 330.0_f64; // E4

    let min_tau = ((sr / max_freq).floor() as usize).max(2);
    let max_tau = (sr / min_freq).ceil() as usize;

    // Analyze up to ~120ms window from the most energetic region of the slice
    let desired_win = ((0.12 * sr) as usize).max(max_tau * 2 + 2);
    let win_len = mono.len().min(desired_win);
    if win_len <= min_tau * 2 + 4 {
        return PitchEstimate {
            freq_hz: 0.0,
            midi_note: 36,
            note_name: "C2".to_string(),
            cents_offset: 0.0,
            confidence: 0.0,
        };
    }

    // Pick analysis window offset with highest energy (skip silent leading transient)
    let mut best_offset = 0usize;
    if mono.len() > win_len {
        let step = (win_len / 4).max(1);
        let mut best_energy = -1.0_f64;
        let mut off = 0;
        while off + win_len <= mono.len() {
            let e: f64 = mono[off..off + win_len]
                .iter()
                .step_by(4)
                .map(|&s| (s as f64) * (s as f64))
                .sum();
            if e > best_energy {
                best_energy = e;
                best_offset = off;
            }
            off += step;
        }
    }

    let seg = &mono[best_offset..best_offset + win_len];
    let effective_max_tau = max_tau.min(win_len / 2 - 1);
    if effective_max_tau <= min_tau + 2 {
        return PitchEstimate {
            freq_hz: 0.0,
            midi_note: 36,
            note_name: "C2".to_string(),
            cents_offset: 0.0,
            confidence: 0.0,
        };
    }

    let w = win_len - effective_max_tau;
    let mut diff = vec![0.0_f64; effective_max_tau + 1];
    for tau in 1..=effective_max_tau {
        let mut sum = 0.0_f64;
        for j in 0..w {
            let d = (seg[j] - seg[j + tau]) as f64;
            sum += d * d;
        }
        diff[tau] = sum;
    }

    let mut cmndf = vec![1.0_f64; effective_max_tau + 1];
    let mut running_sum = 0.0_f64;
    for tau in 1..=effective_max_tau {
        running_sum += diff[tau];
        if running_sum > 1e-12 {
            cmndf[tau] = diff[tau] * (tau as f64) / running_sum;
        }
    }

    let threshold = 0.15_f64;
    let mut tau_est = None;
    let mut tau = min_tau;
    while tau < effective_max_tau {
        if cmndf[tau] < threshold {
            while tau + 1 < effective_max_tau && cmndf[tau + 1] < cmndf[tau] {
                tau += 1;
            }
            tau_est = Some(tau);
            break;
        }
        tau += 1;
    }

    let best_tau = match tau_est {
        Some(t) => t,
        None => {
            let mut min_val = f64::MAX;
            let mut min_idx = min_tau;
            for t in min_tau..=effective_max_tau {
                if cmndf[t] < min_val {
                    min_val = cmndf[t];
                    min_idx = t;
                }
            }
            min_idx
        }
    };

    // Parabolic interpolation around best_tau for sub-sample precision
    let refined_tau = if best_tau > 1 && best_tau < effective_max_tau {
        let s0 = cmndf[best_tau - 1];
        let s1 = cmndf[best_tau];
        let s2 = cmndf[best_tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-12 {
            best_tau as f64 + (s2 - s0) / denom
        } else {
            best_tau as f64
        }
    } else {
        best_tau as f64
    };

    let freq_hz = if refined_tau > 0.0 {
        sr / refined_tau
    } else {
        0.0
    };
    let confidence = (1.0 - cmndf[best_tau]).clamp(0.0, 1.0);
    let (midi_note, note_name, cents_offset) = freq_to_midi_and_cents(freq_hz);

    PitchEstimate {
        freq_hz,
        midi_note,
        note_name,
        cents_offset,
        confidence,
    }
}

pub fn freq_to_midi_and_cents(freq_hz: f64) -> (u8, String, f64) {
    if freq_hz <= 0.0 {
        return (36, "C2".to_string(), 0.0);
    }
    let exact_midi = 69.0 + 12.0 * (freq_hz / 440.0).log2();
    let nearest = exact_midi.round().clamp(0.0, 127.0) as u8;
    let cents = (exact_midi - nearest as f64) * 100.0;
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let octave = (nearest as i32 / 12) - 1;
    let name = format!("{}{}", NAMES[(nearest % 12) as usize], octave);
    (nearest, name, cents)
}

/// Parses optional natural-language query filters like `"heavy sub"`, `"0.5 bar"`, `"1 bar"`, `"2 bar"`, `"4 bar"`.
pub fn parse_query_overrides(query: &str, default_bars: f64) -> (f64, bool) {
    let q = query.to_ascii_lowercase();
    let bars = if q.contains("0.25 bar") || q.contains("1/4 bar") {
        0.25
    } else if q.contains("0.5 bar") || q.contains("half bar") {
        0.5
    } else if q.contains("4 bar") {
        4.0
    } else if q.contains("2 bar") {
        2.0
    } else if q.contains("1 bar") {
        1.0
    } else {
        default_bars
    };
    let heavy_sub = q.contains("heavy sub") || q.contains("sub");
    (bars, heavy_sub)
}

/// Computes RMS in dBFS for a stereo buffer.
fn compute_rms_db(buf: &StereoBuffer) -> f64 {
    let n = buf.len();
    if n == 0 {
        return -120.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let l = buf.left[i] as f64;
        let r = buf.right[i] as f64;
        sum += 0.5 * (l * l + r * r);
    }
    let rms = (sum / n as f64).sqrt();
    if rms > 1e-9 {
        20.0 * rms.log10()
    } else {
        -120.0
    }
}

/// Slices a bass stem WAV into exact beat-synced zero-crossing WAVs with DSP conditioning.
pub fn slice_bass_wav(
    input_wav: &Path,
    out_dir: &Path,
    cfg: &SliceConfig,
) -> Result<Vec<BassSlice>, String> {
    if cfg.bpm <= 0.0 {
        return Err("BPM must be > 0".to_string());
    }
    let mut buf = read_wav(input_wav)?;
    let (bars_per_slice, heavy_sub_only) = match &cfg.query_filter {
        Some(q) => parse_query_overrides(q, cfg.bars_per_slice),
        None => (cfg.bars_per_slice, false),
    };
    if bars_per_slice <= 0.0 {
        return Err("bars_per_slice must be > 0".to_string());
    }

    if cfg.enable_sub_mono {
        let _ = apply_linkwitz_riley_sub_mono(&mut buf, cfg.sub_mono_hz);
    }
    if cfg.tanh_drive > 0.0 {
        apply_tanh_saturation(&mut buf, cfg.tanh_drive);
    }

    let mono = buf.to_mono();
    let total_frames = buf.len();
    let frames_per_bar = (60.0 / cfg.bpm) * 4.0 * buf.sample_rate as f64;
    let slice_frames = (bars_per_slice * frames_per_bar).round() as usize;
    if slice_frames < 16 {
        return Err("Computed slice length is too small".to_string());
    }
    let zc_window = ((cfg.zero_cross_window_ms * 0.001 * buf.sample_rate as f64).round() as usize)
        .min(slice_frames / 4);

    let stem_prefix = input_wav
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bass");

    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create out_dir {}: {}", out_dir.display(), e))?;

    let mut candidates = Vec::new();
    let mut cursor = 0usize;
    let mut idx = 0usize;

    while cursor + slice_frames / 2 < total_frames && candidates.len() < cfg.max_slices * 2 {
        let start = if cursor == 0 {
            find_nearest_zero_crossing(&mono, 0, zc_window)
        } else {
            find_nearest_zero_crossing(&mono, cursor, zc_window)
        };
        let raw_end = (cursor + slice_frames).min(total_frames - 1);
        let end = find_nearest_zero_crossing(&mono, raw_end, zc_window).max(start + 1);
        if end <= start + 16 {
            break;
        }

        let mut slice_buf = StereoBuffer {
            sample_rate: buf.sample_rate,
            left: buf.left[start..end].to_vec(),
            right: buf.right[start..end].to_vec(),
        };
        let sub_ratio = apply_linkwitz_riley_sub_mono(&mut slice_buf, cfg.sub_mono_hz);
        apply_raised_cosine_micro_fades(&mut slice_buf, cfg.fade_ms);

        let rms_db = compute_rms_db(&slice_buf);
        let slice_mono = slice_buf.to_mono();
        let pitch = detect_bass_pitch_yin(&slice_mono, slice_buf.sample_rate);

        // Skip near-silent slices (< -55 dBFS)
        if rms_db > -55.0 {
            candidates.push((idx, start, end, rms_db, sub_ratio, pitch, slice_buf));
            idx += 1;
        }
        cursor += slice_frames;
    }

    if heavy_sub_only {
        candidates.sort_by(|a, b| {
            b.4.partial_cmp(&a.4)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    candidates.truncate(cfg.max_slices);

    let mut results = Vec::with_capacity(candidates.len());
    for (out_idx, (_, start, end, rms_db, sub_ratio, pitch, slice_buf)) in
        candidates.into_iter().enumerate()
    {
        let sample_name = format!(
            "{}_s{:02}_{}_{}bpm",
            stem_prefix,
            out_idx + 1,
            pitch.note_name.replace('#', "s"),
            cfg.bpm.round() as u32
        );
        let file_path = out_dir.join(format!("{}.wav", sample_name));
        write_wav_24bit(&file_path, &slice_buf)?;
        results.push(BassSlice {
            index: out_idx,
            file_path,
            sample_name,
            start_frame: start,
            end_frame: end,
            num_frames: end - start,
            bars: bars_per_slice,
            rms_db,
            sub_energy_ratio: sub_ratio,
            pitch,
        });
    }

    Ok(results)
}
