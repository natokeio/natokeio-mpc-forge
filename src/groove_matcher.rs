use crate::dsp_simd::SimdDspEngine;
use crate::slicer::{read_wav, StereoBuffer};
use std::path::Path;

/// Magic header for `natokeio_sample_index.bin` (`"NMSI0001"`).
pub const SAMPLE_INDEX_MAGIC: &[u8; 8] = b"NMSI0001";

/// Sample category stored in `natokeio_sample_index.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SampleRole {
    Kick = 0,
    Snare = 1,
    HiHat = 2,
    Chop = 3,
}

impl SampleRole {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Kick),
            1 => Ok(Self::Snare),
            2 => Ok(Self::HiHat),
            3 => Ok(Self::Chop),
            _ => Err(format!("Unknown SampleRole byte {}", v)),
        }
    }
}

/// Entry inside `natokeio_sample_index.bin`.
#[derive(Debug, Clone)]
pub struct SampleIndexEntry {
    pub role: SampleRole,
    pub sample_name: String,
    pub file_path: String,
    pub root_midi_note: u8,
    pub centroid_hz: f32,
    pub decay_ms: f32,
    pub transient_punch_ms: f32,
    pub num_frames: u32,
}

/// Extracted acoustic & groove profile of a bass WAV/slice.
#[derive(Debug, Clone)]
pub struct BassProfile {
    pub root_midi_note: u8,
    pub root_note_name: String,
    pub freq_hz: f64,
    pub cents_offset: f64,
    /// Energy ratio: `40-85 Hz` / (`40-85 Hz` + `85-250 Hz`).
    pub sub_energy_ratio: f32,
    /// Envelope release/decay time in milliseconds (time from peak to -20 dB).
    pub decay_ms: f32,
    /// Estimated groove swing (`0.50..=0.75`).
    pub estimated_swing: f32,
}

/// Akai MPC filter type IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MpcFilterType {
    Off = 0,
    LowPass = 1,
    BandPass = 2,
    HighPass = 3,
}

/// Matched pad assignment with computed tuning, filter carving, and envelope decay.
#[derive(Debug, Clone)]
pub struct MatchedPadSpec {
    pub pad_index: usize,
    pub role: SampleRole,
    pub sample_name: String,
    pub sample_file: String,
    pub root_midi_note: u8,
    pub num_frames: u32,
    /// Coarse semitone shift (`-12..=+12`).
    pub tune_coarse: i32,
    /// Fine tuning in cents (`-50..=+50`).
    pub tune_fine: i32,
    pub filter_type: MpcFilterType,
    /// Filter cutoff in Hz (e.g. `45.0` for kick sub-carve HPF, `18000.0` open).
    pub cutoff_hz: f32,
    /// Filter resonance (`0.0..=1.0`).
    pub resonance: f32,
    /// Envelope decay time in milliseconds.
    pub decay_ms: f32,
    /// Swing offset in fraction (`0.50..=0.75`).
    pub swing: f32,
}

/// Complete matched 16-pad drum & chop kit derived from a `BassProfile`.
#[derive(Debug, Clone)]
pub struct MatchedKit {
    pub bass_profile: BassProfile,
    pub kick: MatchedPadSpec,
    pub snare: MatchedPadSpec,
    pub hihat: MatchedPadSpec,
    pub chops: Vec<MatchedPadSpec>,
    pub pads: Vec<MatchedPadSpec>,
}

/// Writes `SampleIndexEntry` records to a compact binary `natokeio_sample_index.bin` (zero external crates).
pub fn write_sample_index(path: &Path, entries: &[SampleIndexEntry]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(16 + entries.len() * 64);
    buf.extend_from_slice(SAMPLE_INDEX_MAGIC);
    buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());

    for e in entries {
        buf.push(e.role as u8);
        buf.push(e.root_midi_note);
        buf.extend_from_slice(&e.centroid_hz.to_le_bytes());
        buf.extend_from_slice(&e.decay_ms.to_le_bytes());
        buf.extend_from_slice(&e.transient_punch_ms.to_le_bytes());
        buf.extend_from_slice(&e.num_frames.to_le_bytes());

        let name_b = e.sample_name.as_bytes();
        let path_b = e.file_path.as_bytes();
        buf.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(name_b);
        buf.extend_from_slice(&(path_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(path_b);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("Failed to create index dir: {}", err))?;
        }
    }
    std::fs::write(path, buf)
        .map_err(|err| format!("Failed to write sample index {}: {}", path.display(), err))
}

/// Reads a compact binary `natokeio_sample_index.bin`.
pub fn read_sample_index(path: &Path) -> Result<Vec<SampleIndexEntry>, String> {
    let data = std::fs::read(path)
        .map_err(|err| format!("Failed to read sample index {}: {}", path.display(), err))?;
    if data.len() < 12 || &data[0..8] != SAMPLE_INDEX_MAGIC {
        return Err("Invalid natokeio_sample_index.bin header (expected NMSI0001)".to_string());
    }
    let count = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    let mut pos = 12usize;
    let mut out = Vec::with_capacity(count);

    for _ in 0..count {
        if pos + 18 > data.len() {
            return Err("Truncated sample index entry".to_string());
        }
        let role = SampleRole::from_u8(data[pos])?;
        let root_midi_note = data[pos + 1];
        let centroid_hz =
            f32::from_le_bytes([data[pos + 2], data[pos + 3], data[pos + 4], data[pos + 5]]);
        let decay_ms =
            f32::from_le_bytes([data[pos + 6], data[pos + 7], data[pos + 8], data[pos + 9]]);
        let transient_punch_ms = f32::from_le_bytes([
            data[pos + 10],
            data[pos + 11],
            data[pos + 12],
            data[pos + 13],
        ]);
        let num_frames = u32::from_le_bytes([
            data[pos + 14],
            data[pos + 15],
            data[pos + 16],
            data[pos + 17],
        ]);
        pos += 18;

        if pos + 2 > data.len() {
            return Err("Truncated sample_name length".to_string());
        }
        let name_len = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + name_len > data.len() {
            return Err("Truncated sample_name bytes".to_string());
        }
        let sample_name = String::from_utf8(data[pos..pos + name_len].to_vec())
            .map_err(|e| format!("Invalid UTF-8 in sample_name: {}", e))?;
        pos += name_len;

        if pos + 2 > data.len() {
            return Err("Truncated file_path length".to_string());
        }
        let path_len = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + path_len > data.len() {
            return Err("Truncated file_path bytes".to_string());
        }
        let file_path = String::from_utf8(data[pos..pos + path_len].to_vec())
            .map_err(|e| format!("Invalid UTF-8 in file_path: {}", e))?;
        pos += path_len;

        out.push(SampleIndexEntry {
            role,
            sample_name,
            file_path,
            root_midi_note,
            centroid_hz,
            decay_ms,
            transient_punch_ms,
            num_frames,
        });
    }

    Ok(out)
}

/// Computes `40-85 Hz` vs `85-250 Hz` sub-energy ratio using a lightweight DFT band probe
/// (no extra crates, exact band selectivity).
fn compute_sub_vs_lowmid_ratio(mono: &[f32], sample_rate: u32) -> f32 {
    let n = mono.len().min(4096);
    if n < 256 {
        return 0.5;
    }
    let sr = sample_rate as f32;
    let bin_hz = sr / n as f32;
    let k_start = (40.0 / bin_hz).floor().max(1.0) as usize;
    let k_split = (85.0 / bin_hz).round().max(k_start as f32 + 1.0) as usize;
    let k_end = ((250.0 / bin_hz).ceil() as usize).min(n / 2);

    let mut e_sub = 0.0_f32;
    let mut e_mid = 0.0_f32;
    let two_pi_inv_n = 2.0 * std::f32::consts::PI / n as f32;

    for k in k_start..=k_end {
        let w = two_pi_inv_n * k as f32;
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        // Stride 2 keeps Goertzel/DFT ultra-fast while remaining aliasing-free well above 250 Hz
        let mut i = 0usize;
        while i < n {
            let s = mono[i];
            let ang = w * i as f32;
            re = s.mul_add(ang.cos(), re);
            im = (-s).mul_add(ang.sin(), im);
            i += 2;
        }
        let mag2 = re.mul_add(re, im * im);
        if k <= k_split {
            e_sub += mag2;
        } else {
            e_mid += mag2;
        }
    }

    let tot = e_sub + e_mid;
    if tot > 1e-12 {
        (e_sub / tot).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Estimates amplitude envelope decay time (ms) from peak RMS window to -20 dB (10% amplitude).
fn estimate_decay_ms(mono: &[f32], sample_rate: u32) -> f32 {
    let win = ((sample_rate as f32 * 0.010).round() as usize).max(64); // 10 ms RMS windows
    if mono.len() < win * 2 {
        return (mono.len() as f32 / sample_rate as f32) * 1000.0;
    }

    let num_wins = mono.len() / win;
    let mut env = Vec::with_capacity(num_wins);
    let mut peak_val = 0.0_f32;
    let mut peak_idx = 0usize;

    for w in 0..num_wins {
        let slice = &mono[w * win..(w + 1) * win];
        let mut sum2 = 0.0_f32;
        for &s in slice {
            sum2 = s.mul_add(s, sum2);
        }
        let rms = (sum2 / win as f32).sqrt();
        if rms > peak_val {
            peak_val = rms;
            peak_idx = w;
        }
        env.push(rms);
    }

    if peak_val <= 1e-6 {
        return 100.0;
    }

    // -20 dB threshold = 0.1 * peak_val
    let thresh = peak_val * 0.10;
    let mut end_idx = num_wins - 1;
    for (idx, &val) in env.iter().enumerate().skip(peak_idx + 1) {
        if val <= thresh {
            end_idx = idx;
            break;
        }
    }

    let decay_frames = (end_idx.saturating_sub(peak_idx) + 1) * win;
    (decay_frames as f32 / sample_rate as f32) * 1000.0
}

/// Estimates groove swing (`0.50..=0.75`) from onset inter-interval ratios.
/// Falls back to `0.54` (subtle MPC pocket) for single-note / sustained bass hits.
fn estimate_swing_from_onsets(mono: &[f32], sample_rate: u32) -> f32 {
    let hop = ((sample_rate as f32 * 0.010).round() as usize).max(64);
    if mono.len() < hop * 20 {
        return 0.54;
    }
    let mut onsets = Vec::new();
    let mut prev_rms = 0.0_f32;
    let mut last_onset = 0usize;
    let min_gap = ((sample_rate as f32 * 0.080).round() as usize).max(hop * 4);

    let mut pos = 0usize;
    while pos + hop <= mono.len() {
        let mut sum2 = 0.0_f32;
        for &s in &mono[pos..pos + hop] {
            sum2 = s.mul_add(s, sum2);
        }
        let rms = (sum2 / hop as f32).sqrt();
        if rms > 0.05 && rms > prev_rms * 2.0 && pos.saturating_sub(last_onset) >= min_gap {
            onsets.push(pos);
            last_onset = pos;
        }
        prev_rms = rms;
        pos += hop;
    }

    if onsets.len() < 3 {
        return 0.54;
    }

    let mut ratio_sum = 0.0_f32;
    let mut pairs = 0usize;
    for w in onsets.windows(3) {
        let d1 = (w[1] - w[0]) as f32;
        let d2 = (w[2] - w[1]) as f32;
        let pair = d1 + d2;
        if pair > 0.0 {
            let r = d1 / pair;
            if (0.48..=0.76).contains(&r) {
                ratio_sum += r;
                pairs += 1;
            }
        }
    }

    if pairs > 0 {
        (ratio_sum / pairs as f32).clamp(0.50, 0.75)
    } else {
        0.54
    }
}

/// Step A: Extracts `BassProfile` from an in-memory `StereoBuffer` using `dsp_simd::SimdDspEngine`.
pub fn extract_bass_profile(buf: &StereoBuffer) -> BassProfile {
    let mono = buf.to_mono();
    let (mut engine, _tx) = SimdDspEngine::new(buf.sample_rate, 4096);
    let (pitch, _sub_40_90) = engine.simd_yin_pitch_and_energy(&mono);
    let sub_energy_ratio = compute_sub_vs_lowmid_ratio(&mono, buf.sample_rate);
    let decay_ms = estimate_decay_ms(&mono, buf.sample_rate);
    let estimated_swing = estimate_swing_from_onsets(&mono, buf.sample_rate);

    BassProfile {
        root_midi_note: pitch.midi_note,
        root_note_name: pitch.note_name,
        freq_hz: pitch.freq_hz,
        cents_offset: pitch.cents_offset,
        sub_energy_ratio,
        decay_ms,
        estimated_swing,
    }
}

/// Step A (file wrapper): Loads a bass WAV and extracts its `BassProfile`.
pub fn extract_bass_profile_from_wav(bass_wav: &Path) -> Result<BassProfile, String> {
    let buf = read_wav(bass_wav)?;
    Ok(extract_bass_profile(&buf))
}

/// Computes minimal semitone shift in `-12..=+12` to tune `sample_midi` to the nearest
/// pitch-class match of either `root` (`+0`) or perfect fifth (`+7`) of `bass_root`.
pub fn compute_root_or_fifth_tuning(sample_midi: u8, bass_root: u8) -> i32 {
    let root_pc = (bass_root % 12) as i32;
    let fifth_pc = ((bass_root + 7) % 12) as i32;
    let sample_pc = (sample_midi % 12) as i32;

    let mut best_shift = 0i32;
    let mut best_abs = 99i32;

    for target_pc in [root_pc, fifth_pc] {
        let mut diff = target_pc - sample_pc;
        if diff > 6 {
            diff -= 12;
        } else if diff < -6 {
            diff += 12;
        }
        if diff.abs() < best_abs {
            best_abs = diff.abs();
            best_shift = diff;
        }
    }
    best_shift.clamp(-12, 12)
}

/// Returns true if `sample_midi` belongs to the minor pentatonic / bass-compatible scale
/// relative to `bass_root`: root (+0), minor third (+3), fourth (+5), fifth (+7), minor seventh (+10).
pub fn is_scale_compatible(sample_midi: u8, bass_root: u8) -> bool {
    let interval = (sample_midi as i32 - bass_root as i32).rem_euclid(12);
    matches!(interval, 0 | 3 | 5 | 7 | 10)
}

/// Step B: Selects complementary Kick, Snare, Hi-Hat, and Scale-matched Chops from the index,
/// computing exact `.xpm` tuning, HPF/LPF carving, and decay parameters.
pub fn match_kit_from_profile(
    profile: &BassProfile,
    index: &[SampleIndexEntry],
) -> Result<MatchedKit, String> {
    let is_long_sub_bass = profile.decay_ms > 350.0 || profile.sub_energy_ratio > 0.60;

    // 1. Kick pairing & frequency carving
    let kicks: Vec<&SampleIndexEntry> = index
        .iter()
        .filter(|e| e.role == SampleRole::Kick)
        .collect();
    if kicks.is_empty() {
        return Err("No Kick samples found in sample index".to_string());
    }

    let best_kick = if is_long_sub_bass {
        // Long/sub-heavy bass -> pick punchy mid-low kick (75-115 Hz centroid, short decay)
        kicks
            .iter()
            .min_by(|a, b| {
                let score_a = (a.centroid_hz - 95.0).abs() + a.decay_ms * 0.25;
                let score_b = (b.centroid_hz - 95.0).abs() + b.decay_ms * 0.25;
                score_a
                    .partial_cmp(&score_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap()
    } else {
        // Short/percussive bass -> pick deep sub-kick (< 55 Hz centroid)
        kicks
            .iter()
            .min_by(|a, b| {
                let score_a = (a.centroid_hz - 45.0).abs();
                let score_b = (b.centroid_hz - 45.0).abs();
                score_a
                    .partial_cmp(&score_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .copied()
            .unwrap()
    };

    let kick_pad = MatchedPadSpec {
        pad_index: 0,
        role: SampleRole::Kick,
        sample_name: best_kick.sample_name.clone(),
        sample_file: best_kick.file_path.clone(),
        root_midi_note: best_kick.root_midi_note,
        num_frames: best_kick.num_frames,
        tune_coarse: 0,
        tune_fine: 0,
        filter_type: if is_long_sub_bass {
            MpcFilterType::HighPass
        } else {
            MpcFilterType::Off
        },
        cutoff_hz: if is_long_sub_bass { 45.0 } else { 20_000.0 },
        resonance: if is_long_sub_bass { 0.12 } else { 0.0 },
        decay_ms: if is_long_sub_bass {
            best_kick.decay_ms.min(180.0)
        } else {
            best_kick.decay_ms.max(260.0)
        },
        swing: profile.estimated_swing,
    };

    // 2. Snare pairing + harmonic tuning to root or fifth (+7)
    let snares: Vec<&SampleIndexEntry> = index
        .iter()
        .filter(|e| e.role == SampleRole::Snare)
        .collect();
    if snares.is_empty() {
        return Err("No Snare samples found in sample index".to_string());
    }
    let target_snare_decay = if is_long_sub_bass { 220.0 } else { 150.0 };
    let best_snare = snares
        .iter()
        .min_by(|a, b| {
            let sa = (a.decay_ms - target_snare_decay).abs() + a.transient_punch_ms * 2.0;
            let sb = (b.decay_ms - target_snare_decay).abs() + b.transient_punch_ms * 2.0;
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .unwrap();

    let snare_tune = compute_root_or_fifth_tuning(best_snare.root_midi_note, profile.root_midi_note);
    let snare_pad = MatchedPadSpec {
        pad_index: 1,
        role: SampleRole::Snare,
        sample_name: best_snare.sample_name.clone(),
        sample_file: best_snare.file_path.clone(),
        root_midi_note: best_snare.root_midi_note,
        num_frames: best_snare.num_frames,
        tune_coarse: snare_tune,
        tune_fine: (-profile.cents_offset).round().clamp(-50.0, 50.0) as i32,
        filter_type: MpcFilterType::HighPass,
        cutoff_hz: 110.0,
        resonance: 0.08,
        decay_ms: best_snare.decay_ms,
        swing: profile.estimated_swing,
    };

    // 3. Hi-Hat pairing complementing bass groove density
    let hats: Vec<&SampleIndexEntry> = index
        .iter()
        .filter(|e| e.role == SampleRole::HiHat)
        .collect();
    if hats.is_empty() {
        return Err("No HiHat samples found in sample index".to_string());
    }
    let target_hat_decay = if is_long_sub_bass { 90.0 } else { 65.0 };
    let best_hat = hats
        .iter()
        .min_by(|a, b| {
            (a.decay_ms - target_hat_decay)
                .abs()
                .partial_cmp(&(b.decay_ms - target_hat_decay).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .unwrap();

    let hat_pad = MatchedPadSpec {
        pad_index: 2,
        role: SampleRole::HiHat,
        sample_name: best_hat.sample_name.clone(),
        sample_file: best_hat.file_path.clone(),
        root_midi_note: best_hat.root_midi_note,
        num_frames: best_hat.num_frames,
        tune_coarse: 0,
        tune_fine: 0,
        filter_type: MpcFilterType::HighPass,
        cutoff_hz: 320.0,
        resonance: 0.05,
        decay_ms: best_hat.decay_ms,
        swing: profile.estimated_swing,
    };

    // 4. Scale-matched Chop candidates (root, +3, +5, +7, +10) filling up to 13 remaining pads
    let mut chops_selected = Vec::new();
    for entry in index.iter().filter(|e| e.role == SampleRole::Chop) {
        if is_scale_compatible(entry.root_midi_note, profile.root_midi_note) {
            let pad_idx = 3 + chops_selected.len();
            if pad_idx >= 16 {
                break;
            }
            chops_selected.push(MatchedPadSpec {
                pad_index: pad_idx,
                role: SampleRole::Chop,
                sample_name: entry.sample_name.clone(),
                sample_file: entry.file_path.clone(),
                root_midi_note: entry.root_midi_note,
                num_frames: entry.num_frames,
                tune_coarse: 0,
                tune_fine: (-profile.cents_offset).round().clamp(-50.0, 50.0) as i32,
                filter_type: MpcFilterType::HighPass,
                cutoff_hz: 140.0,
                resonance: 0.05,
                decay_ms: entry.decay_ms,
                swing: profile.estimated_swing,
            });
        }
    }

    let mut pads = Vec::with_capacity(3 + chops_selected.len());
    pads.push(kick_pad.clone());
    pads.push(snare_pad.clone());
    pads.push(hat_pad.clone());
    pads.extend(chops_selected.iter().cloned());

    Ok(MatchedKit {
        bass_profile: profile.clone(),
        kick: kick_pad,
        snare: snare_pad,
        hihat: hat_pad,
        chops: chops_selected,
        pads,
    })
}

/// End-to-end helper: analyzes `bass_wav`, reads `index_path`, matches kit, and returns `MatchedKit`.
pub fn match_bass_to_index(bass_wav: &Path, index_path: &Path) -> Result<MatchedKit, String> {
    let profile = extract_bass_profile_from_wav(bass_wav)?;
    let entries = read_sample_index(index_path)?;
    match_kit_from_profile(&profile, &entries)
}
