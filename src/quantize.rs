use std::collections::HashMap;
use std::path::Path;

/// Quantization grid resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridDivision {
    Quarter,      // 1/4
    Eighth,       // 1/8
    Sixteenth,    // 1/16
    ThirtySecond, // 1/32
}

impl GridDivision {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim() {
            "1/4" | "quarter" | "4" => Ok(Self::Quarter),
            "1/8" | "eighth" | "8" => Ok(Self::Eighth),
            "1/16" | "sixteenth" | "16" => Ok(Self::Sixteenth),
            "1/32" | "thirtysecond" | "32" => Ok(Self::ThirtySecond),
            other => Err(format!(
                "Invalid grid '{}'. Expected 1/4, 1/8, 1/16, or 1/32",
                other
            )),
        }
    }

    /// Number of grid steps per quarter note.
    pub fn steps_per_quarter(self) -> f64 {
        match self {
            Self::Quarter => 1.0,
            Self::Eighth => 2.0,
            Self::Sixteenth => 4.0,
            Self::ThirtySecond => 8.0,
        }
    }
}

/// Stepless quantize + deadband + MPC swing configuration.
#[derive(Debug, Clone, Copy)]
pub struct QuantizeConfig {
    /// Quantize pull strength in `0.0..=1.0` (`0%` = untouched, `100%` = hard grid).
    pub strength: f64,
    /// Grid subdivision (`1/4`, `1/8`, `1/16`, `1/32`).
    pub grid: GridDivision,
    /// Human groove preservation threshold in milliseconds (`±ms`).
    pub deadband_ms: f64,
    /// Stepless MPC swing in `0.50..=0.75` (`0.50` = straight, `0.6667` = triplet, `0.75` = dotted).
    pub swing: f64,
    /// Tempo in BPM (used for ms <-> tick/frame conversion).
    pub bpm: f64,
}

impl Default for QuantizeConfig {
    fn default() -> Self {
        Self {
            strength: 0.65,
            grid: GridDivision::Sixteenth,
            deadband_ms: 8.0,
            swing: 0.54,
            bpm: 120.0,
        }
    }
}

/// Result of steplessly quantizing a single timestamp (in ticks or frames).
#[derive(Debug, Clone, Copy)]
pub struct QuantizedPoint {
    pub original: f64,
    pub quantized: f64,
    pub shift_ms: f64,
    pub preserved_by_deadband: bool,
}

/// Core stepless quantizer with MPC swing and deadband groove preservation.
///
/// `pos`: position in arbitrary linear units (ticks or audio frames).
/// `units_per_quarter`: PPQN (for MIDI) or frames-per-quarter-note (for audio).
pub fn quantize_position(
    pos: f64,
    units_per_quarter: f64,
    cfg: &QuantizeConfig,
) -> QuantizedPoint {
    let strength = cfg.strength.clamp(0.0, 1.0);
    let swing = cfg.swing.clamp(0.50, 0.75);
    let step = units_per_quarter / cfg.grid.steps_per_quarter();
    let ms_per_unit = (60_000.0 / cfg.bpm.max(1.0)) / units_per_quarter;

    let nearest_idx = (pos / step).round().max(0.0) as u64;
    let base_grid = nearest_idx as f64 * step;
    // MPC swing shifts odd-indexed subdivisions forward by (swing - 0.50) * 2.0 * step
    let swing_shift = if nearest_idx % 2 == 1 {
        (swing - 0.50) * 2.0 * step
    } else {
        0.0
    };
    let target = base_grid + swing_shift;
    let delta = target - pos;
    let delta_ms = delta * ms_per_unit;

    if delta_ms.abs() <= cfg.deadband_ms {
        return QuantizedPoint {
            original: pos,
            quantized: pos,
            shift_ms: 0.0,
            preserved_by_deadband: true,
        };
    }

    let applied_delta = delta * strength;
    let quantized = (pos + applied_delta).max(0.0);
    QuantizedPoint {
        original: pos,
        quantized,
        shift_ms: applied_delta * ms_per_unit,
        preserved_by_deadband: false,
    }
}

/// Audio transient slice-offset quantize mapping.
#[derive(Debug, Clone, Copy)]
pub struct SliceOffsetMap {
    pub slice_index: usize,
    pub original_frame: usize,
    pub quantized_frame: usize,
    pub shift_ms: f64,
    pub preserved_by_deadband: bool,
}

/// Quantizes a list of audio transient slice start frames using stepless quantize + swing + deadband.
pub fn quantize_slice_offsets(
    offsets_frames: &[usize],
    sample_rate: u32,
    cfg: &QuantizeConfig,
) -> Vec<SliceOffsetMap> {
    let frames_per_quarter = (60.0 / cfg.bpm.max(1.0)) * sample_rate as f64;
    offsets_frames
        .iter()
        .enumerate()
        .map(|(i, &frame)| {
            let qp = quantize_position(frame as f64, frames_per_quarter, cfg);
            SliceOffsetMap {
                slice_index: i,
                original_frame: frame,
                quantized_frame: qp.quantized.round() as usize,
                shift_ms: qp.shift_ms,
                preserved_by_deadband: qp.preserved_by_deadband,
            }
        })
        .collect()
}

// ============================================================================
// Pure-Rust Standard MIDI File (SMF Format 0 & 1) Parser / Quantizer / Writer
// ============================================================================

#[derive(Debug, Clone)]
pub struct MidiEvent {
    pub abs_tick: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct MidiFile {
    pub format: u16,
    pub ppqn: u16,
    pub tracks: Vec<Vec<MidiEvent>>,
}

fn read_vlq(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    for _ in 0..4 {
        if *pos >= data.len() {
            return Err("Unexpected EOF reading MIDI VLQ".to_string());
        }
        let b = data[*pos];
        *pos += 1;
        val = (val << 7) | (b & 0x7F) as u32;
        if b & 0x80 == 0 {
            return Ok(val);
        }
    }
    Err("MIDI VLQ exceeded 4 bytes".to_string())
}

fn write_vlq(out: &mut Vec<u8>, mut val: u32) {
    let mut buf = [0u8; 4];
    let mut n = 0;
    buf[n] = (val & 0x7F) as u8;
    n += 1;
    val >>= 7;
    while val > 0 {
        buf[n] = ((val & 0x7F) as u8) | 0x80;
        n += 1;
        val >>= 7;
    }
    for i in (0..n).rev() {
        out.push(buf[i]);
    }
}

pub fn parse_midi(data: &[u8]) -> Result<MidiFile, String> {
    if data.len() < 14 || &data[0..4] != b"MThd" {
        return Err("Invalid MIDI header (missing MThd)".to_string());
    }
    let header_len = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if header_len < 6 || 8 + header_len > data.len() {
        return Err("Corrupt MThd length".to_string());
    }
    let format = u16::from_be_bytes([data[8], data[9]]);
    let num_tracks = u16::from_be_bytes([data[10], data[11]]) as usize;
    let division = u16::from_be_bytes([data[12], data[13]]);
    if division & 0x8000 != 0 {
        return Err("SMPTE timecode MIDI files are not supported (expected PPQN)".to_string());
    }
    let ppqn = division;

    let mut pos = 8 + header_len;
    let mut tracks = Vec::with_capacity(num_tracks);

    for _ in 0..num_tracks {
        if pos + 8 > data.len() || &data[pos..pos + 4] != b"MTrk" {
            return Err("Missing MTrk chunk".to_string());
        }
        let trk_len =
            u32::from_be_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        let trk_end = pos + trk_len;
        if trk_end > data.len() {
            return Err("Truncated MTrk chunk".to_string());
        }

        let mut abs_tick = 0u64;
        let mut running_status: Option<u8> = None;
        let mut events = Vec::new();

        while pos < trk_end {
            let delta = read_vlq(data, &mut pos)? as u64;
            abs_tick += delta;
            if pos >= trk_end {
                break;
            }
            let first = data[pos];
            let (status, consumed_status) = if first & 0x80 != 0 {
                pos += 1;
                if first < 0xF0 {
                    running_status = Some(first);
                }
                (first, true)
            } else {
                let rs = running_status.ok_or("Running status used without prior status byte")?;
                (rs, false)
            };
            let _ = consumed_status;

            let mut ev_bytes = vec![status];
            if status == 0xFF {
                // Meta event: FF <type> <len> <data>
                if pos >= trk_end {
                    return Err("Truncated Meta event".to_string());
                }
                let meta_type = data[pos];
                pos += 1;
                let meta_len = read_vlq(data, &mut pos)? as usize;
                if pos + meta_len > trk_end {
                    return Err("Truncated Meta payload".to_string());
                }
                ev_bytes.push(meta_type);
                write_vlq(&mut ev_bytes, meta_len as u32);
                ev_bytes.extend_from_slice(&data[pos..pos + meta_len]);
                pos += meta_len;
            } else if status == 0xF0 || status == 0xF7 {
                let sysex_len = read_vlq(data, &mut pos)? as usize;
                if pos + sysex_len > trk_end {
                    return Err("Truncated SysEx payload".to_string());
                }
                write_vlq(&mut ev_bytes, sysex_len as u32);
                ev_bytes.extend_from_slice(&data[pos..pos + sysex_len]);
                pos += sysex_len;
            } else {
                let data_len = match status & 0xF0 {
                    0xC0 | 0xD0 => 1,
                    0x80 | 0x90 | 0xA0 | 0xB0 | 0xE0 => 2,
                    _ => return Err(format!("Unsupported MIDI status byte 0x{:02X}", status)),
                };
                if pos + data_len > trk_end {
                    return Err("Truncated channel message".to_string());
                }
                ev_bytes.extend_from_slice(&data[pos..pos + data_len]);
                pos += data_len;
            }

            events.push(MidiEvent {
                abs_tick,
                bytes: ev_bytes,
            });
        }
        tracks.push(events);
        pos = trk_end;
    }

    Ok(MidiFile {
        format,
        ppqn,
        tracks,
    })
}

pub fn serialize_midi(midi: &MidiFile) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&midi.format.to_be_bytes());
    out.extend_from_slice(&(midi.tracks.len() as u16).to_be_bytes());
    out.extend_from_slice(&midi.ppqn.to_be_bytes());

    for track in &midi.tracks {
        let mut sorted = track.clone();
        sorted.sort_by_key(|e| e.abs_tick);

        let mut trk_buf = Vec::new();
        let mut prev_tick = 0u64;
        for ev in &sorted {
            let delta = ev.abs_tick.saturating_sub(prev_tick) as u32;
            prev_tick = ev.abs_tick;
            write_vlq(&mut trk_buf, delta);
            trk_buf.extend_from_slice(&ev.bytes);
        }

        out.extend_from_slice(b"MTrk");
        out.extend_from_slice(&(trk_buf.len() as u32).to_be_bytes());
        out.extend_from_slice(&trk_buf);
    }

    out
}

/// Summary statistics from quantizing a MIDI file.
#[derive(Debug, Clone)]
pub struct MidiQuantizeReport {
    pub notes_total: usize,
    pub notes_quantized: usize,
    pub notes_preserved_deadband: usize,
    pub avg_abs_shift_ms: f64,
}

/// Applies stepless quantize + deadband + swing to all Note On events in a `MidiFile`,
/// shifting matching Note Off events by the same delta to preserve exact note durations.
pub fn quantize_midi(midi: &mut MidiFile, cfg: &QuantizeConfig) -> MidiQuantizeReport {
    let ppqn = midi.ppqn as f64;
    let mut notes_total = 0usize;
    let mut notes_quantized = 0usize;
    let mut notes_preserved_deadband = 0usize;
    let mut total_abs_shift_ms = 0.0_f64;

    for track in &mut midi.tracks {
        // Track pending shift (i64 ticks) per (channel, note) so Note Off preserves duration
        let mut active_shifts: HashMap<(u8, u8), i64> = HashMap::new();

        for ev in track.iter_mut() {
            if ev.bytes.len() < 3 {
                continue;
            }
            let status = ev.bytes[0];
            let kind = status & 0xF0;
            let ch = status & 0x0F;
            let note = ev.bytes[1];
            let vel = ev.bytes[2];

            let is_note_on = kind == 0x90 && vel > 0;
            let is_note_off = kind == 0x80 || (kind == 0x90 && vel == 0);

            if is_note_on {
                notes_total += 1;
                let qp = quantize_position(ev.abs_tick as f64, ppqn, cfg);
                let new_tick = qp.quantized.round() as u64;
                let tick_delta = new_tick as i64 - ev.abs_tick as i64;
                ev.abs_tick = new_tick;
                active_shifts.insert((ch, note), tick_delta);

                if qp.preserved_by_deadband {
                    notes_preserved_deadband += 1;
                } else {
                    notes_quantized += 1;
                    total_abs_shift_ms += qp.shift_ms.abs();
                }
            } else if is_note_off {
                if let Some(shift) = active_shifts.remove(&(ch, note)) {
                    let shifted = (ev.abs_tick as i64 + shift).max(0) as u64;
                    ev.abs_tick = shifted;
                }
            }
        }
    }

    let avg_abs_shift_ms = if notes_quantized > 0 {
        total_abs_shift_ms / notes_quantized as f64
    } else {
        0.0
    };

    MidiQuantizeReport {
        notes_total,
        notes_quantized,
        notes_preserved_deadband,
        avg_abs_shift_ms,
    }
}

/// Reads a `.mid` file, applies stepless quantize, and writes the quantized `.mid` file.
pub fn quantize_midi_file(
    input_path: &Path,
    output_path: &Path,
    cfg: &QuantizeConfig,
) -> Result<MidiQuantizeReport, String> {
    let raw = std::fs::read(input_path)
        .map_err(|e| format!("Failed to read MIDI {}: {}", input_path.display(), e))?;
    let mut midi = parse_midi(&raw)?;
    let report = quantize_midi(&mut midi, cfg);
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
        }
    }
    let out_bytes = serialize_midi(&midi);
    std::fs::write(output_path, out_bytes)
        .map_err(|e| format!("Failed to write MIDI {}: {}", output_path.display(), e))?;
    Ok(report)
}

/// Helper to construct a clean Format 0 MIDI file from `(start_tick, duration_ticks, note, velocity)`.
pub fn build_simple_midi(ppqn: u16, bpm: f64, notes: &[(u64, u64, u8, u8)]) -> MidiFile {
    let us_per_quarter = (60_000_000.0 / bpm.max(1.0)).round() as u32;
    let mut events = vec![MidiEvent {
        abs_tick: 0,
        bytes: vec![
            0xFF,
            0x51,
            0x03,
            ((us_per_quarter >> 16) & 0xFF) as u8,
            ((us_per_quarter >> 8) & 0xFF) as u8,
            (us_per_quarter & 0xFF) as u8,
        ],
    }];

    let mut max_tick = 0u64;
    for &(start, dur, note, vel) in notes {
        events.push(MidiEvent {
            abs_tick: start,
            bytes: vec![0x90, note & 0x7F, vel & 0x7F],
        });
        let end = start + dur;
        events.push(MidiEvent {
            abs_tick: end,
            bytes: vec![0x80, note & 0x7F, 0x00],
        });
        if end > max_tick {
            max_tick = end;
        }
    }

    events.push(MidiEvent {
        abs_tick: max_tick + ppqn as u64,
        bytes: vec![0xFF, 0x2F, 0x00],
    });

    MidiFile {
        format: 0,
        ppqn,
        tracks: vec![events],
    }
}
