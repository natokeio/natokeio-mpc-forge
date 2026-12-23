use crate::dsp_simd::simd_raised_cosine_fade;
use crate::slicer::{detect_bass_pitch_yin, write_wav_24bit, BassSlice, StereoBuffer};
use crate::vocal_dynamics::VocalDynamics;
use crate::xpm_export::{generate_drum_xpm, write_xpm_file};
use rtrb::{Consumer, Producer, RingBuffer};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Silence gate threshold for auto-trim: `-48 dBFS` (`10^(-48/20)`).
pub const SILENCE_GATE_LIN: f32 = 0.003_981_072;

/// Lock-free state machine for one-button vocal capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VocalRecState {
    Idle = 0,
    ArmedWaitBar1 = 1,
    Recording = 2,
    AutoTrimAndExport = 3,
}

impl VocalRecState {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ArmedWaitBar1,
            2 => Self::Recording,
            3 => Self::AutoTrimAndExport,
            _ => Self::Idle,
        }
    }
}

/// Export result produced when a vocal take stops and auto-trims.
#[derive(Debug, Clone)]
pub struct VocalTakeExport {
    pub take_number: u32,
    pub wav_path: PathBuf,
    pub xpm_path: PathBuf,
    pub trimmed_frames: usize,
    pub raw_frames: usize,
}

/// Real-time (zero-alloc) side of the one-button vocal capture engine.
pub struct VocalRecArm {
    pub sample_rate: u32,
    pub out_root: PathBuf,
    state: Arc<AtomicU8>,
    take_counter: Arc<AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    tx: Producer<f32>,
    vocal_dyn: VocalDynamics,
    writer_rx: Option<Consumer<f32>>,
    worker: Option<JoinHandle<Option<VocalTakeExport>>>,
    last_export: Option<VocalTakeExport>,
}

impl VocalRecArm {
    /// Allocates lock-free `rtrb` ring buffer (131,072 samples ~3s) once at init time.
    /// Zero heap allocations occur inside `process_rt_mono`.
    pub fn new(sample_rate: u32, out_root: PathBuf) -> Self {
        let (tx, rx) = RingBuffer::<f32>::new(131_072);
        let (mut vocal_dyn, _vtx) = VocalDynamics::new(sample_rate);
        vocal_dyn.threshold_db = -18.0;
        vocal_dyn.ratio = 3.5;
        vocal_dyn.makeup_db = 3.0;
        vocal_dyn.limiter_ceiling_db = -1.0;

        Self {
            sample_rate,
            out_root,
            state: Arc::new(AtomicU8::new(VocalRecState::Idle as u8)),
            take_counter: Arc::new(AtomicU32::new(0)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            tx,
            vocal_dyn,
            writer_rx: Some(rx),
            worker: None,
            last_export: None,
        }
    }

    pub fn state(&self) -> VocalRecState {
        VocalRecState::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn last_export(&self) -> Option<&VocalTakeExport> {
        self.last_export.as_ref()
    }

    /// Single-button toggle:
    /// - `Idle` -> `ArmedWaitBar1` (spawns background writer draining `rtrb`)
    /// - `ArmedWaitBar1` or `Recording` -> `AutoTrimAndExport` -> finalizes WAV + `.xpm` -> `Idle`
    pub fn toggle(&mut self) -> VocalRecState {
        match self.state() {
            VocalRecState::Idle => {
                self.arm_for_bar1();
                VocalRecState::ArmedWaitBar1
            }
            VocalRecState::ArmedWaitBar1 | VocalRecState::Recording => {
                let _ = self.stop_and_export();
                VocalRecState::Idle
            }
            VocalRecState::AutoTrimAndExport => VocalRecState::AutoTrimAndExport,
        }
    }

    /// Arms capture and starts the background ring-buffer consumer thread.
    pub fn arm_for_bar1(&mut self) {
        if self.state() != VocalRecState::Idle {
            return;
        }
        self.stop_flag.store(false, Ordering::Release);
        self.state
            .store(VocalRecState::ArmedWaitBar1 as u8, Ordering::Release);

        let rx = match self.writer_rx.take() {
            Some(c) => c,
            None => {
                let (new_tx, new_rx) = RingBuffer::<f32>::new(131_072);
                self.tx = new_tx;
                new_rx
            }
        };

        let take_num = self.take_counter.fetch_add(1, Ordering::AcqRel) + 1;
        let sr = self.sample_rate;
        let out_root = self.out_root.clone();
        let stop_flag = Arc::clone(&self.stop_flag);
        let state_arc = Arc::clone(&self.state);

        self.worker = Some(thread::spawn(move || {
            let mut rx = rx;
            let mut captured = Vec::<f32>::with_capacity(sr as usize * 8);

            while !stop_flag.load(Ordering::Acquire) {
                let mut drained = false;
                while let Ok(sample) = rx.pop() {
                    captured.push(sample);
                    drained = true;
                }
                if !drained {
                    thread::sleep(Duration::from_millis(2));
                }
            }
            // Final drain after stop
            while let Ok(sample) = rx.pop() {
                captured.push(sample);
            }

            state_arc.store(VocalRecState::AutoTrimAndExport as u8, Ordering::Release);
            let res = if !captured.is_empty() {
                export_trimmed_take(&captured, sr, &out_root, take_num).ok()
            } else {
                None
            };
            state_arc.store(VocalRecState::Idle as u8, Ordering::Release);
            res
        }));
    }

    /// Transport Bar-1 trigger: transitions `ArmedWaitBar1` -> `Recording` lock-free.
    #[inline(always)]
    pub fn notify_bar1_hit(&self) {
        let _ = self.state.compare_exchange(
            VocalRecState::ArmedWaitBar1 as u8,
            VocalRecState::Recording as u8,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }

    /// Zero-allocation Real-Time audio callback for mono vocal capture.
    /// Runs `VocalDynamics` (compressor + `-1.0 dBFS` brickwall limiter) in-place and pushes
    /// samples into the lock-free `rtrb` ring buffer when in `Recording` state.
    /// If `at_bar1` is true while `ArmedWaitBar1`, transitions seamlessly into `Recording`.
    #[inline(never)]
    pub fn process_rt_mono(&mut self, mono_in: &mut [f32], at_bar1: bool) {
        if at_bar1 {
            self.notify_bar1_hit();
        }
        if self.state() != VocalRecState::Recording {
            return;
        }
        // Zero-alloc: process in fixed 256-sample stack chunks through VocalDynamics
        let mut scratch_r = [0.0_f32; 256];
        let mut pos = 0usize;
        while pos < mono_in.len() {
            let chunk = (mono_in.len() - pos).min(256);
            scratch_r[..chunk].copy_from_slice(&mono_in[pos..pos + chunk]);
            let _ = self
                .vocal_dyn
                .process_block(&mut mono_in[pos..pos + chunk], &mut scratch_r[..chunk]);
            for &s in &mono_in[pos..pos + chunk] {
                let _ = self.tx.push(s);
            }
            pos += chunk;
        }
    }

    /// Stops recording, joins background auto-trim & `.xpm` export thread, and returns export metadata.
    pub fn stop_and_export(&mut self) -> Option<VocalTakeExport> {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            if let Ok(exported) = handle.join() {
                self.last_export = exported.clone();
                // Recreate fresh ring buffer for next take
                let (new_tx, new_rx) = RingBuffer::<f32>::new(131_072);
                self.tx = new_tx;
                self.writer_rx = Some(new_rx);
                return exported;
            }
        }
        self.state
            .store(VocalRecState::Idle as u8, Ordering::Release);
        None
    }
}

/// Trims leading/trailing silence (`< -48 dBFS`) at zero-crossings, applies 3 ms raised-cosine
/// micro-fades, writes 24-bit WAV (`Vocal_Takes/vocal_take_NNN.wav`), and exports a ready-to-trigger
/// Akai MPC `.xpm` pad program (`Vocal_Take_NNN.xpm`).
pub fn export_trimmed_take(
    raw_mono: &[f32],
    sample_rate: u32,
    out_root: &Path,
    take_number: u32,
) -> Result<VocalTakeExport, String> {
    let raw_frames = raw_mono.len();
    if raw_frames == 0 {
        return Err("Empty vocal take".to_string());
    }

    let first_loud = raw_mono
        .iter()
        .position(|&s| s.abs() >= SILENCE_GATE_LIN)
        .unwrap_or(0);
    let last_loud = raw_mono
        .iter()
        .rposition(|&s| s.abs() >= SILENCE_GATE_LIN)
        .unwrap_or(raw_frames - 1);

    // Snap trim edges to nearest zero-crossing within ±256 samples
    let mut start = first_loud;
    for i in (first_loud.saturating_sub(256)..first_loud).rev() {
        if (raw_mono[i] <= 0.0 && raw_mono[i + 1] >= 0.0)
            || (raw_mono[i] >= 0.0 && raw_mono[i + 1] <= 0.0)
        {
            start = i;
            break;
        }
    }
    let mut end = (last_loud + 1).min(raw_frames);
    for i in last_loud..(last_loud + 256).min(raw_frames - 1) {
        if (raw_mono[i] <= 0.0 && raw_mono[i + 1] >= 0.0)
            || (raw_mono[i] >= 0.0 && raw_mono[i + 1] <= 0.0)
        {
            end = i + 1;
            break;
        }
    }
    if end <= start {
        start = 0;
        end = raw_frames;
    }

    let mut left = raw_mono[start..end].to_vec();
    let mut right = left.clone();
    simd_raised_cosine_fade(&mut left, &mut right, sample_rate, 3.0);

    let trimmed_frames = left.len();
    let takes_dir = out_root.join("Vocal_Takes");
    std::fs::create_dir_all(&takes_dir)
        .map_err(|e| format!("Failed to create Vocal_Takes dir: {}", e))?;

    let sample_name = format!("vocal_take_{:03}", take_number);
    let wav_path = takes_dir.join(format!("{}.wav", sample_name));
    let xpm_path = takes_dir.join(format!("Vocal_Take_{:03}.xpm", take_number));

    let buf = StereoBuffer {
        sample_rate,
        left: left.clone(),
        right,
    };
    write_wav_24bit(&wav_path, &buf)?;

    let pitch = detect_bass_pitch_yin(&left, sample_rate);
    let slice = BassSlice {
        index: 0,
        file_path: wav_path.clone(),
        sample_name: sample_name.clone(),
        start_frame: 0,
        end_frame: trimmed_frames,
        num_frames: trimmed_frames,
        bars: 1.0,
        rms_db: -14.0,
        sub_energy_ratio: 0.1,
        pitch,
    };
    let xpm_xml = generate_drum_xpm(&format!("Vocal_Take_{:03}", take_number), &[slice]);
    write_xpm_file(&xpm_path, &xpm_xml)?;

    Ok(VocalTakeExport {
        take_number,
        wav_path,
        xpm_path,
        trimmed_frames,
        raw_frames,
    })
}
