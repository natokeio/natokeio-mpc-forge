use crate::slicer::{read_wav, write_wav_24bit};
use rtrb::{Consumer, Producer, RingBuffer};
use std::f32::consts::PI;
use std::path::Path;

/// Maximum pre-allocated stereo delay buffer: 2.0 seconds @ 48 kHz = 96,000 frames per channel.
pub const MAX_DELAY_FRAMES: usize = 96_000;

/// Tempo-synced delay subdivisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DelayDivision {
    Eighth = 0,       // 1/8
    DottedEighth = 1, // 1/8D
    Quarter = 2,      // 1/4
    Slapback95ms = 3, // Slapback 95 ms fixed
}

impl DelayDivision {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Eighth,
            1 => Self::DottedEighth,
            2 => Self::Quarter,
            _ => Self::Slapback95ms,
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1/8" | "8" | "eighth" => Ok(Self::Eighth),
            "1/8d" | "8d" | "dotted" => Ok(Self::DottedEighth),
            "1/4" | "4" | "quarter" => Ok(Self::Quarter),
            "slapback" | "95ms" | "slap" => Ok(Self::Slapback95ms),
            other => Err(format!(
                "Invalid delay division '{}' (expected 1/8, 1/8D, 1/4, or slapback)",
                other
            )),
        }
    }

    pub fn delay_seconds(self, bpm: f32) -> f32 {
        let q = 60.0 / bpm.clamp(40.0, 240.0);
        match self {
            Self::Eighth => q * 0.5,
            Self::DottedEighth => q * 0.75,
            Self::Quarter => q,
            Self::Slapback95ms => 0.095,
        }
    }
}

/// Lock-free Q-Link / MIDI CC updates for the One-Button FX Strip.
#[derive(Debug, Clone, Copy)]
pub enum FxStripParamUpdate {
    ToggleEnabled(bool),
    LowDb(f32),
    MidDb(f32),
    HighDb(f32),
    RumbleHpfEnable(bool),
    EchoFeedback(f32),
    DelayMix(f32),
    DelayDiv(DelayDivision),
    Bpm(f32),
}

/// Direct Form II Transposed Biquad (Audio EQ Cookbook).
#[derive(Debug, Clone, Copy)]
struct BiquadEq {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadEq {
    fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass_75hz(sr: f32) -> Self {
        let w0 = 2.0 * PI * 75.0 / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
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

    fn low_shelf(sr: f32, freq_hz: f32, gain_db: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / 0.9 - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(sr: f32, freq_hz: f32, q: f32, gain_db: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_shelf(sr: f32, freq_hz: f32, gain_db: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / 0.9 - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn update_coeffs(&mut self, next: BiquadEq) {
        self.b0 = next.b0;
        self.b1 = next.b1;
        self.b2 = next.b2;
        self.a1 = next.a1;
        self.a2 = next.a2;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0.mul_add(x, self.z1);
        self.z1 = self.b1.mul_add(x, (-self.a1).mul_add(y, self.z2));
        self.z2 = self.b2.mul_add(x, -self.a2 * y);
        y
    }
}

/// Zero-allocation One-Button 3-Band EQ (Low 100 Hz / Mid 1.8 kHz / High 8.5 kHz) +
/// BPM-Synced Analog-Voiced Echo/Delay Strip.
pub struct VocalFxStrip {
    pub sample_rate: f32,
    pub fx_strip_enabled: bool,
    pub rumble_hpf_enabled: bool,
    pub low_db: f32,
    pub mid_db: f32,
    pub high_db: f32,
    pub echo_feedback: f32,
    pub delay_mix: f32,
    pub delay_division: DelayDivision,
    pub bpm: f32,

    // Smoothed 10 ms bypass crossfade state (0.0 = bypassed, 1.0 = active)
    bypass_mix: f32,
    bypass_step: f32,

    // Stereo 3-band EQ + optional 75 Hz rumble HPF
    hpf_l: BiquadEq,
    hpf_r: BiquadEq,
    low_l: BiquadEq,
    low_r: BiquadEq,
    mid_l: BiquadEq,
    mid_r: BiquadEq,
    high_l: BiquadEq,
    high_r: BiquadEq,

    // Pre-allocated static delay ring buffer (2.0s @ 48 kHz = 96,000 frames per ch, 0 RT allocs)
    delay_buf_l: Box<[f32; MAX_DELAY_FRAMES]>,
    delay_buf_r: Box<[f32; MAX_DELAY_FRAMES]>,
    write_pos: usize,
    // One-pole 3.5 kHz analog tape damping filter in feedback loop
    damp_coeff: f32,
    damp_state_l: f32,
    damp_state_r: f32,

    param_rx: Consumer<FxStripParamUpdate>,
}

impl VocalFxStrip {
    /// Allocates static delay buffers once at init time (ZERO heap allocations in `process_block`).
    pub fn new(sample_rate: u32) -> (Self, Producer<FxStripParamUpdate>) {
        let (tx, rx) = RingBuffer::<FxStripParamUpdate>::new(64);
        let sr = (sample_rate.max(8000)) as f32;
        let fade_samples = (0.010 * sr).max(1.0); // 10 ms click-free crossfade
        let damp_coeff = (-2.0 * PI * 3500.0 / sr).exp();

        let mut strip = Self {
            sample_rate: sr,
            fx_strip_enabled: true,
            rumble_hpf_enabled: false,
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            echo_feedback: 0.28,
            delay_mix: 0.18,
            delay_division: DelayDivision::Eighth,
            bpm: 120.0,
            bypass_mix: 1.0,
            bypass_step: 1.0 / fade_samples,
            hpf_l: BiquadEq::highpass_75hz(sr),
            hpf_r: BiquadEq::highpass_75hz(sr),
            low_l: BiquadEq::bypass(),
            low_r: BiquadEq::bypass(),
            mid_l: BiquadEq::bypass(),
            mid_r: BiquadEq::bypass(),
            high_l: BiquadEq::bypass(),
            high_r: BiquadEq::bypass(),
            delay_buf_l: vec![0.0_f32; MAX_DELAY_FRAMES].into_boxed_slice().try_into().unwrap(),
            delay_buf_r: vec![0.0_f32; MAX_DELAY_FRAMES].into_boxed_slice().try_into().unwrap(),
            write_pos: 0,
            damp_coeff,
            damp_state_l: 0.0,
            damp_state_r: 0.0,
            param_rx: rx,
        };
        strip.recompute_eq();
        (strip, tx)
    }

    pub fn recompute_eq(&mut self) {
        let sr = self.sample_rate;
        let lo = BiquadEq::low_shelf(sr, 100.0, self.low_db.clamp(-12.0, 12.0));
        let mi = BiquadEq::peaking(sr, 1800.0, 1.1, self.mid_db.clamp(-12.0, 12.0));
        let hi = BiquadEq::high_shelf(sr, 8500.0, self.high_db.clamp(-12.0, 12.0));
        self.low_l.update_coeffs(lo);
        self.low_r.update_coeffs(lo);
        self.mid_l.update_coeffs(mi);
        self.mid_r.update_coeffs(mi);
        self.high_l.update_coeffs(hi);
        self.high_r.update_coeffs(hi);
    }

    /// Toggles `fx_strip_enabled` with 10 ms smoothed click-free crossfade.
    pub fn toggle_enabled(&mut self) -> bool {
        self.fx_strip_enabled = !self.fx_strip_enabled;
        self.fx_strip_enabled
    }

    #[inline(always)]
    fn read_delay_linear(buf: &[f32; MAX_DELAY_FRAMES], read_pos: f32) -> f32 {
        let len = MAX_DELAY_FRAMES as f32;
        let mut p = read_pos;
        while p < 0.0 {
            p += len;
        }
        while p >= len {
            p -= len;
        }
        let i0 = p as usize;
        let i1 = (i0 + 1) % MAX_DELAY_FRAMES;
        let frac = p - i0 as f32;
        buf[i0].mul_add(1.0 - frac, buf[i1] * frac)
    }

    /// Zero-allocation Real-Time block processor:
    /// 3-Band EQ (+ optional 75 Hz HPF) -> BPM-synced analog-damped Echo/Delay ->
    /// 10 ms smoothed click-free bypass crossfade.
    #[inline(never)]
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let mut eq_dirty = false;
        while let Ok(msg) = self.param_rx.pop() {
            match msg {
                FxStripParamUpdate::ToggleEnabled(en) => self.fx_strip_enabled = en,
                FxStripParamUpdate::LowDb(v) => {
                    self.low_db = v.clamp(-12.0, 12.0);
                    eq_dirty = true;
                }
                FxStripParamUpdate::MidDb(v) => {
                    self.mid_db = v.clamp(-12.0, 12.0);
                    eq_dirty = true;
                }
                FxStripParamUpdate::HighDb(v) => {
                    self.high_db = v.clamp(-12.0, 12.0);
                    eq_dirty = true;
                }
                FxStripParamUpdate::RumbleHpfEnable(en) => self.rumble_hpf_enabled = en,
                FxStripParamUpdate::EchoFeedback(v) => self.echo_feedback = v.clamp(0.0, 0.75),
                FxStripParamUpdate::DelayMix(v) => self.delay_mix = v.clamp(0.0, 0.50),
                FxStripParamUpdate::DelayDiv(d) => self.delay_division = d,
                FxStripParamUpdate::Bpm(b) => self.bpm = b.clamp(40.0, 240.0),
            }
        }
        if eq_dirty {
            self.recompute_eq();
        }

        let n = left.len().min(right.len());
        let delay_samples = (self.delay_division.delay_seconds(self.bpm) * self.sample_rate)
            .clamp(1.0, (MAX_DELAY_FRAMES - 2) as f32);
        let fb = self.echo_feedback.clamp(0.0, 0.75);
        let wet_mix = self.delay_mix.clamp(0.0, 0.50);
        let one_minus_damp = 1.0 - self.damp_coeff;
        let target_mix = if self.fx_strip_enabled { 1.0_f32 } else { 0.0_f32 };

        for i in 0..n {
            let dry_l = left[i];
            let dry_r = right[i];

            // 1. Optional 75 Hz rumble HPF + 3-Band Biquad EQ
            let mut eq_l = if self.rumble_hpf_enabled {
                self.hpf_l.process(dry_l)
            } else {
                dry_l
            };
            let mut eq_r = if self.rumble_hpf_enabled {
                self.hpf_r.process(dry_r)
            } else {
                dry_r
            };

            eq_l = self.high_l.process(self.mid_l.process(self.low_l.process(eq_l)));
            eq_r = self.high_r.process(self.mid_r.process(self.low_r.process(eq_r)));

            // 2. BPM-synced analog-damped Echo/Delay (linear interpolation + 3.5 kHz 1-pole LPF)
            let read_pos = self.write_pos as f32 - delay_samples;
            let del_l = Self::read_delay_linear(&self.delay_buf_l, read_pos);
            let del_r = Self::read_delay_linear(&self.delay_buf_r, read_pos);

            // In-loop 3.5 kHz one-pole low-pass damping
            self.damp_state_l = one_minus_damp.mul_add(del_l, self.damp_coeff * self.damp_state_l);
            self.damp_state_r = one_minus_damp.mul_add(del_r, self.damp_coeff * self.damp_state_r);

            self.delay_buf_l[self.write_pos] = (eq_l + self.damp_state_l * fb).clamp(-2.0, 2.0);
            self.delay_buf_r[self.write_pos] = (eq_r + self.damp_state_r * fb).clamp(-2.0, 2.0);
            self.write_pos = (self.write_pos + 1) % MAX_DELAY_FRAMES;

            let proc_l = eq_l + self.damp_state_l * wet_mix;
            let proc_r = eq_r + self.damp_state_r * wet_mix;

            // 3. 10 ms smoothed click-free master bypass crossfade
            if self.bypass_mix < target_mix {
                self.bypass_mix = (self.bypass_mix + self.bypass_step).min(target_mix);
            } else if self.bypass_mix > target_mix {
                self.bypass_mix = (self.bypass_mix - self.bypass_step).max(target_mix);
            }

            let m = self.bypass_mix;
            left[i] = dry_l.mul_add(1.0 - m, proc_l * m);
            right[i] = dry_r.mul_add(1.0 - m, proc_r * m);
        }
    }
}

/// Offline CLI runner for `mpc-forge fx-strip`.
#[allow(clippy::too_many_arguments)]
pub fn process_fx_strip_wav(
    input_wav: &Path,
    output_wav: &Path,
    low_db: f32,
    mid_db: f32,
    high_db: f32,
    rumble_hpf: bool,
    echo_feedback: f32,
    delay_mix: f32,
    delay_div: DelayDivision,
    bpm: f32,
) -> Result<(), String> {
    let mut buf = read_wav(input_wav)?;
    let (mut strip, _tx) = VocalFxStrip::new(buf.sample_rate);
    strip.low_db = low_db.clamp(-12.0, 12.0);
    strip.mid_db = mid_db.clamp(-12.0, 12.0);
    strip.high_db = high_db.clamp(-12.0, 12.0);
    strip.rumble_hpf_enabled = rumble_hpf;
    strip.echo_feedback = echo_feedback.clamp(0.0, 0.75);
    strip.delay_mix = delay_mix.clamp(0.0, 0.50);
    strip.delay_division = delay_div;
    strip.bpm = bpm.clamp(40.0, 240.0);
    strip.recompute_eq();

    let n = buf.len();
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + 512).min(n);
        strip.process_block(&mut buf.left[pos..end], &mut buf.right[pos..end]);
        pos = end;
    }

    write_wav_24bit(output_wav, &buf)
}
