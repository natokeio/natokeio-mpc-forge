use crate::slicer::{freq_to_midi_and_cents, PitchEstimate};
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use rtrb::{Consumer, Producer, RingBuffer};
use std::f32::consts::PI;
use std::sync::Arc;
use wide::{f32x4, f32x8};

/// Peak ceiling for `-1.0 dBFS` (`10^(-1/20)`).
pub const LIMITER_CEILING_NEG1_DBFS: f32 = 0.891_250_94;

/// Lock-free real-time parameter update message (passed via `rtrb`).
#[derive(Debug, Clone, Copy)]
pub enum DspParamUpdate {
    Drive(f32),
    SubMonoEnable(bool),
    SubMonoHz(f32),
    OutputGain(f32),
}

/// Real-time block processing telemetry (zero-alloc return).
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockTelemetry {
    pub phase_correlation: f32,
    pub peak_left: f32,
    pub peak_right: f32,
}

/// 2nd-order Butterworth biquad filter in f32 for low-latency RT crossover.
#[derive(Debug, Clone, Copy)]
struct BiquadF32 {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadF32 {
    fn lowpass(sr: f32, cutoff_hz: f32) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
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

    fn highpass(sr: f32, cutoff_hz: f32) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sr;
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

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0.mul_add(x, self.z1);
        self.z1 = self.b1.mul_add(x, (-self.a1).mul_add(y, self.z2));
        self.z2 = self.b2.mul_add(x, -self.a2 * y);
        y
    }
}

/// Persistent Linkwitz-Riley 4th-order (< 120 Hz) sub-mono crossover state.
#[derive(Debug, Clone, Copy)]
pub struct SubMonoLr4State {
    lp_l1: BiquadF32,
    lp_l2: BiquadF32,
    lp_r1: BiquadF32,
    lp_r2: BiquadF32,
    hp_l1: BiquadF32,
    hp_l2: BiquadF32,
    hp_r1: BiquadF32,
    hp_r2: BiquadF32,
    sample_rate: f32,
    cutoff_hz: f32,
}

impl SubMonoLr4State {
    pub fn new(sample_rate: f32, cutoff_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(30.0, 300.0);
        Self {
            lp_l1: BiquadF32::lowpass(sample_rate, fc),
            lp_l2: BiquadF32::lowpass(sample_rate, fc),
            lp_r1: BiquadF32::lowpass(sample_rate, fc),
            lp_r2: BiquadF32::lowpass(sample_rate, fc),
            hp_l1: BiquadF32::highpass(sample_rate, fc),
            hp_l2: BiquadF32::highpass(sample_rate, fc),
            hp_r1: BiquadF32::highpass(sample_rate, fc),
            hp_r2: BiquadF32::highpass(sample_rate, fc),
            sample_rate,
            cutoff_hz: fc,
        }
    }

    pub fn set_cutoff(&mut self, cutoff_hz: f32) {
        let fc = cutoff_hz.clamp(30.0, 300.0);
        if (fc - self.cutoff_hz).abs() > 0.5 {
            *self = Self::new(self.sample_rate, fc);
        }
    }
}

/// Branchless SIMD Padé rational `tanh(x)` approximation (`f32x8`):
/// `x * (27 + x^2) / (27 + 9 * x^2)` clamped to `[-3.0, 3.0]`.
/// Emits native AVX2 `vfmadd`/`vmulps ymm` on Haswell and NEON `vmla.f32`/`vmul.f32 q0-q15` on ARMv7-A.
#[inline(always)]
fn fast_tanh_f32x8(x: f32x8) -> f32x8 {
    let neg3 = f32x8::splat(-3.0);
    let pos3 = f32x8::splat(3.0);
    let xc = x.max(neg3).min(pos3);
    let x2 = xc * xc;
    let c27 = f32x8::splat(27.0);
    let c9 = f32x8::splat(9.0);
    let num = xc * (c27 + x2);
    let den = x2.mul_add(c9, c27);
    num / den
}

#[inline(always)]
fn fast_tanh_scalar(x: f32) -> f32 {
    let xc = x.clamp(-3.0, 3.0);
    let x2 = xc * xc;
    (xc * (27.0 + x2)) / x2.mul_add(9.0, 27.0)
}

/// Vectorized `tanh` harmonic drive + `-1.0 dBFS` peak limiter (0 heap allocations).
/// `drive` in `0.0..=1.0`.
#[inline(never)]
pub fn simd_soft_clip_tanh(left: &mut [f32], right: &mut [f32], drive: f32) {
    let n = left.len().min(right.len());
    let d = drive.clamp(0.0, 1.0);
    let gain = 1.0 + d * 4.0;
    let inv_norm = if d > 1e-6 {
        LIMITER_CEILING_NEG1_DBFS / fast_tanh_scalar(gain)
    } else {
        1.0
    };

    let v_gain = f32x8::splat(gain);
    let v_inv = f32x8::splat(inv_norm);
    let v_pos_lim = f32x8::splat(LIMITER_CEILING_NEG1_DBFS);
    let v_neg_lim = f32x8::splat(-LIMITER_CEILING_NEG1_DBFS);

    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        let l_arr: [f32; 8] = left[base..base + 8].try_into().unwrap();
        let r_arr: [f32; 8] = right[base..base + 8].try_into().unwrap();
        let vl = f32x8::from(l_arr);
        let vr = f32x8::from(r_arr);

        let (ol, or) = if d > 1e-6 {
            (
                (fast_tanh_f32x8(vl * v_gain) * v_inv)
                    .max(v_neg_lim)
                    .min(v_pos_lim),
                (fast_tanh_f32x8(vr * v_gain) * v_inv)
                    .max(v_neg_lim)
                    .min(v_pos_lim),
            )
        } else {
            (
                vl.max(v_neg_lim).min(v_pos_lim),
                vr.max(v_neg_lim).min(v_pos_lim),
            )
        };

        let ol_arr: [f32; 8] = ol.into();
        let or_arr: [f32; 8] = or.into();
        left[base..base + 8].copy_from_slice(&ol_arr);
        right[base..base + 8].copy_from_slice(&or_arr);
    }

    for i in (chunks * 8)..n {
        if d > 1e-6 {
            left[i] = (fast_tanh_scalar(left[i] * gain) * inv_norm)
                .clamp(-LIMITER_CEILING_NEG1_DBFS, LIMITER_CEILING_NEG1_DBFS);
            right[i] = (fast_tanh_scalar(right[i] * gain) * inv_norm)
                .clamp(-LIMITER_CEILING_NEG1_DBFS, LIMITER_CEILING_NEG1_DBFS);
        } else {
            left[i] = left[i].clamp(-LIMITER_CEILING_NEG1_DBFS, LIMITER_CEILING_NEG1_DBFS);
            right[i] = right[i].clamp(-LIMITER_CEILING_NEG1_DBFS, LIMITER_CEILING_NEG1_DBFS);
        }
    }
}

/// Vectorized (`f32x4`) click-free raised-cosine (Hann half-window) micro-fades (`fade_ms`, e.g. 3 ms).
#[inline(never)]
pub fn simd_raised_cosine_fade(left: &mut [f32], right: &mut [f32], sample_rate: u32, fade_ms: f32) {
    let n = left.len().min(right.len());
    if n < 4 || fade_ms <= 0.0 {
        return;
    }
    let fade_frames = ((fade_ms * 0.001 * sample_rate as f32).round() as usize).min(n / 2);
    if fade_frames < 2 {
        return;
    }
    let inv_denom = PI / (fade_frames - 1) as f32;

    let chunks = fade_frames / 4;
    for c in 0..chunks {
        let base = c * 4;
        let g = f32x4::from([
            0.5 * (1.0 - ((base) as f32 * inv_denom).cos()),
            0.5 * (1.0 - ((base + 1) as f32 * inv_denom).cos()),
            0.5 * (1.0 - ((base + 2) as f32 * inv_denom).cos()),
            0.5 * (1.0 - ((base + 3) as f32 * inv_denom).cos()),
        ]);

        // Fade-in
        let l_in = f32x4::from(<[f32; 4]>::try_from(&left[base..base + 4]).unwrap()) * g;
        let r_in = f32x4::from(<[f32; 4]>::try_from(&right[base..base + 4]).unwrap()) * g;
        let l_in_arr: [f32; 4] = l_in.into();
        let r_in_arr: [f32; 4] = r_in.into();
        left[base..base + 4].copy_from_slice(&l_in_arr);
        right[base..base + 4].copy_from_slice(&r_in_arr);

        // Fade-out (mirror)
        let g_arr: [f32; 4] = g.into();
        for k in 0..4 {
            let tail = n - 1 - (base + k);
            left[tail] *= g_arr[k];
            right[tail] *= g_arr[k];
        }
    }

    for i in (chunks * 4)..fade_frames {
        let g = 0.5 * (1.0 - (i as f32 * inv_denom).cos());
        left[i] *= g;
        right[i] *= g;
        let tail = n - 1 - i;
        left[tail] *= g;
        right[tail] *= g;
    }
}

/// `< 120 Hz` Linkwitz-Riley sub-mono summing + vectorized (`f32x4`) stereo phase correlation meter.
/// Returns phase correlation in `[-1.0, +1.0]` (`+1.0` = pure mono / in-phase, `-1.0` = out-of-phase).
#[inline(never)]
pub fn simd_sub_mono_crossover(
    left: &mut [f32],
    right: &mut [f32],
    state: &mut SubMonoLr4State,
) -> f32 {
    let n = left.len().min(right.len());
    for i in 0..n {
        let xl = left[i];
        let xr = right[i];

        let lo_l = state.lp_l2.process(state.lp_l1.process(xl));
        let lo_r = state.lp_r2.process(state.lp_r1.process(xr));
        let lo_mono = 0.5 * (lo_l + lo_r);

        let hi_l = state.hp_l2.process(state.hp_l1.process(xl));
        let hi_r = state.hp_r2.process(state.hp_r1.process(xr));

        left[i] = lo_mono + hi_l;
        right[i] = lo_mono + hi_r;
    }

    // Vectorized phase correlation meter using f32x4 FMA
    let mut v_lr = f32x4::ZERO;
    let mut v_ll = f32x4::ZERO;
    let mut v_rr = f32x4::ZERO;

    let chunks = n / 4;
    for c in 0..chunks {
        let base = c * 4;
        let vl = f32x4::from(<[f32; 4]>::try_from(&left[base..base + 4]).unwrap());
        let vr = f32x4::from(<[f32; 4]>::try_from(&right[base..base + 4]).unwrap());
        v_lr = vl.mul_add(vr, v_lr);
        v_ll = vl.mul_add(vl, v_ll);
        v_rr = vr.mul_add(vr, v_rr);
    }

    let mut sum_lr = v_lr.reduce_add();
    let mut sum_ll = v_ll.reduce_add();
    let mut sum_rr = v_rr.reduce_add();

    for i in (chunks * 4)..n {
        sum_lr = left[i].mul_add(right[i], sum_lr);
        sum_ll = left[i].mul_add(left[i], sum_ll);
        sum_rr = right[i].mul_add(right[i], sum_rr);
    }

    let denom = (sum_ll * sum_rr).sqrt();
    if denom > 1e-12 {
        (sum_lr / denom).clamp(-1.0, 1.0)
    } else {
        1.0
    }
}

/// Zero-allocation Real-Time SIMD DSP Engine (Haswell AVX2 + ARMv7-A NEON).
/// All scratch buffers (FFT, YIN autocorrelation) are pre-allocated in `new()`.
pub struct SimdDspEngine {
    pub sample_rate: u32,
    pub max_block_size: usize,
    pub drive: f32,
    pub sub_mono_enable: bool,
    pub output_gain: f32,
    lr4_state: SubMonoLr4State,
    param_rx: Consumer<DspParamUpdate>,
    // Pre-allocated realfft buffers (4096-point FFT for ~10.7 Hz bin resolution @ 44.1 kHz)
    fft: Arc<dyn RealToComplex<f32>>,
    fft_size: usize,
    fft_in: Vec<f32>,
    fft_out: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    hann_win: Vec<f32>,
    // Pre-allocated YIN scratch buffers
    yin_diff: Vec<f32>,
    yin_cmndf: Vec<f32>,
}

impl SimdDspEngine {
    /// Creates a new RT-safe `SimdDspEngine` and returns `(engine, lock_free_param_producer)`.
    pub fn new(sample_rate: u32, max_block_size: usize) -> (Self, Producer<DspParamUpdate>) {
        let (tx, rx) = RingBuffer::<DspParamUpdate>::new(64);
        let fft_size = 4096usize;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_size);
        let fft_out = fft.make_output_vec();
        let fft_scratch = fft.make_scratch_vec();
        let fft_in = vec![0.0_f32; fft_size];

        let mut hann_win = Vec::with_capacity(fft_size);
        let denom = (fft_size - 1) as f32;
        for i in 0..fft_size {
            hann_win.push(0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()));
        }

        let max_tau = ((sample_rate as f32 / 27.5).ceil() as usize).max(2048);
        let engine = Self {
            sample_rate,
            max_block_size,
            drive: 0.0,
            sub_mono_enable: true,
            output_gain: 1.0,
            lr4_state: SubMonoLr4State::new(sample_rate as f32, 120.0),
            param_rx: rx,
            fft,
            fft_size,
            fft_in,
            fft_out,
            fft_scratch,
            hann_win,
            yin_diff: vec![0.0_f32; max_tau + 2],
            yin_cmndf: vec![1.0_f32; max_tau + 2],
        };
        (engine, tx)
    }

    /// Zero-allocation RT audio block processor.
    /// Drains lock-free `rtrb` parameter queue, runs `<120 Hz` LR4 sub-mono crossover,
    /// applies SIMD `tanh` drive + `-1.0 dBFS` limiter + output gain.
    #[inline(never)]
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) -> BlockTelemetry {
        while let Ok(msg) = self.param_rx.pop() {
            match msg {
                DspParamUpdate::Drive(d) => self.drive = d.clamp(0.0, 1.0),
                DspParamUpdate::SubMonoEnable(en) => self.sub_mono_enable = en,
                DspParamUpdate::SubMonoHz(hz) => self.lr4_state.set_cutoff(hz),
                DspParamUpdate::OutputGain(g) => self.output_gain = g.clamp(0.0, 2.0),
            }
        }

        let n = left.len().min(right.len());
        let corr = if self.sub_mono_enable {
            simd_sub_mono_crossover(&mut left[..n], &mut right[..n], &mut self.lr4_state)
        } else {
            1.0
        };

        simd_soft_clip_tanh(&mut left[..n], &mut right[..n], self.drive);

        if (self.output_gain - 1.0).abs() > 1e-6 {
            let vg = f32x8::splat(self.output_gain);
            let chunks = n / 8;
            for c in 0..chunks {
                let b = c * 8;
                let ol: [f32; 8] =
                    (f32x8::from(<[f32; 8]>::try_from(&left[b..b + 8]).unwrap()) * vg).into();
                let or: [f32; 8] =
                    (f32x8::from(<[f32; 8]>::try_from(&right[b..b + 8]).unwrap()) * vg).into();
                left[b..b + 8].copy_from_slice(&ol);
                right[b..b + 8].copy_from_slice(&or);
            }
            for i in (chunks * 8)..n {
                left[i] *= self.output_gain;
                right[i] *= self.output_gain;
            }
        }

        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;
        for i in 0..n {
            peak_l = peak_l.max(left[i].abs());
            peak_r = peak_r.max(right[i].abs());
        }

        BlockTelemetry {
            phase_correlation: corr,
            peak_left: peak_l,
            peak_right: peak_r,
        }
    }

    /// Vectorized (`f32x8`) YIN pitch detector (root MIDI note + cents) AND `realfft`
    /// sub-bass energy profiler (`40–90 Hz` band ratio).
    /// Zero heap allocations in the DSP inner loop (uses pre-allocated scratch buffers).
    #[inline(never)]
    pub fn simd_yin_pitch_and_energy(&mut self, mono: &[f32]) -> (PitchEstimate, f32) {
        let sr = self.sample_rate as f32;

        // 1. Sub-bass 40-90 Hz energy ratio via pre-allocated realfft
        let copy_len = mono.len().min(self.fft_size);
        for i in 0..copy_len {
            self.fft_in[i] = mono[i] * self.hann_win[i];
        }
        for i in copy_len..self.fft_size {
            self.fft_in[i] = 0.0;
        }

        let _ = self.fft.process_with_scratch(
            &mut self.fft_in,
            &mut self.fft_out,
            &mut self.fft_scratch,
        );

        let bin_hz = sr / self.fft_size as f32;
        let mut sub_band_e = 0.0_f32;
        let mut total_e = 0.0_f32;
        for (k, c) in self.fft_out.iter().enumerate() {
            let mag2 = c.re.mul_add(c.re, c.im * c.im);
            let f = k as f32 * bin_hz;
            total_e += mag2;
            if (40.0..=90.0).contains(&f) {
                sub_band_e += mag2;
            }
        }
        let sub_energy_ratio = if total_e > 1e-12 {
            (sub_band_e / total_e).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 2. Vectorized (f32x8) YIN autocorrelation pitch detection (27.5 Hz .. 330 Hz)
        let min_tau = ((sr / 330.0).floor() as usize).max(2);
        let max_tau = ((sr / 27.5).ceil() as usize)
            .min(self.yin_diff.len() - 1)
            .min(mono.len() / 2);

        if max_tau <= min_tau + 2 || mono.len() < min_tau * 2 + 16 {
            return (
                PitchEstimate {
                    freq_hz: 0.0,
                    midi_note: 36,
                    note_name: "C2".to_string(),
                    cents_offset: 0.0,
                    confidence: 0.0,
                },
                sub_energy_ratio,
            );
        }

        let win_len = mono.len().min((max_tau * 2 + 64).max(4096));
        let seg = &mono[..win_len];
        let w = win_len - max_tau;
        let v_chunks = w / 8;

        self.yin_diff[0] = 0.0;
        for tau in 1..=max_tau {
            let mut acc = f32x8::ZERO;
            for c in 0..v_chunks {
                let b = c * 8;
                let a = f32x8::from(<[f32; 8]>::try_from(&seg[b..b + 8]).unwrap());
                let b_vec =
                    f32x8::from(<[f32; 8]>::try_from(&seg[b + tau..b + tau + 8]).unwrap());
                let d = a - b_vec;
                acc = d.mul_add(d, acc);
            }
            let mut sum = acc.reduce_add();
            for j in (v_chunks * 8)..w {
                let d = seg[j] - seg[j + tau];
                sum = d.mul_add(d, sum);
            }
            self.yin_diff[tau] = sum;
        }

        self.yin_cmndf[0] = 1.0;
        let mut running = 0.0_f32;
        for tau in 1..=max_tau {
            running += self.yin_diff[tau];
            self.yin_cmndf[tau] = if running > 1e-12 {
                self.yin_diff[tau] * (tau as f32) / running
            } else {
                1.0
            };
        }

        let threshold = 0.15_f32;
        let mut best_tau = min_tau;
        let mut found = false;
        let mut t = min_tau;
        while t < max_tau {
            if self.yin_cmndf[t] < threshold {
                while t + 1 < max_tau && self.yin_cmndf[t + 1] < self.yin_cmndf[t] {
                    t += 1;
                }
                best_tau = t;
                found = true;
                break;
            }
            t += 1;
        }
        if !found {
            let mut min_val = f32::MAX;
            for tau in min_tau..=max_tau {
                if self.yin_cmndf[tau] < min_val {
                    min_val = self.yin_cmndf[tau];
                    best_tau = tau;
                }
            }
        }

        let refined_tau = if best_tau > 1 && best_tau < max_tau {
            let s0 = self.yin_cmndf[best_tau - 1] as f64;
            let s1 = self.yin_cmndf[best_tau] as f64;
            let s2 = self.yin_cmndf[best_tau + 1] as f64;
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
            self.sample_rate as f64 / refined_tau
        } else {
            0.0
        };
        let confidence = (1.0 - self.yin_cmndf[best_tau] as f64).clamp(0.0, 1.0);
        let (midi_note, note_name, cents_offset) = freq_to_midi_and_cents(freq_hz);

        (
            PitchEstimate {
                freq_hz,
                midi_note,
                note_name,
                cents_offset,
                confidence,
            },
            sub_energy_ratio,
        )
    }
}
