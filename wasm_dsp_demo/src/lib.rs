//! Zero-Allocation Real-Time Rust WASM SIMD128 AudioWorklet DSP Engine
//! Derived from `natokeio_mpc_forge` (`vocal_dynamics`, `vocal_fx_strip`, `dsp_simd`).
//!
//! Processing chain (0 heap allocations in `process_block`, 128-sample WebAudio quantum):
//!   1. 75 Hz Rumble High-Pass Filter (2nd-order Butterworth DF-II Transposed)
//!   2. Adaptive VoIP Noise Gate / Noise Floor Suppressor (RMS envelope + VAD hysteresis)
//!   3. 3-Band Broadcast Vocal EQ (Low Shelf 100 Hz, Presence Peak 1.8 kHz, Air Shelf 8.5 kHz)
//!   4. 5-9 kHz Sibilance Detector & Dynamic De-Esser (7.0 kHz Q=1.75 Bandpass sidechain)
//!   5. Feed-Forward Soft-Knee Vocal Compressor + Makeup Gain
//!   6. Branchless SIMD (`f32x4` -> WASM `v128` / x86 AVX2 / ARM NEON) Padé rational `tanh(x)`
//!      analog saturation + Soft-Knee Brickwall Limiter (`-1.0 dBFS` ceiling guaranteed)
//!   7. Linkwitz-Riley 4th-order (< 120 Hz) Sub-Mono Crossover + SIMD Stereo Phase Correlation
//!   8. Zero-alloc Telemetry export buffer (read directly from WASM linear memory)

use core::cell::UnsafeCell;
use core::f32::consts::{FRAC_1_SQRT_2, PI};
use wide::f32x4;

pub const MAX_BLOCK: usize = 128;
pub const TELEMETRY_LEN: usize = 12;

/// Single-threaded WASM AudioWorklet static cell (zero Rust 2024 `static_mut_refs` warnings).
struct WasmCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for WasmCell<T> {}
impl<T> WasmCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

/// Static linear memory buffers for zero-copy JS AudioWorklet <-> WASM transfer.
static IN_OUT_L: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);
static IN_OUT_R: WasmCell<[f32; MAX_BLOCK]> = WasmCell::new([0.0; MAX_BLOCK]);
static TELEMETRY: WasmCell<[f32; TELEMETRY_LEN]> = WasmCell::new([0.0; TELEMETRY_LEN]);
static ENGINE: WasmCell<Option<NatokeioDspEngine>> = WasmCell::new(None);

#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

/// Zero-libm IEEE-754 + 4th-order Horner `log2(x)` (< 0.05 dB error across [-96, +12] dBFS).
#[inline(always)]
fn fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (((bits >> 23) & 0xff) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let u = m - 1.0;
    let p = fmadd(
        fmadd(fmadd(-0.20224587_f32, u, 0.48089835), u, -0.72134752),
        u,
        1.44269504,
    ) * u;
    exp + p
}

/// Zero-libm IEEE-754 + 4th-order Horner `2^x` (< 0.007 dB error across [-60, +24] dB).
#[inline(always)]
fn fast_exp2(x: f32) -> f32 {
    let xc = x.clamp(-126.0, 126.0);
    let xi = xc.floor();
    let f = xc - xi;
    let p = fmadd(
        fmadd(
            fmadd(fmadd(0.00961813_f32, f, 0.05550411), f, 0.24022651),
            f,
            0.69314718,
        ),
        f,
        1.0,
    );
    let scale = f32::from_bits((((xi as i32 + 127) as u32) & 0xff) << 23);
    p * scale
}

#[inline(always)]
fn db_to_lin(db: f32) -> f32 {
    // 10^(db/20) = 2^(db * log2(10)/20) = 2^(db * 0.166096405)
    fast_exp2(db * 0.166096405)
}

#[inline(always)]
fn lin_to_db(lin: f32) -> f32 {
    if lin > 1e-9 {
        // 20 * log10(lin) = (20 / log2(10)) * log2(lin) = 6.0205999 * log2(lin)
        6.0205999 * fast_log2(lin)
    } else {
        -120.0
    }
}

/// Branchless SIMD Padé rational `tanh(x)` approximation (`f32x4` -> WASM `v128` SIMD):
/// `x * (27 + x^2) / (27 + 9 * x^2)` clamped to `[-3.0, 3.0]`.
#[inline(always)]
fn fast_tanh_f32x4(x: f32x4) -> f32x4 {
    let xc = x.max(f32x4::splat(-3.0)).min(f32x4::splat(3.0));
    let x2 = xc * xc;
    let c27 = f32x4::splat(27.0);
    let c9 = f32x4::splat(9.0);
    let num = xc * (c27 + x2);
    let den = x2 * c9 + c27;
    num / den
}

#[inline(always)]
fn fast_tanh_scalar(x: f32) -> f32 {
    let xc = x.clamp(-3.0, 3.0);
    let x2 = xc * xc;
    (xc * (27.0 + x2)) / fmadd(x2, 9.0, 27.0)
}

/// Direct Form II Transposed Biquad (Audio EQ Cookbook, 0 allocations).
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    const fn bypass() -> Self {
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

    fn highpass(sr: f32, cutoff_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(20.0, sr * 0.45);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0: ((1.0 + cos_w0) * 0.5) * inv_a0,
            b1: -(1.0 + cos_w0) * inv_a0,
            b2: ((1.0 + cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn lowpass(sr: f32, cutoff_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(20.0, sr * 0.45);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0: ((1.0 - cos_w0) * 0.5) * inv_a0,
            b1: (1.0 - cos_w0) * inv_a0,
            b2: ((1.0 - cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn bandpass(sr: f32, center_hz: f32, q: f32) -> Self {
        let fc = center_hz.clamp(100.0, sr * 0.45);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let inv_a0 = 1.0 / (1.0 + alpha);
        Self {
            b0: alpha * inv_a0,
            b1: 0.0,
            b2: -alpha * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn low_shelf(sr: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::bypass();
        }
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq_hz.clamp(25.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / 0.9 - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let inv_a0 = 1.0 / ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(sr: f32, freq_hz: f32, q: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::bypass();
        }
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq_hz.clamp(25.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let inv_a0 = 1.0 / (1.0 + alpha / a);
        Self {
            b0: (1.0 + alpha * a) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 - alpha * a) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha / a) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_shelf(sr: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::bypass();
        }
        let a = 10.0_f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq_hz.clamp(25.0, sr * 0.45) / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / 0.9 - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let inv_a0 = 1.0 / ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn update_coeffs(&mut self, next: Biquad) {
        self.b0 = next.b0;
        self.b1 = next.b1;
        self.b2 = next.b2;
        self.a1 = next.a1;
        self.a2 = next.a2;
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = fmadd(self.b0, x, self.z1);
        self.z1 = fmadd(self.b1, x, fmadd(-self.a1, y, self.z2));
        self.z2 = fmadd(self.b2, x, -self.a2 * y);
        y
    }
}

/// Complete Zero-Alloc Real-Time DSP Engine (VoIP Call Enhancer + Studio Vocal Strip).
pub struct NatokeioDspEngine {
    sr: f32,
    // Control flags
    pub enabled: bool,
    pub hpf_enabled: bool,
    pub gate_enabled: bool,
    pub deesser_enabled: bool,
    pub sub_mono_enabled: bool,

    // Parameters
    pub gate_thresh_db: f32,
    pub gate_floor_db: f32,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub comp_thresh_db: f32,
    pub comp_ratio: f32,
    pub comp_knee_db: f32,
    pub comp_attack_ms: f32,
    pub comp_release_ms: f32,
    pub comp_makeup_db: f32,
    pub drive: f32,
    pub ceiling_db: f32,
    pub deess_amount: f32,

    // Derived coefficients
    atk_coeff: f32,
    rel_coeff: f32,
    gate_atk: f32,
    gate_rel: f32,
    bypass_mix: f32,
    bypass_step: f32,

    // Filter states
    hpf_l: Biquad,
    hpf_r: Biquad,
    low_l: Biquad,
    low_r: Biquad,
    mid_l: Biquad,
    mid_r: Biquad,
    high_l: Biquad,
    high_r: Biquad,
    sib_bp_l: Biquad,
    sib_bp_r: Biquad,
    // LR4 Sub-Mono (< 120 Hz)
    sub_lp_l1: Biquad,
    sub_lp_l2: Biquad,
    sub_lp_r1: Biquad,
    sub_lp_r2: Biquad,
    sub_hp_l1: Biquad,
    sub_hp_l2: Biquad,
    sub_hp_r1: Biquad,
    sub_hp_r2: Biquad,

    // Envelope states
    comp_env_db: f32,
    gate_gain: f32,
    noise_floor_rms: f32,
    vad_smooth: f32,
    sib_env: f32,

    // Block counter
    blocks_processed: u64,
}

impl NatokeioDspEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8000.0, 192000.0);
        let mut eng = Self {
            sr,
            enabled: true,
            hpf_enabled: true,
            gate_enabled: true,
            deesser_enabled: true,
            sub_mono_enabled: false,
            gate_thresh_db: -34.0,
            gate_floor_db: -24.0,
            eq_low_db: -1.5,
            eq_mid_db: 2.5,
            eq_high_db: 1.5,
            comp_thresh_db: -20.0,
            comp_ratio: 3.8,
            comp_knee_db: 6.0,
            comp_attack_ms: 6.0,
            comp_release_ms: 85.0,
            comp_makeup_db: 4.0,
            drive: 0.12,
            ceiling_db: -1.0,
            deess_amount: 0.55,
            atk_coeff: 0.0,
            rel_coeff: 0.0,
            gate_atk: 0.0,
            gate_rel: 0.0,
            bypass_mix: 1.0,
            bypass_step: 1.0 / (0.010 * sr).max(1.0),
            hpf_l: Biquad::highpass(sr, 85.0),
            hpf_r: Biquad::highpass(sr, 85.0),
            low_l: Biquad::bypass(),
            low_r: Biquad::bypass(),
            mid_l: Biquad::bypass(),
            mid_r: Biquad::bypass(),
            high_l: Biquad::bypass(),
            high_r: Biquad::bypass(),
            sib_bp_l: Biquad::bandpass(sr, 7000.0, 1.75),
            sib_bp_r: Biquad::bandpass(sr, 7000.0, 1.75),
            sub_lp_l1: Biquad::lowpass(sr, 120.0),
            sub_lp_l2: Biquad::lowpass(sr, 120.0),
            sub_lp_r1: Biquad::lowpass(sr, 120.0),
            sub_lp_r2: Biquad::lowpass(sr, 120.0),
            sub_hp_l1: Biquad::highpass(sr, 120.0),
            sub_hp_l2: Biquad::highpass(sr, 120.0),
            sub_hp_r1: Biquad::highpass(sr, 120.0),
            sub_hp_r2: Biquad::highpass(sr, 120.0),
            comp_env_db: -96.0,
            gate_gain: 1.0,
            noise_floor_rms: 0.003,
            vad_smooth: 0.0,
            sib_env: 0.0,
            blocks_processed: 0,
        };
        eng.recompute_all();
        eng
    }

    pub fn apply_preset(&mut self, preset_id: u32) {
        match preset_id {
            // 0 = VoIP / Call Center Clean Voice
            0 => {
                self.hpf_enabled = true;
                self.gate_enabled = true;
                self.deesser_enabled = true;
                self.sub_mono_enabled = false;
                self.gate_thresh_db = -33.0;
                self.gate_floor_db = -26.0;
                self.eq_low_db = -2.0;
                self.eq_mid_db = 3.2;
                self.eq_high_db = 1.5;
                self.comp_thresh_db = -22.0;
                self.comp_ratio = 4.2;
                self.comp_knee_db = 6.0;
                self.comp_attack_ms = 5.0;
                self.comp_release_ms = 75.0;
                self.comp_makeup_db = 5.0;
                self.drive = 0.08;
                self.ceiling_db = -1.0;
                self.deess_amount = 0.60;
            }
            // 1 = Broadcast / Rap Studio Vocal (MPC Forge Signature)
            1 => {
                self.hpf_enabled = true;
                self.gate_enabled = false;
                self.deesser_enabled = true;
                self.sub_mono_enabled = false;
                self.gate_thresh_db = -45.0;
                self.gate_floor_db = -12.0;
                self.eq_low_db = 1.5;
                self.eq_mid_db = 2.0;
                self.eq_high_db = 3.0;
                self.comp_thresh_db = -18.0;
                self.comp_ratio = 4.5;
                self.comp_knee_db = 4.0;
                self.comp_attack_ms = 4.0;
                self.comp_release_ms = 65.0;
                self.comp_makeup_db = 4.5;
                self.drive = 0.35;
                self.ceiling_db = -1.0;
                self.deess_amount = 0.50;
            }
            // 2 = Master Bus / Club Sub-Mono + Analog Tape Drive
            _ => {
                self.hpf_enabled = false;
                self.gate_enabled = false;
                self.deesser_enabled = false;
                self.sub_mono_enabled = true;
                self.eq_low_db = 2.0;
                self.eq_mid_db = 0.5;
                self.eq_high_db = 1.8;
                self.comp_thresh_db = -14.0;
                self.comp_ratio = 2.4;
                self.comp_knee_db = 8.0;
                self.comp_attack_ms = 15.0;
                self.comp_release_ms = 120.0;
                self.comp_makeup_db = 2.5;
                self.drive = 0.45;
                self.ceiling_db = -1.0;
                self.deess_amount = 0.0;
            }
        }
        self.recompute_all();
    }

    pub fn recompute_all(&mut self) {
        let atk_s = self.comp_attack_ms.max(0.1) * 0.001;
        let rel_s = self.comp_release_ms.max(5.0) * 0.001;
        self.atk_coeff = (-1.0 / (atk_s * self.sr)).exp();
        self.rel_coeff = (-1.0 / (rel_s * self.sr)).exp();
        self.gate_atk = (-1.0 / (0.003 * self.sr)).exp();
        self.gate_rel = (-1.0 / (0.065 * self.sr)).exp();

        let lo = Biquad::low_shelf(self.sr, 100.0, self.eq_low_db.clamp(-12.0, 12.0));
        let mi = Biquad::peaking(self.sr, 1800.0, 1.1, self.eq_mid_db.clamp(-12.0, 12.0));
        let hi = Biquad::high_shelf(self.sr, 8500.0, self.eq_high_db.clamp(-12.0, 12.0));
        self.low_l.update_coeffs(lo);
        self.low_r.update_coeffs(lo);
        self.mid_l.update_coeffs(mi);
        self.mid_r.update_coeffs(mi);
        self.high_l.update_coeffs(hi);
        self.high_r.update_coeffs(hi);
    }

    #[inline(always)]
    fn soft_knee_gr_db(&self, input_db: f32) -> f32 {
        let thresh = self.comp_thresh_db;
        let ratio = self.comp_ratio.max(1.0);
        let knee = self.comp_knee_db.max(0.0);
        let half_knee = knee * 0.5;
        let over = input_db - thresh;
        if knee <= 1e-4 {
            if over <= 0.0 {
                0.0
            } else {
                over * (1.0 / ratio - 1.0)
            }
        } else if over <= -half_knee {
            0.0
        } else if over >= half_knee {
            over * (1.0 / ratio - 1.0)
        } else {
            let x = over + half_knee;
            (1.0 / ratio - 1.0) * (x * x) / (2.0 * knee)
        }
    }

    /// Processes `n` stereo frames (`n <= 128`) in-place with ZERO heap allocations.
    /// Writes 12 telemetry floats into `telemetry`.
    #[inline(never)]
    pub fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        telemetry: &mut [f32; TELEMETRY_LEN],
    ) {
        let n = left.len().min(right.len()).min(MAX_BLOCK);
        if n == 0 {
            return;
        }
        self.blocks_processed += 1;

        // Input metering (vectorized f32x4 RMS & Peak)
        let mut in_peak = 0.0_f32;
        let mut v_in_sq = f32x4::ZERO;
        let chunks = n / 4;
        for c in 0..chunks {
            let b = c * 4;
            let vl = f32x4::from([left[b], left[b + 1], left[b + 2], left[b + 3]]);
            let vr = f32x4::from([right[b], right[b + 1], right[b + 2], right[b + 3]]);
            let vm = (vl + vr) * f32x4::splat(0.5);
            v_in_sq += vm * vm;
            let p = vl.abs().max(vr.abs());
            let pa: [f32; 4] = p.into();
            for v in pa {
                if v > in_peak {
                    in_peak = v;
                }
            }
        }
        let mut in_sq = v_in_sq.reduce_add();
        for i in (chunks * 4)..n {
            let m = 0.5 * (left[i] + right[i]);
            in_sq = m.mul_add(m, in_sq);
            in_peak = in_peak.max(left[i].abs()).max(right[i].abs());
        }
        let in_rms = (in_sq / n as f32).sqrt();
        let in_rms_db = lin_to_db(in_rms);

        // Adaptive noise floor tracking (slow rise during quiet periods, fast drop)
        if in_rms < self.noise_floor_rms {
            self.noise_floor_rms = 0.92 * self.noise_floor_rms + 0.08 * in_rms;
        } else if in_rms < self.noise_floor_rms * 1.8 {
            self.noise_floor_rms = 0.995 * self.noise_floor_rms + 0.005 * in_rms;
        }
        let adaptive_thresh = self.gate_thresh_db.max(lin_to_db(self.noise_floor_rms) + 5.0);
        let vad_target = if in_rms_db > adaptive_thresh { 1.0_f32 } else { 0.0_f32 };
        self.vad_smooth = 0.78 * self.vad_smooth + 0.22 * vad_target;

        // Snapshot dry buffer on stack for click-free bypass crossfade (0 heap alloc)
        let mut dry_l = [0.0_f32; MAX_BLOCK];
        let mut dry_r = [0.0_f32; MAX_BLOCK];
        dry_l[..n].copy_from_slice(&left[..n]);
        dry_r[..n].copy_from_slice(&right[..n]);

        let gate_floor_lin = db_to_lin(self.gate_floor_db);
        let makeup_lin = db_to_lin(self.comp_makeup_db);
        let atk = self.atk_coeff;
        let rel = self.rel_coeff;
        let gate_open_target = if self.gate_enabled {
            if in_rms_db > adaptive_thresh {
                1.0
            } else {
                let below = (adaptive_thresh - in_rms_db).min(18.0) / 18.0;
                1.0 - below * (1.0 - gate_floor_lin)
            }
        } else {
            1.0
        };

        let mut max_gr_db = 0.0_f32;
        let mut sib_sq = 0.0_f32;
        let mut full_sq = 0.0_f32;

        // Stages 1–5: HPF -> Adaptive Gate -> 3-Band EQ -> Sibilance De-Esser -> Soft-Knee Comp
        for i in 0..n {
            let mut l = left[i];
            let mut r = right[i];

            if self.hpf_enabled {
                l = self.hpf_l.process(l);
                r = self.hpf_r.process(r);
            }

            // Smooth noise gate gain
            if gate_open_target > self.gate_gain {
                self.gate_gain = fmadd(self.gate_atk, self.gate_gain - gate_open_target, gate_open_target);
            } else {
                self.gate_gain = fmadd(self.gate_rel, self.gate_gain - gate_open_target, gate_open_target);
            }
            l *= self.gate_gain;
            r *= self.gate_gain;

            // 3-Band Vocal EQ
            l = self.high_l.process(self.mid_l.process(self.low_l.process(l)));
            r = self.high_r.process(self.mid_r.process(self.low_r.process(r)));

            // 5-9 kHz Sibilance detector + dynamic de-esser
            let sib_l = self.sib_bp_l.process(l);
            let sib_r = self.sib_bp_r.process(r);
            let sib_m = 0.5 * (sib_l + sib_r);
            let full_m = 0.5 * (l + r);
            sib_sq = fmadd(sib_m, sib_m, sib_sq);
            full_sq = fmadd(full_m, full_m, full_sq);

            if self.deesser_enabled && self.deess_amount > 0.01 {
                let s_abs = sib_l.abs().max(sib_r.abs());
                self.sib_env = 0.96 * self.sib_env + 0.04 * s_abs;
                let s_over = (self.sib_env - 0.05).max(0.0);
                let duck = (s_over * 5.0 * self.deess_amount).min(0.65);
                l -= sib_l * duck;
                r -= sib_r * duck;
            }

            // Feed-forward soft-knee compressor + makeup gain
            let det = l.abs().max(r.abs());
            let det_db = lin_to_db(det).max(-96.0);
            if det_db > self.comp_env_db {
                self.comp_env_db = fmadd(atk, self.comp_env_db - det_db, det_db);
            } else {
                self.comp_env_db = fmadd(rel, self.comp_env_db - det_db, det_db);
            }
            let gr_db = self.soft_knee_gr_db(self.comp_env_db);
            if gr_db < max_gr_db {
                max_gr_db = gr_db;
            }
            let gain = db_to_lin(gr_db) * makeup_lin;
            left[i] = l * gain;
            right[i] = r * gain;
        }

        // Stage 6: Optional LR4 Sub-Mono (<120 Hz) crossover
        if self.sub_mono_enabled {
            for i in 0..n {
                let xl = left[i];
                let xr = right[i];
                let lo_l = self.sub_lp_l2.process(self.sub_lp_l1.process(xl));
                let lo_r = self.sub_lp_r2.process(self.sub_lp_r1.process(xr));
                let lo_m = 0.5 * (lo_l + lo_r);
                let hi_l = self.sub_hp_l2.process(self.sub_hp_l1.process(xl));
                let hi_r = self.sub_hp_r2.process(self.sub_hp_r1.process(xr));
                left[i] = lo_m + hi_l;
                right[i] = lo_m + hi_r;
            }
        }

        // Stage 7: Vectorized SIMD (`f32x4` -> WASM v128) Padé `tanh(x)` Drive + Soft-Knee Brickwall Limiter
        let d = self.drive.clamp(0.0, 1.0);
        let drive_gain = 1.0 + d * 3.5;
        let inv_norm = if d > 1e-5 {
            1.0 / fast_tanh_scalar(drive_gain)
        } else {
            1.0
        };
        let ceiling = db_to_lin(self.ceiling_db.clamp(-12.0, -0.1));
        let knee_start = ceiling * 0.90;
        let knee_span = (ceiling - knee_start).max(1e-6);

        let v_drive = f32x4::splat(drive_gain);
        let v_inv_norm = f32x4::splat(inv_norm);
        let v_ceil = f32x4::splat(ceiling);
        let v_neg_ceil = f32x4::splat(-ceiling);
        let v_kstart = f32x4::splat(knee_start);
        let v_kspan = f32x4::splat(knee_span);
        let v_one = f32x4::splat(1.0);
        let v_zero = f32x4::ZERO;
        let v_eps = f32x4::splat(1e-9);

        let target_mix = if self.enabled { 1.0_f32 } else { 0.0_f32 };

        let mut v_lr = f32x4::ZERO;
        let mut v_ll = f32x4::ZERO;
        let mut v_rr = f32x4::ZERO;
        let mut v_out_sq = f32x4::ZERO;
        let mut out_peak = 0.0_f32;

        for c in 0..chunks {
            let b = c * 4;
            let mut vl = f32x4::from([left[b], left[b + 1], left[b + 2], left[b + 3]]);
            let mut vr = f32x4::from([right[b], right[b + 1], right[b + 2], right[b + 3]]);

            if d > 1e-5 {
                vl = fast_tanh_f32x4(vl * v_drive) * v_inv_norm;
                vr = fast_tanh_f32x4(vr * v_drive) * v_inv_norm;
            }

            // Branchless soft-knee brickwall limiter
            let abs_l = vl.abs();
            let over_l = (abs_l - v_kstart).max(v_zero);
            let shaped_l = v_kstart + (v_kspan * over_l) / (v_kspan + over_l);
            let scale_l = (shaped_l / abs_l.max(v_eps)).min(v_one);
            vl = (vl * scale_l).max(v_neg_ceil).min(v_ceil);

            let abs_r = vr.abs();
            let over_r = (abs_r - v_kstart).max(v_zero);
            let shaped_r = v_kstart + (v_kspan * over_r) / (v_kspan + over_r);
            let scale_r = (shaped_r / abs_r.max(v_eps)).min(v_one);
            vr = (vr * scale_r).max(v_neg_ceil).min(v_ceil);

            // Smooth 10 ms click-free bypass crossfade
            let mut mix_arr = [0.0_f32; 4];
            for k in 0..4 {
                if self.bypass_mix < target_mix {
                    self.bypass_mix = (self.bypass_mix + self.bypass_step).min(target_mix);
                } else if self.bypass_mix > target_mix {
                    self.bypass_mix = (self.bypass_mix - self.bypass_step).max(target_mix);
                }
                mix_arr[k] = self.bypass_mix;
            }
            let v_m = f32x4::from(mix_arr);
            let v_1m = v_one - v_m;
            let v_dl = f32x4::from([dry_l[b], dry_l[b + 1], dry_l[b + 2], dry_l[b + 3]]);
            let v_dr = f32x4::from([dry_r[b], dry_r[b + 1], dry_r[b + 2], dry_r[b + 3]]);
            let ol = v_dl * v_1m + vl * v_m;
            let or = v_dr * v_1m + vr * v_m;

            // SIMD phase correlation + output RMS/peak
            v_lr += ol * or;
            v_ll += ol * ol;
            v_rr += or * or;
            let om = (ol + or) * f32x4::splat(0.5);
            v_out_sq += om * om;

            let ol_arr: [f32; 4] = ol.into();
            let or_arr: [f32; 4] = or.into();
            for k in 0..4 {
                left[b + k] = ol_arr[k];
                right[b + k] = or_arr[k];
                let pk = ol_arr[k].abs().max(or_arr[k].abs());
                if pk > out_peak {
                    out_peak = pk;
                }
            }
        }

        let sum_lr = v_lr.reduce_add();
        let sum_ll = v_ll.reduce_add();
        let sum_rr = v_rr.reduce_add();
        let denom = (sum_ll * sum_rr).sqrt();
        let phase_corr = if denom > 1e-12 {
            (sum_lr / denom).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let out_rms = (v_out_sq.reduce_add() / n as f32).sqrt();
        let sib_ratio = if full_sq > 1e-12 {
            (sib_sq / full_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };

        telemetry[0] = lin_to_db(in_peak);
        telemetry[1] = lin_to_db(out_peak);
        telemetry[2] = in_rms_db;
        telemetry[3] = lin_to_db(out_rms);
        telemetry[4] = max_gr_db; // <= 0.0 dB
        telemetry[5] = sib_ratio;
        telemetry[6] = self.vad_smooth;
        telemetry[7] = phase_corr;
        telemetry[8] = lin_to_db(self.noise_floor_rms);
        telemetry[9] = lin_to_db(self.gate_gain);
        telemetry[10] = if cfg!(target_feature = "simd128") {
            1.0
        } else {
            0.0
        };
        telemetry[11] = self.blocks_processed as f32;
    }
}

// ======================= C / WASM FFI EXPORTS =======================

#[no_mangle]
pub extern "C" fn dsp_init(sample_rate: f32) {
    unsafe {
        *ENGINE.get() = Some(NatokeioDspEngine::new(sample_rate));
    }
}

#[no_mangle]
pub extern "C" fn dsp_left_ptr() -> *mut f32 {
    IN_OUT_L.get() as *mut f32
}

#[no_mangle]
pub extern "C" fn dsp_right_ptr() -> *mut f32 {
    IN_OUT_R.get() as *mut f32
}

#[no_mangle]
pub extern "C" fn dsp_telemetry_ptr() -> *const f32 {
    TELEMETRY.get() as *const f32
}

#[no_mangle]
pub extern "C" fn dsp_process(frames: u32) {
    let n = (frames as usize).min(MAX_BLOCK);
    unsafe {
        if let Some(eng) = (*ENGINE.get()).as_mut() {
            let l = core::slice::from_raw_parts_mut(IN_OUT_L.get() as *mut f32, n);
            let r = core::slice::from_raw_parts_mut(IN_OUT_R.get() as *mut f32, n);
            let tel = &mut *TELEMETRY.get();
            eng.process_block(l, r, tel);
        }
    }
}

#[no_mangle]
pub extern "C" fn dsp_set_preset(preset_id: u32) {
    unsafe {
        if let Some(eng) = (*ENGINE.get()).as_mut() {
            eng.apply_preset(preset_id);
        }
    }
}

#[no_mangle]
pub extern "C" fn dsp_set_param(id: u32, val: f32) {
    unsafe {
        if let Some(eng) = (*ENGINE.get()).as_mut() {
            match id {
                0 => eng.enabled = val >= 0.5,
                1 => eng.hpf_enabled = val >= 0.5,
                2 => eng.gate_enabled = val >= 0.5,
                3 => eng.deesser_enabled = val >= 0.5,
                4 => eng.sub_mono_enabled = val >= 0.5,
                5 => eng.gate_thresh_db = val.clamp(-60.0, -10.0),
                6 => eng.gate_floor_db = val.clamp(-48.0, 0.0),
                7 => {
                    eng.eq_low_db = val.clamp(-12.0, 12.0);
                    eng.recompute_all();
                }
                8 => {
                    eng.eq_mid_db = val.clamp(-12.0, 12.0);
                    eng.recompute_all();
                }
                9 => {
                    eng.eq_high_db = val.clamp(-12.0, 12.0);
                    eng.recompute_all();
                }
                10 => eng.comp_thresh_db = val.clamp(-48.0, 0.0),
                11 => eng.comp_ratio = val.clamp(1.0, 12.0),
                12 => eng.comp_makeup_db = val.clamp(-6.0, 18.0),
                13 => eng.drive = val.clamp(0.0, 1.0),
                14 => eng.ceiling_db = val.clamp(-12.0, -0.1),
                15 => eng.deess_amount = val.clamp(0.0, 1.0),
                _ => {}
            }
        }
    }
}

/// Runs `iterations` blocks of 128 stereo frames internally for browser benchmarking
/// (uses precomputed voice+noise stimulus so only pure DSP latency is timed).
#[no_mangle]
pub extern "C" fn dsp_benchmark(iterations: u32) -> f32 {
    unsafe {
        let eng_slot = &mut *ENGINE.get();
        let eng = eng_slot.get_or_insert_with(|| NatokeioDspEngine::new(48000.0));
        let l = &mut *IN_OUT_L.get();
        let r = &mut *IN_OUT_R.get();
        let tel = &mut *TELEMETRY.get();
        let mut src_l = [0.0_f32; MAX_BLOCK];
        let mut src_r = [0.0_f32; MAX_BLOCK];
        for i in 0..MAX_BLOCK {
            let t = i as f32 / 48000.0;
            let v = 0.35 * (2.0 * PI * 220.0 * t).sin()
                + 0.20 * (2.0 * PI * 680.0 * t).sin()
                + 0.12 * (2.0 * PI * 2400.0 * t).sin();
            let s = 0.03 * (2.0 * PI * 7100.0 * t).sin();
            src_l[i] = v + s;
            src_r[i] = v * 0.96 - s;
        }
        let mut acc = 0.0_f32;
        for _ in 0..iterations {
            *l = src_l;
            *r = src_r;
            eng.process_block(l, r, tel);
            acc += l[0];
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brickwall_ceiling_never_exceeded() {
        let mut eng = NatokeioDspEngine::new(48000.0);
        eng.apply_preset(1);
        eng.drive = 0.9;
        eng.comp_makeup_db = 12.0;
        let mut l = [0.0_f32; MAX_BLOCK];
        let mut r = [0.0_f32; MAX_BLOCK];
        let mut tel = [0.0_f32; TELEMETRY_LEN];
        let ceiling = db_to_lin(-1.0) + 1e-5;
        for b in 0..50 {
            for i in 0..MAX_BLOCK {
                let t = (b * MAX_BLOCK + i) as f32 / 48000.0;
                l[i] = (2.0 * PI * 440.0 * t).sin() * 2.5;
                r[i] = (2.0 * PI * 660.0 * t).sin() * 2.5;
            }
            eng.process_block(&mut l, &mut r, &mut tel);
            for i in 0..MAX_BLOCK {
                assert!(l[i].is_finite() && l[i].abs() <= ceiling, "L={}", l[i]);
                assert!(r[i].is_finite() && r[i].abs() <= ceiling, "R={}", r[i]);
            }
        }
    }

    #[test]
    fn gate_attenuates_quiet_office_noise() {
        let mut eng = NatokeioDspEngine::new(48000.0);
        eng.apply_preset(0);
        let mut l = [0.002_f32; MAX_BLOCK];
        let mut r = [-0.002_f32; MAX_BLOCK];
        let mut tel = [0.0_f32; TELEMETRY_LEN];
        for _ in 0..40 {
            l.fill(0.002);
            r.fill(-0.002);
            eng.process_block(&mut l, &mut r, &mut tel);
        }
        assert!(tel[9] < -10.0, "Expected gate attenuation < -10 dB, got {}", tel[9]);
    }
}
