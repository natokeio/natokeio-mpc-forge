use crate::slicer::{read_wav, write_wav_24bit, StereoBuffer};
use rtrb::{Consumer, Producer, RingBuffer};
use std::f32::consts::PI;
use std::path::Path;
use wide::f32x8;

/// Lock-free Q-Link parameter updates for MPC 3.10.1 Standalone `.so`.
#[derive(Debug, Clone, Copy)]
pub enum VocalParamUpdate {
    ThresholdDb(f32),
    Ratio(f32),
    KneeDb(f32),
    AttackMs(f32),
    ReleaseMs(f32),
    MakeupDb(f32),
    LimiterCeilingDb(f32),
}

/// Vocal acoustic analysis & auto-recommended compressor/limiter settings.
#[derive(Debug, Clone, Copy)]
pub struct VocalRecommendation {
    pub peak_db: f32,
    pub rms_db: f32,
    pub crest_db: f32,
    /// Energy ratio in `5-9 kHz` sibilance band (`0.0..=1.0`).
    pub sibilance_ratio: f32,
    pub sibilance_warning: bool,
    pub is_high_dynamics_rap: bool,
    pub threshold_db: f32,
    pub ratio: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
    pub limiter_ceiling_db: f32,
}

/// Result report from offline `process_vocal_wav`.
#[derive(Debug, Clone, Copy)]
pub struct VocalLevelReport {
    pub recommendation: VocalRecommendation,
    pub out_peak_db: f32,
    pub out_rms_db: f32,
    pub out_crest_db: f32,
    pub crest_reduction_db: f32,
}

#[inline(always)]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

#[inline(always)]
fn lin_to_db(lin: f32) -> f32 {
    if lin > 1e-9 {
        20.0 * lin.log10()
    } else {
        -180.0
    }
}

/// Lightweight 2nd-order bandpass biquad to measure `5-9 kHz` sibilance energy without extra crates.
#[derive(Debug, Clone, Copy)]
struct BandpassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BandpassBiquad {
    fn new(sample_rate: f32, center_hz: f32, q: f32) -> Self {
        let fc = center_hz.clamp(100.0, sample_rate * 0.45);
        let w0 = 2.0 * PI * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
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

/// Zero-allocation, lock-free Real-Time SIMD Vocal Compressor + Brickwall Volume Limiter.
pub struct VocalDynamics {
    pub sample_rate: f32,
    pub threshold_db: f32,
    pub ratio: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
    pub limiter_ceiling_db: f32,
    attack_coeff: f32,
    release_coeff: f32,
    env_db: f32,
    param_rx: Consumer<VocalParamUpdate>,
}

impl VocalDynamics {
    /// Creates a new RT-safe `VocalDynamics` processor + lock-free `rtrb::Producer`.
    pub fn new(sample_rate: u32) -> (Self, Producer<VocalParamUpdate>) {
        let (tx, rx) = RingBuffer::<VocalParamUpdate>::new(64);
        let sr = (sample_rate.max(8000)) as f32;
        let mut vd = Self {
            sample_rate: sr,
            threshold_db: -16.0,
            ratio: 2.8,
            knee_db: 6.0,
            attack_ms: 12.0,
            release_ms: 110.0,
            makeup_db: 2.5,
            limiter_ceiling_db: -1.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            env_db: -96.0,
            param_rx: rx,
        };
        vd.recompute_coeffs();
        (vd, tx)
    }

    #[inline]
    fn recompute_coeffs(&mut self) {
        let atk_s = (self.attack_ms.max(0.1)) * 0.001;
        let rel_s = (self.release_ms.max(5.0)) * 0.001;
        self.attack_coeff = (-1.0 / (atk_s * self.sample_rate)).exp();
        self.release_coeff = (-1.0 / (rel_s * self.sample_rate)).exp();
    }

    /// Applies an auto-recommendation directly to this processor.
    pub fn apply_recommendation(&mut self, rec: &VocalRecommendation) {
        self.threshold_db = rec.threshold_db;
        self.ratio = rec.ratio;
        self.knee_db = rec.knee_db;
        self.attack_ms = rec.attack_ms;
        self.release_ms = rec.release_ms;
        self.makeup_db = rec.makeup_db;
        self.limiter_ceiling_db = rec.limiter_ceiling_db;
        self.recompute_coeffs();
    }

    /// Analyzes Peak dBFS, RMS dBFS, Crest Factor (`peak_db - rms_db`), and `5-9 kHz` sibilance
    /// energy ratio, returning optimal compressor + brickwall limiter parameters.
    pub fn recommend_from_buffer(
        left: &[f32],
        right: &[f32],
        sample_rate: u32,
    ) -> VocalRecommendation {
        let n = left.len().min(right.len());
        if n == 0 {
            return VocalRecommendation {
                peak_db: -120.0,
                rms_db: -120.0,
                crest_db: 0.0,
                sibilance_ratio: 0.0,
                sibilance_warning: false,
                is_high_dynamics_rap: false,
                threshold_db: -16.0,
                ratio: 2.8,
                knee_db: 6.0,
                attack_ms: 12.0,
                release_ms: 110.0,
                makeup_db: 2.5,
                limiter_ceiling_db: -1.0,
            };
        }

        // Bandpass centered at 7.0 kHz with Q = 1.75 (~5-9 kHz passband)
        let mut sib_bp = BandpassBiquad::new(sample_rate as f32, 7000.0, 1.75);
        let mut peak = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        let mut sib_sq = 0.0_f64;

        for i in 0..n {
            let l = left[i];
            let r = right[i];
            peak = peak.max(l.abs()).max(r.abs());
            let m = 0.5 * (l + r);
            sum_sq += (m as f64) * (m as f64);
            let s = sib_bp.process(m);
            sib_sq += (s as f64) * (s as f64);
        }

        let rms = (sum_sq / n as f64).sqrt() as f32;
        let peak_db = lin_to_db(peak);
        let rms_db = lin_to_db(rms);
        let crest_db = (peak_db - rms_db).max(0.0);
        let sibilance_ratio = if sum_sq > 1e-12 {
            (sib_sq / sum_sq).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let sibilance_warning = sibilance_ratio > 0.18;
        let is_high_dynamics_rap = crest_db > 14.0;

        if is_high_dynamics_rap {
            VocalRecommendation {
                peak_db,
                rms_db,
                crest_db,
                sibilance_ratio,
                sibilance_warning,
                is_high_dynamics_rap: true,
                threshold_db: -20.0,
                ratio: 4.5,
                knee_db: 4.0,
                attack_ms: 4.0,
                release_ms: 65.0,
                makeup_db: 4.5,
                limiter_ceiling_db: -1.0,
            }
        } else {
            VocalRecommendation {
                peak_db,
                rms_db,
                crest_db,
                sibilance_ratio,
                sibilance_warning,
                is_high_dynamics_rap: false,
                threshold_db: -16.0,
                ratio: 2.8,
                knee_db: 6.0,
                attack_ms: 12.0,
                release_ms: 110.0,
                makeup_db: 2.5,
                limiter_ceiling_db: -1.0,
            }
        }
    }

    /// Computes soft-knee static gain reduction in dB (`<= 0.0`).
    #[inline(always)]
    fn soft_knee_gain_reduction_db(&self, input_db: f32) -> f32 {
        let thresh = self.threshold_db;
        let ratio = self.ratio.max(1.0);
        let knee = self.knee_db.max(0.0);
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

    /// Zero-allocation Real-Time SIMD Vocal Compressor + Brickwall Volume Limiter.
    /// Drains lock-free `rtrb` Q-Link updates, runs feed-forward soft-knee compression,
    /// applies smooth makeup gain, and runs vectorized (`f32x8`) soft-knee brickwall limiter
    /// guaranteeing ZERO samples exceed `limiter_ceiling_db`.
    /// Returns block peak linear amplitude after limiting.
    #[inline(never)]
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) -> f32 {
        let mut coeffs_dirty = false;
        while let Ok(msg) = self.param_rx.pop() {
            match msg {
                VocalParamUpdate::ThresholdDb(v) => self.threshold_db = v.clamp(-60.0, 0.0),
                VocalParamUpdate::Ratio(v) => self.ratio = v.clamp(1.0, 20.0),
                VocalParamUpdate::KneeDb(v) => self.knee_db = v.clamp(0.0, 24.0),
                VocalParamUpdate::AttackMs(v) => {
                    self.attack_ms = v.clamp(0.1, 100.0);
                    coeffs_dirty = true;
                }
                VocalParamUpdate::ReleaseMs(v) => {
                    self.release_ms = v.clamp(5.0, 1000.0);
                    coeffs_dirty = true;
                }
                VocalParamUpdate::MakeupDb(v) => self.makeup_db = v.clamp(-12.0, 24.0),
                VocalParamUpdate::LimiterCeilingDb(v) => {
                    self.limiter_ceiling_db = v.clamp(-12.0, 0.0);
                }
            }
        }
        if coeffs_dirty {
            self.recompute_coeffs();
        }

        let n = left.len().min(right.len());
        let makeup_lin = db_to_lin(self.makeup_db);
        let atk = self.attack_coeff;
        let rel = self.release_coeff;

        // 1. Feed-forward soft-knee compressor + smooth makeup gain (0 alloc)
        for i in 0..n {
            let det = left[i].abs().max(right[i].abs());
            let det_db = lin_to_db(det).max(-96.0);
            if det_db > self.env_db {
                self.env_db = atk.mul_add(self.env_db - det_db, det_db);
            } else {
                self.env_db = rel.mul_add(self.env_db - det_db, det_db);
            }
            let gr_db = self.soft_knee_gain_reduction_db(self.env_db);
            let gain = db_to_lin(gr_db) * makeup_lin;
            left[i] *= gain;
            right[i] *= gain;
        }

        // 2. Vectorized (f32x8) soft-knee brickwall limiter guaranteeing |x| <= ceiling
        let ceiling = db_to_lin(self.limiter_ceiling_db);
        let knee_start = ceiling * 0.90;
        let knee_span = (ceiling - knee_start).max(1e-6);

        let v_ceil = f32x8::splat(ceiling);
        let v_neg_ceil = f32x8::splat(-ceiling);
        let v_kstart = f32x8::splat(knee_start);
        let v_kspan = f32x8::splat(knee_span);
        let v_one = f32x8::splat(1.0);
        let v_zero = f32x8::ZERO;

        let chunks = n / 8;
        for c in 0..chunks {
            let b = c * 8;
            let vl = f32x8::from(<[f32; 8]>::try_from(&left[b..b + 8]).unwrap());
            let vr = f32x8::from(<[f32; 8]>::try_from(&right[b..b + 8]).unwrap());

            // Branchless soft-knee saturation above knee_start, then strict brickwall clamp
            let abs_l = vl.abs();
            let over_l = (abs_l - v_kstart).max(v_zero);
            let shaped_l = v_kstart + (v_kspan * over_l) / (v_kspan + over_l);
            let scale_l = (shaped_l / abs_l.max(f32x8::splat(1e-9))).min(v_one);
            let out_l = (vl * scale_l).max(v_neg_ceil).min(v_ceil);

            let abs_r = vr.abs();
            let over_r = (abs_r - v_kstart).max(v_zero);
            let shaped_r = v_kstart + (v_kspan * over_r) / (v_kspan + over_r);
            let scale_r = (shaped_r / abs_r.max(f32x8::splat(1e-9))).min(v_one);
            let out_r = (vr * scale_r).max(v_neg_ceil).min(v_ceil);

            let ol_arr: [f32; 8] = out_l.into();
            let or_arr: [f32; 8] = out_r.into();
            left[b..b + 8].copy_from_slice(&ol_arr);
            right[b..b + 8].copy_from_slice(&or_arr);
        }

        for i in (chunks * 8)..n {
            for s in [&mut left[i], &mut right[i]] {
                let a = s.abs();
                if a > knee_start {
                    let over = a - knee_start;
                    let shaped = knee_start + (knee_span * over) / (knee_span + over);
                    *s = s.signum() * shaped;
                }
                *s = s.clamp(-ceiling, ceiling);
            }
        }

        let mut peak_out = 0.0_f32;
        for i in 0..n {
            peak_out = peak_out.max(left[i].abs()).max(right[i].abs());
        }
        peak_out
    }
}

/// End-to-end offline vocal leveler (`mpc-forge vocal-level`).
pub fn process_vocal_wav(
    input_wav: &Path,
    output_wav: &Path,
    ceiling_db: f32,
    use_auto: bool,
) -> Result<VocalLevelReport, String> {
    let mut buf: StereoBuffer = read_wav(input_wav)?;
    let mut rec = VocalDynamics::recommend_from_buffer(&buf.left, &buf.right, buf.sample_rate);
    rec.limiter_ceiling_db = ceiling_db.clamp(-12.0, 0.0);

    let (mut vd, _tx) = VocalDynamics::new(buf.sample_rate);
    if use_auto {
        vd.apply_recommendation(&rec);
    } else {
        vd.limiter_ceiling_db = rec.limiter_ceiling_db;
    }

    // Process in 512-frame RT-style blocks
    let n = buf.len();
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + 512).min(n);
        let _ = vd.process_block(&mut buf.left[pos..end], &mut buf.right[pos..end]);
        pos = end;
    }

    let post = VocalDynamics::recommend_from_buffer(&buf.left, &buf.right, buf.sample_rate);
    write_wav_24bit(output_wav, &buf)?;

    Ok(VocalLevelReport {
        recommendation: rec,
        out_peak_db: post.peak_db,
        out_rms_db: post.rms_db,
        out_crest_db: post.crest_db,
        crest_reduction_db: (rec.crest_db - post.crest_db).max(0.0),
    })
}
