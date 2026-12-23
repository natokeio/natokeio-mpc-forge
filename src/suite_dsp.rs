//! Real-time zero-allocation DSP building blocks for Natokeio MPC Suite v2.0
//! (`Natokeio Track Strip` + `Natokeio Master Console`), optimized for Haswell AVX2
//! and Akai MPC X ARMv7l NEON (`PREEMPT_RT`, `< 1%` CPU per instance).

use crate::natokeio_bus::{
    load_f32, shared_bus, store_f32, GenrePreset, SpectralRoleClassifier, TrackRole, BUS_SLOTS,
};
use std::f32::consts::PI;
use std::sync::atomic::Ordering;

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db * 0.05)
}

#[inline]
pub fn lin_to_db(lin: f32) -> f32 {
    20.0 * lin.max(1e-6).log10()
}

/// Fast rational tanh soft-clipper (zero transcendental calls in inner loop).
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    let x = x.clamp(-3.5, 3.5);
    let x2 = x * x;
    x * (27.0 + x2) / (27.0 + 9.0 * x2)
}

/// Stereo biquad (Direct Form II Transposed) for HPF / Shelf / Peak EQ.
#[derive(Clone, Copy)]
pub struct StereoBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1_l: f32,
    z2_l: f32,
    z1_r: f32,
    z2_r: f32,
}

impl Default for StereoBiquad {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }
}

impl StereoBiquad {
    pub fn set_hpf(&mut self, sr: f32, freq: f32, q: f32) {
        let w0 = 2.0 * PI * freq.clamp(18.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let a0 = 1.0 + alpha;
        let inv = 1.0 / a0;
        self.b0 = ((1.0 + cos_w) * 0.5) * inv;
        self.b1 = (-(1.0 + cos_w)) * inv;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w) * inv;
        self.a2 = (1.0 - alpha) * inv;
    }

    pub fn set_peak(&mut self, sr: f32, freq: f32, q: f32, gain_db: f32) {
        if gain_db.abs() < 0.05 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let a = 10.0f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq.clamp(25.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let a0 = 1.0 + alpha / a;
        let inv = 1.0 / a0;
        self.b0 = (1.0 + alpha * a) * inv;
        self.b1 = (-2.0 * cos_w) * inv;
        self.b2 = (1.0 - alpha * a) * inv;
        self.a1 = (-2.0 * cos_w) * inv;
        self.a2 = (1.0 - alpha / a) * inv;
    }

    pub fn set_low_shelf(&mut self, sr: f32, freq: f32, gain_db: f32) {
        if gain_db.abs() < 0.05 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let a = 10.0f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq.clamp(25.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w * 0.5 * 1.4142135;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha) * inv;
        self.b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w) * inv;
        self.b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) * inv;
        self.a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w) * inv;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) * inv;
    }

    pub fn set_high_shelf(&mut self, sr: f32, freq: f32, gain_db: f32) {
        if gain_db.abs() < 0.05 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let a = 10.0f32.powf(gain_db * 0.025);
        let w0 = 2.0 * PI * freq.clamp(200.0, sr * 0.45) / sr;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w * 0.5 * 1.4142135;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha) * inv;
        self.b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w) * inv;
        self.b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) * inv;
        self.a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w) * inv;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) * inv;
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let yl = self.b0 * l + self.z1_l;
        self.z1_l = self.b1 * l - self.a1 * yl + self.z2_l;
        self.z2_l = self.b2 * l - self.a2 * yl;

        let yr = self.b0 * r + self.z1_r;
        self.z1_r = self.b1 * r - self.a1 * yr + self.z2_r;
        self.z2_r = self.b2 * r - self.a2 * yr;
        (yl, yr)
    }
}

/// Role-tailored musical EQ/Tone profile ("instant good sound" defaults per instrument group).
#[derive(Clone, Copy)]
pub struct RoleToneProfile {
    pub hpf_hz: f32,
    pub low_db: f32,
    pub mid_hz: f32,
    pub mid_db: f32,
    pub air_db: f32,
    pub width: f32,
    pub auto_mix_trim_db: f32,
}

pub fn role_profile(role: TrackRole, genre: GenrePreset) -> RoleToneProfile {
    let bass_boost = match genre {
        GenrePreset::Trap808 | GenrePreset::ClubMaster => 2.5,
        GenrePreset::HouseTechno | GenrePreset::DnBBreaks => 1.8,
        GenrePreset::LoFiChill => 0.8,
        _ => 1.2,
    };
    let air_boost = match genre {
        GenrePreset::PopRnBVocal | GenrePreset::ClubMaster => 2.5,
        GenrePreset::LoFiChill => -2.5,
        _ => 1.2,
    };

    match role {
        TrackRole::Kick => RoleToneProfile {
            hpf_hz: 28.0,
            low_db: 2.0 + bass_boost * 0.5,
            mid_hz: 320.0,
            mid_db: -2.5,
            air_db: 1.5,
            width: 0.35,
            auto_mix_trim_db: 0.5,
        },
        TrackRole::Bass808 => RoleToneProfile {
            hpf_hz: 26.0,
            low_db: 2.2 + bass_boost * 0.7,
            mid_hz: 700.0,
            mid_db: 1.5,
            air_db: -2.0,
            width: 0.25,
            auto_mix_trim_db: -0.5,
        },
        TrackRole::Drums => RoleToneProfile {
            hpf_hz: 45.0,
            low_db: 1.2,
            mid_hz: 2800.0,
            mid_db: 1.8,
            air_db: 1.8 + air_boost * 0.4,
            width: 1.05,
            auto_mix_trim_db: 0.0,
        },
        TrackRole::Piano => RoleToneProfile {
            hpf_hz: 90.0,
            low_db: 0.8,
            mid_hz: 2400.0,
            mid_db: 1.6,
            air_db: 1.2 + air_boost * 0.5,
            width: 1.22,
            auto_mix_trim_db: -1.5,
        },
        TrackRole::StringsPad => RoleToneProfile {
            hpf_hz: 120.0,
            low_db: -1.2,
            mid_hz: 550.0,
            mid_db: -1.5,
            air_db: 2.4 + air_boost * 0.5,
            width: 1.45,
            auto_mix_trim_db: -2.5,
        },
        TrackRole::Vocal => RoleToneProfile {
            hpf_hz: 105.0,
            low_db: -1.5,
            mid_hz: 3200.0,
            mid_db: 2.4,
            air_db: 3.0 + air_boost * 0.5,
            width: 0.95,
            auto_mix_trim_db: 1.2,
        },
        TrackRole::SynthLead => RoleToneProfile {
            hpf_hz: 110.0,
            low_db: -0.8,
            mid_hz: 2100.0,
            mid_db: 2.0,
            air_db: 1.8 + air_boost * 0.4,
            width: 1.25,
            auto_mix_trim_db: -1.0,
        },
        TrackRole::FxPerc | TrackRole::Auto => RoleToneProfile {
            hpf_hz: 140.0,
            low_db: -1.5,
            mid_hz: 3800.0,
            mid_db: 1.2,
            air_db: 2.0,
            width: 1.38,
            auto_mix_trim_db: -2.0,
        },
    }
}

/// 32-parameter (2 × 16 Q-Link tabs) Track Strip DSP engine with Auto-Role,
/// Cross-Track Auto-Sidechain, Vocal Priority Ducking, and Master Console remote control.
pub struct TrackStripEngine {
    pub sample_rate: f32,
    pub params: [f32; 32],
    pub slot_idx: usize,
    pub classifier: SpectralRoleClassifier,
    hpf: StereoBiquad,
    eq_low: StereoBiquad,
    eq_mid: StereoBiquad,
    eq_high: StereoBiquad,
    deess_lp: f32,
    trans_fast: f32,
    trans_slow: f32,
    comp_env: f32,
    sc_env: f32,
    voc_env: f32,
    sub_lp_l: f32,
    sub_lp_r: f32,
    lim_env: f32,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_pos: usize,
    pub last_gr_db: f32,
    pub last_sc_src: u8,
    pub last_role: TrackRole,
    dirty_eq: bool,
}

impl TrackStripEngine {
    pub fn new(sample_rate: f32) -> Self {
        let bus = shared_bus();
        let slot_idx = bus.claim_free_slot();
        let mut params = [0.0f32; 32];
        // Tab 1 defaults (Q1..Q16)
        params[0] = (slot_idx as f32) / 7.0; // Q1 Bus Slot (1..8)
        params[1] = 0.0; // Q2 Role = AUTO
        params[2] = 0.0; // Q3 Genre = BoomBap (or follow Master)
        params[3] = 0.55; // Q4 Instant Tone
        params[4] = 0.15; // Q5 HPF
        params[5] = 0.5; // Q6 Low EQ (0 dB)
        params[6] = 0.5; // Q7 Mid EQ (0 dB)
        params[7] = 0.5; // Q8 High/Air (0 dB)
        params[8] = 0.5; // Q9 Transient (neutral)
        params[9] = 0.15; // Q10 Sat/Drive
        params[10] = 0.0; // Q11 12-Bit Crunch
        params[11] = 0.5; // Q12 Stereo Width (100%)
        params[12] = 0.12; // Q13 Space/Delay
        params[13] = 0.25; // Q14 De-Ess/Smooth
        params[14] = 0.6; // Q15 Output Trim (0 dB)
        params[15] = 1.0; // Q16 Auto-Mix Follow ON

        // Tab 2 defaults (Q17..Q32)
        params[16] = 0.55; // Q17 Comp Thresh (-18 dB)
        params[17] = 0.25; // Q18 Comp Ratio (~4:1)
        params[18] = 0.18; // Q19 Comp Attack (~10 ms)
        params[19] = 0.30; // Q20 Comp Release (~120 ms)
        params[20] = 0.15; // Q21 Comp Makeup
        params[21] = 0.80; // Q22 Comp Mix (80%)
        params[22] = 0.0; // Q23 SC Source = AUTO
        params[23] = 0.45; // Q24 SC Depth
        params[24] = 0.08; // Q25 SC Attack
        params[25] = 0.25; // Q26 SC Release
        params[26] = 0.50; // Q27 Vocal Duck
        params[27] = 0.35; // Q28 Sub-Mono Hz (~100 Hz)
        params[28] = 0.20; // Q29 Soft Clip
        params[29] = 1.0; // Q30 Auto-Gain ON
        params[30] = 0.0; // Q31 GR Meter (RO)
        params[31] = 0.0; // Q32 Bus Status (RO)

        let mut eng = Self {
            sample_rate: sample_rate.max(8000.0),
            params,
            slot_idx,
            classifier: SpectralRoleClassifier::new(sample_rate),
            hpf: StereoBiquad::default(),
            eq_low: StereoBiquad::default(),
            eq_mid: StereoBiquad::default(),
            eq_high: StereoBiquad::default(),
            deess_lp: 0.0,
            trans_fast: 0.0,
            trans_slow: 0.0,
            comp_env: 0.0,
            sc_env: 0.0,
            voc_env: 0.0,
            sub_lp_l: 0.0,
            sub_lp_r: 0.0,
            lim_env: 0.0,
            delay_l: vec![0.0; 24000],
            delay_r: vec![0.0; 24000],
            delay_pos: 0,
            last_gr_db: 0.0,
            last_sc_src: 0,
            last_role: TrackRole::Piano,
            dirty_eq: true,
        };
        eng.refresh_filters(TrackRole::Piano, GenrePreset::BoomBap);
        eng
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        self.classifier.set_sample_rate(self.sample_rate);
        self.dirty_eq = true;
    }

    pub fn apply_genre_preset(&mut self, genre: GenrePreset) {
        self.params[2] = (genre as u8 as f32) / 7.0;
        match genre {
            GenrePreset::BoomBap => {
                self.params[3] = 0.60;
                self.params[9] = 0.25;
                self.params[10] = 0.18;
                self.params[23] = 0.40;
            }
            GenrePreset::Trap808 => {
                self.params[3] = 0.70;
                self.params[9] = 0.30;
                self.params[10] = 0.0;
                self.params[23] = 0.60;
            }
            GenrePreset::HouseTechno => {
                self.params[3] = 0.65;
                self.params[9] = 0.20;
                self.params[10] = 0.0;
                self.params[23] = 0.72;
            }
            GenrePreset::DnBBreaks => {
                self.params[3] = 0.70;
                self.params[8] = 0.65;
                self.params[9] = 0.28;
                self.params[23] = 0.55;
            }
            GenrePreset::PopRnBVocal => {
                self.params[3] = 0.62;
                self.params[12] = 0.22;
                self.params[26] = 0.70;
                self.params[23] = 0.35;
            }
            GenrePreset::LoFiChill => {
                self.params[3] = 0.55;
                self.params[9] = 0.35;
                self.params[10] = 0.32;
                self.params[12] = 0.28;
            }
            GenrePreset::RockPunk => {
                self.params[3] = 0.68;
                self.params[8] = 0.62;
                self.params[9] = 0.40;
                self.params[23] = 0.25;
            }
            GenrePreset::ClubMaster => {
                self.params[3] = 0.75;
                self.params[9] = 0.25;
                self.params[23] = 0.68;
                self.params[28] = 0.38;
            }
        }
        self.dirty_eq = true;
    }

    pub fn set_param(&mut self, idx: usize, val: f32) {
        if idx >= 32 {
            return;
        }
        let v = val.clamp(0.0, 1.0);
        if idx == 0 {
            let new_slot = ((v * 7.0 + 0.5) as usize).min(BUS_SLOTS - 1);
            if new_slot != self.slot_idx {
                let bus = shared_bus();
                bus.release_slot(self.slot_idx);
                self.slot_idx = new_slot;
                bus.slots[self.slot_idx].active.store(1, Ordering::Release);
            }
        }
        self.params[idx] = v;
        if matches!(idx, 1..=7) {
            self.dirty_eq = true;
        }
    }

    fn refresh_filters(&mut self, role: TrackRole, genre: GenrePreset) {
        let prof = role_profile(role, genre);
        let tone_amt = self.params[3];
        let hpf_hz = 20.0 + self.params[4] * 260.0;
        let eff_hpf = (prof.hpf_hz * tone_amt + hpf_hz * (1.0 - tone_amt * 0.5)).clamp(20.0, 320.0);
        let low_db = (self.params[5] - 0.5) * 24.0 + prof.low_db * tone_amt;
        let mid_db = (self.params[6] - 0.5) * 24.0 + prof.mid_db * tone_amt;
        let high_db = (self.params[7] - 0.5) * 24.0 + prof.air_db * tone_amt;

        self.hpf.set_hpf(self.sample_rate, eff_hpf, 0.707);
        self.eq_low.set_low_shelf(self.sample_rate, 110.0, low_db.clamp(-14.0, 14.0));
        self.eq_mid.set_peak(self.sample_rate, prof.mid_hz, 1.1, mid_db.clamp(-14.0, 14.0));
        self.eq_high.set_high_shelf(self.sample_rate, 9500.0, high_db.clamp(-14.0, 14.0));
        self.dirty_eq = false;
    }

    pub fn process_block(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if n == 0 {
            return;
        }
        let bus = shared_bus();
        let follow_auto_mix = self.params[15] >= 0.5 && bus.auto_mix_on.load(Ordering::Relaxed) != 0;
        let genre = if follow_auto_mix {
            GenrePreset::from_u8(bus.global_genre.load(Ordering::Relaxed))
        } else {
            GenrePreset::from_norm(self.params[2])
        };

        let user_role = TrackRole::from_norm(self.params[1]);
        let detected = self.classifier.analyze_block(&in_l[..n], &in_r[..n]);
        let eff_role = if user_role == TrackRole::Auto {
            detected
        } else {
            user_role
        };
        if eff_role != self.last_role || self.dirty_eq {
            self.last_role = eff_role;
            self.refresh_filters(eff_role, genre);
        }

        // Publish slot activity, detected role & 3-band RMS for Dynamic Clash Guard
        let (b_sub, b_mid, b_hi) = self.classifier.band_rms();
        let my_slot = &bus.slots[self.slot_idx];
        my_slot.active.store(1, Ordering::Relaxed);
        my_slot.effective_role.store(eff_role as u8, Ordering::Relaxed);
        store_f32(&my_slot.band_sub_bits, b_sub);
        store_f32(&my_slot.band_mid_bits, b_mid);
        store_f32(&my_slot.band_high_bits, b_hi);
        my_slot.heartbeat.fetch_add(1, Ordering::Relaxed);

        // Read Master Console remote overrides
        let remote_trim_db = if follow_auto_mix {
            load_f32(&my_slot.remote_trim_db_bits).clamp(-12.0, 12.0)
        } else {
            0.0
        };
        let remote_punch = if follow_auto_mix {
            (load_f32(&my_slot.remote_punch_bits) - 0.5) * 0.6
        } else {
            0.0
        };

        // Resolve sidechain source: 0=AUTO, 1=OFF, 2..9 = Slot 1..8
        let sc_mode_idx = (self.params[22] * 9.0 + 0.5) as u8;
        let sc_src_opt: Option<usize> = match sc_mode_idx {
            0 => bus.resolve_auto_sidechain(self.slot_idx, eff_role).map(|(i, _)| i),
            1 => None,
            k => {
                let idx = (k - 2) as usize;
                if idx < BUS_SLOTS && idx != self.slot_idx {
                    Some(idx)
                } else {
                    None
                }
            }
        };
        self.last_sc_src = sc_src_opt.map(|i| (i + 1) as u8).unwrap_or(0);
        my_slot.sc_source_slot.store(self.last_sc_src, Ordering::Relaxed);

        let sc_ext_env = sc_src_opt
            .map(|i| load_f32(&bus.slots[i].envelope_bits))
            .unwrap_or(0.0);

        let voc_ext_env = if eff_role != TrackRole::Vocal && eff_role != TrackRole::Kick {
            bus.find_vocal_slot(self.slot_idx)
                .map(|i| load_f32(&bus.slots[i].envelope_bits))
                .unwrap_or(0.0)
        } else {
            0.0
        };

        let prof = role_profile(eff_role, genre);
        let tone_amt = self.params[3];
        let trans_amt = (self.params[8] - 0.5) * 2.0 + remote_punch;
        let drive = 1.0 + (self.params[9] + remote_punch.max(0.0) * 0.5).clamp(0.0, 1.0) * 4.5;
        let crunch = self.params[10];
        let width = (self.params[11] * 2.0) * (1.0 - tone_amt * 0.3 + prof.width * tone_amt * 0.3);
        let delay_mix = self.params[12] * 0.45;
        let deess_amt = self.params[13];
        let user_trim_db = (self.params[14] - 0.6) * 30.0;
        let auto_mix_trim = if follow_auto_mix { prof.auto_mix_trim_db } else { 0.0 };
        let headroom_guard_db = if follow_auto_mix {
            load_f32(&bus.master_headroom_trim_db_bits).clamp(-6.0, 0.0)
        } else {
            0.0
        };
        let (clash_sub_cut, clash_mid_cut) = if follow_auto_mix {
            bus.compute_clash_attenuation(self.slot_idx, eff_role)
        } else {
            (1.0, 1.0)
        };
        let out_gain = db_to_lin(user_trim_db + remote_trim_db + auto_mix_trim + headroom_guard_db);

        // Compressor & SC params
        let comp_thresh_db = -40.0 + self.params[16] * 40.0;
        let comp_ratio = 1.0 + self.params[17] * 15.0;
        let comp_atk = 1.0 - (-1.0 / ((0.0005 + self.params[18] * 0.08) * self.sample_rate)).exp();
        let comp_rel = 1.0 - (-1.0 / ((0.020 + self.params[19] * 0.48) * self.sample_rate)).exp();
        let comp_makeup = db_to_lin(self.params[20] * 18.0);
        let comp_mix = self.params[21];

        let global_sc = if follow_auto_mix {
            load_f32(&bus.global_sc_depth_bits) * 2.0
        } else {
            1.0
        };
        let sc_depth = (self.params[23] * global_sc).clamp(0.0, 1.0);
        let sc_atk = 1.0 - (-1.0 / ((0.0005 + self.params[24] * 0.03) * self.sample_rate)).exp();
        let sc_rel = 1.0 - (-1.0 / ((0.030 + self.params[25] * 0.37) * self.sample_rate)).exp();

        let voc_prio = if follow_auto_mix {
            load_f32(&bus.vocal_priority_bits)
        } else {
            0.5
        };
        let voc_duck_depth = self.params[26] * voc_prio;
        let sub_hz = 40.0 + self.params[27] * 160.0;
        let c_sub = 1.0 - (-2.0 * PI * sub_hz / self.sample_rate).exp();
        let soft_clip = self.params[28];

        let delay_len = self.delay_l.len();
        let tap_l = ((self.sample_rate * 0.1875) as usize).min(delay_len - 1);
        let tap_r = ((self.sample_rate * 0.2500) as usize).min(delay_len - 1);

        let mut blk_env_peak = 0.0f32;
        let mut worst_gr_db = 0.0f32;

        for i in 0..n {
            let mut l = in_l[i];
            let mut r = in_r[i];

            // Measure input peak for outgoing bus envelope
            let in_pk = l.abs().max(r.abs());
            if in_pk > blk_env_peak {
                blk_env_peak = in_pk;
            }

            // 1. HPF + 3-Band Role-Aware EQ
            (l, r) = self.hpf.process(l, r);
            (l, r) = self.eq_low.process(l, r);
            (l, r) = self.eq_mid.process(l, r);
            (l, r) = self.eq_high.process(l, r);

            // 2. Gentle De-Esser / Harshness smoother
            if deess_amt > 0.01 {
                let mono = 0.5 * (l + r);
                self.deess_lp += 0.35 * (mono - self.deess_lp);
                let sib = (mono - self.deess_lp).abs();
                let att = 1.0 / (1.0 + sib * deess_amt * 3.5);
                l *= att;
                r *= att;
            }

            // 3. Transient Shaper
            let pk = l.abs().max(r.abs());
            self.trans_fast += 0.12 * (pk - self.trans_fast);
            self.trans_slow += 0.008 * (pk - self.trans_slow);
            let trans_diff = (self.trans_fast - self.trans_slow).clamp(-0.5, 0.5);
            let trans_gain = (1.0 + trans_diff * trans_amt * 2.5).clamp(0.4, 2.2);
            l *= trans_gain;
            r *= trans_gain;

            // 4. Saturation & 12-bit Crunch
            if drive > 1.02 {
                l = fast_tanh(l * drive) / drive.sqrt();
                r = fast_tanh(r * drive) / drive.sqrt();
            }
            if crunch > 0.01 {
                let steps = 4096.0 - crunch * 3968.0; // down to 128 levels (~7-bit)
                l = (l * steps).round() / steps;
                r = (r * steps).round() / steps;
            }

            // 5. Track Compressor (parallel mix)
            let det = l.abs().max(r.abs());
            let coeff = if det > self.comp_env { comp_atk } else { comp_rel };
            self.comp_env += coeff * (det - self.comp_env);
            let env_db = lin_to_db(self.comp_env);
            let over = (env_db - comp_thresh_db).max(0.0);
            let comp_gr_db = -over * (1.0 - 1.0 / comp_ratio);
            let comp_g = db_to_lin(comp_gr_db) * comp_makeup;
            l = l * (1.0 - comp_mix) + (l * comp_g) * comp_mix;
            r = r * (1.0 - comp_mix) + (r * comp_g) * comp_mix;

            // 6. Cross-Track Auto-Sidechain + Vocal Priority Ducking
            let sc_c = if sc_ext_env > self.sc_env { sc_atk } else { sc_rel };
            self.sc_env += sc_c * (sc_ext_env - self.sc_env);
            let sc_duck_db = -(self.sc_env * 24.0 * sc_depth).min(18.0);

            let voc_c = if voc_ext_env > self.voc_env { sc_atk } else { sc_rel };
            self.voc_env += voc_c * (voc_ext_env - self.voc_env);
            let voc_duck_db = -(self.voc_env * 14.0 * voc_duck_depth).min(10.0);

            let total_gr = comp_gr_db + sc_duck_db + voc_duck_db;
            if total_gr < worst_gr_db {
                worst_gr_db = total_gr;
            }
            let duck_lin = db_to_lin(sc_duck_db + voc_duck_db);
            l *= duck_lin;
            r *= duck_lin;

            // 7. Sub-Mono + Stereo Width + 3-Band Frequency Clash Guard + Mono-Sum Compensation
            self.sub_lp_l += c_sub * (l - self.sub_lp_l);
            self.sub_lp_r += c_sub * (r - self.sub_lp_r);
            let sub_mono = 0.5 * (self.sub_lp_l + self.sub_lp_r) * clash_sub_cut;
            let hi_l = (l - self.sub_lp_l) * clash_mid_cut;
            let hi_r = (r - self.sub_lp_r) * clash_mid_cut;
            let mid = 0.5 * (hi_l + hi_r);
            let side = 0.5 * (hi_l - hi_r) * width;
            let mono_comp = 1.0 - (1.0 - width.min(1.0)) * 0.28;
            l = (sub_mono + mid + side) * mono_comp;
            r = (sub_mono + mid - side) * mono_comp;

            // 8. Space / Tempo Ping-Pong Delay
            if delay_mix > 0.005 {
                let rd_l = (self.delay_pos + delay_len - tap_l) % delay_len;
                let rd_r = (self.delay_pos + delay_len - tap_r) % delay_len;
                let dl = self.delay_l[rd_l];
                let dr = self.delay_r[rd_r];
                self.delay_l[self.delay_pos] = (l + dr * 0.35).clamp(-2.0, 2.0);
                self.delay_r[self.delay_pos] = (r + dl * 0.35).clamp(-2.0, 2.0);
                l += dl * delay_mix;
                r += dr * delay_mix;
                self.delay_pos = (self.delay_pos + 1) % delay_len;
            }

            // 9. Output Trim + Soft Clip + Transparent -0.5 dBFS Safety Peak Limiter
            l *= out_gain;
            r *= out_gain;
            if soft_clip > 0.01 {
                let clip_drv = 1.0 + soft_clip * 2.5;
                l = fast_tanh(l * clip_drv);
                r = fast_tanh(r * clip_drv);
            }
            const TRACK_CEILING: f32 = 0.944; // -0.5 dBFS
            let out_pk = l.abs().max(r.abs());
            if out_pk > self.lim_env {
                self.lim_env = out_pk;
            } else {
                self.lim_env = 0.9985 * self.lim_env + 0.0015 * out_pk;
            }
            if self.lim_env > TRACK_CEILING {
                let lg = TRACK_CEILING / self.lim_env;
                l *= lg;
                r *= lg;
            }

            out_l[i] = if l.is_finite() { l.clamp(-TRACK_CEILING, TRACK_CEILING) } else { 0.0 };
            out_r[i] = if r.is_finite() { r.clamp(-TRACK_CEILING, TRACK_CEILING) } else { 0.0 };
        }

        // Publish outgoing envelope + GR meter to shared bus
        let prev_env = load_f32(&my_slot.envelope_bits);
        let smooth_env = 0.65 * prev_env + 0.35 * blk_env_peak;
        store_f32(&my_slot.envelope_bits, smooth_env);
        store_f32(&my_slot.gain_reduction_bits, worst_gr_db);
        self.last_gr_db = worst_gr_db;
    }
}

impl Drop for TrackStripEngine {
    fn drop(&mut self) {
        shared_bus().release_slot(self.slot_idx);
    }
}

/// 32-parameter (2 × 16 Q-Link tabs) Master Console + Auto-Mix/Auto-Master DSP engine.
/// Tab 1 (`Q1..Q16`): Remote 8-slot Trim & Punch/Glue control over all `Natokeio Track Strip` instances.
/// Tab 2 (`Q17..Q32`): Global Genre Preset, Auto-Mix, Auto-Master, Vocal Priority, OTT 3-Band Glue,
/// Air Exciter, Tape Warmth, Stereo Width, Soft-Clipper, and True-Peak Limiter.
pub struct MasterConsoleEngine {
    pub sample_rate: f32,
    pub params: [f32; 32],
    lp_low_l: f32,
    lp_low_r: f32,
    lp_hi_l: f32,
    lp_hi_r: f32,
    env_low: f32,
    env_mid: f32,
    env_hi: f32,
    sub_lp_l: f32,
    sub_lp_r: f32,
    eq_low: StereoBiquad,
    eq_mid: StereoBiquad,
    eq_air: StereoBiquad,
    lim_env: f32,
    dirty_eq: bool,
}

impl MasterConsoleEngine {
    pub fn new(sample_rate: f32) -> Self {
        let mut params = [0.5f32; 32];
        // Tab 1: Q1..Q8 Slot 1..8 Trim (0.5 = 0 dB), Q9..Q16 Slot 1..8 Punch (0.5 = neutral)
        // Tab 2:
        params[16] = 0.0; // Q17 Genre Preset (Boom Bap)
        params[17] = 1.0; // Q18 Auto-Mix ON
        params[18] = 1.0; // Q19 Auto-Master ON
        params[19] = 0.55; // Q20 Vocal Priority
        params[20] = 0.50; // Q21 Global SC Depth
        params[21] = 0.38; // Q22 OTT Punch
        params[22] = 0.58; // Q23 Low Glue
        params[23] = 0.55; // Q24 Mid Clarity
        params[24] = 0.60; // Q25 Air Exciter
        params[25] = 0.28; // Q26 Tape Warmth
        params[26] = 0.55; // Q27 Stereo Width (110%)
        params[27] = 0.35; // Q28 Sub-Mono Hz (~100 Hz)
        params[28] = 0.30; // Q29 Soft Clipper
        params[29] = 0.95; // Q30 Limiter Ceiling (-0.4 dB)
        params[30] = 0.50; // Q31 Master Gain (0 dB)
        params[31] = 0.0; // Q32 Bus Active (RO)

        let mut m = Self {
            sample_rate: sample_rate.max(8000.0),
            params,
            lp_low_l: 0.0,
            lp_low_r: 0.0,
            lp_hi_l: 0.0,
            lp_hi_r: 0.0,
            env_low: 0.0,
            env_mid: 0.0,
            env_hi: 0.0,
            sub_lp_l: 0.0,
            sub_lp_r: 0.0,
            eq_low: StereoBiquad::default(),
            eq_mid: StereoBiquad::default(),
            eq_air: StereoBiquad::default(),
            lim_env: 0.0,
            dirty_eq: true,
        };
        m.sync_bus_globals();
        m.refresh_eq();
        m
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        self.dirty_eq = true;
    }

    pub fn apply_genre_preset(&mut self, genre: GenrePreset) {
        self.params[16] = (genre as u8 as f32) / 7.0;
        match genre {
            GenrePreset::BoomBap => {
                self.params[21] = 0.35; // OTT
                self.params[22] = 0.60; // Low
                self.params[23] = 0.55; // Mid
                self.params[24] = 0.58; // Air
                self.params[25] = 0.38; // Tape
                self.params[28] = 0.30; // Clip
            }
            GenrePreset::Trap808 => {
                self.params[21] = 0.45;
                self.params[22] = 0.68;
                self.params[23] = 0.56;
                self.params[24] = 0.66;
                self.params[25] = 0.25;
                self.params[28] = 0.48;
            }
            GenrePreset::HouseTechno => {
                self.params[21] = 0.50;
                self.params[22] = 0.64;
                self.params[23] = 0.58;
                self.params[24] = 0.64;
                self.params[25] = 0.22;
                self.params[28] = 0.40;
            }
            GenrePreset::DnBBreaks => {
                self.params[21] = 0.55;
                self.params[22] = 0.65;
                self.params[23] = 0.62;
                self.params[24] = 0.68;
                self.params[25] = 0.30;
                self.params[28] = 0.50;
            }
            GenrePreset::PopRnBVocal => {
                self.params[19] = 0.72; // Vocal Priority
                self.params[21] = 0.38;
                self.params[22] = 0.56;
                self.params[23] = 0.60;
                self.params[24] = 0.70;
                self.params[25] = 0.20;
                self.params[28] = 0.28;
            }
            GenrePreset::LoFiChill => {
                self.params[21] = 0.25;
                self.params[22] = 0.58;
                self.params[23] = 0.50;
                self.params[24] = 0.38;
                self.params[25] = 0.55;
                self.params[28] = 0.25;
            }
            GenrePreset::RockPunk => {
                self.params[21] = 0.42;
                self.params[22] = 0.58;
                self.params[23] = 0.64;
                self.params[24] = 0.60;
                self.params[25] = 0.45;
                self.params[28] = 0.42;
            }
            GenrePreset::ClubMaster => {
                self.params[21] = 0.58;
                self.params[22] = 0.68;
                self.params[23] = 0.60;
                self.params[24] = 0.70;
                self.params[25] = 0.28;
                self.params[28] = 0.52;
            }
        }
        self.sync_bus_globals();
        self.dirty_eq = true;
    }

    pub fn set_param(&mut self, idx: usize, val: f32) {
        if idx >= 32 {
            return;
        }
        self.params[idx] = val.clamp(0.0, 1.0);
        if idx < 16 || matches!(idx, 16..=20) {
            self.sync_bus_globals();
        }
        if matches!(idx, 16 | 18 | 22..=24) {
            self.dirty_eq = true;
        }
    }

    fn sync_bus_globals(&self) {
        let bus = shared_bus();
        bus.global_genre
            .store(GenrePreset::from_norm(self.params[16]) as u8, Ordering::Relaxed);
        bus.auto_mix_on
            .store(u8::from(self.params[17] >= 0.5), Ordering::Relaxed);
        bus.auto_master_on
            .store(u8::from(self.params[18] >= 0.5), Ordering::Relaxed);
        store_f32(&bus.vocal_priority_bits, self.params[19]);
        store_f32(&bus.global_sc_depth_bits, self.params[20]);
        for i in 0..BUS_SLOTS {
            let trim_db = (self.params[i] - 0.5) * 24.0;
            store_f32(&bus.slots[i].remote_trim_db_bits, trim_db);
            store_f32(&bus.slots[i].remote_punch_bits, self.params[8 + i]);
        }
    }

    fn refresh_eq(&mut self) {
        let auto_m = if self.params[18] >= 0.5 { 1.0 } else { 0.0 };
        let low_db = (self.params[22] - 0.5) * 12.0 + auto_m * 1.2;
        let mid_db = (self.params[23] - 0.5) * 10.0 + auto_m * 0.8;
        let air_db = (self.params[24] - 0.5) * 14.0 + auto_m * 1.8;
        self.eq_low.set_low_shelf(self.sample_rate, 95.0, low_db.clamp(-10.0, 10.0));
        self.eq_mid.set_peak(self.sample_rate, 2600.0, 0.9, mid_db.clamp(-10.0, 10.0));
        self.eq_air.set_high_shelf(self.sample_rate, 11000.0, air_db.clamp(-10.0, 12.0));
        self.dirty_eq = false;
    }

    pub fn process_block(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if n == 0 {
            return;
        }
        if self.dirty_eq {
            self.refresh_eq();
        }
        let auto_m = self.params[18] >= 0.5;
        let ott_amt = self.params[21] * if auto_m { 1.0 } else { 0.5 };
        let tape = self.params[25];
        let width = self.params[26] * 2.0;
        let sub_hz = 40.0 + self.params[27] * 160.0;
        let clip_amt = self.params[28];
        let ceiling = db_to_lin(-6.0 + self.params[29] * 5.9);
        let master_gain = db_to_lin((self.params[30] - 0.5) * 24.0 + if auto_m { 1.5 } else { 0.0 });

        let c_lo = 1.0 - (-2.0 * PI * 180.0 / self.sample_rate).exp();
        let c_hi = 1.0 - (-2.0 * PI * 3200.0 / self.sample_rate).exp();
        let c_sub = 1.0 - (-2.0 * PI * sub_hz / self.sample_rate).exp();
        let mut max_pre_clip_pk = 0.0f32;

        for i in 0..n {
            let mut l = in_l[i];
            let mut r = in_r[i];

            // 1. 3-Band OTT Multiband Glue (upward + downward punch)
            if ott_amt > 0.01 {
                self.lp_low_l += c_lo * (l - self.lp_low_l);
                self.lp_low_r += c_lo * (r - self.lp_low_r);
                self.lp_hi_l += c_hi * (l - self.lp_hi_l);
                self.lp_hi_r += c_hi * (r - self.lp_hi_r);

                let lo_l = self.lp_low_l;
                let lo_r = self.lp_low_r;
                let mi_l = self.lp_hi_l - lo_l;
                let mi_r = self.lp_hi_r - lo_r;
                let hi_l = l - self.lp_hi_l;
                let hi_r = r - self.lp_hi_r;

                self.env_low = 0.992 * self.env_low + 0.008 * lo_l.abs().max(lo_r.abs());
                self.env_mid = 0.990 * self.env_mid + 0.008 * mi_l.abs().max(mi_r.abs());
                self.env_hi = 0.988 * self.env_hi + 0.012 * hi_l.abs().max(hi_r.abs());

                let g_lo = (0.28 / (self.env_low + 0.14)).clamp(0.65, 1.85);
                let g_mi = (0.26 / (self.env_mid + 0.14)).clamp(0.65, 1.85);
                let g_hi = (0.22 / (self.env_hi + 0.12)).clamp(0.65, 1.95);

                let wet_l = lo_l * g_lo + mi_l * g_mi + hi_l * g_hi;
                let wet_r = lo_r * g_lo + mi_r * g_mi + hi_r * g_hi;
                l = l * (1.0 - ott_amt) + wet_l * ott_amt;
                r = r * (1.0 - ott_amt) + wet_r * ott_amt;
            }

            // 2. Master Tone EQ + Air Exciter
            (l, r) = self.eq_low.process(l, r);
            (l, r) = self.eq_mid.process(l, r);
            (l, r) = self.eq_air.process(l, r);

            // 3. Tape Warmth
            if tape > 0.01 {
                let d = 1.0 + tape * 2.2;
                l = fast_tanh(l * d) / d.powf(0.65);
                r = fast_tanh(r * d) / d.powf(0.65);
            }

            // 4. Sub-Mono + Stereo Width with Mono-Sum Loudness Compensation
            self.sub_lp_l += c_sub * (l - self.sub_lp_l);
            self.sub_lp_r += c_sub * (r - self.sub_lp_r);
            let sub_m = 0.5 * (self.sub_lp_l + self.sub_lp_r);
            let hi_l = l - self.sub_lp_l;
            let hi_r = r - self.sub_lp_r;
            let mid = 0.5 * (hi_l + hi_r);
            let side = 0.5 * (hi_l - hi_r) * width;
            let mono_comp = 1.0 - (1.0 - width.min(1.0)) * 0.28;
            l = (sub_m + mid + side) * mono_comp;
            r = (sub_m + mid - side) * mono_comp;

            // 5. Master Gain + Soft Clipper + Brickwall Ceiling Limiter
            l *= master_gain;
            r *= master_gain;
            let pre_pk = l.abs().max(r.abs());
            if pre_pk > max_pre_clip_pk {
                max_pre_clip_pk = pre_pk;
            }
            if clip_amt > 0.01 {
                let d = 1.0 + clip_amt * 1.8;
                l = fast_tanh(l * d);
                r = fast_tanh(r * d);
            }
            let pk = l.abs().max(r.abs());
            if pk > self.lim_env {
                self.lim_env = pk;
            } else {
                self.lim_env = 0.9985 * self.lim_env + 0.0015 * pk;
            }
            if self.lim_env > ceiling {
                let g = ceiling / self.lim_env;
                l *= g;
                r *= g;
            }

            out_l[i] = if l.is_finite() { l.clamp(-ceiling, ceiling) } else { 0.0 };
            out_r[i] = if r.is_finite() { r.clamp(-ceiling, ceiling) } else { 0.0 };
        }

        // Master Headroom Guard: if pre-clipper mix exceeds ceiling by > +3 dB,
        // smoothly back off Auto-Mix Follow tracks via NatokeioBus (-0..-4.5 dB).
        let bus = shared_bus();
        let prev_trim = load_f32(&bus.master_headroom_trim_db_bits).clamp(-4.5, 0.0);
        let over_db = lin_to_db((max_pre_clip_pk / ceiling.max(0.1)).max(1.0));
        let target_trim = if over_db > 3.0 {
            (-((over_db - 3.0) * 0.6)).clamp(-4.5, 0.0)
        } else {
            0.0
        };
        let coeff = if target_trim < prev_trim { 0.15 } else { 0.02 };
        store_f32(
            &bus.master_headroom_trim_db_bits,
            prev_trim + coeff * (target_trim - prev_trim),
        );
    }
}
