//! Lock-free cross-plugin 8-slot shared audio/control bus (`NatokeioBus`)
//! backed by a 4 KiB `MAP_SHARED` file (`/tmp/natokeio_mpc_bus_v2.shm`).
//!
//! Enables zero-latency cross-track Auto-Sidechain, Spectral Role Auto-Detection,
//! Global Genre Presets, Auto-Mix, Vocal Priority, and Master Console remote control
//! across separate `.so` VST2 plugin instances inside `/usr/bin/MPC`.

use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::raw::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::OnceLock;

pub const BUS_SLOTS: usize = 8;
pub const BUS_MAGIC: u32 = 0x4E54_4B33; // "NTK3" (v2.1 with 3-band clash + headroom guard)
const BUS_SHM_PATH: &str = "/tmp/natokeio_mpc_bus_v2.shm";

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrackRole {
    Auto = 0,
    Kick = 1,
    Bass808 = 2,
    Drums = 3,
    Piano = 4,
    StringsPad = 5,
    Vocal = 6,
    SynthLead = 7,
    FxPerc = 8,
}

impl TrackRole {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Kick,
            2 => Self::Bass808,
            3 => Self::Drums,
            4 => Self::Piano,
            5 => Self::StringsPad,
            6 => Self::Vocal,
            7 => Self::SynthLead,
            8 => Self::FxPerc,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 8.0 + 0.5) as u8;
        Self::from_u8(idx)
    }

    #[inline]
    pub fn short_name(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Kick => "KICK",
            Self::Bass808 => "808/BASS",
            Self::Drums => "DRUMS",
            Self::Piano => "PIANO",
            Self::StringsPad => "STRINGS",
            Self::Vocal => "VOCAL",
            Self::SynthLead => "LEAD",
            Self::FxPerc => "FX/PERC",
        }
    }

    #[inline]
    pub fn is_trigger_source(self) -> bool {
        matches!(self, Self::Kick | Self::Vocal | Self::Drums)
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GenrePreset {
    BoomBap = 0,
    Trap808 = 1,
    HouseTechno = 2,
    DnBBreaks = 3,
    PopRnBVocal = 4,
    LoFiChill = 5,
    RockPunk = 6,
    ClubMaster = 7,
}

impl GenrePreset {
    pub const COUNT: usize = 8;

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Trap808,
            2 => Self::HouseTechno,
            3 => Self::DnBBreaks,
            4 => Self::PopRnBVocal,
            5 => Self::LoFiChill,
            6 => Self::RockPunk,
            7 => Self::ClubMaster,
            _ => Self::BoomBap,
        }
    }

    #[inline]
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 7.0 + 0.5) as u8;
        Self::from_u8(idx)
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::BoomBap => "Boom Bap MPC",
            Self::Trap808 => "Trap / 808",
            Self::HouseTechno => "House/Techno",
            Self::DnBBreaks => "DnB / Breaks",
            Self::PopRnBVocal => "Pop/R&B Voc",
            Self::LoFiChill => "Lo-Fi Chill",
            Self::RockPunk => "Rock / Punk",
            Self::ClubMaster => "Club Master",
        }
    }
}

#[repr(C)]
pub struct BusSlot {
    pub active: AtomicU8,
    pub effective_role: AtomicU8,
    pub sc_source_slot: AtomicU8, // 0 = none, 1..8 = slot index+1
    pub _pad: AtomicU8,
    pub envelope_bits: AtomicU32,       // f32 linear peak/RMS envelope (0..2)
    pub gain_reduction_bits: AtomicU32, // f32 dB (<= 0.0)
    pub remote_trim_db_bits: AtomicU32, // f32 dB (-12..+12) from Master Console
    pub remote_punch_bits: AtomicU32,   // f32 (0..1, 0.5=neutral) from Master Console
    pub band_sub_bits: AtomicU32,       // f32 <130 Hz RMS
    pub band_mid_bits: AtomicU32,       // f32 130..2400 Hz RMS
    pub band_high_bits: AtomicU32,      // f32 >2400 Hz RMS
    pub heartbeat: AtomicU32,
}

#[repr(C)]
pub struct NatokeioSharedBus {
    pub magic: AtomicU32,
    pub global_genre: AtomicU8,
    pub auto_mix_on: AtomicU8,
    pub auto_master_on: AtomicU8,
    pub _pad: AtomicU8,
    pub vocal_priority_bits: AtomicU32,        // f32 0..1
    pub global_sc_depth_bits: AtomicU32,       // f32 0..1
    pub master_headroom_trim_db_bits: AtomicU32, // f32 <= 0.0 dB auto-headroom guard
    pub slots: [BusSlot; BUS_SLOTS],
}

#[inline]
pub fn load_f32(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Ordering::Relaxed))
}

#[inline]
pub fn store_f32(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Ordering::Relaxed);
}

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
}

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;

static BUS_PTR: OnceLock<usize> = OnceLock::new();

/// Returns a `'static` reference to the process-shared (and cross-`.so` shared)
/// `NatokeioSharedBus`. Falls back to a leaked heap bus if `/tmp` is unavailable.
pub fn shared_bus() -> &'static NatokeioSharedBus {
    let addr = *BUS_PTR.get_or_init(|| {
        let map_size = 4096usize;
        if let Ok(file) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(BUS_SHM_PATH)
        {
            if file.set_len(map_size as u64).is_ok() {
                let p = unsafe {
                    mmap(
                        ptr::null_mut(),
                        map_size,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if !p.is_null() && (p as usize) != usize::MAX {
                    let bus = unsafe { &*(p as *const NatokeioSharedBus) };
                    if bus.magic.load(Ordering::Acquire) != BUS_MAGIC {
                        init_bus(bus);
                    }
                    return p as usize;
                }
            }
        }
        // Fallback: in-process heap allocation
        let boxed = Box::new(unsafe { std::mem::zeroed::<NatokeioSharedBus>() });
        let ptr_raw = Box::into_raw(boxed);
        init_bus(unsafe { &*ptr_raw });
        ptr_raw as usize
    });
    unsafe { &*(addr as *const NatokeioSharedBus) }
}

fn init_bus(bus: &NatokeioSharedBus) {
    bus.global_genre.store(GenrePreset::BoomBap as u8, Ordering::Relaxed);
    bus.auto_mix_on.store(1, Ordering::Relaxed);
    bus.auto_master_on.store(1, Ordering::Relaxed);
    store_f32(&bus.vocal_priority_bits, 0.55);
    store_f32(&bus.global_sc_depth_bits, 0.50);
    store_f32(&bus.master_headroom_trim_db_bits, 0.0);
    for slot in &bus.slots {
        slot.active.store(0, Ordering::Relaxed);
        slot.effective_role.store(TrackRole::Auto as u8, Ordering::Relaxed);
        slot.sc_source_slot.store(0, Ordering::Relaxed);
        store_f32(&slot.envelope_bits, 0.0);
        store_f32(&slot.gain_reduction_bits, 0.0);
        store_f32(&slot.remote_trim_db_bits, 0.0);
        store_f32(&slot.remote_punch_bits, 0.5);
        store_f32(&slot.band_sub_bits, 0.0);
        store_f32(&slot.band_mid_bits, 0.0);
        store_f32(&slot.band_high_bits, 0.0);
        slot.heartbeat.store(0, Ordering::Relaxed);
    }
    bus.magic.store(BUS_MAGIC, Ordering::Release);
}

impl NatokeioSharedBus {
    /// Claims the first inactive slot (0..7) or wraps around.
    pub fn claim_free_slot(&self) -> usize {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot
                .active
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return i;
            }
        }
        0
    }

    pub fn release_slot(&self, idx: usize) {
        if idx < BUS_SLOTS {
            self.slots[idx].active.store(0, Ordering::Release);
            store_f32(&self.slots[idx].envelope_bits, 0.0);
            store_f32(&self.slots[idx].gain_reduction_bits, 0.0);
        }
    }

    /// Resolves the best automatic sidechain source slot (0..7) for a given track role.
    /// Returns `Some((src_slot_idx, src_role))` or `None` if this role is a trigger source.
    pub fn resolve_auto_sidechain(&self, my_slot: usize, my_role: TrackRole) -> Option<(usize, TrackRole)> {
        if my_role.is_trigger_source() || my_role == TrackRole::Auto {
            return None;
        }
        let find_role = |target: TrackRole| -> Option<(usize, TrackRole)> {
            for i in 0..BUS_SLOTS {
                if i == my_slot {
                    continue;
                }
                if self.slots[i].active.load(Ordering::Relaxed) != 0 {
                    let r = TrackRole::from_u8(self.slots[i].effective_role.load(Ordering::Relaxed));
                    if r == target {
                        return Some((i, r));
                    }
                }
            }
            None
        };

        match my_role {
            TrackRole::Bass808 | TrackRole::FxPerc => {
                find_role(TrackRole::Kick).or_else(|| find_role(TrackRole::Drums))
            }
            TrackRole::Piano | TrackRole::SynthLead => {
                find_role(TrackRole::Vocal).or_else(|| find_role(TrackRole::Kick))
            }
            TrackRole::StringsPad => {
                find_role(TrackRole::Vocal)
                    .or_else(|| find_role(TrackRole::Kick))
                    .or_else(|| find_role(TrackRole::Drums))
            }
            _ => None,
        }
    }

    /// Finds any active Vocal slot (excluding `my_slot`) for Vocal Priority ducking.
    pub fn find_vocal_slot(&self, my_slot: usize) -> Option<usize> {
        for i in 0..BUS_SLOTS {
            if i == my_slot {
                continue;
            }
            if self.slots[i].active.load(Ordering::Relaxed) != 0
                && TrackRole::from_u8(self.slots[i].effective_role.load(Ordering::Relaxed))
                    == TrackRole::Vocal
            {
                return Some(i);
            }
        }
        None
    }

    pub fn active_count_and_sc(&self) -> (usize, usize) {
        let mut act = 0usize;
        let mut sc = 0usize;
        for s in &self.slots {
            if s.active.load(Ordering::Relaxed) != 0 {
                act += 1;
                if s.sc_source_slot.load(Ordering::Relaxed) != 0 {
                    sc += 1;
                }
            }
        }
        (act, sc)
    }

    /// Dynamic 3-Band Frequency Clash Guard:
    /// Computes linear attenuation `(sub_cut, mid_cut)` in `0.58..=1.0` when higher-priority
    /// active slots are occupying the same Sub (<130 Hz) or Mid (130..2400 Hz) band.
    pub fn compute_clash_attenuation(&self, my_slot: usize, my_role: TrackRole) -> (f32, f32) {
        let sub_prio = |r: TrackRole| -> u8 {
            match r {
                TrackRole::Kick => 4,
                TrackRole::Bass808 => 3,
                TrackRole::Drums => 2,
                _ => 1,
            }
        };
        let mid_prio = |r: TrackRole| -> u8 {
            match r {
                TrackRole::Vocal => 4,
                TrackRole::Kick | TrackRole::Drums => 3,
                TrackRole::SynthLead | TrackRole::Piano => 2,
                _ => 1,
            }
        };
        let my_sp = sub_prio(my_role);
        let my_mp = mid_prio(my_role);
        let mut rival_sub = 0.0f32;
        let mut rival_mid = 0.0f32;

        for (i, s) in self.slots.iter().enumerate() {
            if i == my_slot || s.active.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let r = TrackRole::from_u8(s.effective_role.load(Ordering::Relaxed));
            if sub_prio(r) > my_sp {
                rival_sub += load_f32(&s.band_sub_bits);
            }
            if mid_prio(r) > my_mp {
                rival_mid += load_f32(&s.band_mid_bits);
            }
        }
        let sub_cut = if rival_sub > 0.05 {
            (1.0 - (rival_sub - 0.05) * 1.1).clamp(0.58, 1.0)
        } else {
            1.0
        };
        let mid_cut = if rival_mid > 0.06 {
            (1.0 - (rival_mid - 0.06) * 0.9).clamp(0.65, 1.0)
        } else {
            1.0
        };
        (sub_cut, mid_cut)
    }
}

/// Real-time zero-allocation spectral & transient classifier (runs inside `process_replacing`).
/// Uses 3 cheap 1-pole crossover bands (Sub <130 Hz, Mid 130–2500 Hz, High >2500 Hz)
/// plus fast/slow envelope crest factor to classify audio into one of the 8 `TrackRole`s.
pub struct SpectralRoleClassifier {
    lp_sub: f32,
    lp_mid: f32,
    c_sub: f32,
    c_mid: f32,
    e_sub: f32,
    e_mid: f32,
    e_high: f32,
    env_fast: f32,
    env_slow: f32,
    detected: TrackRole,
    hold_blocks: u32,
}

impl SpectralRoleClassifier {
    pub fn new(sample_rate: f32) -> Self {
        let mut s = Self {
            lp_sub: 0.0,
            lp_mid: 0.0,
            c_sub: 0.0,
            c_mid: 0.0,
            e_sub: 1e-6,
            e_mid: 1e-6,
            e_high: 1e-6,
            env_fast: 1e-6,
            env_slow: 1e-6,
            detected: TrackRole::Piano,
            hold_blocks: 0,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.c_sub = 1.0 - (-2.0 * std::f32::consts::PI * 130.0 / sr).exp();
        self.c_mid = 1.0 - (-2.0 * std::f32::consts::PI * 2400.0 / sr).exp();
    }

    #[inline]
    pub fn detected_role(&self) -> TrackRole {
        self.detected
    }

    /// Returns smoothed `(sub_rms, mid_rms, high_rms)` for 3-band clash guard publication.
    #[inline]
    pub fn band_rms(&self) -> (f32, f32, f32) {
        (self.e_sub.sqrt(), self.e_mid.sqrt(), self.e_high.sqrt())
    }

    pub fn analyze_block(&mut self, in_l: &[f32], in_r: &[f32]) -> TrackRole {
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return self.detected;
        }
        let mut blk_sub = 0.0f32;
        let mut blk_mid = 0.0f32;
        let mut blk_high = 0.0f32;
        let mut blk_peak = 0.0f32;
        let mut blk_sum = 0.0f32;

        for i in 0..n {
            let x = 0.5 * (in_l[i] + in_r[i]);
            self.lp_sub += self.c_sub * (x - self.lp_sub);
            self.lp_mid += self.c_mid * (x - self.lp_mid);
            let sub = self.lp_sub;
            let mid = self.lp_mid - self.lp_sub;
            let high = x - self.lp_mid;

            blk_sub += sub * sub;
            blk_mid += mid * mid;
            blk_high += high * high;
            let ax = x.abs();
            if ax > blk_peak {
                blk_peak = ax;
            }
            blk_sum += ax;
        }

        let inv_n = 1.0 / n as f32;
        let mean_abs = blk_sum * inv_n;
        if mean_abs < 0.002 {
            // Silence: keep last classification stable
            return self.detected;
        }

        self.e_sub = 0.92 * self.e_sub + 0.08 * (blk_sub * inv_n);
        self.e_mid = 0.92 * self.e_mid + 0.08 * (blk_mid * inv_n);
        self.e_high = 0.92 * self.e_high + 0.08 * (blk_high * inv_n);
        self.env_fast = 0.70 * self.env_fast + 0.30 * blk_peak;
        self.env_slow = 0.97 * self.env_slow + 0.03 * mean_abs;

        let total = (self.e_sub + self.e_mid + self.e_high).max(1e-9);
        let r_sub = self.e_sub / total;
        let r_mid = self.e_mid / total;
        let r_high = self.e_high / total;
        let crest = self.env_fast / self.env_slow.max(1e-5);

        let candidate = if r_sub > 0.52 {
            if crest > 2.8 {
                TrackRole::Kick
            } else {
                TrackRole::Bass808
            }
        } else if r_high > 0.36 && crest > 2.6 {
            TrackRole::Drums
        } else if r_high > 0.48 {
            TrackRole::FxPerc
        } else if r_mid > 0.58 && crest < 1.85 {
            TrackRole::StringsPad
        } else if r_mid > 0.45 && r_high > 0.14 && crest < 2.6 {
            TrackRole::Vocal
        } else if crest > 2.35 {
            TrackRole::Piano
        } else {
            TrackRole::SynthLead
        };

        if candidate != self.detected {
            self.hold_blocks += 1;
            if self.hold_blocks >= 12 {
                self.detected = candidate;
                self.hold_blocks = 0;
            }
        } else {
            self.hold_blocks = 0;
        }
        self.detected
    }
}
