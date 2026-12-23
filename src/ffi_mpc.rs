use crate::dsp_simd::{DspParamUpdate, SimdDspEngine};
use crate::groove_matcher::match_bass_to_index;
use crate::vocal_dynamics::{VocalDynamics, VocalParamUpdate};
use crate::vocal_fx_strip::{DelayDivision, FxStripParamUpdate, VocalFxStrip};
use crate::vocal_rec_arm::VocalRecArm;
use crate::xpm_export::{generate_matched_kit_xpm, write_xpm_file};
use rtrb::Producer;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::slice;

/// Opaque C-ABI handle for Akai MPC 3.10.1 Developer `.so` dynamic loading.
/// Combines bass SIMD engine + RT Vocal Compressor/Limiter + One-Button 3-Band EQ & Echo/Delay Strip + Vocal Rec Arm.
pub struct MpcForgeHandle {
    engine: SimdDspEngine,
    param_tx: Producer<DspParamUpdate>,
    vocal: VocalDynamics,
    vocal_tx: Producer<VocalParamUpdate>,
    fx_strip: VocalFxStrip,
    fx_tx: Producer<FxStripParamUpdate>,
    fx_enabled_shadow: bool,
    rec_arm: VocalRecArm,
}

/// Initializes a zero-alloc RT `MpcForgeHandle` instance.
/// Returns NULL on invalid arguments (`sample_rate == 0` or `max_block_size == 0`).
#[no_mangle]
pub extern "C" fn mpc_forge_init(sample_rate: u32, max_block_size: u32) -> *mut MpcForgeHandle {
    if sample_rate == 0 || max_block_size == 0 {
        return std::ptr::null_mut();
    }
    let (engine, param_tx) = SimdDspEngine::new(sample_rate, max_block_size as usize);
    let (vocal, vocal_tx) = VocalDynamics::new(sample_rate);
    let (fx_strip, fx_tx) = VocalFxStrip::new(sample_rate);
    let rec_arm = VocalRecArm::new(sample_rate, PathBuf::from("/tmp/natokeio_mpc_takes"));
    Box::into_raw(Box::new(MpcForgeHandle {
        engine,
        param_tx,
        vocal,
        vocal_tx,
        fx_strip,
        fx_tx,
        fx_enabled_shadow: true,
        rec_arm,
    }))
}

/// One-Button Vocal Capture Toggle (`Idle` -> `ArmedWaitBar1` -> `AutoTrimAndExport` -> `Idle`).
/// Returns current state ID (`0=Idle`, `1=ArmedWaitBar1`, `2=Recording`, `3=AutoTrimAndExport`), or `-1` on null handle.
///
/// # Safety
/// `handle` must be a valid pointer returned by `mpc_forge_init`.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_toggle_vocal_rec(handle: *mut MpcForgeHandle) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    h.rec_arm.toggle() as i32
}

/// Releases an `MpcForgeHandle` allocated by `mpc_forge_init`.
///
/// # Safety
/// `handle` must be either NULL or a valid pointer returned by `mpc_forge_init`.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_destroy(handle: *mut MpcForgeHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// One-Button click-free 10 ms smoothed toggle for the EQ + Echo/Delay FX Strip.
/// Returns `1` if now enabled, `0` if bypassed, `-1` on null handle.
///
/// # Safety
/// `handle` must be a valid pointer returned by `mpc_forge_init`.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_toggle_fx_strip(handle: *mut MpcForgeHandle) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    h.fx_enabled_shadow = !h.fx_enabled_shadow;
    let _ = h
        .fx_tx
        .push(FxStripParamUpdate::ToggleEnabled(h.fx_enabled_shadow));
    if h.fx_enabled_shadow { 1 } else { 0 }
}

/// Lock-free Q-Link / MIDI CC parameter setter (RT-safe via `rtrb` SPSC ring buffers).
/// - Bass/Master DSP:
///   * `0`: `tanh_drive` (`0.0..=1.0`)
///   * `1`: `sub_mono_enable` (`> 0.5`)
///   * `2`: `sub_mono_hz` (`30.0..=300.0`)
///   * `3`: `output_gain` (`0.0..=2.0`)
/// - Vocal Dynamics Q-Links:
///   * `10`: `vocal_thresh` (`-60.0..=0.0 dBFS`)
///   * `11`: `vocal_ratio` (`1.0..=20.0`)
///   * `12`: `vocal_makeup` (`-12.0..=24.0 dB`)
///   * `13`: `vocal_ceiling` (`-12.0..=0.0 dBFS`)
/// - One-Button FX Strip Q-Links / MIDI CC:
///   * `20`: `fx_low_db` (`-12.0..=+12.0 dB`, 100 Hz Low-Shelf)
///   * `21`: `fx_mid_db` (`-12.0..=+12.0 dB`, 1.8 kHz Peaking Q=1.1)
///   * `22`: `fx_high_db` (`-12.0..=+12.0 dB`, 8.5 kHz High-Shelf)
///   * `23`: `fx_echo_feedback` (`0.0..=0.75`)
///   * `24`: `fx_delay_mix` (`0.0..=0.50`)
///   * `25`: `fx_delay_div` (`0=1/8, 1=1/8D, 2=1/4, 3=Slapback 95ms`)
///   * `26`: `fx_bpm` (`40.0..=240.0`)
///   * `27`: `fx_rumble_hpf` (`> 0.5` enables 75 Hz HPF)
///
/// # Safety
/// `handle` must be a valid pointer returned by `mpc_forge_init`.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_set_param(
    handle: *mut MpcForgeHandle,
    param_id: u32,
    value: f32,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    match param_id {
        0 => h.param_tx.push(DspParamUpdate::Drive(value)).map_or(-3, |_| 0),
        1 => h
            .param_tx
            .push(DspParamUpdate::SubMonoEnable(value > 0.5))
            .map_or(-3, |_| 0),
        2 => h
            .param_tx
            .push(DspParamUpdate::SubMonoHz(value))
            .map_or(-3, |_| 0),
        3 => h
            .param_tx
            .push(DspParamUpdate::OutputGain(value))
            .map_or(-3, |_| 0),
        10 => h
            .vocal_tx
            .push(VocalParamUpdate::ThresholdDb(value))
            .map_or(-3, |_| 0),
        11 => h
            .vocal_tx
            .push(VocalParamUpdate::Ratio(value))
            .map_or(-3, |_| 0),
        12 => h
            .vocal_tx
            .push(VocalParamUpdate::MakeupDb(value))
            .map_or(-3, |_| 0),
        13 => h
            .vocal_tx
            .push(VocalParamUpdate::LimiterCeilingDb(value))
            .map_or(-3, |_| 0),
        20 => h
            .fx_tx
            .push(FxStripParamUpdate::LowDb(value))
            .map_or(-3, |_| 0),
        21 => h
            .fx_tx
            .push(FxStripParamUpdate::MidDb(value))
            .map_or(-3, |_| 0),
        22 => h
            .fx_tx
            .push(FxStripParamUpdate::HighDb(value))
            .map_or(-3, |_| 0),
        23 => h
            .fx_tx
            .push(FxStripParamUpdate::EchoFeedback(value))
            .map_or(-3, |_| 0),
        24 => h
            .fx_tx
            .push(FxStripParamUpdate::DelayMix(value))
            .map_or(-3, |_| 0),
        25 => h
            .fx_tx
            .push(FxStripParamUpdate::DelayDiv(DelayDivision::from_u8(
                value.round().clamp(0.0, 3.0) as u8,
            )))
            .map_or(-3, |_| 0),
        26 => h
            .fx_tx
            .push(FxStripParamUpdate::Bpm(value))
            .map_or(-3, |_| 0),
        27 => h
            .fx_tx
            .push(FxStripParamUpdate::RumbleHpfEnable(value > 0.5))
            .map_or(-3, |_| 0),
        _ => -2,
    }
}

/// Zero-allocation RT stereo bass/master DSP block callback.
///
/// # Safety
/// `handle`, `left`, and `right` must be valid non-null pointers for `num_frames` elements.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_process(
    handle: *mut MpcForgeHandle,
    left: *mut f32,
    right: *mut f32,
    num_frames: u32,
) -> f32 {
    let Some(h) = handle.as_mut() else {
        return 0.0;
    };
    if left.is_null() || right.is_null() || num_frames == 0 {
        return 0.0;
    }
    let n = num_frames as usize;
    let l_slice = slice::from_raw_parts_mut(left, n);
    let r_slice = slice::from_raw_parts_mut(right, n);
    h.engine.process_block(l_slice, r_slice).phase_correlation
}

/// Zero-allocation RT stereo vocal compressor + brickwall volume limiter block callback.
///
/// # Safety
/// `handle`, `left`, and `right` must be valid non-null pointers for `num_frames` elements.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_vocal_process(
    handle: *mut MpcForgeHandle,
    left: *mut f32,
    right: *mut f32,
    num_frames: u32,
) -> f32 {
    let Some(h) = handle.as_mut() else {
        return 0.0;
    };
    if left.is_null() || right.is_null() || num_frames == 0 {
        return 0.0;
    }
    let n = num_frames as usize;
    let l_slice = slice::from_raw_parts_mut(left, n);
    let r_slice = slice::from_raw_parts_mut(right, n);
    h.vocal.process_block(l_slice, r_slice)
}

/// Zero-allocation RT One-Button 3-Band EQ + BPM-Synced Echo/Delay Strip block callback.
///
/// # Safety
/// `handle`, `left`, and `right` must be valid non-null pointers for `num_frames` elements.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_fx_process(
    handle: *mut MpcForgeHandle,
    left: *mut f32,
    right: *mut f32,
    num_frames: u32,
) -> i32 {
    let Some(h) = handle.as_mut() else {
        return -1;
    };
    if left.is_null() || right.is_null() || num_frames == 0 {
        return -1;
    }
    let n = num_frames as usize;
    let l_slice = slice::from_raw_parts_mut(left, n);
    let r_slice = slice::from_raw_parts_mut(right, n);
    h.fx_strip.process_block(l_slice, r_slice);
    0
}

/// Offline C-ABI entrypoint for automatic bass-to-kit matching and `.xpm` generation.
///
/// # Safety
/// `bass_wav_path`, `index_bin_path`, and `out_xpm_path` must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn mpc_forge_match_bass(
    bass_wav_path: *const c_char,
    index_bin_path: *const c_char,
    out_xpm_path: *const c_char,
) -> i32 {
    if bass_wav_path.is_null() || index_bin_path.is_null() || out_xpm_path.is_null() {
        return -1;
    }
    let Ok(bass_str) = CStr::from_ptr(bass_wav_path).to_str() else {
        return -1;
    };
    let Ok(index_str) = CStr::from_ptr(index_bin_path).to_str() else {
        return -1;
    };
    let Ok(out_str) = CStr::from_ptr(out_xpm_path).to_str() else {
        return -1;
    };

    let out_path = Path::new(out_str);
    let prog_name = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("NATOKEIO_MATCHED_KIT");

    match match_bass_to_index(Path::new(bass_str), Path::new(index_str)) {
        Ok(kit) => {
            let xml = generate_matched_kit_xpm(prog_name, &kit);
            match write_xpm_file(out_path, &xml) {
                Ok(()) => 0,
                Err(_) => -2,
            }
        }
        Err(_) => -2,
    }
}
