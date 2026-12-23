//! Natokeio Master Console — Dedicated Akai MPC 3.x Standalone VST 2.4 Master Effect (`NTKM`).
//! 32 parameters (2 × 16 Q-Link tabs) + 8 Genre Master Presets:
//! - Tab 1 (`Q1–Q16`): Remote 8-slot Track Trim & Punch/Glue control across all active `Natokeio Track Strip` instances
//!   with live OLED status (`1:KICK [TRIG]`, `2:BASS [SC#1]`, etc.).
//! - Tab 2 (`Q17–Q32`): Genre Preset, Auto-Mix ON, Auto-Master ON, Vocal Priority, Global SC Depth,
//!   OTT 3-Band Glue, Low/Mid/Air, Tape Warmth, Stereo Width, Sub-Mono, Soft Clipper & Brickwall Limiter.

use natokeio_mpc_forge::natokeio_bus::{shared_bus, GenrePreset, TrackRole};
use natokeio_mpc_forge::suite_dsp::MasterConsoleEngine;
use natokeio_mpc_forge::vst2_mpc_abi::{
    AEffect, AudioMasterCallback, EFF_CAN_DO, EFF_CLOSE, EFF_GET_EFFECT_NAME,
    EFF_GET_PARAM_DISPLAY, EFF_GET_PARAM_LABEL, EFF_GET_PARAM_NAME, EFF_GET_PLUG_CATEGORY,
    EFF_GET_PRODUCT_STRING, EFF_GET_VENDOR_STRING, EFF_MAINS_CHANGED, EFF_OPEN,
    EFF_SET_BLOCK_SIZE, EFF_SET_SAMPLE_RATE, K_EFFECT_MAGIC, K_PLUG_CATEG_EFFECT,
};
use std::ffi::c_void;
use std::os::raw::c_char;
use std::ptr;
use std::slice;
use std::sync::atomic::Ordering;

const UNIQUE_ID_NTKM: i32 = 0x4E54_4B4D; // "NTKM"
const NUM_PARAMS: i32 = 32;
const NUM_PROGRAMS: i32 = 8;

const EFF_SET_PROGRAM: i32 = 2;
const EFF_GET_PROGRAM: i32 = 3;
const EFF_GET_PROGRAM_NAME: i32 = 5;
const EFF_GET_PROGRAM_NAME_INDEXED: i32 = 29;
const EFF_FLAGS_CAN_REPLACING: i32 = 1 << 4;

const PARAM_NAMES: [&str; 32] = [
    // Tab 1: Q1..Q16 — 8-Track Remote Console
    "Slot 1 Trim",
    "Slot 2 Trim",
    "Slot 3 Trim",
    "Slot 4 Trim",
    "Slot 5 Trim",
    "Slot 6 Trim",
    "Slot 7 Trim",
    "Slot 8 Trim",
    "Slot 1 Punch",
    "Slot 2 Punch",
    "Slot 3 Punch",
    "Slot 4 Punch",
    "Slot 5 Punch",
    "Slot 6 Punch",
    "Slot 7 Punch",
    "Slot 8 Punch",
    // Tab 2: Q17..Q32 — Auto-Mix, Auto-Master & Mastering Chain
    "Genre Preset",
    "Auto-Mix ON",
    "Auto-Master",
    "Vocal Prio",
    "Global SC",
    "OTT Punch",
    "Low Glue",
    "Mid Clarity",
    "Air Exciter",
    "Tape Warmth",
    "Stereo Width",
    "Sub-Mono Hz",
    "Soft Clipper",
    "Lim Ceiling",
    "Master Gain",
    "Bus Active",
];

struct PluginInstance {
    engine: MasterConsoleEngine,
    current_program: i32,
}

unsafe fn copy_cstr(dst: *mut c_void, text: &str, max_len: usize) {
    if dst.is_null() || max_len == 0 {
        return;
    }
    let out = slice::from_raw_parts_mut(dst as *mut u8, max_len);
    let bytes = text.as_bytes();
    let n = bytes.len().min(max_len - 1);
    out[..n].copy_from_slice(&bytes[..n]);
    out[n] = 0;
}

unsafe extern "C" fn dispatcher(
    effect: *mut AEffect,
    opcode: i32,
    index: i32,
    value: isize,
    ptr_arg: *mut c_void,
    opt: f32,
) -> isize {
    if effect.is_null() {
        return 0;
    }
    let inst = &mut *((*effect).object as *mut PluginInstance);
    match opcode {
        EFF_OPEN => 1,
        EFF_CLOSE => {
            let _ = Box::from_raw((*effect).object as *mut PluginInstance);
            let _ = Box::from_raw(effect);
            1
        }
        EFF_SET_PROGRAM => {
            let p = (value as i32).clamp(0, NUM_PROGRAMS - 1);
            inst.current_program = p;
            inst.engine.apply_genre_preset(GenrePreset::from_u8(p as u8));
            1
        }
        EFF_GET_PROGRAM => inst.current_program as isize,
        EFF_GET_PROGRAM_NAME => {
            copy_cstr(ptr_arg, GenrePreset::from_u8(inst.current_program as u8).name(), 24);
            1
        }
        EFF_GET_PROGRAM_NAME_INDEXED => {
            if (0..NUM_PROGRAMS).contains(&index) {
                copy_cstr(ptr_arg, GenrePreset::from_u8(index as u8).name(), 24);
                1
            } else {
                0
            }
        }
        EFF_GET_PARAM_NAME => {
            if let Some(name) = PARAM_NAMES.get(index as usize) {
                copy_cstr(ptr_arg, name, 24);
            }
            1
        }
        EFF_GET_PARAM_LABEL => {
            let lbl = match index {
                0..=7 | 29 | 30 => "dB",
                27 => "Hz",
                _ => "",
            };
            copy_cstr(ptr_arg, lbl, 16);
            1
        }
        EFF_GET_PARAM_DISPLAY => {
            let i = index as usize;
            if i < 32 {
                let v = inst.engine.params[i];
                let bus = shared_bus();
                let s = match i {
                    0..=7 => {
                        let slot = &bus.slots[i];
                        let db = (v - 0.5) * 24.0;
                        if slot.active.load(Ordering::Relaxed) != 0 {
                            let role = TrackRole::from_u8(slot.effective_role.load(Ordering::Relaxed));
                            let sc = slot.sc_source_slot.load(Ordering::Relaxed);
                            if sc > 0 {
                                format!("{}[SC#{}]{:+.0}", role.short_name(), sc, db)
                            } else if role.is_trigger_source() {
                                format!("{}[TRG]{:+.0}", role.short_name(), db)
                            } else {
                                format!("{} {:+.1}", role.short_name(), db)
                            }
                        } else {
                            format!("--- {:+.1}", db)
                        }
                    }
                    8..=15 => {
                        let idx = i - 8;
                        let pct = (v - 0.5) * 200.0;
                        if bus.slots[idx].active.load(Ordering::Relaxed) != 0 {
                            format!("{:+.0}%", pct)
                        } else {
                            "IDLE".to_string()
                        }
                    }
                    16 => GenrePreset::from_norm(v).name().to_string(),
                    17 | 18 => if v >= 0.5 { "ON".to_string() } else { "OFF".to_string() },
                    26 => format!("{:.0}%", v * 200.0),
                    27 => format!("{:.0}", 40.0 + v * 160.0),
                    29 => format!("{:.1}", -6.0 + v * 5.9),
                    30 => format!("{:+.1}", (v - 0.5) * 24.0),
                    31 => {
                        let (act, sc) = bus.active_count_and_sc();
                        format!("{} TRK|SC:{}", act, sc)
                    }
                    _ => format!("{:.0}%", v * 100.0),
                };
                copy_cstr(ptr_arg, &s, 24);
            }
            1
        }
        EFF_SET_SAMPLE_RATE => {
            inst.engine.set_sample_rate(opt);
            1
        }
        EFF_SET_BLOCK_SIZE | EFF_MAINS_CHANGED => 1,
        EFF_GET_PLUG_CATEGORY => K_PLUG_CATEG_EFFECT as isize,
        EFF_GET_EFFECT_NAME => {
            copy_cstr(ptr_arg, "Natokeio Master Console", 32);
            1
        }
        EFF_GET_VENDOR_STRING => {
            copy_cstr(ptr_arg, "Natokeio Audio", 64);
            1
        }
        EFF_GET_PRODUCT_STRING => {
            copy_cstr(ptr_arg, "Natokeio Master Console v2.0", 64);
            1
        }
        EFF_CAN_DO => {
            if !ptr_arg.is_null() {
                let s = std::ffi::CStr::from_ptr(ptr_arg as *const c_char)
                    .to_string_lossy();
                if s == "receiveVstEvents" || s == "receiveVstMidiEvent" {
                    return 1;
                }
            }
            0
        }
        _ => 0,
    }
}

unsafe extern "C" fn set_parameter(effect: *mut AEffect, index: i32, value: f32) {
    if !effect.is_null() && index >= 0 {
        let inst = &mut *((*effect).object as *mut PluginInstance);
        inst.engine.set_param(index as usize, value);
    }
}

unsafe extern "C" fn get_parameter(effect: *mut AEffect, index: i32) -> f32 {
    if effect.is_null() || index < 0 || index >= NUM_PARAMS {
        return 0.0;
    }
    let inst = &*((*effect).object as *const PluginInstance);
    inst.engine.params[index as usize]
}

unsafe extern "C" fn process_replacing(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
) {
    if effect.is_null() || inputs.is_null() || outputs.is_null() || sample_frames <= 0 {
        return;
    }
    let n = sample_frames as usize;
    let in_l = slice::from_raw_parts(*inputs.add(0), n);
    let in_r = slice::from_raw_parts(*inputs.add(1), n);
    let out_l = slice::from_raw_parts_mut(*outputs.add(0), n);
    let out_r = slice::from_raw_parts_mut(*outputs.add(1), n);
    let inst = &mut *((*effect).object as *mut PluginInstance);
    inst.engine.process_block(in_l, in_r, out_l, out_r);
}

#[no_mangle]
pub unsafe extern "C" fn VSTPluginMain(_audio_master: AudioMasterCallback) -> *mut AEffect {
    let inst = Box::new(PluginInstance {
        engine: MasterConsoleEngine::new(44100.0),
        current_program: 0,
    });
    let eff = Box::new(AEffect {
        magic: K_EFFECT_MAGIC,
        dispatcher,
        process: process_replacing,
        set_parameter,
        get_parameter,
        num_programs: NUM_PROGRAMS,
        num_params: NUM_PARAMS,
        num_inputs: 2,
        num_outputs: 2,
        flags: EFF_FLAGS_CAN_REPLACING,
        reserved1: 0,
        reserved2: 0,
        initial_delay: 0,
        real_qualities: 0,
        off_qualities: 0,
        io_ratio: 1.0,
        object: Box::into_raw(inst) as *mut c_void,
        user: ptr::null_mut(),
        unique_id: UNIQUE_ID_NTKM,
        version: 2000,
        process_replacing,
        process_double_replacing: None,
        future: [0u8; 56],
    });
    Box::into_raw(eff)
}
