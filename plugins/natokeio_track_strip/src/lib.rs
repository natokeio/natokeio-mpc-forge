//! Natokeio Track Strip — Akai MPC 3.x Standalone VST 2.4 Effect Plugin (`NTKT`).
//! 32 parameters (2 × 16 Q-Link tabs) + 8 Genre Presets + Spectral Role Auto-Classifier
//! + Lock-Free Cross-Track Auto-Sidechain + Vocal Priority Ducking.

use natokeio_mpc_forge::natokeio_bus::{GenrePreset, TrackRole};
use natokeio_mpc_forge::suite_dsp::TrackStripEngine;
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

const UNIQUE_ID_NTKT: i32 = 0x4E54_4B54; // "NTKT"
const NUM_PARAMS: i32 = 32;
const NUM_PROGRAMS: i32 = 8;

const EFF_SET_PROGRAM: i32 = 2;
const EFF_GET_PROGRAM: i32 = 3;
const EFF_GET_PROGRAM_NAME: i32 = 5;
const EFF_GET_PROGRAM_NAME_INDEXED: i32 = 29;
const EFF_FLAGS_CAN_REPLACING: i32 = 1 << 4;

const PARAM_NAMES: [&str; 32] = [
    // Tab 1: Q1..Q16 — Track Sound & Auto-Role
    "Bus Slot",
    "Track Role",
    "Genre Style",
    "Instant Tone",
    "HPF Cutoff",
    "Low EQ",
    "Mid EQ",
    "High / Air",
    "Transient",
    "Sat / Drive",
    "12-Bit Crunch",
    "Stereo Width",
    "Space Delay",
    "De-Ess/Smth",
    "Output Trim",
    "AutoMix Flw",
    // Tab 2: Q17..Q32 — Compressor & Auto-Sidechain
    "Comp Thresh",
    "Comp Ratio",
    "Comp Attack",
    "Comp Rel",
    "Comp Makeup",
    "Comp Mix",
    "SC Source",
    "SC Depth",
    "SC Attack",
    "SC Release",
    "Vocal Duck",
    "Sub-Mono Hz",
    "Soft Clip",
    "Auto-Gain",
    "GR Meter",
    "Bus Status",
];

struct PluginInstance {
    engine: TrackStripEngine,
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
                4 | 27 => "Hz",
                5..=7 | 14 | 16 | 20 | 30 => "dB",
                18 | 19 | 24 | 25 => "ms",
                _ => "",
            };
            copy_cstr(ptr_arg, lbl, 16);
            1
        }
        EFF_GET_PARAM_DISPLAY => {
            let i = index as usize;
            if i < 32 {
                let v = inst.engine.params[i];
                let s = match i {
                    0 => format!("SLOT {}", inst.engine.slot_idx + 1),
                    1 => {
                        let u = TrackRole::from_norm(v);
                        if u == TrackRole::Auto {
                            format!("AUTO:{}", inst.engine.last_role.short_name())
                        } else {
                            u.short_name().to_string()
                        }
                    }
                    2 => GenrePreset::from_norm(v).name().to_string(),
                    4 => format!("{:.0}", 20.0 + v * 260.0),
                    5..=7 => format!("{:+.1}", (v - 0.5) * 24.0),
                    11 => format!("{:.0}%", v * 200.0),
                    14 => format!("{:+.1}", (v - 0.6) * 30.0),
                    15 | 29 => if v >= 0.5 { "ON".to_string() } else { "OFF".to_string() },
                    16 => format!("{:.1}", -40.0 + v * 40.0),
                    17 => format!("{:.1}:1", 1.0 + v * 15.0),
                    18 => format!("{:.1}", 0.5 + v * 80.0),
                    19 => format!("{:.0}", 20.0 + v * 480.0),
                    20 => format!("+{:.1}", v * 18.0),
                    22 => {
                        let m = (v * 9.0 + 0.5) as u8;
                        match m {
                            0 => {
                                if inst.engine.last_sc_src > 0 {
                                    format!("AUTO<-#{}", inst.engine.last_sc_src)
                                } else if inst.engine.last_role.is_trigger_source() {
                                    "TRIGGER".to_string()
                                } else {
                                    "AUTO:NONE".to_string()
                                }
                            }
                            1 => "OFF".to_string(),
                            k => format!("SLOT {}", k - 1),
                        }
                    }
                    24 => format!("{:.1}", 0.5 + v * 30.0),
                    25 => format!("{:.0}", 30.0 + v * 370.0),
                    27 => format!("{:.0}", 40.0 + v * 160.0),
                    30 => {
                        if inst.engine.last_role.is_trigger_source() && inst.engine.last_sc_src == 0 {
                            "TRIG".to_string()
                        } else {
                            format!("{:.1}", inst.engine.last_gr_db)
                        }
                    }
                    31 => {
                        if inst.engine.last_sc_src > 0 {
                            format!("#{} SC<-#{}", inst.engine.slot_idx + 1, inst.engine.last_sc_src)
                        } else {
                            format!("#{} {}", inst.engine.slot_idx + 1, inst.engine.last_role.short_name())
                        }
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
            copy_cstr(ptr_arg, "Natokeio Track Strip", 32);
            1
        }
        EFF_GET_VENDOR_STRING => {
            copy_cstr(ptr_arg, "Natokeio Audio", 64);
            1
        }
        EFF_GET_PRODUCT_STRING => {
            copy_cstr(ptr_arg, "Natokeio Track Strip v2.0", 64);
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
        engine: TrackStripEngine::new(44100.0),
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
        unique_id: UNIQUE_ID_NTKT,
        version: 2000,
        process_replacing,
        process_double_replacing: None,
        future: [0u8; 56],
    });
    Box::into_raw(eff)
}
