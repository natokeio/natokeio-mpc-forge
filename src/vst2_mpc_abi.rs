use crate::dsp_simd::{DspParamUpdate, SimdDspEngine};
use crate::vocal_dynamics::{VocalDynamics, VocalParamUpdate};
use crate::vocal_fx_strip::{DelayDivision, FxStripParamUpdate, VocalFxStrip};
use crate::vocal_rec_arm::VocalRecArm;
use rtrb::Producer;
use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::path::PathBuf;
use std::ptr;
use std::slice;

/// Official VST 2.4 magic `'VstP'` (`0x56737450`).
pub const K_EFFECT_MAGIC: i32 = 0x5673_7450;
/// Unique Natokeio Forge 4-char ID `'NTKF'` (`0x4E544B46`).
pub const UNIQUE_ID_NTKF: i32 = 0x4E54_4B46;
/// Number of normalized Q-Link parameters (4 banks x 4 knobs).
pub const NUM_PARAMS: i32 = 16;

// Standard VST 2.4 Opcodes
pub const EFF_OPEN: i32 = 0;
pub const EFF_CLOSE: i32 = 1;
pub const EFF_GET_PARAM_LABEL: i32 = 6;
pub const EFF_GET_PARAM_DISPLAY: i32 = 7;
pub const EFF_GET_PARAM_NAME: i32 = 8;
pub const EFF_SET_SAMPLE_RATE: i32 = 10;
pub const EFF_SET_BLOCK_SIZE: i32 = 11;
pub const EFF_MAINS_CHANGED: i32 = 12;
pub const EFF_PROCESS_EVENTS: i32 = 25;
pub const EFF_GET_PLUG_CATEGORY: i32 = 35;
pub const EFF_GET_EFFECT_NAME: i32 = 45;
pub const EFF_GET_VENDOR_STRING: i32 = 47;
pub const EFF_GET_PRODUCT_STRING: i32 = 48;
pub const EFF_CAN_DO: i32 = 51;
pub const K_PLUG_CATEG_EFFECT: i32 = 1;

pub type AudioMasterCallback = unsafe extern "C" fn(
    effect: *mut AEffect,
    opcode: i32,
    index: i32,
    value: isize,
    ptr: *mut c_void,
    opt: f32,
) -> isize;

/// Official VST 2.4 `AEffect` C-ABI struct layout compatible with Akai MPC 3.x Standalone.
#[repr(C)]
pub struct AEffect {
    pub magic: i32,
    pub dispatcher: unsafe extern "C" fn(
        effect: *mut AEffect,
        opcode: i32,
        index: i32,
        value: isize,
        ptr: *mut c_void,
        opt: f32,
    ) -> isize,
    pub process: unsafe extern "C" fn(
        effect: *mut AEffect,
        inputs: *const *const f32,
        outputs: *mut *mut f32,
        sample_frames: i32,
    ),
    pub set_parameter: unsafe extern "C" fn(effect: *mut AEffect, index: i32, value: f32),
    pub get_parameter: unsafe extern "C" fn(effect: *mut AEffect, index: i32) -> f32,
    pub num_programs: i32,
    pub num_params: i32,
    pub num_inputs: i32,
    pub num_outputs: i32,
    pub flags: i32,
    pub reserved1: isize,
    pub reserved2: isize,
    pub initial_delay: i32,
    pub real_qualities: i32,
    pub off_qualities: i32,
    pub io_ratio: f32,
    pub object: *mut c_void,
    pub user: *mut c_void,
    pub unique_id: i32,
    pub version: i32,
    pub process_replacing: unsafe extern "C" fn(
        effect: *mut AEffect,
        inputs: *const *const f32,
        outputs: *mut *mut f32,
        sample_frames: i32,
    ),
    pub process_double_replacing: Option<
        unsafe extern "C" fn(
            effect: *mut AEffect,
            inputs: *const *const f64,
            outputs: *mut *mut f64,
            sample_frames: i32,
        ),
    >,
    pub future: [u8; 56],
}

/// Minimal VST 2.4 MIDI event structs for `effProcessEvents` (MIDI CC / Q-Link / Transport).
#[repr(C)]
pub struct VstMidiEvent {
    pub event_type: i32, // 1 = kVstMidiType
    pub byte_size: i32,
    pub delta_frames: i32,
    pub flags: i32,
    pub note_length: i32,
    pub note_offset: i32,
    pub midi_data: [u8; 4],
    pub detune: i8,
    pub note_off_velocity: i8,
    pub reserved1: u8,
    pub reserved2: u8,
}

#[repr(C)]
pub struct VstEvents {
    pub num_events: i32,
    pub reserved: isize,
    pub events: [*const VstMidiEvent; 2],
}

/// Internal plugin state owned by `AEffect.object`.
pub struct NatokeioVstPlugin {
    pub sample_rate: u32,
    pub block_size: usize,
    pub params: [f32; 16],
    pub dsp: SimdDspEngine,
    pub dsp_tx: Producer<DspParamUpdate>,
    pub vocal: VocalDynamics,
    pub vocal_tx: Producer<VocalParamUpdate>,
    pub fx_strip: VocalFxStrip,
    pub fx_tx: Producer<FxStripParamUpdate>,
    pub rec_arm: VocalRecArm,
    pub bar1_pending: bool,
    // Pre-allocated RT scratch buffers (ZERO heap allocations in processReplacing)
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
}

const PARAM_NAMES: [&str; 16] = [
    // Bank 1
    "Vocal Rec",
    "FX Strip",
    "Vocal Thr",
    "Lim Ceil",
    // Bank 2
    "EQ Low",
    "EQ Mid",
    "EQ High",
    "Echo FB",
    // Bank 3
    "Dly Mix",
    "Dly Div",
    "Quant %",
    "Swing %",
    // Bank 4
    "Bass Mtch",
    "Sub Mono",
    "Sat Drive",
    "Auto XPM",
];

const PARAM_LABELS: [&str; 16] = [
    "On/Off", "On/Off", "dB", "dBFS", "dB", "dB", "dB", "%", "%", "Div", "%", "%", "Trig", "Hz",
    "%", "Trig",
];

impl NatokeioVstPlugin {
    fn new(sample_rate: u32, block_size: usize) -> Self {
        let (dsp, dsp_tx) = SimdDspEngine::new(sample_rate, block_size);
        let (vocal, vocal_tx) = VocalDynamics::new(sample_rate);
        let (fx_strip, fx_tx) = VocalFxStrip::new(sample_rate);
        let rec_arm = VocalRecArm::new(sample_rate, PathBuf::from("/tmp/natokeio_mpc_takes"));

        let mut params = [0.0_f32; 16];
        params[1] = 1.0; // FX Strip ON
        params[2] = 0.70; // Vocal Comp Thresh (~ -18 dB)
        params[3] = 0.916; // Limiter Ceiling (-1.0 dBFS)
        params[4] = 0.5; // EQ Low 0 dB
        params[5] = 0.5; // EQ Mid 0 dB
        params[6] = 0.5; // EQ High 0 dB
        params[7] = 0.37; // Echo FB (~0.28)
        params[8] = 0.36; // Delay Mix (~0.18)
        params[9] = 0.0; // Delay Div (1/8)
        params[10] = 0.65; // Stepless Quantize 65%
        params[11] = 0.16; // MPC Swing (~54%)
        params[13] = 0.333; // Sub-Mono Cutoff (~120 Hz)
        params[14] = 0.15; // Saturate Drive

        Self {
            sample_rate,
            block_size,
            params,
            dsp,
            dsp_tx,
            vocal,
            vocal_tx,
            fx_strip,
            fx_tx,
            rec_arm,
            bar1_pending: false,
            scratch_l: vec![0.0_f32; block_size.max(2048)],
            scratch_r: vec![0.0_f32; block_size.max(2048)],
        }
    }

    fn apply_param(&mut self, idx: usize, val: f32) {
        let v = val.clamp(0.0, 1.0);
        let prev = self.params[idx];
        self.params[idx] = v;

        match idx {
            0 => {
                // Rising edge > 0.5 toggles vocal capture
                if (prev <= 0.5 && v > 0.5) || (prev > 0.5 && v <= 0.5) {
                    self.rec_arm.toggle();
                }
            }
            1 => {
                let _ = self
                    .fx_tx
                    .push(FxStripParamUpdate::ToggleEnabled(v > 0.5));
            }
            2 => {
                let thresh = -60.0 + v * 60.0;
                let _ = self.vocal_tx.push(VocalParamUpdate::ThresholdDb(thresh));
            }
            3 => {
                let ceil = -12.0 + v * 12.0;
                let _ = self
                    .vocal_tx
                    .push(VocalParamUpdate::LimiterCeilingDb(ceil));
            }
            4 => {
                let _ = self.fx_tx.push(FxStripParamUpdate::LowDb(-12.0 + v * 24.0));
            }
            5 => {
                let _ = self.fx_tx.push(FxStripParamUpdate::MidDb(-12.0 + v * 24.0));
            }
            6 => {
                let _ = self
                    .fx_tx
                    .push(FxStripParamUpdate::HighDb(-12.0 + v * 24.0));
            }
            7 => {
                let _ = self
                    .fx_tx
                    .push(FxStripParamUpdate::EchoFeedback(v * 0.75));
            }
            8 => {
                let _ = self.fx_tx.push(FxStripParamUpdate::DelayMix(v * 0.50));
            }
            9 => {
                let div = DelayDivision::from_u8((v * 3.0).round() as u8);
                let _ = self.fx_tx.push(FxStripParamUpdate::DelayDiv(div));
            }
            13 => {
                let hz = 30.0 + v * 270.0;
                let _ = self.dsp_tx.push(DspParamUpdate::SubMonoHz(hz));
            }
            14 => {
                let _ = self.dsp_tx.push(DspParamUpdate::Drive(v));
            }
            _ => {}
        }
    }

    fn format_param_display(&self, idx: usize) -> String {
        let v = self.params[idx];
        match idx {
            0 | 1 => if v > 0.5 { "ON" } else { "OFF" }.to_string(),
            2 => format!("{:.1}", -60.0 + v * 60.0),
            3 => format!("{:.1}", -12.0 + v * 12.0),
            4..=6 => format!("{:+.1}", -12.0 + v * 24.0),
            7 => format!("{:.0}", v * 75.0),
            8 => format!("{:.0}", v * 50.0),
            9 => match (v * 3.0).round() as u8 {
                0 => "1/8",
                1 => "1/8D",
                2 => "1/4",
                _ => "95ms",
            }
            .to_string(),
            10 => format!("{:.0}", v * 100.0),
            11 => format!("{:.1}", 50.0 + v * 25.0),
            13 => format!("{:.0}", 30.0 + v * 270.0),
            14 => format!("{:.0}", v * 100.0),
            _ => if v > 0.5 { "TRIG" } else { "IDLE" }.to_string(),
        }
    }
}

unsafe fn write_c_str(dst: *mut c_void, text: &str, max_len: usize) {
    if dst.is_null() || max_len == 0 {
        return;
    }
    let out = slice::from_raw_parts_mut(dst as *mut u8, max_len);
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(max_len - 1);
    out[..copy_len].copy_from_slice(&bytes[..copy_len]);
    out[copy_len] = 0;
}

unsafe extern "C" fn vst_dispatcher(
    effect: *mut AEffect,
    opcode: i32,
    index: i32,
    _value: isize,
    ptr: *mut c_void,
    opt: f32,
) -> isize {
    if effect.is_null() {
        return 0;
    }
    let plug_ptr = (*effect).object as *mut NatokeioVstPlugin;
    if plug_ptr.is_null() {
        return 0;
    }

    match opcode {
        EFF_OPEN => 1,
        EFF_CLOSE => {
            drop(Box::from_raw(plug_ptr));
            (*effect).object = ptr::null_mut();
            drop(Box::from_raw(effect));
            1
        }
        EFF_SET_SAMPLE_RATE => {
            let sr = (opt.round() as u32).max(8000);
            let plug = &mut *plug_ptr;
            plug.sample_rate = sr;
            let (dsp, dsp_tx) = SimdDspEngine::new(sr, plug.block_size);
            let (vocal, vocal_tx) = VocalDynamics::new(sr);
            let (fx_strip, fx_tx) = VocalFxStrip::new(sr);
            plug.dsp = dsp;
            plug.dsp_tx = dsp_tx;
            plug.vocal = vocal;
            plug.vocal_tx = vocal_tx;
            plug.fx_strip = fx_strip;
            plug.fx_tx = fx_tx;
            1
        }
        EFF_SET_BLOCK_SIZE => {
            let bs = (_value as usize).max(64);
            let plug = &mut *plug_ptr;
            plug.block_size = bs;
            if plug.scratch_l.len() < bs {
                plug.scratch_l.resize(bs, 0.0);
                plug.scratch_r.resize(bs, 0.0);
            }
            1
        }
        EFF_MAINS_CHANGED => 1,
        EFF_GET_PARAM_NAME => {
            let idx = (index as usize).min(15);
            write_c_str(ptr, PARAM_NAMES[idx], 24);
            1
        }
        EFF_GET_PARAM_LABEL => {
            let idx = (index as usize).min(15);
            write_c_str(ptr, PARAM_LABELS[idx], 24);
            1
        }
        EFF_GET_PARAM_DISPLAY => {
            let idx = (index as usize).min(15);
            let disp = (*plug_ptr).format_param_display(idx);
            write_c_str(ptr, &disp, 24);
            1
        }
        EFF_GET_PLUG_CATEGORY => K_PLUG_CATEG_EFFECT as isize,
        EFF_GET_EFFECT_NAME | EFF_GET_PRODUCT_STRING => {
            write_c_str(ptr, "Natokeio MPC Forge", 64);
            1
        }
        EFF_GET_VENDOR_STRING => {
            write_c_str(ptr, "Natokeio Audio", 64);
            1
        }
        EFF_CAN_DO => {
            if !ptr.is_null() {
                if let Ok(s) = CStr::from_ptr(ptr as *const c_char).to_str() {
                    if matches!(
                        s,
                        "receiveVstMidiEvent" | "receiveVstEvents" | "receiveVstTimeInfo"
                    ) {
                        return 1;
                    }
                }
            }
            0
        }
        EFF_PROCESS_EVENTS => {
            if !ptr.is_null() {
                let evs = &*(ptr as *const VstEvents);
                let count = evs.num_events.max(0) as usize;
                let ptr_arr = slice::from_raw_parts(evs.events.as_ptr(), count);
                let plug = &mut *plug_ptr;
                for &ev_ptr in ptr_arr {
                    if ev_ptr.is_null() {
                        continue;
                    }
                    let ev = &*ev_ptr;
                    if ev.event_type == 1 && (ev.midi_data[0] & 0xF0) == 0xB0 {
                        // Map MIDI CC 20..35 directly to Q-Link parameters 0..15
                        let cc = ev.midi_data[1];
                        let val = ev.midi_data[2] as f32 / 127.0;
                        if (20..36).contains(&cc) {
                            plug.apply_param((cc - 20) as usize, val);
                        }
                    } else if ev.event_type == 1 && ev.midi_data[0] == 0xFA {
                        // MIDI Start -> Bar 1 hit for armed vocal capture
                        plug.bar1_pending = true;
                    }
                }
            }
            1
        }
        _ => 0,
    }
}

unsafe extern "C" fn vst_set_parameter(effect: *mut AEffect, index: i32, value: f32) {
    if effect.is_null() || !(0..NUM_PARAMS).contains(&index) {
        return;
    }
    let plug_ptr = (*effect).object as *mut NatokeioVstPlugin;
    if !plug_ptr.is_null() {
        (*plug_ptr).apply_param(index as usize, value);
    }
}

unsafe extern "C" fn vst_get_parameter(effect: *mut AEffect, index: i32) -> f32 {
    if effect.is_null() || !(0..NUM_PARAMS).contains(&index) {
        return 0.0;
    }
    let plug_ptr = (*effect).object as *const NatokeioVstPlugin;
    if !plug_ptr.is_null() {
        (*plug_ptr).params[index as usize]
    } else {
        0.0
    }
}

/// Zero-allocation Real-Time VST 2.4 `processReplacing` stereo/mono float32 audio callback.
unsafe extern "C" fn vst_process_replacing(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
) {
    if effect.is_null() || inputs.is_null() || outputs.is_null() || sample_frames <= 0 {
        return;
    }
    let plug_ptr = (*effect).object as *mut NatokeioVstPlugin;
    if plug_ptr.is_null() {
        return;
    }
    let plug = &mut *plug_ptr;
    let total = sample_frames as usize;
    let in_l_ptr = *inputs;
    let in_r_ptr = *inputs.add(1);
    let out_l_ptr = *outputs;
    let out_r_ptr = *outputs.add(1);
    if in_l_ptr.is_null() || out_l_ptr.is_null() {
        return;
    }

    let in_l = slice::from_raw_parts(in_l_ptr, total);
    let in_r = if !in_r_ptr.is_null() {
        slice::from_raw_parts(in_r_ptr, total)
    } else {
        in_l
    };
    let out_l = slice::from_raw_parts_mut(out_l_ptr, total);
    let mut out_r = if !out_r_ptr.is_null() {
        Some(slice::from_raw_parts_mut(out_r_ptr, total))
    } else {
        None
    };

    let cap = plug.scratch_l.len().min(plug.scratch_r.len()).max(1);
    let mut pos = 0usize;
    let mut bar1 = plug.bar1_pending;
    plug.bar1_pending = false;

    while pos < total {
        let chunk = (total - pos).min(cap);
        plug.scratch_l[..chunk].copy_from_slice(&in_l[pos..pos + chunk]);
        plug.scratch_r[..chunk].copy_from_slice(&in_r[pos..pos + chunk]);

        // 1. Optional one-button mono vocal capture (lock-free rtrb)
        plug.rec_arm
            .process_rt_mono(&mut plug.scratch_l[..chunk], bar1);
        bar1 = false;

        // 2. Vocal compressor + brickwall limiter
        let _ = plug
            .vocal
            .process_block(&mut plug.scratch_l[..chunk], &mut plug.scratch_r[..chunk]);

        // 3. One-button 3-band EQ + BPM-synced Echo/Delay strip
        plug.fx_strip
            .process_block(&mut plug.scratch_l[..chunk], &mut plug.scratch_r[..chunk]);

        // 4. Master SIMD sub-mono + tanh soft-clip
        let _ = plug
            .dsp
            .process_block(&mut plug.scratch_l[..chunk], &mut plug.scratch_r[..chunk]);

        out_l[pos..pos + chunk].copy_from_slice(&plug.scratch_l[..chunk]);
        if let Some(ref mut r_slice) = out_r {
            r_slice[pos..pos + chunk].copy_from_slice(&plug.scratch_r[..chunk]);
        }
        pos += chunk;
    }
}

/// Official Akai MPC VST 2.4 C-ABI Entrypoint (`VSTPluginMain`).
#[cfg(feature = "vst-entry")]
#[no_mangle]
pub extern "C" fn VSTPluginMain(_audio_master: Option<AudioMasterCallback>) -> *mut AEffect {
    let plugin = Box::new(NatokeioVstPlugin::new(44_100, 512));
    let effect = Box::new(AEffect {
        magic: K_EFFECT_MAGIC,
        dispatcher: vst_dispatcher,
        process: vst_process_replacing,
        set_parameter: vst_set_parameter,
        get_parameter: vst_get_parameter,
        num_programs: 1,
        num_params: NUM_PARAMS,
        num_inputs: 2,
        num_outputs: 2,
        flags: 1 << 4, // effFlagsCanReplacing
        reserved1: 0,
        reserved2: 0,
        initial_delay: 0,
        real_qualities: 0,
        off_qualities: 0,
        io_ratio: 1.0,
        object: Box::into_raw(plugin) as *mut c_void,
        user: ptr::null_mut(),
        unique_id: UNIQUE_ID_NTKF,
        version: 1000,
        process_replacing: vst_process_replacing,
        process_double_replacing: None,
        future: [0u8; 56],
    });
    Box::into_raw(effect)
}
