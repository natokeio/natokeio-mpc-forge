use natokeio_mpc_forge::dsp_simd::{
    simd_raised_cosine_fade, simd_soft_clip_tanh, simd_sub_mono_crossover, DspParamUpdate,
    SimdDspEngine, SubMonoLr4State, LIMITER_CEILING_NEG1_DBFS,
};
use natokeio_mpc_forge::ffi_mpc::{
    mpc_forge_destroy, mpc_forge_init, mpc_forge_process, mpc_forge_set_param,
};
use natokeio_mpc_forge::quantize::{
    build_simple_midi, parse_midi, quantize_midi, quantize_position, quantize_slice_offsets,
    serialize_midi, GridDivision, QuantizeConfig,
};
use natokeio_mpc_forge::slicer::{
    detect_bass_pitch_yin, read_wav, slice_bass_wav, write_wav_24bit, SliceConfig, StereoBuffer,
};
use natokeio_mpc_forge::xpm_export::{generate_drum_xpm, generate_keygroup_xpm, validate_xpm_xml};
use std::f32::consts::PI;

fn synth_bass_sine(freq_hz: f32, sample_rate: u32, seconds: f32) -> StereoBuffer {
    let n = (sample_rate as f32 * seconds) as usize;
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let fundamental = (2.0 * PI * freq_hz * t).sin() * 0.75;
        let harm2 = (2.0 * PI * freq_hz * 2.0 * t).sin() * 0.15;
        left.push(fundamental + harm2);
        right.push(fundamental + harm2);
    }
    StereoBuffer {
        sample_rate,
        left,
        right,
    }
}

#[test]
fn test_stepless_quantize_strength_0_50_100() {
    let ppqn = 480.0; // 1/16 step = 120 ticks
    let off_tick = 140.0; // +20 ticks late from 120

    let cfg0 = QuantizeConfig {
        strength: 0.0,
        grid: GridDivision::Sixteenth,
        deadband_ms: 0.0,
        swing: 0.50,
        bpm: 120.0,
    };
    let q0 = quantize_position(off_tick, ppqn, &cfg0);
    assert!((q0.quantized - 140.0).abs() < 1e-6);

    let cfg50 = QuantizeConfig {
        strength: 0.5,
        ..cfg0
    };
    let q50 = quantize_position(off_tick, ppqn, &cfg50);
    assert!((q50.quantized - 130.0).abs() < 1e-6);

    let cfg100 = QuantizeConfig {
        strength: 1.0,
        ..cfg0
    };
    let q100 = quantize_position(off_tick, ppqn, &cfg100);
    assert!((q100.quantized - 120.0).abs() < 1e-6);
}

#[test]
fn test_stepless_quantize_deadband_preserves_groove() {
    let ppqn = 480.0; // @ 120 BPM, 1 quarter = 500ms, 1 tick = 1.04167 ms
    let cfg = QuantizeConfig {
        strength: 1.0,
        grid: GridDivision::Sixteenth,
        deadband_ms: 8.0, // ~7.68 ticks
        swing: 0.50,
        bpm: 120.0,
    };

    // 5 ticks off (~5.2 ms) -> INSIDE ±8 ms deadband -> preserved untouched
    let inside = quantize_position(125.0, ppqn, &cfg);
    assert!(inside.preserved_by_deadband);
    assert!((inside.quantized - 125.0).abs() < 1e-6);

    // 20 ticks off (~20.8 ms) -> OUTSIDE ±8 ms deadband -> quantized to 120
    let outside = quantize_position(140.0, ppqn, &cfg);
    assert!(!outside.preserved_by_deadband);
    assert!((outside.quantized - 120.0).abs() < 1e-6);
}

#[test]
fn test_stepless_quantize_mpc_swing() {
    let ppqn = 480.0; // 1/16 step = 120 ticks
    let cfg = QuantizeConfig {
        strength: 1.0,
        grid: GridDivision::Sixteenth,
        deadband_ms: 0.0,
        swing: 0.666_666_7, // classic 66.7% triplet MPC swing
        bpm: 120.0,
    };
    // Even grid index (0) -> stays at 0
    let downbeat = quantize_position(5.0, ppqn, &cfg);
    assert!((downbeat.quantized - 0.0).abs() < 1e-4);

    // Odd grid index (1 -> base 120) -> shifted by (0.6667 - 0.5)*2*120 = +40 ticks -> 160
    let offbeat = quantize_position(120.0, ppqn, &cfg);
    assert!((offbeat.quantized - 160.0).abs() < 0.05);
}

#[test]
fn test_midi_roundtrip_and_slice_offset_quantize() {
    let mut midi = build_simple_midi(
        480,
        120.0,
        &[
            (15, 100, 36, 110),  // ~15.6ms late -> snapped toward 0
            (123, 100, 38, 100), // ~3.1ms late -> preserved by 8ms deadband
            (260, 120, 41, 105), // ~20.8ms late -> snapped toward 240
        ],
    );
    let cfg = QuantizeConfig {
        strength: 1.0,
        grid: GridDivision::Sixteenth,
        deadband_ms: 8.0,
        swing: 0.50,
        bpm: 120.0,
    };
    let report = quantize_midi(&mut midi, &cfg);
    assert_eq!(report.notes_total, 3);
    assert_eq!(report.notes_preserved_deadband, 1);
    assert_eq!(report.notes_quantized, 2);

    // Serialize -> validate with `midly` AND our parser
    let bytes = serialize_midi(&midi);
    let smf = midly::Smf::parse(&bytes).expect("midly should parse quantized SMF cleanly");
    assert_eq!(smf.tracks.len(), 1);
    let reparsed = parse_midi(&bytes).expect("internal SMF parser should roundtrip");
    assert_eq!(reparsed.ppqn, 480);

    // Audio transient slice-offset quantize check (44.1 kHz @ 120 BPM -> 1/16 = 5512.5 frames)
    let offsets = [5650usize, 11025, 16900];
    let mapped = quantize_slice_offsets(&offsets, 44_100, &cfg);
    assert_eq!(mapped.len(), 3);
    assert!(mapped[0].preserved_by_deadband); // ~3.1ms off
    assert!(mapped[1].preserved_by_deadband); // 0ms off
    assert!(!mapped[2].preserved_by_deadband); // ~8.2ms off -> pulled
}

#[test]
fn test_pitch_detection_f1_43_65hz_and_a1_55hz() {
    let sr = 44_100u32;
    let f1_buf = synth_bass_sine(43.6535, sr, 0.5);
    let a1_buf = synth_bass_sine(55.0, sr, 0.5);

    // Scalar YIN
    let p_f1 = detect_bass_pitch_yin(&f1_buf.left, sr);
    assert_eq!(p_f1.midi_note, 29, "43.65 Hz must map to F1 (MIDI 29)");
    assert_eq!(p_f1.note_name, "F1");
    assert!(
        (p_f1.freq_hz - 43.6535).abs() < 0.35,
        "F1 freq error too high: {}",
        p_f1.freq_hz
    );

    let p_a1 = detect_bass_pitch_yin(&a1_buf.left, sr);
    assert_eq!(p_a1.midi_note, 33, "55.0 Hz must map to A1 (MIDI 33)");
    assert_eq!(p_a1.note_name, "A1");
    assert!(
        (p_a1.freq_hz - 55.0).abs() < 0.35,
        "A1 freq error too high: {}",
        p_a1.freq_hz
    );

    // Vectorized SIMD YIN + 40-90 Hz sub-bass energy profiler
    let (mut engine, _tx) = SimdDspEngine::new(sr, 4096);
    let (sp_f1, sub_e_f1) = engine.simd_yin_pitch_and_energy(&f1_buf.left);
    assert_eq!(sp_f1.midi_note, 29);
    assert!(
        sub_e_f1 > 0.80,
        "43.65 Hz bass must have >80% energy in 40-90 Hz band, got {}",
        sub_e_f1
    );

    let (sp_a1, sub_e_a1) = engine.simd_yin_pitch_and_energy(&a1_buf.left);
    assert_eq!(sp_a1.midi_note, 33);
    assert!(
        sub_e_a1 > 0.70,
        "55.0 Hz bass must have >70% energy in 40-90 Hz band, got {}",
        sub_e_a1
    );
}

#[test]
fn test_simd_dsp_soft_clip_fade_crossover_and_ffi() {
    let sr = 44_100u32;
    let n = 1024usize;
    let mut left = vec![0.0_f32; n];
    let mut right = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        // Out-of-phase 60 Hz sub on L/R would cancel if not summed, test stereo spread
        left[i] = (2.0 * PI * 60.0 * t).sin() * 1.4;
        right[i] = (2.0 * PI * 60.0 * t).sin() * 0.6;
    }

    // Sub-mono crossover (< 120 Hz)
    let mut lr4 = SubMonoLr4State::new(sr as f32, 120.0);
    let corr = simd_sub_mono_crossover(&mut left, &mut right, &mut lr4);
    assert!(corr > 0.98, "Sub-mono <120 Hz must yield high correlation, got {}", corr);

    // Soft-clip tanh + -1.0 dBFS peak limiter
    simd_soft_clip_tanh(&mut left, &mut right, 0.8);
    let max_peak = left
        .iter()
        .chain(right.iter())
        .fold(0.0_f32, |m, &x| m.max(x.abs()));
    assert!(
        max_peak <= LIMITER_CEILING_NEG1_DBFS + 1e-4,
        "Peak {} exceeded -1.0 dBFS ceiling",
        max_peak
    );

    // Raised-cosine 3ms micro-fade -> zero-click edges
    simd_raised_cosine_fade(&mut left, &mut right, sr, 3.0);
    assert!(left[0].abs() < 1e-6 && left[n - 1].abs() < 1e-6);
    assert!(right[0].abs() < 1e-6 && right[n - 1].abs() < 1e-6);

    // Lock-free RT engine + C-ABI FFI roundtrip
    let (mut engine, mut tx) = SimdDspEngine::new(sr, 256);
    tx.push(DspParamUpdate::Drive(0.5)).unwrap();
    tx.push(DspParamUpdate::SubMonoEnable(true)).unwrap();
    let mut blk_l = vec![0.5_f32; 256];
    let mut blk_r = vec![0.5_f32; 256];
    let telem = engine.process_block(&mut blk_l, &mut blk_r);
    assert!(telem.peak_left <= LIMITER_CEILING_NEG1_DBFS + 1e-4);

    unsafe {
        let h = mpc_forge_init(sr, 256);
        assert!(!h.is_null());
        assert_eq!(mpc_forge_set_param(h, 0, 0.4), 0);
        assert_eq!(mpc_forge_set_param(h, 1, 1.0), 0);
        let c_corr = mpc_forge_process(h, blk_l.as_mut_ptr(), blk_r.as_mut_ptr(), 256);
        assert!(c_corr >= -1.0 && c_corr <= 1.0);
        mpc_forge_destroy(h);
    }
}

#[test]
fn test_zero_crossing_slicer_and_akai_xpm_export() {
    let tmp_dir = std::env::temp_dir().join("natokeio_mpc_forge_test_xpm");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let src_wav = tmp_dir.join("synth_a1_bass.wav");
    // 4 seconds @ 120 BPM = 2 full bars
    let buf = synth_bass_sine(55.0, 44_100, 4.0);
    write_wav_24bit(&src_wav, &buf).unwrap();

    let out_dir = tmp_dir.join("slices");
    let cfg = SliceConfig {
        bpm: 120.0,
        bars_per_slice: 0.5,
        enable_sub_mono: true,
        tanh_drive: 0.25,
        fade_ms: 3.0,
        ..SliceConfig::default()
    };

    let slices = slice_bass_wav(&src_wav, &out_dir, &cfg).expect("slice_bass_wav failed");
    assert!(slices.len() >= 3, "Expected >=3 slices, got {}", slices.len());

    // Verify 0 click discontinuities at slice boundaries
    for s in &slices {
        let w = read_wav(&s.file_path).unwrap();
        assert!(
            w.left[0].abs() < 1e-4 && w.left[w.len() - 1].abs() < 1e-4,
            "Slice {} edge discontinuity: start={} end={}",
            s.sample_name,
            w.left[0],
            w.left[w.len() - 1]
        );
        assert_eq!(s.pitch.midi_note, 33, "Slice pitch must detect A1 (33)");
    }

    // Verify Akai MPC Drum & Keygroup .xpm XML
    let drum_xml = generate_drum_xpm("NATOKEIO_SUB_DRUM", &slices);
    validate_xpm_xml(&drum_xml).expect("Drum .xpm XML invalid");
    assert!(drum_xml.contains("<Program type=\"Drum\">"));
    assert!(drum_xml.contains("<MuteGroup>1</MuteGroup>"));

    let kg_xml = generate_keygroup_xpm("NATOKEIO_SUB_KG", &slices[0]);
    validate_xpm_xml(&kg_xml).expect("Keygroup .xpm XML invalid");
    assert!(kg_xml.contains("<Program type=\"Keygroup\">"));
    assert!(kg_xml.contains("<RootNote>33</RootNote>"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
