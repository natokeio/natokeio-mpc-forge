use natokeio_mpc_forge::slicer::read_wav;
use natokeio_mpc_forge::vocal_rec_arm::{VocalRecArm, VocalRecState};
use natokeio_mpc_forge::vst2_mpc_abi::{
    VSTPluginMain, EFF_CAN_DO, EFF_CLOSE, EFF_GET_EFFECT_NAME, EFF_GET_PARAM_DISPLAY,
    EFF_GET_PARAM_NAME, EFF_GET_PLUG_CATEGORY, EFF_OPEN, EFF_SET_BLOCK_SIZE, EFF_SET_SAMPLE_RATE,
    K_EFFECT_MAGIC, K_PLUG_CATEG_EFFECT, NUM_PARAMS, UNIQUE_ID_NTKF,
};
use natokeio_mpc_forge::xpm_export::validate_xpm_xml;
use std::f32::consts::PI;
use std::ffi::{c_void, CStr, CString};

#[test]
fn test_vst2_plugin_main_init_16_qlinks_and_process_replacing() {
    unsafe {
        let eff = VSTPluginMain(None);
        assert!(!eff.is_null(), "VSTPluginMain returned null");
        assert_eq!((*eff).magic, K_EFFECT_MAGIC);
        assert_eq!((*eff).unique_id, UNIQUE_ID_NTKF);
        assert_eq!((*eff).num_params, NUM_PARAMS);

        // Open, sample rate, block size, category, canDo
        assert_eq!(((*eff).dispatcher)(eff, EFF_OPEN, 0, 0, std::ptr::null_mut(), 0.0), 1);
        assert_eq!(
            ((*eff).dispatcher)(eff, EFF_SET_SAMPLE_RATE, 0, 0, std::ptr::null_mut(), 48_000.0),
            1
        );
        assert_eq!(
            ((*eff).dispatcher)(eff, EFF_SET_BLOCK_SIZE, 0, 256, std::ptr::null_mut(), 0.0),
            1
        );
        assert_eq!(
            ((*eff).dispatcher)(eff, EFF_GET_PLUG_CATEGORY, 0, 0, std::ptr::null_mut(), 0.0),
            K_PLUG_CATEG_EFFECT as isize
        );

        let can_midi = CString::new("receiveVstMidiEvent").unwrap();
        assert_eq!(
            ((*eff).dispatcher)(
                eff,
                EFF_CAN_DO,
                0,
                0,
                can_midi.as_ptr() as *mut c_void,
                0.0
            ),
            1
        );

        let mut name_buf = [0u8; 64];
        ((*eff).dispatcher)(
            eff,
            EFF_GET_EFFECT_NAME,
            0,
            0,
            name_buf.as_mut_ptr() as *mut c_void,
            0.0,
        );
        let eff_name = CStr::from_ptr(name_buf.as_ptr() as *const i8)
            .to_str()
            .unwrap();
        assert_eq!(eff_name, "Natokeio MPC Forge");

        // 16-param Q-Link roundtrip (skip index 0 toggle to avoid spawning bg rec thread here)
        for idx in 1..NUM_PARAMS {
            let target = 0.25 + (idx as f32) * 0.04;
            ((*eff).set_parameter)(eff, idx, target);
            let got = ((*eff).get_parameter)(eff, idx);
            assert!(
                (got - target).abs() < 1e-5,
                "Param {} mismatch: got {} expected {}",
                idx,
                got,
                target
            );

            let mut pbuf = [0u8; 32];
            ((*eff).dispatcher)(
                eff,
                EFF_GET_PARAM_NAME,
                idx,
                0,
                pbuf.as_mut_ptr() as *mut c_void,
                0.0,
            );
            assert!(!CStr::from_ptr(pbuf.as_ptr() as *const i8)
                .to_str()
                .unwrap()
                .is_empty());

            ((*eff).dispatcher)(
                eff,
                EFF_GET_PARAM_DISPLAY,
                idx,
                0,
                pbuf.as_mut_ptr() as *mut c_void,
                0.0,
            );
            assert!(!CStr::from_ptr(pbuf.as_ptr() as *const i8)
                .to_str()
                .unwrap()
                .is_empty());
        }

        // Zero-alloc processReplacing stereo float32 loop
        let n = 256usize;
        let in_l: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin() * 0.6)
            .collect();
        let in_r = in_l.clone();
        let mut out_l = vec![0.0_f32; n];
        let mut out_r = vec![0.0_f32; n];
        let in_ptrs = [in_l.as_ptr(), in_r.as_ptr()];
        let mut out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];

        ((*eff).process_replacing)(eff, in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), n as i32);

        let mut energy = 0.0_f32;
        for (&l, &r) in out_l.iter().zip(out_r.iter()) {
            assert!(l.is_finite() && r.is_finite(), "NaN/Inf in processReplacing");
            assert!(l.abs() <= 0.95 && r.abs() <= 0.95, "Output exceeded ceiling");
            energy += l * l + r * r;
        }
        assert!(energy > 0.1, "processReplacing produced silence");

        // Clean close & free
        assert_eq!(
            ((*eff).dispatcher)(eff, EFF_CLOSE, 0, 0, std::ptr::null_mut(), 0.0),
            1
        );
    }
}

#[test]
fn test_one_button_vocal_rec_arm_auto_trim_and_xpm_export() {
    let tmp_dir = std::env::temp_dir().join("natokeio_vocal_rec_arm_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let sr = 44_100u32;
    let mut rec = VocalRecArm::new(sr, tmp_dir.clone());
    assert_eq!(rec.state(), VocalRecState::Idle);

    // 1. Single toggle arms capture waiting for Bar 1
    assert_eq!(rec.toggle(), VocalRecState::ArmedWaitBar1);

    // 2. Feed audio with leading silence (0.15s) + vocal tone (0.25s) + trailing silence (0.15s)
    let lead = vec![0.0_f32; (sr as f32 * 0.15) as usize];
    let body: Vec<f32> = (0..(sr as f32 * 0.25) as usize)
        .map(|i| (2.0 * PI * 220.0 * i as f32 / sr as f32).sin() * 0.5)
        .collect();
    let trail = vec![0.0_f32; (sr as f32 * 0.15) as usize];

    let mut full = Vec::new();
    full.extend_from_slice(&lead);
    full.extend_from_slice(&body);
    full.extend_from_slice(&trail);

    // Push in 512-sample RT chunks, firing Bar 1 on chunk 0
    for (idx, chunk) in full.chunks_mut(512).enumerate() {
        rec.process_rt_mono(chunk, idx == 0);
    }
    assert_eq!(rec.state(), VocalRecState::Recording);

    // 3. Second toggle stops, auto-trims silence, writes 24-bit WAV + .xpm pad program
    assert_eq!(rec.toggle(), VocalRecState::Idle);
    let exp = rec.last_export().expect("Expected VocalTakeExport metadata");
    assert_eq!(exp.take_number, 1);
    assert!(exp.wav_path.exists(), "WAV not created");
    assert!(exp.xpm_path.exists(), "XPM not created");
    assert!(
        exp.trimmed_frames < exp.raw_frames,
        "Expected silence auto-trim: trimmed={} raw={}",
        exp.trimmed_frames,
        exp.raw_frames
    );

    // Verify zero-click edges on exported WAV
    let wav = read_wav(&exp.wav_path).unwrap();
    assert!(wav.left[0].abs() < 1e-4 && wav.left[wav.len() - 1].abs() < 1e-4);

    // Verify valid Akai MPC Drum .xpm XML
    let xml = std::fs::read_to_string(&exp.xpm_path).unwrap();
    validate_xpm_xml(&xml).expect("Vocal take .xpm XML invalid");
    assert!(xml.contains("vocal_take_001"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
