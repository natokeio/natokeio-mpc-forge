use natokeio_mpc_forge::ffi_mpc::{
    mpc_forge_destroy, mpc_forge_init, mpc_forge_set_param, mpc_forge_vocal_process,
};
use natokeio_mpc_forge::slicer::{write_wav_24bit, StereoBuffer};
use natokeio_mpc_forge::vocal_dynamics::{process_vocal_wav, VocalDynamics, VocalParamUpdate};
use std::f32::consts::PI;

#[test]
fn test_auto_recommender_rap_vs_melodic_and_sibilance() {
    let sr = 44_100u32;
    let n = 44_100usize; // 1.0 sec

    // 1. High-crest aggressive rap vocal (short loud peaks + quiet body -> crest > 14 dB)
    let mut rap_l = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let base = (2.0 * PI * 220.0 * t).sin() * 0.08;
        // Sharp consonant/transient bursts every 0.25s
        let burst = if (i % 11025) < 220 { 0.90 } else { 0.0 };
        rap_l[i] = base + burst * (2.0 * PI * 600.0 * t).sin();
    }
    let rec_rap = VocalDynamics::recommend_from_buffer(&rap_l, &rap_l, sr);
    assert!(
        rec_rap.crest_db > 14.0,
        "Expected rap crest > 14 dB, got {}",
        rec_rap.crest_db
    );
    assert!(rec_rap.is_high_dynamics_rap);
    assert!((rec_rap.threshold_db - (-20.0)).abs() < 1e-4);
    assert!((rec_rap.ratio - 4.5).abs() < 1e-4);
    assert!((rec_rap.makeup_db - 4.5).abs() < 1e-4);

    // 2. Balanced melodic vocal (steady tone + 7 kHz sibilance -> crest <= 14 dB + sibilance warning)
    let mut mel_l = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let body = (2.0 * PI * 330.0 * t).sin() * 0.40;
        let sib = (2.0 * PI * 7000.0 * t).sin() * 0.28; // strong 7 kHz sibilance
        mel_l[i] = body + sib;
    }
    let rec_mel = VocalDynamics::recommend_from_buffer(&mel_l, &mel_l, sr);
    assert!(
        rec_mel.crest_db <= 14.0,
        "Expected melodic crest <= 14 dB, got {}",
        rec_mel.crest_db
    );
    assert!(!rec_mel.is_high_dynamics_rap);
    assert!((rec_mel.threshold_db - (-16.0)).abs() < 1e-4);
    assert!((rec_mel.ratio - 2.8).abs() < 1e-4);
    assert!(
        rec_mel.sibilance_warning,
        "Expected sibilance warning for strong 7 kHz energy, ratio={}",
        rec_mel.sibilance_ratio
    );
}

#[test]
fn test_brickwall_limiter_enforces_neg1_dbfs_on_plus6_dbfs_spikes() {
    let sr = 44_100u32;
    let (mut vd, mut tx) = VocalDynamics::new(sr);
    tx.push(VocalParamUpdate::ThresholdDb(-20.0)).unwrap();
    tx.push(VocalParamUpdate::Ratio(4.5)).unwrap();
    tx.push(VocalParamUpdate::MakeupDb(6.0)).unwrap();
    tx.push(VocalParamUpdate::LimiterCeilingDb(-1.0)).unwrap();

    let n = 1024usize;
    let mut left = vec![0.25_f32; n];
    let mut right = vec![0.25_f32; n];
    // Inject +6 dBFS (~2.0 linear) transient spikes
    for idx in [10, 100, 250, 512, 900] {
        left[idx] = 2.0;
        right[idx] = -2.0;
    }

    let peak = vd.process_block(&mut left, &mut right);
    let ceiling_lin = 10.0_f32.powf(-1.0 / 20.0); // 0.89125094
    assert!(
        peak <= ceiling_lin + 1e-5,
        "Peak {} exceeded -1.0 dBFS ceiling {}",
        peak,
        ceiling_lin
    );
    for (&l, &r) in left.iter().zip(right.iter()) {
        assert!(l.is_finite() && r.is_finite(), "NaN/Inf detected in output");
        assert!(l.abs() <= ceiling_lin + 1e-5 && r.abs() <= ceiling_lin + 1e-5);
    }
}

#[test]
fn test_crest_factor_tightening_and_c_abi_qlinks() {
    let sr = 44_100u32;
    let n = 44_100usize;
    let mut left = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let base = (2.0 * PI * 240.0 * t).sin() * 0.12;
        let spike = if (i % 11025) < 400 {
            0.85 * (2.0 * PI * 480.0 * t).sin()
        } else {
            0.0
        };
        left[i] = (base + spike).clamp(-0.98, 0.98);
    }

    let tmp = std::env::temp_dir().join("natokeio_vocal_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("raw_vocal.wav");
    let out_wav = tmp.join("leveled_vocal.wav");

    write_wav_24bit(
        &in_wav,
        &StereoBuffer {
            sample_rate: sr,
            left: left.clone(),
            right: left.clone(),
        },
    )
    .unwrap();

    let rep = process_vocal_wav(&in_wav, &out_wav, -1.0, true).expect("process_vocal_wav failed");
    assert!(
        rep.crest_reduction_db > 1.0,
        "Expected crest factor tightening >1 dB, got {}",
        rep.crest_reduction_db
    );
    assert!(
        rep.out_peak_db <= -0.95,
        "Output peak {} dBFS exceeded -1.0 dBFS ceiling",
        rep.out_peak_db
    );

    // Verify C-ABI Q-Links (param 10..13) + zero-alloc mpc_forge_vocal_process
    unsafe {
        let h = mpc_forge_init(sr, 256);
        assert!(!h.is_null());
        assert_eq!(mpc_forge_set_param(h, 10, -18.0), 0); // vocal_thresh
        assert_eq!(mpc_forge_set_param(h, 11, 4.0), 0); // vocal_ratio
        assert_eq!(mpc_forge_set_param(h, 12, 3.5), 0); // vocal_makeup
        assert_eq!(mpc_forge_set_param(h, 13, -1.0), 0); // vocal_ceiling
        let mut bl = vec![1.5_f32; 256];
        let mut br = vec![-1.5_f32; 256];
        let pk = mpc_forge_vocal_process(h, bl.as_mut_ptr(), br.as_mut_ptr(), 256);
        assert!(pk <= 0.892);
        mpc_forge_destroy(h);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
