use natokeio_mpc_forge::ffi_mpc::{
    mpc_forge_destroy, mpc_forge_fx_process, mpc_forge_init, mpc_forge_set_param,
    mpc_forge_toggle_fx_strip,
};
use natokeio_mpc_forge::vocal_fx_strip::{DelayDivision, FxStripParamUpdate, VocalFxStrip};
use std::f32::consts::PI;

fn rms(buf: &[f32]) -> f32 {
    let s: f64 = buf.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (s / buf.len().max(1) as f64).sqrt() as f32
}

#[test]
fn test_click_free_bypass_toggle() {
    let sr = 48_000u32;
    let (mut strip, mut tx) = VocalFxStrip::new(sr);
    tx.push(FxStripParamUpdate::MidDb(9.0)).unwrap();
    tx.push(FxStripParamUpdate::DelayMix(0.0)).unwrap();

    // Steady 1.8 kHz tone
    let n = 2048usize;
    let mut left: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * 1800.0 * i as f32 / sr as f32).sin() * 0.25)
        .collect();
    let mut right = left.clone();

    // Warm up active state
    strip.process_block(&mut left[..512], &mut right[..512]);
    // Toggle bypass OFF (10 ms smooth ramp = 480 samples)
    assert!(!strip.toggle_enabled());
    strip.process_block(&mut left[512..1536], &mut right[512..1536]);

    // Check max sample-to-sample delta across transition has no hard step click
    let mut max_diff = 0.0_f32;
    for i in 512..1536 {
        max_diff = max_diff.max((left[i] - left[i - 1]).abs());
        assert!(left[i].is_finite() && right[i].is_finite());
    }
    // 1.8 kHz sine @ 48 kHz with 0.7 peak has max natural slope ~0.165/sample; a hard click would jump >0.45
    assert!(
        max_diff < 0.35,
        "Click detected during bypass toggle: max_diff={}",
        max_diff
    );
}

#[test]
fn test_3band_biquad_eq_boost_and_cut_accuracy() {
    let sr = 48_000u32;
    let n = 4096usize;

    for (freq, param_boost, param_cut) in [
        (80.0_f32, FxStripParamUpdate::LowDb(6.0), FxStripParamUpdate::LowDb(-6.0)),
        (1800.0_f32, FxStripParamUpdate::MidDb(6.0), FxStripParamUpdate::MidDb(-6.0)),
        (10_000.0_f32, FxStripParamUpdate::HighDb(6.0), FxStripParamUpdate::HighDb(-6.0)),
    ] {
        let base: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f32 / sr as f32).sin() * 0.25)
            .collect();
        let ref_rms = rms(&base[1024..]);

        // +6 dB boost
        let (mut s_boost, mut tx_b) = VocalFxStrip::new(sr);
        tx_b.push(FxStripParamUpdate::DelayMix(0.0)).unwrap();
        tx_b.push(param_boost).unwrap();
        let mut lb = base.clone();
        let mut rb = base.clone();
        s_boost.process_block(&mut lb, &mut rb);
        let boost_db = 20.0 * (rms(&lb[1024..]) / ref_rms).log10();
        assert!(
            boost_db > 3.5 && boost_db < 7.5,
            "Freq {} Hz +6 dB boost measured {:.2} dB",
            freq,
            boost_db
        );

        // -6 dB cut
        let (mut s_cut, mut tx_c) = VocalFxStrip::new(sr);
        tx_c.push(FxStripParamUpdate::DelayMix(0.0)).unwrap();
        tx_c.push(param_cut).unwrap();
        let mut lc = base.clone();
        let mut rc = base.clone();
        s_cut.process_block(&mut lc, &mut rc);
        let cut_db = 20.0 * (rms(&lc[1024..]) / ref_rms).log10();
        assert!(
            cut_db < -3.5 && cut_db > -7.5,
            "Freq {} Hz -6 dB cut measured {:.2} dB",
            freq,
            cut_db
        );
    }
}

#[test]
fn test_echo_feedback_bounded_decay_and_ffi_qlinks() {
    let sr = 48_000u32;
    let (mut strip, mut tx) = VocalFxStrip::new(sr);
    tx.push(FxStripParamUpdate::DelayDiv(DelayDivision::Slapback95ms))
        .unwrap();
    tx.push(FxStripParamUpdate::EchoFeedback(0.75)).unwrap(); // max feedback
    tx.push(FxStripParamUpdate::DelayMix(0.50)).unwrap();

    // Feed a short impulse burst then 1.5 seconds of silence
    let total = 72_000usize;
    let mut left = vec![0.0_f32; total];
    let mut right = vec![0.0_f32; total];
    for i in 0..128 {
        left[i] = 0.8 * (2.0 * PI * 1000.0 * i as f32 / sr as f32).sin();
        right[i] = left[i];
    }

    strip.process_block(&mut left, &mut right);

    // Check echo energy appears around 95ms (~4560 samples) and decays strictly over time
    let first_echo_rms = rms(&left[4500..4900]);
    let late_tail_rms = rms(&left[60_000..72_000]);
    assert!(
        first_echo_rms > 0.05,
        "Expected audible first slapback echo, got rms={}",
        first_echo_rms
    );
    assert!(
        late_tail_rms < first_echo_rms * 0.25,
        "Echo feedback did not decay cleanly: first={} late={}",
        first_echo_rms,
        late_tail_rms
    );

    for (&l, &r) in left.iter().zip(right.iter()) {
        assert!(l.is_finite() && r.is_finite(), "NaN/Inf in delay output");
        assert!(l.abs() < 2.5 && r.abs() < 2.5, "Runaway oscillation detected");
    }

    // Verify C-ABI one-button toggle + Q-Link param IDs 20..27
    unsafe {
        let h = mpc_forge_init(sr, 256);
        assert!(!h.is_null());
        assert_eq!(mpc_forge_set_param(h, 20, 2.5), 0); // fx_low_db
        assert_eq!(mpc_forge_set_param(h, 21, 3.0), 0); // fx_mid_db
        assert_eq!(mpc_forge_set_param(h, 22, 4.0), 0); // fx_high_db
        assert_eq!(mpc_forge_set_param(h, 23, 0.35), 0); // fx_echo_feedback
        assert_eq!(mpc_forge_set_param(h, 24, 0.22), 0); // fx_delay_mix
        assert_eq!(mpc_forge_set_param(h, 25, 1.0), 0); // fx_delay_div (1/8D)
        assert_eq!(mpc_forge_set_param(h, 26, 128.0), 0); // fx_bpm
        assert_eq!(mpc_forge_toggle_fx_strip(h), 0); // toggled OFF
        assert_eq!(mpc_forge_toggle_fx_strip(h), 1); // toggled ON
        let mut bl = vec![0.2_f32; 256];
        let mut br = vec![0.2_f32; 256];
        assert_eq!(mpc_forge_fx_process(h, bl.as_mut_ptr(), br.as_mut_ptr(), 256), 0);
        mpc_forge_destroy(h);
    }
}
