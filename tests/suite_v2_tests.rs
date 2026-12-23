use natokeio_mpc_forge::natokeio_bus::{GenrePreset, TrackRole};
use natokeio_mpc_forge::suite_dsp::{MasterConsoleEngine, TrackStripEngine};

#[test]
fn test_auto_sidechain_kick_ducks_bass_and_master_console_controls_bus() {
    let mut kick = TrackStripEngine::new(44100.0);
    kick.set_param(0, 0.0 / 7.0); // Slot 1
    kick.set_param(1, 1.0 / 8.0); // Role = Kick

    let mut bass = TrackStripEngine::new(44100.0);
    bass.set_param(0, 1.0 / 7.0); // Slot 2
    bass.set_param(1, 2.0 / 8.0); // Role = 808/Bass
    bass.set_param(22, 0.0);      // SC Source = AUTO
    bass.set_param(23, 0.85);     // SC Depth = 85%

    let mut master = MasterConsoleEngine::new(44100.0);
    master.apply_genre_preset(GenrePreset::Trap808);

    let kick_in = [0.8f32; 128];
    let bass_in = [0.4f32; 128];
    let mut out_l = [0.0f32; 128];
    let mut out_r = [0.0f32; 128];

    for _ in 0..8 {
        kick.process_block(&kick_in, &kick_in, &mut out_l, &mut out_r);
        bass.process_block(&bass_in, &bass_in, &mut out_l, &mut out_r);
    }

    assert_eq!(bass.last_role, TrackRole::Bass808);
    assert_eq!(bass.last_sc_src, 1, "Bass must auto-sidechain from Slot 1 (Kick)");
    assert!(bass.last_gr_db < -2.0, "Expected strong ducking GR, got {}", bass.last_gr_db);

    // Master Console processes stereo mix cleanly without NaN/Inf
    let mut m_out_l = [0.0f32; 128];
    let mut m_out_r = [0.0f32; 128];
    master.process_block(&out_l, &out_r, &mut m_out_l, &mut m_out_r);
    assert!(m_out_l.iter().all(|x| x.is_finite()));
    assert!(m_out_r.iter().all(|x| x.is_finite()));
}

#[test]
fn test_spectral_classifier_detects_sub_bass() {
    let mut strip = TrackStripEngine::new(44100.0);
    strip.set_param(0, 2.0 / 7.0); // Slot 3
    strip.set_param(1, 0.0);       // AUTO role

    let mut in_buf = [0.0f32; 128];
    let mut out_l = [0.0f32; 128];
    let mut out_r = [0.0f32; 128];
    let mut phase = 0.0f32;
    for _ in 0..30 {
        for s in &mut in_buf {
            *s = 0.5 * phase.sin();
            phase += 2.0 * std::f32::consts::PI * 55.0 / 44100.0;
        }
        strip.process_block(&in_buf, &in_buf, &mut out_l, &mut out_r);
    }
    assert!(
        matches!(strip.last_role, TrackRole::Bass808 | TrackRole::Kick),
        "55 Hz sine should classify as Bass808 or Kick, got {:?}",
        strip.last_role
    );
}

#[test]
fn test_frequency_clash_guard_and_mono_limiter() {
    use natokeio_mpc_forge::natokeio_bus::{load_f32, shared_bus};

    let mut vocal = TrackStripEngine::new(44100.0);
    vocal.set_param(0, 5.0 / 7.0); // Slot 6
    vocal.set_param(1, 6.0 / 8.0); // Role = Vocal

    let mut piano = TrackStripEngine::new(44100.0);
    piano.set_param(0, 3.0 / 7.0); // Slot 4
    piano.set_param(1, 4.0 / 8.0); // Role = Piano
    piano.set_param(11, 0.0);      // Full MONO width = 0%
    piano.set_param(14, 1.0);      // Hot output trim (+12 dB)

    let mut in_mid = [0.0f32; 128];
    let mut out_l = [0.0f32; 128];
    let mut out_r = [0.0f32; 128];
    let mut phase = 0.0f32;
    for _ in 0..20 {
        for s in &mut in_mid {
            *s = 0.7 * phase.sin();
            phase += 2.0 * std::f32::consts::PI * 900.0 / 44100.0;
        }
        vocal.process_block(&in_mid, &in_mid, &mut out_l, &mut out_r);
        piano.process_block(&in_mid, &in_mid, &mut out_l, &mut out_r);
    }

    let (_, mid_cut) = shared_bus().compute_clash_attenuation(3, TrackRole::Piano);
    assert!(mid_cut < 0.95, "Expected Vocal mid energy to attenuate Piano mid clash, got {}", mid_cut);
    assert!(
        out_l.iter().all(|&x| x.is_finite() && x.abs() <= 0.95),
        "Track Strip mono limiter must cap peaks <= -0.5 dBFS"
    );

    // Master Headroom Guard reacts to hot input
    let mut master = MasterConsoleEngine::new(44100.0);
    master.set_param(30, 1.0); // +12 dB Master Gain
    let hot = [0.95f32; 128];
    for _ in 0..15 {
        master.process_block(&hot, &hot, &mut out_l, &mut out_r);
    }
    let trim = load_f32(&shared_bus().master_headroom_trim_db_bits);
    assert!(trim < -0.1, "Expected Master Headroom Guard trim < -0.1 dB, got {}", trim);
}
