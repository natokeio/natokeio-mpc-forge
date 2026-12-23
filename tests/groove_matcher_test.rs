use natokeio_mpc_forge::ffi_mpc::mpc_forge_match_bass;
use natokeio_mpc_forge::groove_matcher::{
    extract_bass_profile, match_kit_from_profile, read_sample_index, write_sample_index,
    MpcFilterType, SampleIndexEntry, SampleRole,
};
use natokeio_mpc_forge::slicer::{write_wav_24bit, StereoBuffer};
use natokeio_mpc_forge::xpm_export::{generate_matched_kit_xpm, validate_xpm_xml};
use std::f32::consts::PI;
use std::ffi::CString;

fn synth_decayed_bass(
    freq_hz: f32,
    sample_rate: u32,
    total_sec: f32,
    decay_ms: f32,
    add_mid_harmonics: bool,
) -> StereoBuffer {
    let n = (sample_rate as f32 * total_sec) as usize;
    let tau_sec = (decay_ms / 1000.0) / 2.302585; // time to reach -20 dB (0.1)
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let env = (-t / tau_sec).exp();
        let mut s = (2.0 * PI * freq_hz * t).sin() * 0.85;
        if add_mid_harmonics {
            s += (2.0 * PI * freq_hz * 2.0 * t).sin() * 0.65;
            s += (2.0 * PI * freq_hz * 3.0 * t).sin() * 0.45;
        }
        let v = (s * env).clamp(-0.98, 0.98);
        left.push(v);
        right.push(v);
    }
    StereoBuffer {
        sample_rate,
        left,
        right,
    }
}

fn build_fixture_index() -> Vec<SampleIndexEntry> {
    vec![
        SampleIndexEntry {
            role: SampleRole::Kick,
            sample_name: "KICK_PUNCHY_95HZ".to_string(),
            file_path: "KICK_PUNCHY_95HZ.wav".to_string(),
            root_midi_note: 42,
            centroid_hz: 95.0,
            decay_ms: 130.0,
            transient_punch_ms: 4.0,
            num_frames: 12000,
        },
        SampleIndexEntry {
            role: SampleRole::Kick,
            sample_name: "KICK_DEEP_SUB_46HZ".to_string(),
            file_path: "KICK_DEEP_SUB_46HZ.wav".to_string(),
            root_midi_note: 30,
            centroid_hz: 46.0,
            decay_ms: 340.0,
            transient_punch_ms: 8.0,
            num_frames: 22000,
        },
        SampleIndexEntry {
            role: SampleRole::Snare,
            sample_name: "SNARE_CRISP_D3".to_string(),
            file_path: "SNARE_CRISP_D3.wav".to_string(),
            root_midi_note: 50, // D3 (pc=2)
            centroid_hz: 240.0,
            decay_ms: 195.0,
            transient_punch_ms: 3.5,
            num_frames: 16000,
        },
        SampleIndexEntry {
            role: SampleRole::HiHat,
            sample_name: "HH_CLOSED_TIGHT".to_string(),
            file_path: "HH_CLOSED_TIGHT.wav".to_string(),
            root_midi_note: 72,
            centroid_hz: 8200.0,
            decay_ms: 75.0,
            transient_punch_ms: 1.5,
            num_frames: 6000,
        },
        // Scale chops: A minor pentatonic = A(9), C(0), D(2), E(4), G(7)
        // F minor pentatonic = F(5), Ab(8), Bb(10), C(0), Eb(3)
        SampleIndexEntry {
            role: SampleRole::Chop,
            sample_name: "CHOP_RHODES_C4".to_string(),
            file_path: "CHOP_RHODES_C4.wav".to_string(),
            root_midi_note: 60, // C4 (in both F min & A min!)
            centroid_hz: 700.0,
            decay_ms: 420.0,
            transient_punch_ms: 12.0,
            num_frames: 32000,
        },
        SampleIndexEntry {
            role: SampleRole::Chop,
            sample_name: "CHOP_STAB_E4".to_string(),
            file_path: "CHOP_STAB_E4.wav".to_string(),
            root_midi_note: 64, // E4 (+7 fifth of A1, NOT in F min pentatonic)
            centroid_hz: 900.0,
            decay_ms: 300.0,
            transient_punch_ms: 9.0,
            num_frames: 24000,
        },
        SampleIndexEntry {
            role: SampleRole::Chop,
            sample_name: "CHOP_VOX_FS4".to_string(),
            file_path: "CHOP_VOX_FS4.wav".to_string(),
            root_midi_note: 66, // F#4 (excluded from both A min and F min)
            centroid_hz: 1100.0,
            decay_ms: 280.0,
            transient_punch_ms: 10.0,
            num_frames: 22000,
        },
    ]
}

#[test]
fn test_sub_808_f1_selects_punchy_kick_45hz_hpf_and_tunes_snare() {
    // Sub-808 bass: F1 (43.65 Hz), 600 ms decay, pure sub
    let buf = synth_decayed_bass(43.6535, 44_100, 1.0, 600.0, false);
    let profile = extract_bass_profile(&buf);

    assert_eq!(profile.root_midi_note, 29, "Expected F1 (MIDI 29)");
    assert!(
        profile.decay_ms > 350.0,
        "Expected >350ms decay, got {}",
        profile.decay_ms
    );
    assert!(
        profile.sub_energy_ratio > 0.60,
        "Expected sub_energy_ratio >0.60, got {}",
        profile.sub_energy_ratio
    );

    let index = build_fixture_index();
    let kit = match_kit_from_profile(&profile, &index).expect("match_kit_from_profile failed");

    // Must choose punchy mid-low kick + 45 Hz HPF
    assert_eq!(kit.kick.sample_name, "KICK_PUNCHY_95HZ");
    assert_eq!(kit.kick.filter_type, MpcFilterType::HighPass);
    assert!((kit.kick.cutoff_hz - 45.0).abs() < 1e-3);

    // Snare (D3 = pc 2) tuned to F (pc 5 -> +3st) or C (pc 0 -> -2st). Nearest is C (-2st)!
    let tuned_snare_pc = (kit.snare.root_midi_note as i32 + kit.snare.tune_coarse).rem_euclid(12);
    let f_pc = (29 % 12) as i32; // 5 (F)
    let c_pc = ((29 + 7) % 12) as i32; // 0 (C)
    assert!(
        tuned_snare_pc == f_pc || tuned_snare_pc == c_pc,
        "Snare must tune to F or C, got pc={} (tune={})",
        tuned_snare_pc,
        kit.snare.tune_coarse
    );

    // XPM XML must include valid <TuneCoarse>, <Cutoff>, <Decay>
    let xml = generate_matched_kit_xpm("NATOKEIO_808_F1_KIT", &kit);
    validate_xpm_xml(&xml).expect("Matched kit .xpm XML invalid");
    assert!(xml.contains("<TuneCoarse>"));
    assert!(xml.contains("<Cutoff>"));
    assert!(xml.contains("<CutoffHz>45.0</CutoffHz>"));
    assert!(xml.contains("<Decay>"));
}

#[test]
fn test_short_funk_a1_selects_deep_sub_kick_and_scale_chops() {
    // Short funk bass: A1 (55.0 Hz), 140 ms decay, strong 2nd/3rd harmonics (110/165 Hz)
    let buf = synth_decayed_bass(55.0, 44_100, 0.5, 140.0, true);
    let profile = extract_bass_profile(&buf);

    assert_eq!(profile.root_midi_note, 33, "Expected A1 (MIDI 33)");
    assert!(
        profile.decay_ms < 250.0,
        "Expected short funk decay, got {}",
        profile.decay_ms
    );

    let index = build_fixture_index();
    let kit = match_kit_from_profile(&profile, &index).expect("match_kit_from_profile failed");

    // Must pair deep sub-kick (< 55 Hz)
    assert_eq!(kit.kick.sample_name, "KICK_DEEP_SUB_46HZ");
    assert_eq!(kit.kick.filter_type, MpcFilterType::Off);

    // Scale chops for A1: C4 (+3) and E4 (+7) match; F#4 (+9) must be excluded
    let chop_names: Vec<&str> = kit.chops.iter().map(|c| c.sample_name.as_str()).collect();
    assert!(chop_names.contains(&"CHOP_RHODES_C4"));
    assert!(chop_names.contains(&"CHOP_STAB_E4"));
    assert!(!chop_names.contains(&"CHOP_VOX_FS4"));
}

#[test]
fn test_binary_index_roundtrip_and_c_abi_match_bass() {
    let tmp_dir = std::env::temp_dir().join("natokeio_groove_matcher_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let idx_path = tmp_dir.join("natokeio_sample_index.bin");
    let entries = build_fixture_index();
    write_sample_index(&idx_path, &entries).expect("write_sample_index failed");
    let loaded = read_sample_index(&idx_path).expect("read_sample_index failed");
    assert_eq!(loaded.len(), entries.len());

    let bass_path = tmp_dir.join("sub_f1.wav");
    let buf = synth_decayed_bass(43.6535, 44_100, 0.9, 600.0, false);
    write_wav_24bit(&bass_path, &buf).unwrap();

    let out_xpm = tmp_dir.join("matched_kit.xpm");
    let c_bass = CString::new(bass_path.to_str().unwrap()).unwrap();
    let c_idx = CString::new(idx_path.to_str().unwrap()).unwrap();
    let c_out = CString::new(out_xpm.to_str().unwrap()).unwrap();

    let rc = unsafe { mpc_forge_match_bass(c_bass.as_ptr(), c_idx.as_ptr(), c_out.as_ptr()) };
    assert_eq!(rc, 0, "mpc_forge_match_bass C-ABI failed with {}", rc);

    let xml = std::fs::read_to_string(&out_xpm).unwrap();
    validate_xpm_xml(&xml).expect("C-ABI generated .xpm invalid");
    assert!(xml.contains("<TuneCoarse>"));
    assert!(xml.contains("<Cutoff>"));
    assert!(xml.contains("<Decay>"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
