use natokeio_mpc_forge::dsp_simd::{simd_raised_cosine_fade, DspParamUpdate, SimdDspEngine};
use natokeio_mpc_forge::groove_matcher::match_bass_to_index;
use natokeio_mpc_forge::quantize::{quantize_midi_file, GridDivision, QuantizeConfig};
use natokeio_mpc_forge::slicer::{slice_bass_wav, SliceConfig};
use natokeio_mpc_forge::stem_cuda::{check_cuda_worker_status, extract_bass_stem, StemCudaConfig};
use natokeio_mpc_forge::vocal_dynamics::process_vocal_wav;
use natokeio_mpc_forge::vocal_fx_strip::{process_fx_strip_wav, DelayDivision};
use natokeio_mpc_forge::xpm_export::{
    generate_drum_xpm, generate_keygroup_xpm, generate_matched_kit_xpm, write_xpm_file,
};
use std::f32::consts::PI;
use std::path::PathBuf;
use std::process::ExitCode;

fn print_usage() {
    eprintln!(
        "mpc-forge 0.1.0 — NATOKEIO Dual-Arch (Haswell AVX2 / ARMv7-A NEON) MPC X Audio & MIDI Engine

USAGE:
  mpc-forge extract-stem --input <track.wav> --out-dir <dir> [--model htdemucs] [--device cuda]
  mpc-forge slice-bass   --input <bass.wav>  --out-dir <dir> --bpm <120> --bars <1.0>
                         [--sub-mono <true|false>] [--drive <0.0..1.0>] [--query <str>]
                         [--program-name <name>] [--xpm-mode <both|drum|keygroup>]
  mpc-forge quantize     --input <in.mid> --output <out.mid> --grid <1/4|1/8|1/16|1/32>
                         --strength <0.0..1.0> --deadband-ms <8.0> --swing <0.50..0.75> [--bpm <120>]
  mpc-forge match-bass   --bass <bass.wav> --index <natokeio_sample_index.bin> --out <matched_kit.xpm>
  mpc-forge vocal-level  --in <vocal.wav> --out <leveled_vocal.wav> [--ceiling -1.0] [--auto]
  mpc-forge fx-strip     --in <in.wav> --out <out.wav> --low <db> --mid <db> --high <db>
                         --echo <0..0.75> --delay-mix <0..0.5> --bpm <bpm> [--delay-div 1/8|1/8D|1/4|slapback] [--hpf]
  mpc-forge bench-simd   (RT zero-alloc SIMD DSP + YIN 55 Hz A1 smoke test)
  mpc-forge probe-cuda"
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn run_bench_simd() -> ExitCode {
    let sr = 44_100u32;
    let n = 4096usize;
    let (mut engine, mut tx) = SimdDspEngine::new(sr, n);
    let _ = tx.push(DspParamUpdate::Drive(0.35));
    let _ = tx.push(DspParamUpdate::SubMonoEnable(true));

    let mut left = vec![0.0_f32; n];
    let mut right = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let sub = (2.0 * PI * 55.0 * t).sin() * 0.8;
        left[i] = sub;
        right[i] = sub * 0.9;
    }

    let telem = engine.process_block(&mut left, &mut right);
    simd_raised_cosine_fade(&mut left, &mut right, sr, 3.0);
    let (pitch, sub_ratio) = engine.simd_yin_pitch_and_energy(&left);

    println!(
        "BENCH_SIMD_OK arch={} freq={:.2}Hz note={} ({:+.1}c) sub_40_90={:.2} corr={:.3} peak={:.3}",
        std::env::consts::ARCH,
        pitch.freq_hz,
        pitch.note_name,
        pitch.cents_offset,
        sub_ratio,
        telem.phase_correlation,
        telem.peak_left.max(telem.peak_right)
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(1);
    }

    match args[1].as_str() {
        "bench-simd" => run_bench_simd(),
        "probe-cuda" => {
            let cfg = StemCudaConfig::default();
            match check_cuda_worker_status(&cfg) {
                Ok(msg) => {
                    println!("CUDA_WORKER_OK: {}", msg);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("CUDA_WORKER_UNAVAILABLE: {}", e);
                    ExitCode::from(2)
                }
            }
        }
        "fx-strip" => {
            let input = match get_arg(&args, "--in").or_else(|| get_arg(&args, "--input")) {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --in <in.wav>");
                    return ExitCode::from(1);
                }
            };
            let output = match get_arg(&args, "--out").or_else(|| get_arg(&args, "--output")) {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --out <out.wav>");
                    return ExitCode::from(1);
                }
            };
            let low_db = get_arg(&args, "--low")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let mid_db = get_arg(&args, "--mid")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let high_db = get_arg(&args, "--high")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let echo_fb = get_arg(&args, "--echo")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.28);
            let delay_mix = get_arg(&args, "--delay-mix")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.18);
            let bpm = get_arg(&args, "--bpm")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(120.0);
            let div = match get_arg(&args, "--delay-div") {
                Some(s) => match DelayDivision::from_str(&s) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("{}", e);
                        return ExitCode::from(1);
                    }
                },
                None => DelayDivision::Eighth,
            };
            let rumble_hpf = has_flag(&args, "--hpf");

            match process_fx_strip_wav(
                &input, &output, low_db, mid_db, high_db, rumble_hpf, echo_fb, delay_mix, div, bpm,
            ) {
                Ok(()) => {
                    println!(
                        "FX_STRIP_OK eq=({:+.1}/{:+.1}/{:+.1}dB) hpf75={} echo_fb={:.2} delay_mix={:.2} div={:?} bpm={:.1} out={}",
                        low_db, mid_db, high_db, rumble_hpf, echo_fb, delay_mix, div, bpm, output.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("FX_STRIP_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "vocal-level" => {
            let input = match get_arg(&args, "--in").or_else(|| get_arg(&args, "--input")) {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --in <vocal.wav>");
                    return ExitCode::from(1);
                }
            };
            let output = match get_arg(&args, "--out").or_else(|| get_arg(&args, "--output")) {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --out <leveled_vocal.wav>");
                    return ExitCode::from(1);
                }
            };
            let ceiling_db = get_arg(&args, "--ceiling")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(-1.0);
            let use_auto = has_flag(&args, "--auto") || true;

            match process_vocal_wav(&input, &output, ceiling_db, use_auto) {
                Ok(rep) => {
                    let r = rep.recommendation;
                    println!(
                        "VOCAL_LEVEL_OK mode={} thresh={:.1}dB ratio={:.1}:1 knee={:.1}dB atk={:.1}ms rel={:.1}ms makeup={:+.1}dB ceiling={:.1}dBFS | crest={:.1}->{:.1}dB (-{:.1}dB) | out_peak={:.2}dBFS | sibilance_warn={} | out={}",
                        if r.is_high_dynamics_rap { "RAP_HIGH_DYN" } else { "MELODIC_BALANCED" },
                        r.threshold_db,
                        r.ratio,
                        r.knee_db,
                        r.attack_ms,
                        r.release_ms,
                        r.makeup_db,
                        r.limiter_ceiling_db,
                        r.crest_db,
                        rep.out_crest_db,
                        rep.crest_reduction_db,
                        rep.out_peak_db,
                        r.sibilance_warning,
                        output.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("VOCAL_LEVEL_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "match-bass" => {
            let bass = match get_arg(&args, "--bass") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --bass");
                    return ExitCode::from(1);
                }
            };
            let index = match get_arg(&args, "--index") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --index");
                    return ExitCode::from(1);
                }
            };
            let out = match get_arg(&args, "--out") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --out");
                    return ExitCode::from(1);
                }
            };
            let prog_name = out
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("NATOKEIO_MATCHED_KIT")
                .to_string();

            match match_bass_to_index(&bass, &index) {
                Ok(kit) => {
                    let xml = generate_matched_kit_xpm(&prog_name, &kit);
                    if let Err(e) = write_xpm_file(&out, &xml) {
                        eprintln!("XPM_ERROR: {}", e);
                        return ExitCode::from(1);
                    }
                    println!(
                        "MATCH_BASS_OK root={} ({:.2}Hz) decay={:.0}ms sub_ratio={:.2} swing={:.2} | kick={} (HPF={:.0}Hz) | snare={} (tune={:+}st) | hihat={} | chops={} | xpm={}",
                        kit.bass_profile.root_note_name,
                        kit.bass_profile.freq_hz,
                        kit.bass_profile.decay_ms,
                        kit.bass_profile.sub_energy_ratio,
                        kit.bass_profile.estimated_swing,
                        kit.kick.sample_name,
                        kit.kick.cutoff_hz,
                        kit.snare.sample_name,
                        kit.snare.tune_coarse,
                        kit.hihat.sample_name,
                        kit.chops.len(),
                        out.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("MATCH_BASS_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "extract-stem" => {
            let input = match get_arg(&args, "--input") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --input");
                    return ExitCode::from(1);
                }
            };
            let out_dir = PathBuf::from(
                get_arg(&args, "--out-dir").unwrap_or_else(|| "./stems_out".to_string()),
            );
            let mut cfg = StemCudaConfig::default();
            if let Some(m) = get_arg(&args, "--model") {
                cfg.model = m;
            }
            if let Some(d) = get_arg(&args, "--device") {
                cfg.device = d;
            }
            match extract_bass_stem(&input, &out_dir, &cfg) {
                Ok(res) => {
                    println!(
                        "STEM_OK bass_wav={} model={} device={}",
                        res.bass_wav.display(),
                        res.model,
                        res.device
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("STEM_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "slice-bass" => {
            let input = match get_arg(&args, "--input") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --input");
                    return ExitCode::from(1);
                }
            };
            let out_dir = PathBuf::from(
                get_arg(&args, "--out-dir").unwrap_or_else(|| "./mpc_slices".to_string()),
            );
            let mut cfg = SliceConfig::default();
            if let Some(v) = get_arg(&args, "--bpm") {
                cfg.bpm = v.parse().unwrap_or(120.0);
            }
            if let Some(v) = get_arg(&args, "--bars") {
                cfg.bars_per_slice = v.parse().unwrap_or(1.0);
            }
            if let Some(v) = get_arg(&args, "--sub-mono") {
                cfg.enable_sub_mono = v != "false" && v != "0";
            }
            if let Some(v) = get_arg(&args, "--drive") {
                cfg.tanh_drive = v.parse().unwrap_or(0.0);
            }
            cfg.query_filter = get_arg(&args, "--query");

            let program_name =
                get_arg(&args, "--program-name").unwrap_or_else(|| "NATOKEIO_BASS".to_string());
            let xpm_mode = get_arg(&args, "--xpm-mode").unwrap_or_else(|| "both".to_string());

            match slice_bass_wav(&input, &out_dir, &cfg) {
                Ok(slices) => {
                    if slices.is_empty() {
                        eprintln!("SLICE_ERROR: No audible slices found");
                        return ExitCode::from(1);
                    }
                    if xpm_mode == "both" || xpm_mode == "drum" {
                        let drum_xml = generate_drum_xpm(&format!("{}_DRUM", program_name), &slices);
                        let drum_path = out_dir.join(format!("{}_DRUM.xpm", program_name));
                        if let Err(e) = write_xpm_file(&drum_path, &drum_xml) {
                            eprintln!("XPM_ERROR: {}", e);
                            return ExitCode::from(1);
                        }
                        println!("XPM_DRUM={}", drum_path.display());
                    }
                    if xpm_mode == "both" || xpm_mode == "keygroup" {
                        let kg_xml =
                            generate_keygroup_xpm(&format!("{}_KG", program_name), &slices[0]);
                        let kg_path = out_dir.join(format!("{}_KG.xpm", program_name));
                        if let Err(e) = write_xpm_file(&kg_path, &kg_xml) {
                            eprintln!("XPM_ERROR: {}", e);
                            return ExitCode::from(1);
                        }
                        println!("XPM_KEYGROUP={}", kg_path.display());
                    }
                    println!(
                        "SLICE_OK count={} root={} ({:.2} Hz, {:+.1}c)",
                        slices.len(),
                        slices[0].pitch.note_name,
                        slices[0].pitch.freq_hz,
                        slices[0].pitch.cents_offset
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("SLICE_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "quantize" => {
            let input = match get_arg(&args, "--input") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --input");
                    return ExitCode::from(1);
                }
            };
            let output = match get_arg(&args, "--output") {
                Some(p) => PathBuf::from(p),
                None => {
                    eprintln!("Missing --output");
                    return ExitCode::from(1);
                }
            };
            let mut cfg = QuantizeConfig::default();
            if let Some(v) = get_arg(&args, "--grid") {
                match GridDivision::from_str(&v) {
                    Ok(g) => cfg.grid = g,
                    Err(e) => {
                        eprintln!("{}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            if let Some(v) = get_arg(&args, "--strength") {
                cfg.strength = v.parse().unwrap_or(0.65);
            }
            if let Some(v) = get_arg(&args, "--deadband-ms") {
                cfg.deadband_ms = v.parse().unwrap_or(8.0);
            }
            if let Some(v) = get_arg(&args, "--swing") {
                cfg.swing = v.parse().unwrap_or(0.54);
            }
            if let Some(v) = get_arg(&args, "--bpm") {
                cfg.bpm = v.parse().unwrap_or(120.0);
            }

            match quantize_midi_file(&input, &output, &cfg) {
                Ok(rep) => {
                    println!(
                        "QUANTIZE_OK notes={} quantized={} deadband_preserved={} avg_shift_ms={:.2} out={}",
                        rep.notes_total,
                        rep.notes_quantized,
                        rep.notes_preserved_deadband,
                        rep.avg_abs_shift_ms,
                        output.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("QUANTIZE_ERROR: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            print_usage();
            ExitCode::from(1)
        }
    }
}
