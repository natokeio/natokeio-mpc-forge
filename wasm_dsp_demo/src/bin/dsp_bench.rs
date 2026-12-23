use natokeio_wasm_dsp::{NatokeioDspEngine, MAX_BLOCK, TELEMETRY_LEN};
use std::f32::consts::PI;
use std::time::Instant;

fn read_max_cpu_temp_c() -> Option<f32> {
    let mut max_c: Option<f32> = None;
    if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
        for e in entries.flatten() {
            let p = e.path();
            if let Ok(files) = std::fs::read_dir(&p) {
                for f in files.flatten() {
                    let name = f.file_name();
                    let s = name.to_string_lossy();
                    if s.starts_with("temp") && s.ends_with("_input") {
                        if let Ok(txt) = std::fs::read_to_string(f.path()) {
                            if let Ok(mc) = txt.trim().parse::<f32>() {
                                let c = mc / 1000.0;
                                if c > 5.0 && c < 120.0 {
                                    max_c = Some(max_c.map_or(c, |m| m.max(c)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    max_c
}

fn main() {
    if let Some(t) = read_max_cpu_temp_c() {
        if t >= 80.0 {
            eprintln!("THERMAL ABORT: CPU {:.1} C >= 80.0 C", t);
            std::process::exit(2);
        }
    }

    let sr = 48_000.0_f32;
    let blocks = 50_000usize; // 133.33 seconds of 48 kHz stereo audio
    let mut eng = NatokeioDspEngine::new(sr);
    eng.apply_preset(0); // VoIP / Call Center Clean Voice

    let mut l_src = [0.0_f32; MAX_BLOCK];
    let mut r_src = [0.0_f32; MAX_BLOCK];
    for i in 0..MAX_BLOCK {
        let t = i as f32 / sr;
        let voice = 0.35 * (2.0 * PI * 220.0 * t).sin()
            + 0.20 * (2.0 * PI * 680.0 * t).sin()
            + 0.12 * (2.0 * PI * 2400.0 * t).sin();
        let noise = 0.03 * (2.0 * PI * 7100.0 * t).sin();
        l_src[i] = voice + noise;
        r_src[i] = voice * 0.96 - noise;
    }

    let mut tel = [0.0_f32; TELEMETRY_LEN];
    let mut times_ns = Vec::with_capacity(blocks);

    // Warmup
    for _ in 0..2000 {
        let mut l = l_src;
        let mut r = r_src;
        eng.process_block(&mut l, &mut r, &mut tel);
    }

    let t_total = Instant::now();
    for b in 0..blocks {
        if b % 10_000 == 0 {
            if let Some(t) = read_max_cpu_temp_c() {
                if t >= 80.0 {
                    eprintln!("THERMAL ABORT mid-bench: {:.1} C", t);
                    std::process::exit(2);
                }
            }
        }
        let mut l = l_src;
        let mut r = r_src;
        let t0 = Instant::now();
        eng.process_block(&mut l, &mut r, &mut tel);
        times_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let total_s = t_total.elapsed().as_secs_f64();
    times_ns.sort_unstable();

    let p50_us = times_ns[blocks / 2] as f64 / 1000.0;
    let p99_us = times_ns[(blocks * 99) / 100] as f64 / 1000.0;
    let mean_us = (total_s * 1e6) / blocks as f64;
    let quantum_us = (MAX_BLOCK as f64 / sr as f64) * 1e6; // 2666.67 us
    let rt_factor = quantum_us / mean_us;
    let cpu_pct = (mean_us / quantum_us) * 100.0;
    let max_temp = read_max_cpu_temp_c().unwrap_or(0.0);

    println!(
        "{{\"blocks\":{},\"sample_rate\":48000,\"block_frames\":{},\"quantum_us\":{:.2},\"mean_us\":{:.3},\"p50_us\":{:.3},\"p99_us\":{:.3},\"realtime_factor\":{:.1},\"cpu_budget_pct\":{:.3},\"out_peak_db\":{:.2},\"max_cpu_temp_c\":{:.1}}}",
        blocks, MAX_BLOCK, quantum_us, mean_us, p50_us, p99_us, rt_factor, cpu_pct, tel[1], max_temp
    );
}
