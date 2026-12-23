# Natokeio MPC Forge — Dual-Arch SIMD & WASM SIMD128 Real-Time Audio DSP

[![Live Browser Demo](https://img.shields.io/badge/LIVE_DEMO-natokeio.com%2Fdsp-39ff14?style=for-the-badge)](https://natokeio.com/dsp/)
[![Rust](https://img.shields.io/badge/Rust-Zero--Alloc_RT_DSP-orange?style=for-the-badge)](https://www.rust-lang.org/)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2_%7C_NEON_%7C_WASM128-00e5ff?style=for-the-badge)](https://natokeio.com/dsp/)

Zero-allocation, lock-free real-time audio DSP engine written in Rust, targeting **x86-64 Haswell AVX2/FMA**, **ARMv7-A / ARM64 NEON** (embedded Linux / Akai MPC Standalone), and **WebAssembly SIMD128 (`AudioWorklet`)** for zero-install browser VoIP & broadcast audio processing.

**Try it live in your browser (zero install, works on Windows, macOS, Linux & iPhone Safari):**
**https://natokeio.com/dsp/**

---

## Verified Benchmarks (128-frame Stereo Quantum @ 48 kHz = 2,666.67 µs Budget)

Measured on Intel Xeon E3-1231 v3 (Haswell 3.8 GHz, AVX2/FMA3), Rust `1.99.1`, Node/V8 `v24.21.0`, full 7-stage stereo DSP chain (85 Hz HPF → Adaptive Gate → 3-Band EQ → 7 kHz Sibilance De-Esser → Soft-Knee Compressor → Branchless SIMD Padé `tanh` Drive → `-1.0 dBFS` Brickwall Limiter → Phase Correlation):

| Runtime / Target | Mean / 128-Frame Block | p99 Latency | Real-Time Factor | Single-Core Budget | Binary / Notes |
|---|---:|---:|---:|---:|---|
| **Native Rust (Haswell AVX2 + FMA3)** | **7.94 µs** | **8.23 µs** | **335.8× RT** | **0.30 %** | 50,000 blocks, 0 heap allocs |
| **Browser Rust WASM SIMD128 (`v128`)** | **8.77 µs** | deterministic | **304.2× RT** | **0.33 %** | **69 KB `.wasm`**, 0 GC pauses, **1.97× vs JS** |
| **Browser Rust WASM Scalar Fallback** | 10.65 µs | deterministic | 250.4× RT | 0.40 % | 70 KB `.wasm` fallback |
| **Equivalent 7-Stage Pure JS (V8)** | 17.31 µs | GC-jittered | 154.1× RT | 0.65 % | Subject to main/worklet GC |

Key optimization: conditional `fmadd` eliminates software `libm::fmaf` calls on `wasm32` while preserving hardware `vfmadd213ps` on Haswell AVX2, combined with zero-`libm` IEEE-754 + 4th-order Horner `fast_log2` / `fast_exp2` (< 0.05 dB accuracy) and branchless Padé rational `tanh(x) = x(27 + x²) / (27 + 9x²)`.

---

## Architecture & Modules (`8,500+` LOC Rust)

```text
Input (Mic / WebRTC / DAW / WAV)
  ├── 85 Hz Butterworth HPF (DF-II Transposed)
  ├── Adaptive VoIP Noise Gate + RMS Noise Floor Tracker + VAD
  ├── 3-Band Broadcast Vocal EQ (100 Hz Shelf / 1.8 kHz Peak / 8.5 kHz Shelf)
  ├── 5-9 kHz Sibilance Detector (7.0 kHz Q=1.75 BP) & Dynamic De-Esser
  ├── Feed-Forward Soft-Knee Compressor + Makeup Gain (rtrb lock-free params)
  ├── Optional LR4 4th-Order Sub-Mono Crossover (< 120 Hz)
  └── Branchless SIMD Padé tanh Saturation + -1.0 dBFS Brickwall Limiter + Phase Meter
```

### Workspace Layout
- `src/dsp_simd.rs` — Branchless `wide::f32x8`/`f32x4` Padé `tanh`, `-1.0 dBFS` limiter, LR4 sub-mono crossover, raised-cosine micro-fades, FFT/YIN pitch engine.
- `src/vocal_dynamics.rs` — Lock-free `rtrb` soft-knee vocal compressor, 5–9 kHz sibilance recommender, SIMD brickwall limiter.
- `src/vocal_fx_strip.rs` — 3-band biquad EQ, BPM-synced analog-damped stereo delay (static ring buffer), 10 ms clickless crossfade bypass.
- `src/suite_dsp.rs` & `src/natokeio_bus.rs` — Multi-track spectral role classifier, frequency clash guard, shared atomic bus.
- `src/vst2_mpc_abi.rs` & `src/ffi_mpc.rs` — C ABI / VST2-compatible entrypoints + 16-parameter Q-Link mapping.
- `src/slicer.rs`, `src/quantize.rs`, `src/groove_matcher.rs`, `src/xpm_export.rs` — Transient/stem slicing, stepless quantizer, Akai MPC `.xpm` exporter.
- `plugins/natokeio_track_strip` & `plugins/natokeio_master_console` — Standalone `cdylib` plugin crates.
- `wasm_dsp_demo/` — Standalone zero-alloc `wasm32-unknown-unknown` (`+simd128` + scalar) AudioWorklet crate, native AVX2 benchmark binary (`dsp_bench`), and zero-dependency HTML5 + Canvas 60 FPS UI (`web/`).
- `tests/` — 6 integration test suites covering brickwall ceiling enforcement, auto-sidechain ducking, 3-band EQ accuracy, clickless bypass, VST2 ABI, and groove/slicer pipelines.

---

## Reproducible Build, Test & Benchmark

```bash
# 1. Run all core integration tests (AVX2/native)
cargo test

# 2. Run WASM DSP unit tests & native AVX2 benchmark (50,000 stereo blocks)
cd wasm_dsp_demo
cargo test
cargo run --release --bin dsp_bench

# 3. Build 69 KB WASM SIMD128 AudioWorklet binary
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --target wasm32-unknown-unknown --release --lib
```

---

## Author & B2B / OEM Licensing

**Tatu Kalliokuusi** — Independent Systems, Real-Time Audio DSP & Embedded Rust Engineer (Helsinki / Lempäälä, Finland)
- Live Demo: [https://natokeio.com/dsp/](https://natokeio.com/dsp/)
- Email: `t.kalliokuusi@gmail.com`
- Available for B2B contracting (Rust, SIMD/WASM, Real-Time Audio DSP, WebRTC media pipelines, Embedded Linux / CAN) and OEM DSP SDK licensing.
