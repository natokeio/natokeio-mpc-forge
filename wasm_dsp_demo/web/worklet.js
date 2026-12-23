// Zero-Allocation Rust WASM SIMD128 AudioWorkletProcessor
// Receives pre-fetched WASM binary via processorOptions.wasmBytes so it runs cleanly
// in all AudioWorkletGlobalScopes (Chrome, Edge, Firefox, iPhone Safari 16.4+) without COOP/COEP.

class NatokeioWasmDspProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.ready = false;
    this.exports = null;
    this.memF32 = null;
    this.lOff = 0;
    this.rOff = 0;
    this.tOff = 0;
    this.frameCount = 0;
    this.pendingParams = [];
    this.pendingPreset = 0;
    this.emaUs = 0;
    this.maxUs = 0;
    this.waveOut = new Float32Array(128);
    this.waveIn = new Float32Array(128);

    const wasmBytes = options && options.processorOptions && options.processorOptions.wasmBytes;
    const initPreset = (options && options.processorOptions && options.processorOptions.preset) || 0;
    this.pendingPreset = initPreset;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "param") {
        if (this.ready) {
          this.exports.dsp_set_param(msg.id, msg.value);
        } else {
          this.pendingParams.push(msg);
        }
      } else if (msg.type === "preset") {
        if (this.ready) {
          this.exports.dsp_set_preset(msg.id);
        } else {
          this.pendingPreset = msg.id;
        }
      } else if (msg.type === "resetPeak") {
        this.maxUs = 0;
      }
    };

    if (wasmBytes) {
      WebAssembly.instantiate(wasmBytes, {})
        .then(({ instance }) => {
          this.exports = instance.exports;
          this.exports.dsp_init(sampleRate);
          this.exports.dsp_set_preset(this.pendingPreset);
          for (let i = 0; i < this.pendingParams.length; i++) {
            const p = this.pendingParams[i];
            this.exports.dsp_set_param(p.id, p.value);
          }
          this.pendingParams.length = 0;
          this.lOff = this.exports.dsp_left_ptr() >>> 2;
          this.rOff = this.exports.dsp_right_ptr() >>> 2;
          this.tOff = this.exports.dsp_telemetry_ptr() >>> 2;
          this.memF32 = new Float32Array(this.exports.memory.buffer);
          this.ready = true;
          this.port.postMessage({ type: "ready", sampleRate });
        })
        .catch((err) => {
          this.port.postMessage({ type: "error", message: String(err) });
        });
    }
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const outL = output[0];
    const outR = output.length > 1 ? output[1] : output[0];
    const frames = outL.length;

    const inL = input && input.length > 0 ? input[0] : null;
    const inR = input && input.length > 1 ? input[1] : inL;

    if (!this.ready || !inL) {
      if (inL) {
        outL.set(inL);
        if (output.length > 1) outR.set(inR);
      } else {
        outL.fill(0);
        if (output.length > 1) outR.fill(0);
      }
      return true;
    }

    // Refresh Float32Array view only if WASM linear memory grew (should never happen at RT)
    if (this.memF32.buffer !== this.exports.memory.buffer) {
      this.memF32 = new Float32Array(this.exports.memory.buffer);
    }

    const mem = this.memF32;
    const lOff = this.lOff;
    const rOff = this.rOff;

    for (let i = 0; i < frames; i++) {
      mem[lOff + i] = inL[i];
      mem[rOff + i] = inR[i];
    }

    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    this.exports.dsp_process(frames);
    const dtUs = typeof performance !== "undefined" ? (performance.now() - t0) * 1000.0 : 0;

    if (dtUs > 0) {
      this.emaUs = this.emaUs === 0 ? dtUs : this.emaUs * 0.92 + dtUs * 0.08;
      if (dtUs > this.maxUs) this.maxUs = dtUs;
    }

    for (let i = 0; i < frames; i++) {
      outL[i] = mem[lOff + i];
      if (output.length > 1) outR[i] = mem[rOff + i];
    }

    this.frameCount++;
    // Post telemetry at ~30 Hz (every 12 quanta @ 48 kHz = ~32 ms)
    if ((this.frameCount % 12) === 0) {
      const tOff = this.tOff;
      for (let i = 0; i < frames; i++) {
        this.waveIn[i] = inL[i];
        this.waveOut[i] = outL[i];
      }
      this.port.postMessage({
        type: "telemetry",
        inPeakDb: mem[tOff],
        outPeakDb: mem[tOff + 1],
        inRmsDb: mem[tOff + 2],
        outRmsDb: mem[tOff + 3],
        grDb: mem[tOff + 4],
        sibRatio: mem[tOff + 5],
        vad: mem[tOff + 6],
        phaseCorr: mem[tOff + 7],
        noiseFloorDb: mem[tOff + 8],
        gateDb: mem[tOff + 9],
        simd128: mem[tOff + 10] > 0.5,
        blocks: mem[tOff + 11],
        emaUs: this.emaUs,
        maxUs: this.maxUs,
        waveIn: Array.from(this.waveIn),
        waveOut: Array.from(this.waveOut),
      });
    }

    return true;
  }
}

registerProcessor("natokeio-wasm-dsp", NatokeioWasmDspProcessor);
