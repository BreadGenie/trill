# Trill (`@frappe/trill`)

**Trill: real-time 48 kHz browser noise suppression in zero-dependency Rust WASM SIMD**

Trill runs causal, full-band 48 kHz speech enhancement directly inside an `AudioWorklet` with zero runtime dependencies, zero external ML runtimes, and deterministic bit-exact `reset()`.

## Headline Metrics

| Metric | Value |
| --- | --- |
| Total download (gzip) | **2.86 MiB** (`2.83 MiB` weights + `26.9 KB` SIMD WASM) |
| WASM binary | `76.4 KB` raw / `26.9 KB` gzip (SIMD), `71.7 KB` raw / `22.2 KB` gzip (Scalar) |
| Frame time (V8 SIMD) | `0.71 ms` median / `0.79 ms` mean per `10 ms` frame (`480` samples @ `48 kHz`) |
| Real-time factor (V8 SIMD) | **0.079** (`~12.6x` faster than real time; Scalar `RTF 0.330`) |
| Linear memory | `13.2 MB` |
| Numerical parity vs PyTorch | `3.87e-7` max abs error (SIMD), `3.58e-7` (Scalar), `reset()` error `0` |

### VBD-40 (40 clips, 95.95 s @ 48 kHz)

| Model | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | WB-PESQ | STOI | SI-SDR 48k (dB) | SI-SDR 16k (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| noisy | 3.297 | 3.131 | 2.669 | 1.971 | 0.921 | 8.31 | 8.35 |
| RNNoise | 3.243 | 3.830 | 2.894 | 2.213 | 0.899 | 12.38 | 12.31 |
| DTLN | 3.231 | 3.783 | 2.866 | 2.391 | 0.926 | 16.66 | 17.05 |
| DeepFilterNet3 | 3.412 | 4.049 | 3.146 | 3.119 | 0.946 | 19.32 | 19.36 |
| **Trill v5 (WASM)** | **3.420** | **4.061** | **3.158** | **3.197** | **0.946** | **19.44** | **19.48** |

### Brutal 5 (66.75 s @ 48 kHz)

| Model | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL |
| --- | ---: | ---: | ---: |
| noisy | 2.806 | 1.755 | 1.813 |
| RNNoise | 3.106 | 3.910 | 2.803 |
| DTLN | 3.185 | 3.355 | 2.621 |
| DeepFilterNet3 | 3.305 | 3.844 | 2.957 |
| **Trill v5 (WASM)** | **3.286** | **3.847** | **2.937** |

Full reports live in [`benchmarks/vbd40-report.md`](benchmarks/vbd40-report.md), [`benchmarks/brutal-report.md`](benchmarks/brutal-report.md), and [`benchmarks/model-manifest.json`](benchmarks/model-manifest.json).

## Live Demo

Try the hosted browser demo at [`https://breadgenie.github.io/trill/`](https://breadgenie.github.io/trill/), or run it locally with zero extra dependencies:

```bash
pnpm build
pnpm demo
```

Then open `http://localhost:4173/demo/` for live microphone processing with synthesized background noise, split-screen 0–24 kHz spectrogram, synced A/B playback, and direct WASM file processing.

## Quickstart

Install the package:

```bash
npm install @frappe/trill
```

Copy the runtime assets from `node_modules/@frappe/trill/assets/` to a static public directory served by your app (default `/trill/`):

```bash
cp node_modules/@frappe/trill/assets/* public/trill/
```

The assets directory contains:
- `trill-worklet-processor.js` — `AudioWorkletProcessor` with ring buffering between 128-sample Web Audio blocks and 480-sample model frames
- `trill_simd.wasm` — `wasm32` SIMD128 engine
- `trill_scalar.wasm` — scalar fallback automatically selected when `supportsWasmSimd()` returns `false`
- `trill_v5.sflt` — quantized `SFLT` v5 model weights

### One-line `MediaStream` API

```ts
import { trill } from '@frappe/trill'

const micStream = await navigator.mediaDevices.getUserMedia({ audio: true })
const handle = await trill(micStream, { baseUrl: '/trill' })

// Use handle.stream in WebRTC / MediaRecorder / AudioContext
// ...

handle.dispose()
```

Pass an existing 48 kHz `AudioContext` via `{ context }` to share a single audio graph; `dispose()` leaves caller-provided contexts open.

### Low-level `AudioWorklet` API

```ts
import { createTrillWorklet } from '@frappe/trill'

const context = new AudioContext({ sampleRate: 48000 })
const worklet = await createTrillWorklet(context, {
  baseUrl: '/trill',
  bypassUntilReady: true,
})

source.connect(worklet.node)
worklet.node.connect(destination)
await worklet.ready

worklet.reset()
worklet.dispose()
```

## Architecture

- **Backbone**: Fine-tuned DeepFilterNet3 (dual-licensed MIT / Apache-2.0) running causally at 48 kHz (`N_FFT = 960`, `HOP_LEN = 480`, `32` ERB bands, `96` DF bins, DF order `5`).
- **Residual Head**: `LearnedCorrectionNet` (`80,576` parameters) consuming the 512-dim backbone embedding and per-band log-energy features to apply bounded ERB attenuation/recovery and cosine-tapered complex residual refinement.
- **Quantization (`SFLT` v5)**: Mixed `keep_df_mixed_int8_fp16` packing (`7` INT8 tensors for large ERB/FC layers, `39` FP16 tensors keeping DF decoder precision intact, `29` FP32 bias/norm tensors) totaling `3.09 MiB` raw / `2.83 MiB` gzip.
- **Engine**: `#![no_std]` Rust crate (`trill-wasm`) with a custom free-list allocator, split-radix/prime-factor 960-point real FFT, custom transcendental math, and handwritten `v128` SIMD kernels with scalar fallback.

## Building From Source

```bash
rustup target add wasm32-unknown-unknown
pnpm install
pnpm build:wasm
pnpm test:rust
pnpm bench:wasm
pnpm typecheck
pnpm build
pnpm test
```

## License & Attribution

Code and SDK are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 BreadGenie`).

The shipped `assets/trill_v5.sflt` weights derive from the DeepFilterNet3 pretrained backbone by Hendrik Schröter et al. (dual-licensed MIT / Apache-2.0). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full license texts.
