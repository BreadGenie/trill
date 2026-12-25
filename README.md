<div align="center" markdown="1">

<img src=".github/assets/trill-logo.svg" alt="Trill logo" width="80" />
<h1>Trill</h1>

**Real-time noise suppression for the browser**

<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat" /></a>

<a href="https://breadgenie.github.io/trill/">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset=".github/assets/trill-hero-dark.png">
        <img width="1000" alt="Trill demo comparing a noisy recording with the cleaned one" src=".github/assets/trill-hero-light.png">
    </picture>
</a>

[Live Demo](https://breadgenie.github.io/trill/) - [Benchmarks](benchmarks)

</div>

## Trill

Trill removes background noise from a microphone while you speak. It runs entirely in the browser, with no server involved.

### Key Features

- **Full-band audio**: Works at 48 kHz, so voices keep their natural detail.
- **Light**: A 2.9 MB download (gzipped) with no runtime dependencies.
- **Fast**: Takes about 0.8 ms to process each 10 ms of audio, and adds 40 ms of delay.
- **Handles quiet voices**: Soft speech is levelled before processing, so it isn't mistaken for noise.
- **Simple API**: Pass in a `MediaStream` and get a clean one back.

## Getting Started

### Installation

Trill is not on npm yet. Build the package from source:

```sh
git clone https://github.com/BreadGenie/trill
cd trill
pnpm install
pnpm build
pnpm pack
```

Then, in your app, install it and copy its assets to a public folder:

```sh
npm install ../trill/frappe-trill-0.1.0.tgz
mkdir -p public/trill
cp node_modules/@frappe/trill/assets/* public/trill/
```

### Usage

```ts
import { trill } from '@frappe/trill'

const microphone = await navigator.mediaDevices.getUserMedia({
  audio: { noiseSuppression: false },
})
const clean = await trill(microphone, { baseUrl: '/trill' })

// Use clean.stream in a call or a recording

clean.dispose()
```

To share an `AudioContext`, pass it as `context`. It must run at 48 kHz, and Trill won't close it.

<details>
<summary>Using the AudioWorklet node directly</summary>

```ts
import { createTrillWorklet } from '@frappe/trill'

const context = new AudioContext({ sampleRate: 48000 })
const worklet = await createTrillWorklet(context, { baseUrl: '/trill' })

source.connect(worklet.node)
worklet.node.connect(destination)
await worklet.ready

worklet.reset() // Clear the state between recordings
worklet.dispose()
```

Audio passes through unprocessed until the model is ready. Set `bypassUntilReady: false` to output silence instead.

</details>

### Experimental v6 Models (Opt-In)

`trill_v5.sflt` remains the production default. Three experimental SFLT v6 weights are also bundled for opt-in testing:

- **`trill_v6_m2.sflt`** (`3.3 MB` gz): Signed EQ, dereverb, soft limiter, and optional personalized voice isolation (`trill_spkenc.sflt`, `0.6 MB` gz).
- **`trill_v6_m3.sflt`** (`3.4 MB` gz): Everything in M2 plus causal declipping (`+3.26 dB` SI-SDR on hard-clipped speech) and 8/16 → 48 kHz bandwidth extension.
- **`trill_v6_m4.sflt`** (`3.5 MB` gz): Everything in M3 (bit-exact `0.0` on single-mic calls) plus hybrid acoustic echo cancellation (causal 0–420 ms GCC-PHAT coarse delay estimator + 240 ms two-path Shadow/Main ES-PBFDAF linear AEC + compact causal 39K-param neural residual suppressor, `~0.62 ms/frame` SIMD WASM).

```ts
import { createSpeakerEnroller, trill } from '@frappe/trill'

// Enroll a speaker from >= 0.5s (recommended 2–4s) of 48 kHz mono PCM
const enroller = await createSpeakerEnroller({ baseUrl: '/trill' })
const speakerEmbedding = enroller.enroll(enrollmentPcm48k)
enroller.dispose()

// Opt into experimental v6 M3 with optional voice isolation
const clean = await trill(microphone, {
  baseUrl: '/trill',
  weightsFile: 'trill_v6_m3.sflt',
  speakerEmbedding,
})

// Clear voice isolation at runtime
await clean.worklet.setSpeakerEmbedding(null)

// Opt into experimental v6 M4 hybrid neural AEC (2-input AudioWorklet: mic + far-end reference)
const cleanAec = await trill(microphone, {
  baseUrl: '/trill',
  weightsFile: 'trill_v6_m4.sflt',
  enableAec: true,
  farEndStream: remoteAudioStream,
})
```

> **Status & caveats:** In streaming WASM benchmarks, v6.1 M3 improves clean-speech PESQ/LSD, hard declipping, muffled speech, and combined 8 kHz + clipping over v5, but still trails v5 slightly on unenrolled VoiceBank+DEMAND (`18.73` vs `19.44 dB` SI-SDR) and two demo noise clips (`dog`, `vacuum`), and 8 kHz BWE has PESQ/listening tradeoffs. See [benchmarks/v6-promotion-gate.md](benchmarks/v6-promotion-gate.md) for the M2/M3 streaming WASM report and [benchmarks/m4-report.json](benchmarks/m4-report.json) for M4 hybrid AEC unseen-speaker DNS4 evaluation (`58.8 dB` far-only linear ERLE, `52.0 dB` nonlinear ERLE, `14.4 dB` converged / `12.2 dB` cold-start double-talk SI-SDR, `-0.35 dB` zero-echo headphone gain error). M4 still exhibits residual transient speech attenuation (`7–10%` mean active frames dropped `>6 dB` during double-talk, with individual clip/hangover runs up to `140–240 ms`), and real-room AECMOS and blinded listening validation remain pending.

## Benchmarks

Results on 40 clips from the VoiceBank+DEMAND test set. Higher is better.

| Model | Overall (DNSMOS) | Noise removal (DNSMOS) | Speech quality (PESQ) | SI-SDR |
| --- | ---: | ---: | ---: | ---: |
| Unprocessed | 2.67 | 3.13 | 1.97 | 8.3 dB |
| RNNoise | 2.89 | 3.83 | 2.21 | 12.4 dB |
| DTLN | 2.87 | 3.78 | 2.39 | 16.7 dB |
| DeepFilterNet3 | 3.15 | 4.05 | 3.12 | 19.3 dB |
| **Trill** | **3.16** | **4.06** | **3.20** | **19.4 dB** |

On five much noisier clips, Trill performs about the same as DeepFilterNet3 (2.94 and 2.96 overall). These scores measure the model without input levelling. See the [full reports](benchmarks).

## Development Setup

You need Node.js 22 and pnpm. To run the demo:

```sh
pnpm install
pnpm build
pnpm demo
```

Open `http://localhost:4173/demo/` in your browser.

To run the tests:

```sh
pnpm typecheck
pnpm test
```

To change the engine, install Rust and rebuild the WebAssembly files:

```sh
rustup target add wasm32-unknown-unknown
pnpm build:wasm
pnpm test:rust
```

## License

[MIT](LICENSE). The model weights are derived from DeepFilterNet3, see [third-party notices](THIRD_PARTY_NOTICES.md).
