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
