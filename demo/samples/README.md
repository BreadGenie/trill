# Demo samples

Each clip is derived from public-domain LibriVox speech readings and CC0 Freesound noise recordings. All sources are free to reuse without attribution.

## Noise suppression samples

| Clip | Speech (LibriVox, public domain) | Noise (Freesound, CC0) | Speech-to-noise ratio |
| --- | --- | --- | --- |
| `cafe.mp3` | How Many Feathers Has a Bird? | [Ambience_Restaurant_01 by BenDrain](https://freesound.org/s/488055/) | 8 dB |
| `keyboard.mp3` | Remarkable Weather of 1911 | [Typing on a keyboard by SamsterBirdies](https://freesound.org/s/489424/) | 3 dB |
| `vacuum.mp3` | Wild Flowers We Know | [vacuum cleaner by hadescolossus](https://freesound.org/s/627541/) | 3 dB |
| `dog.mp3` | Fruit Growing in the Far North | [Barking Dog by SuperStudioBR](https://freesound.org/s/180977/) | 3 dB |

## Restoration samples (experimental v6 M3)

| Clip | Speech (LibriVox, public domain) | Degradation | Target feature |
| --- | --- | --- | --- |
| `phone.mp3` | The First Atlantic Flight | G.711 μ-law 8 kHz telephony round-trip (4 kHz cutoff) | Bandwidth extension (8 → 48 kHz) |
| `clipped.wav` | How to Design Airports | Hard clipping at 24% peak (lossless 16-bit PCM WAV) | Pre-DF3 declipping |

## Echo cancellation samples

Lossless 48 kHz stereo FLAC pairs: left channel = microphone input (near-end voice + delayed, reverberant, nonlinearly distorted laptop speaker echo), right channel = clean far-end speaker reference.

| Clip | Far-end speaker (LibriVox) | Near-end speaker (LibriVox) | Acoustic path |
| --- | --- | --- | --- |
| `echo-far.flac` | Surrealism in 1942 | *(silent)* | 55 ms delay, 160 Hz HPF + soft-clipped speaker, 140 ms room RIR |
| `echo-doubletalk.flac` | Surrealism in 1942 | Phantom Butterflies | 65 ms delay, 160 Hz HPF + soft-clipped speaker, 140 ms room RIR, +2 dB SER double-talk |

All readings come from LibriVox's [Short Nonfiction Collection, Vol. 105](https://archive.org/details/snf105_2504_librivox).
