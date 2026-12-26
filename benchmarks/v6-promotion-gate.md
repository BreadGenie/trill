# Trill v6 Streaming WASM Promotion Gate (`v5` vs `v6.0` vs `v6.1`)

End-to-end streaming evaluation through the shipping WebAssembly builds ([`assets/trill_simd.wasm`](../assets/trill_simd.wasm) and [`assets/trill_scalar.wasm`](../assets/trill_scalar.wasm)) at 48 kHz mono float32. Full aggregate metrics, paired win rates, and SHA-256 digests are in [`v6-promotion-gate.json`](v6-promotion-gate.json).

**Verdict: GO for experimental replacement of v6.0 M2/M3 with v6.1 (`M2.3b` / `M3.1`); KEEP `trill_v5.sflt` as production default.**

| Model | Recommendation | Decisive Evidence |
| --- | --- | --- |
| `trill_v5.sflt` | **Production default** | Still leads unenrolled VBD40 (`19.44` vs `18.73 dB` SI-SDR, `3.197` vs `2.988` WB-PESQ) and `demo_4` `dog`/`vacuum` |
| `trill_v6_m1.sflt` | **Hold** | Matches `v5` on VBD40/demo, but regresses G.711 8 kHz (`SI-SDR 17.10 → 6.25 dB`) |
| `trill_v6_m2.sflt` (**v6.1 M2.3b**) | **Experimental opt-in** | Recovers +3.21 dB VBD40 & +11.47 dB clean SI-SDR over v6.0 M2, flat clean HF (−0.02 dB), stronger unseen TSE (`4.52 dB` Colab export-quant) |
| `trill_v6_m3.sflt` (**v6.1 M3.1**) | **Experimental opt-in** | Frozen M2.3b backbone + calibrated BWE/declipping: beats `v5` on clean PESQ/LSD, clip (`+3.26 dB` SI-SDR / `+0.49` PESQ), combined 8k+clip, muffled PESQ/SI-SDR, and reverb OVRL |

---

## 1. Environment, Assets & Methodology

- **Host:** `Linux-7.3.0-21-1-ARCH-aarch64-with-glibc2.43`, Node `v26.15.1`, Python `3.11.18`.
- **Latency alignment:** All streaming WASM runners compensate the engine's 3-frame (**30.0 ms**) algorithmic latency before scoring, and reference metrics (WB-PESQ, STOI, SI-SDR) additionally search ±60 ms (residual mean lag is ~0.0 ms).
- **Dataset scope:** VBD40 and all 7 degraded stress conditions derive from the 40 paired VoiceBank+DEMAND test clips (2 speakers: `p232`, `p257`, 95.95 s total), plus 4 real demo recordings in [`demo/samples/`](../demo/samples/). Speaker-disjoint 30-speaker TSE and 28-clip BWE validation results from Colab export-matched quantization are labeled separately below.
- **Safety:** Both v6.1 binaries (`0x06`, 79 tensors; `0x0E`, 111 tensors) contain zero non-finite weights/scales, share byte-identical M2.3b backbone payloads, produce zero non-finite clips across 284 real recordings (72,861 frames/model), and remain finite on the NaN-injection frame plus 100 subsequent frames on both SIMD and scalar WASM.

| Asset | SHA-256 (prefix) | Gzip Size |
| --- | --- | ---: |
| `assets/trill_simd.wasm` | `86ab663655ce8e21` | 46.7 KB |
| `assets/trill_scalar.wasm` | `5d7857e62e39cd80` | 39.9 KB |
| `assets/trill_v5.sflt` | `57fe2231de07c9ee` | 2.83 MB |
| `assets/trill_v6_m1.sflt` (retired; superseded by v6.1) | `289a1f07cec86adf` | 2.84 MB |
| `assets/trill_v6_m2.sflt` (**v6.1 M2.3b**) | `168a76d0d18f32f2` | 3.33 MB |
| `assets/trill_v6_m3.sflt` (**v6.1 M3.1**) | `57b20a629d3448fc` | 3.41 MB |

---

## 2. General Noise Suppression (Streaming `trill_simd.wasm`)

### VoiceBank+DEMAND 40 Clips (via [`eval/benchmark.py`](../eval/benchmark.py) + [`rust/infer-wasm.mjs`](../rust/infer-wasm.mjs))

| Runner | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | WB-PESQ | STOI | SI-SDR 48k (dB) | SI-SDR 16k (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noisy` | 3.297 | 3.131 | 2.669 | 1.971 | 0.921 | 8.31 | 8.35 |
| `trill_v5` | 3.420 | **4.061** | **3.158** | **3.197** | 0.946 | **19.44** | **19.48** |
| `trill_v6_m1` | **3.422** | 4.059 | **3.158** | 3.143 | **0.947** | 19.20 | 19.30 |
| `trill_v6_m2` (v6.0) | 3.406 | 3.944 | 3.085 | 2.645 | 0.941 | 15.50 | 15.61 |
| `trill_v6_m3` (v6.0) | 3.406 | 3.944 | 3.084 | 2.647 | 0.941 | 15.50 | 15.61 |
| **`trill_v6_m2` (v6.1 M2.3b)** | 3.419 | 4.015 | 3.132 | 2.987 | 0.943 | 18.71 | 18.75 |
| **`trill_v6_m3` (v6.1 M3.1)** | 3.420 | 4.015 | 3.132 | 2.988 | 0.943 | 18.73 | 18.77 |

### Real Demo Samples (Non-Reference DNSMOS OVRL)

| Clip | Input | `trill_v5` | `v6.0 M3` | **`v6.1 M2.3b`** | **`v6.1 M3.1`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cafe` | 2.132 | 3.022 | 2.918 | 3.084 | **3.085** |
| `dog` | 2.499 | **3.294** | 3.217 | 2.982 | 2.981 |
| `keyboard` | 2.163 | 3.045 | 3.002 | **3.047** | **3.047** |
| `vacuum` | 2.540 | **3.217** | 3.097 | 3.029 | 3.029 |
| **Mean** | 2.333 | **3.144** | 3.059 | 3.035 | 3.035 |

---

## 3. Degraded & Clean Stress Suite (40 Clips × 7 Conditions, Shipping `trill_simd.wasm`)

Lower `LSD 4–16k` is better. Preserved-band `M3.1 vs M2.3b` SNR is measured below 3.2 kHz on `g711_8k_40` and below 3.5 kHz elsewhere.

| Condition | Model | OVRL | WB-PESQ | STOI | SI-SDR 48k | LSD 4–16k | 4–8k err (dB) | 8–16k err (dB) | Max Obs. Peak | M3 vs M2 `<3.5k` SNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **clean_40** | `trill_v5` | 3.213 | 4.473 | 0.991 | 36.89 | 2.52 | -0.21 | -0.16 | 0.495 | — |
| | `v6.0 M3` | **3.243** | 4.369 | 0.996 | 25.49 | 3.98 | +2.82 | +3.84 | 0.658 | 66.79 dB |
| | **`v6.1 M2.3b`** | 3.218 | **4.589** | **0.999** | **36.95** | **0.72** | -0.01 | -0.03 | 0.503 | — |
| | **`v6.1 M3.1`** | 3.218 | 4.583 | 0.998 | 36.90 | 0.79 | -0.01 | -0.03 | 0.589 | 64.37 dB |
| **clip_40** | `trill_v5` | 3.227 | 3.050 | 0.942 | 11.72 | 6.44 | -2.10 | -2.00 | 0.216 | — |
| | `v6.0 M3` | **3.256** | 3.386 | 0.967 | **14.99** | 5.47 | -0.42 | +0.29 | 0.419 | 9.85 dB (active) |
| | **`v6.1 M2.3b`** | 3.238 | 3.254 | 0.957 | 11.92 | **4.94** | -2.20 | -2.10 | 0.229 | — |
| | **`v6.1 M3.1`** | 3.223 | **3.544** | **0.969** | 14.98 | 5.72 | -2.22 | -2.36 | 0.330 | 15.23 dB (active) |
| **comb_g711_clip_40** | `trill_v5` | 3.109 | 1.795 | 0.858 | 9.70 | 35.97 | -18.97 | -33.33 | 0.230 | — |
| | `v6.0 M3` | 3.176 | 1.440 | 0.917 | 11.04 | **17.69** | +5.41 | +6.18 | 0.909 | 8.40 dB (active) |
| | **`v6.1 M2.3b`** | **3.231** | **2.558** | 0.937 | 10.55 | 29.67 | -19.06 | -29.34 | 0.239 | — |
| | **`v6.1 M3.1`** | 3.179 | 1.992 | **0.943** | **12.83** | 20.12 | -5.09 | -4.51 | 0.377 | 14.30 dB (active) |
| **g711_8k_40** | `trill_v5` | 3.173 | 2.926 | 0.947 | 17.10 | 42.52 | -25.36 | -54.84 | 0.517 | — |
| | `v6.0 M3` | **3.227** | 1.667 | 0.965 | 13.35 | **16.07** | +6.06 | +5.86 | 0.789 | 32.60 dB (`<3.2k`) |
| | **`v6.1 M2.3b`** | 3.201 | **3.612** | **0.992** | **22.29** | 37.53 | -22.26 | -49.55 | 0.579 | — |
| | **`v6.1 M3.1`** | 3.177 | 2.393 | 0.980 | 21.01 | 18.76 | -3.65 | -4.48 | 0.578 | 42.39 dB (`<3.2k`) |
| **opus_16k_40** | `trill_v5` | 3.204 | 3.516 | 0.965 | 16.71 | 33.02 | -2.65 | -23.45 | 0.555 | — |
| | `v6.0 M3` | **3.221** | 3.563 | 0.973 | 13.72 | **15.40** | +5.20 | +0.71 | 0.788 | 38.41 dB |
| | **`v6.1 M2.3b`** | 3.167 | **4.156** | **0.984** | **17.82** | 28.25 | -1.95 | -22.37 | 0.576 | — |
| | **`v6.1 M3.1`** | 3.154 | 3.589 | 0.978 | 17.63 | 19.74 | -1.22 | -10.03 | 0.574 | 46.89 dB |
| **muffled_40** | `trill_v5` | 3.203 | 3.766 | 0.977 | 18.17 | 29.00 | -12.60 | -28.17 | 0.500 | — |
| | `v6.0 M3` | **3.227** | 3.511 | 0.982 | 17.90 | **17.08** | -2.15 | -14.71 | 0.672 | 42.68 dB |
| | **`v6.1 M2.3b`** | 3.195 | **4.520** | **0.999** | **21.52** | 21.98 | -9.34 | -23.11 | 0.528 | — |
| | **`v6.1 M3.1`** | 3.164 | 3.886 | 0.988 | 21.18 | 20.26 | -10.20 | -21.35 | 0.529 | 43.29 dB |
| **reverb_40** | `trill_v5` | 2.786 | **1.532** | **0.824** | **-0.06** | 7.64 | -0.12 | -1.37 | 0.766 | — |
| | `v6.0 M3` | 2.708 | 1.528 | 0.822 | -0.29 | 7.61 | +1.95 | +0.76 | 0.906 | 60.67 dB |
| | **`v6.1 M2.3b`** | **2.814** | 1.505 | 0.817 | -0.52 | **7.03** | +1.82 | +0.03 | 0.923 | — |
| | **`v6.1 M3.1`** | **2.814** | 1.506 | 0.817 | -0.52 | 7.05 | +1.82 | +0.03 | 0.923 | 57.01 dB |

---

## 4. Speaker-Disjoint Colab Export-Quantized Results (Separate from Streaming WASM)

Evaluated on 30 unseen DNS4/VCTK `val_test` speakers (20 distinct speaker pairs for TSE; 28 clips for M3.1) under export-matched mixed INT8/FP16 quantization:
- **Enrolled Voice Isolation (`M2.3b`):** `TSE @ 0 dB = 4.52 dB` (`p10 = -0.53 dB`, `flip_cos = 0.544`), `Solo = 23.30 dB` (`p10 = 12.49 dB`), `Absent = 18.24 dB` (`p10 = 0.77 dB`).
- **M3.1 G.711 8 kHz across 28 clips:** `err_4_8k = -1.02 dB` mean (`p90 = +3.38 dB`, `p257 = +1.55 dB`), `err_8_16k = -2.67 dB`.

---

## 5. Known Caveats & Remaining Default-Promotion Blockers

1. **General-NS blockers for replacing `trill_v5.sflt`:** `v6.1 M3.1` still trails `v5` on VBD40 (−0.71 dB SI-SDR / −0.209 WB-PESQ / −0.026 OVRL) and on two of four real demo recordings (`dog`: `2.98` vs `3.29`, `vacuum`: `3.03` vs `3.22`, while winning `cafe` and `keyboard`).
2. **BWE tradeoffs:** Aggregate 4–16 kHz overshoot on G.711 is eliminated (`-3.65 / -4.48 dB` on streaming VBD, `-1.02 dB` mean on Colab 28-clip), though individual clips can still overshoot (`+3.38 dB` p90 on Colab). G.711 WB-PESQ (`2.393` vs `2.926` `v5`) and Opus OVRL (`3.154` vs `3.204` `v5`) remain lower, and G.711/Opus LSD are slightly higher than v6.0 despite much stronger SI-SDR and lower overshoot.
3. **Reverb & clean nuance:** On `reverb_40`, `v6.1` is a perceptual OVRL win (`2.814` vs `2.786`, 67.5% clip win rate) while SI-SDR drops (`-0.52` vs `-0.06 dB`). On `clean_40`, SI-SDR is effectively tied with `v5` (`36.90` vs `36.89 dB`), while WB-PESQ (`4.583` vs `4.473`) and LSD (`0.79` vs `2.52`) improve clearly.
4. **Muffled preservation scope:** The `43.29 dB` `M3.1 vs M2.3b` figure (`min 26.52 dB`) measures low-frequency agreement below 3.5 kHz and does not imply fullband transparency (WB-PESQ still drops from `4.520` on M2.3b to `3.886` on M3.1, though beating `v5`'s `3.766`).
5. **TSE & dataset breadth:** Unseen TSE remains experimental (`p10 = -0.53 dB`, absent `p10 = 0.77 dB`). The seven streaming stress sets reuse the same 40 two-speaker (`p232`, `p257`) clips; broader speaker-diverse evaluation and listening tests are needed before default promotion.
