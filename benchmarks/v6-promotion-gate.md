# Trill v6 Streaming WASM Promotion Gate (`v5` vs `v6_m1` vs `v6_m2` vs `v6_m3`)

End-to-end streaming evaluation through the shipping WebAssembly builds ([`assets/trill_simd.wasm`](../assets/trill_simd.wasm) and [`assets/trill_scalar.wasm`](../assets/trill_scalar.wasm)) at 48 kHz mono float32. Full aggregate metrics and SHA-256 digests are in [`v6-promotion-gate.json`](v6-promotion-gate.json).

**Verdict: NO-GO for default promotion.** Keep `trill_v5.sflt` as production default and ship `trill_v6_m2.sflt` / `trill_v6_m3.sflt` as experimental opt-in.

| Model | Recommendation | Decisive Evidence |
| --- | --- | --- |
| `trill_v5.sflt` | **Production default** | Strongest general noise suppression and clean-speech fidelity |
| `trill_v6_m1.sflt` | **Hold** | Matches `v5` on VBD40/demo and improves muffled/reverb, but regresses G.711 8 kHz severely (`SI-SDR 17.10 → 6.25 dB`) |
| `trill_v6_m2.sflt` | **Experimental opt-in** | Enables personalized voice isolation, but regresses unenrolled VBD40 by −3.94 dB SI-SDR (39/40 clips) and clean speech by −11.4 dB SI-SDR |
| `trill_v6_m3.sflt` | **Experimental opt-in** | Inherits M2's general-NS baseline with negligible aggregate difference; adds strong declipping (`+3.27 dB` SI-SDR, 97.5% win rate) and Opus 16 kHz BWE, but overshoots 8 kHz G.711 HF by +6 dB |

---

## 1. Environment, Assets & Methodology

- **Host:** `Linux-7.3.0-21-1-ARCH-aarch64-with-glibc2.43`, Node `v26.15.1`, Python `3.11.18`, evaluated at commit `29bcf0b543d0fe43935ab67c62fa6554c0eec69b`.
- **Latency alignment:** All streaming WASM runners compensate the engine's 3-frame (**30.0 ms**) algorithmic latency before scoring, and reference metrics (WB-PESQ, STOI, SI-SDR) additionally search ±60 ms (residual mean lag is ~0.0 ms).
- **Dataset scope:** VBD40 and all 7 degraded stress conditions derive from the 40 paired VoiceBank+DEMAND test clips (2 speakers: `p232`, `p257`, 95.95 s total), plus 4 real demo recordings in [`demo/samples/`](../demo/samples/). Broader speaker-disjoint DNS4/VCTK results remain in [`m2-report.json`](m2-report.json) and [`m3-report.json`](m3-report.json).
- **Metric caveats:** WB-PESQ (0–8 kHz reference-based) penalizes synthesized phase/envelope in 4–8 kHz and cannot evaluate 8–16 kHz restoration; G.711 BWE quality requires listening verification alongside objective metrics.

| Asset | SHA-256 (prefix) |
| --- | --- |
| `assets/trill_simd.wasm` | `86ab663655ce8e21` |
| `assets/trill_scalar.wasm` | `5d7857e62e39cd80` |
| `assets/trill_v5.sflt` | `57fe2231de07c9ee` |
| `assets/trill_v6_m1.sflt` | `289a1f07cec86adf` |
| `assets/trill_v6_m2.sflt` | `3c6e0e6788fbee32` |
| `assets/trill_v6_m3.sflt` | `137ff1cec10677d5` |

---

## 2. Streaming WASM Microbenchmark & Batch Throughput

In-process warmed microbenchmark (100 warmup + 500 timed 10 ms frames on synthetic tone; excludes browser AudioWorklet scheduling and buffering), corroborated by real-clip batch throughput across 284 clips (72,861 frames) per model with zero non-finite clips. Post-NaN finiteness check injects one NaN sample on frame 0 and confirms all 100 subsequent frames remain finite.

| Model | Total Gzip (WASM+Weights) | SIMD mean / p95 | SIMD RTF | Batch Real-Clip SIMD | Scalar mean | Linear Mem | Post-NaN Finite (100f) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `trill_v5` | 2.88 MB | 0.191 / 0.205 ms | 0.0191 | 0.191 ms/f | 1.149 ms | 13.19 MB | PASS |
| `trill_v6_m1` | 2.89 MB | 0.189 / 0.198 ms | 0.0189 | 0.189 ms/f | 1.151 ms | 13.19 MB | PASS |
| `trill_v6_m2` | 3.38 MB | 0.190 / 0.202 ms | 0.0190 | 0.190 ms/f | 1.148 ms | 15.56 MB | PASS |
| `trill_v6_m3` | 3.45 MB | 0.298 / 0.305 ms | 0.0298 | 0.310 ms/f | 1.497 ms | 16.69 MB | PASS |

---

## 3. General Noise Suppression (VBD40 + Demo Samples)

### VoiceBank+DEMAND 40 Clips (via [`eval/benchmark.py`](../eval/benchmark.py) + [`rust/infer-wasm.mjs`](../rust/infer-wasm.mjs))

| Runner | DNSMOS SIG | DNSMOS BAK | DNSMOS OVRL | WB-PESQ | STOI | SI-SDR 48k (dB) | SI-SDR 16k (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noisy` | 3.297 | 3.131 | 2.669 | 1.971 | 0.921 | 8.31 | 8.35 |
| `trill_v5` | 3.420 | **4.061** | **3.158** | **3.197** | 0.946 | **19.44** | **19.48** |
| `trill_v6_m1` | **3.422** | 4.059 | **3.158** | 3.143 | **0.947** | 19.20 | 19.30 |
| `trill_v6_m2` | 3.406 | 3.944 | 3.085 | 2.645 | 0.941 | 15.50 | 15.61 |
| `trill_v6_m3` | 3.406 | 3.944 | 3.084 | 2.647 | 0.941 | 15.50 | 15.61 |

On paired VBD40 clips, both `trill_v6_m2` and `trill_v6_m3` trail `trill_v5` in SI-SDR on **39 of 40 clips**.

### Real Demo Samples (Non-Reference DNSMOS OVRL)

| Clip | Input | `trill_v5` | `trill_v6_m1` | `trill_v6_m2` | `trill_v6_m3` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cafe` | 2.132 | **3.022** | 2.977 | 2.918 | 2.918 |
| `dog` | 2.499 | **3.294** | 3.233 | 3.217 | 3.217 |
| `keyboard` | 2.163 | 3.045 | **3.129** | 3.002 | 3.002 |
| `vacuum` | 2.540 | 3.217 | **3.243** | 3.097 | 3.097 |
| **Mean** | 2.333 | 3.144 | **3.146** | 3.058 | 3.059 |

---

## 4. Degraded & Clean Stress Suite (40 Clips × 7 Conditions, Shipping `trill_simd.wasm`)

Lower `LSD 4–16k` is better. `M3 vs M2 <3.5k SNR` uses a 3.2 kHz cutoff on `g711_8k_40` and 3.5 kHz elsewhere.

| Condition | Model | OVRL | WB-PESQ | STOI | SI-SDR 48k | LSD 4–16k | 4–8k err (dB) | 8–16k err (dB) | Max Obs. Peak | M3 vs M2 Preserved SNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **clean_40** | input | 3.198 | 4.644 | 1.000 | 146.74 | 0.00 | 0.00 | 0.00 | 0.500 | — |
| | `trill_v5` | 3.213 | 4.473 | 0.991 | **36.89** | 2.52 | -0.21 | -0.16 | 0.495 | — |
| | `trill_v6_m1` | 3.219 | **4.575** | **0.996** | 33.80 | **1.41** | +0.83 | +1.14 | 0.523 | — |
| | `trill_v6_m2` | **3.244** | 4.371 | 0.996 | 25.48 | 3.96 | +2.82 | +3.84 | 0.630 | — |
| | `trill_v6_m3` | 3.243 | 4.369 | 0.996 | 25.49 | 3.98 | +2.82 | +3.84 | 0.658 | 66.79 dB |
| **reverb_40** | input | 2.170 | 1.276 | 0.776 | -1.78 | 8.84 | +3.23 | +0.50 | 0.980 | — |
| | `trill_v5` | **2.786** | 1.532 | 0.824 | -0.06 | 7.64 | -0.12 | -1.37 | 0.766 | — |
| | `trill_v6_m1` | 2.761 | **1.635** | **0.835** | **+0.07** | **7.02** | +1.62 | +0.71 | 0.844 | — |
| | `trill_v6_m2` | 2.707 | 1.527 | 0.822 | -0.29 | 7.60 | +1.95 | +0.76 | 0.906 | — |
| | `trill_v6_m3` | 2.708 | 1.528 | 0.822 | -0.29 | 7.61 | +1.95 | +0.76 | 0.906 | 60.67 dB |
| **muffled_40** | input | 3.167 | 4.599 | 1.000 | 21.24 | 24.66 | -11.90 | -26.87 | 0.525 | — |
| | `trill_v5` | 3.203 | 3.766 | 0.977 | **18.17** | 29.00 | -12.60 | -28.17 | 0.500 | — |
| | `trill_v6_m1` | 3.248 | 4.368 | 0.987 | 17.37 | 18.10 | -2.57 | -16.24 | 0.644 | — |
| | `trill_v6_m2` | **3.272** | **4.425** | **0.997** | 17.77 | 17.59 | -2.16 | -16.02 | 0.675 | — |
| | `trill_v6_m3` | 3.227 | 3.511 | 0.982 | 17.90 | **17.08** | -2.15 | -14.71 | 0.672 | 42.68 dB |
| **clip_40** | input | 3.215 | 2.785 | 0.960 | 11.92 | 4.37 | -0.95 | -1.18 | 0.203 | — |
| | `trill_v5` | 3.227 | 3.050 | 0.942 | 11.72 | 6.44 | -2.10 | -2.00 | 0.216 | — |
| | `trill_v6_m1` | 3.239 | 3.112 | 0.953 | 11.94 | **4.56** | -1.38 | -0.79 | 0.230 | — |
| | `trill_v6_m2` | **3.267** | 3.055 | 0.953 | 11.52 | 4.95 | -0.40 | +0.77 | 0.260 | — |
| | `trill_v6_m3` | 3.256 | **3.386** | **0.967** | **14.99** | 5.47 | -0.42 | +0.29 | 0.419 | 9.85 dB (active declip) |
| **opus_16k_40** | input | 3.142 | 4.248 | 0.984 | 17.95 | 28.55 | -2.25 | -22.91 | 0.575 | — |
| | `trill_v5` | 3.204 | 3.516 | 0.965 | **16.71** | 33.02 | -2.65 | -23.45 | 0.555 | — |
| | `trill_v6_m1` | 3.231 | 3.873 | 0.971 | 13.06 | 26.34 | +6.49 | -12.71 | 0.780 | — |
| | `trill_v6_m2` | **3.247** | **3.999** | **0.981** | 13.57 | 25.38 | +6.54 | -12.59 | 0.797 | — |
| | `trill_v6_m3` | 3.221 | 3.563 | 0.973 | 13.72 | **15.40** | +5.20 | **+0.71** | 0.788 | 38.41 dB |
| **g711_8k_40** | input | 3.179 | 3.728 | 0.992 | 22.84 | 37.67 | -22.18 | -49.79 | 0.582 | — |
| | `trill_v5` | 3.173 | 2.926 | 0.947 | **17.10** | 42.52 | -25.36 | -54.84 | 0.517 | — |
| | `trill_v6_m1` | 3.058 | 2.365 | 0.869 | 6.25 | 35.55 | -20.11 | -45.25 | 0.561 | — |
| | `trill_v6_m2` | **3.260** | **3.329** | **0.983** | 15.46 | 33.81 | -14.40 | -43.53 | 0.748 | — |
| | `trill_v6_m3` | 3.227 | 1.667 | 0.965 | 13.35 | **16.07** | +6.06 | +5.86 | 0.789 | 32.60 dB (`<3.2k`) |
| **comb_g711_clip_40** | input | 3.212 | 1.849 | 0.945 | 10.76 | 26.78 | -9.52 | -14.57 | 0.220 | — |
| | `trill_v5` | 3.109 | 1.795 | 0.858 | 9.70 | 35.97 | -18.97 | -33.33 | 0.230 | — |
| | `trill_v6_m1` | 3.079 | 1.555 | 0.846 | 9.19 | 25.31 | -12.29 | -18.80 | 0.303 | — |
| | `trill_v6_m2` | **3.249** | **2.202** | **0.924** | 10.51 | 25.37 | -15.98 | -21.44 | 0.272 | — |
| | `trill_v6_m3` | 3.176 | 1.440 | 0.917 | **11.04** | **17.69** | +5.41 | +6.18 | 0.909 | 8.40 dB (active declip) |

---

## 5. Priorities for a Future v6.1 Default-Promotion Pass

1. **Restore M2's general-NS & clean-speech anchor first:** Re-train M2 speaker conditioning with stronger frozen-teacher anchoring and clean identity preservation so unenrolled speech matches `v5`/`v6_m1` before freezing the backbone for M3. Validate on speaker-diverse held-out sets.
2. **Calibrate M3's 8 kHz BWE gain & muffled-speech activation:** Trim the +6 dB 4–16 kHz overshoot on G.711 8 kHz and prevent partial BWE activation on muffled fullband speech, verified with blinded listening tests while keeping the `+3.27 dB` declipping gain intact.
