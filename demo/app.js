import { createTrillWorklet, supportsWasmSimd, TRILL_ASSET_FILES } from '../dist/index.js'

const SAMPLE_RATE = 48000
const HOP_SIZE = 480
const MODEL_LATENCY_FRAMES = 3
const WORKLET_DELAY_SAMPLES = 4 * HOP_SIZE
const OFFLINE_DELAY_SAMPLES = MODEL_LATENCY_FRAMES * HOP_SIZE
const RECORDER_PROCESSOR_NAME = 'trill-demo-recorder'
const ASSETS_BASE_URL = new URL('../assets/', import.meta.url).href.replace(/\/+$/, '')
const RECORDER_WORKLET_URL = new URL('./recorder-worklet.js', import.meta.url).href

const MIN_SPEC_DB = -96
const MAX_SPEC_DB = -18
const MIN_METER_DB = -60
const AXIS_WIDTH = 44

const useSimd = supportsWasmSimd()
const activeWasmFile = useSimd ? TRILL_ASSET_FILES.simdWasm : TRILL_ASSET_FILES.scalarWasm

const dom = {
  engineStatusPill: document.getElementById('engineStatusPill'),
  engineStatusText: document.getElementById('engineStatusText'),
  backendPill: document.getElementById('backendPill'),
  backendText: document.getElementById('backendText'),
  errorBanner: document.getElementById('errorBanner'),
  errorText: document.getElementById('errorText'),
  dismissErrorBtn: document.getElementById('dismissErrorBtn'),
  micToggleBtn: document.getElementById('micToggleBtn'),
  micToggleLabel: document.getElementById('micToggleLabel'),
  recIndicator: document.getElementById('recIndicator'),
  recTimer: document.getElementById('recTimer'),
  monitorToggle: document.getElementById('monitorToggle'),
  liveModeRawBtn: document.getElementById('liveModeRawBtn'),
  liveModeCleanBtn: document.getElementById('liveModeCleanBtn'),
  noiseTypeGroup: document.getElementById('noiseTypeGroup'),
  noiseLevelSlider: document.getElementById('noiseLevelSlider'),
  noiseLevelReadout: document.getElementById('noiseLevelReadout'),
  spectrogramCanvas: document.getElementById('spectrogramCanvas'),
  suppressionValue: document.getElementById('suppressionValue'),
  suppressionBar: document.getElementById('suppressionBar'),
  rawMeterFill: document.getElementById('rawMeterFill'),
  rawMeterPeak: document.getElementById('rawMeterPeak'),
  rawDbText: document.getElementById('rawDbText'),
  cleanMeterFill: document.getElementById('cleanMeterFill'),
  cleanMeterPeak: document.getElementById('cleanMeterPeak'),
  cleanDbText: document.getElementById('cleanDbText'),
  micAbCard: document.getElementById('micAbCard'),
  dropzone: document.getElementById('dropzone'),
  fileInput: document.getElementById('fileInput'),
  fileProgress: document.getElementById('fileProgress'),
  fileProgressLabel: document.getElementById('fileProgressLabel'),
  fileProgressPct: document.getElementById('fileProgressPct'),
  fileProgressFill: document.getElementById('fileProgressFill'),
  fileSpeedBanner: document.getElementById('fileSpeedBanner'),
  fileSpeedPrimary: document.getElementById('fileSpeedPrimary'),
  fileSpeedMeta: document.getElementById('fileSpeedMeta'),
  fileAbCard: document.getElementById('fileAbCard'),
}

const COLOR_STOPS = [
  [0.0, 8, 10, 14],
  [0.22, 24, 34, 72],
  [0.44, 13, 128, 120],
  [0.68, 52, 211, 153],
  [0.86, 251, 191, 36],
  [1.0, 255, 247, 237],
]

const COLOR_LUT = new Uint8ClampedArray(256 * 3)
for (let i = 0; i < 256; i += 1) {
  const t = i / 255
  let s0 = COLOR_STOPS[0]
  let s1 = COLOR_STOPS[COLOR_STOPS.length - 1]
  for (let k = 0; k < COLOR_STOPS.length - 1; k += 1) {
    if (t >= COLOR_STOPS[k][0] && t <= COLOR_STOPS[k + 1][0]) {
      s0 = COLOR_STOPS[k]
      s1 = COLOR_STOPS[k + 1]
      break
    }
  }
  const span = Math.max(1e-6, s1[0] - s0[0])
  const u = (t - s0[0]) / span
  COLOR_LUT[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * u)
  COLOR_LUT[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u)
  COLOR_LUT[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u)
}

function showError(message) {
  dom.errorText.textContent = message
  dom.errorBanner.hidden = false
}

function clearError() {
  dom.errorBanner.hidden = true
  dom.errorText.textContent = ''
}

function setEngineStatus(state, text) {
  dom.engineStatusPill.dataset.state = state
  dom.engineStatusText.textContent = text
}

function formatTimer(seconds) {
  const clamped = Math.max(0, seconds)
  const mins = Math.floor(clamped / 60)
  const secs = clamped % 60
  return `${String(mins).padStart(2, '0')}:${secs.toFixed(1).padStart(4, '0')}`
}

function formatTimeLong(seconds) {
  const clamped = Math.max(0, seconds)
  const mins = Math.floor(clamped / 60)
  const secs = clamped % 60
  return `${String(mins).padStart(2, '0')}:${secs.toFixed(2).padStart(5, '0')}`
}

function formatDb(db) {
  if (!Number.isFinite(db) || db <= MIN_METER_DB + 0.5) return '−∞ dB'
  if (db >= 0) return `+${db.toFixed(1)} dB`
  return `−${Math.abs(db).toFixed(1)} dB`
}

function concatChunks(chunks) {
  let total = 0
  for (let i = 0; i < chunks.length; i += 1) {
    total += chunks[i].length
  }
  const merged = new Float32Array(total)
  let offset = 0
  for (let i = 0; i < chunks.length; i += 1) {
    merged.set(chunks[i], offset)
    offset += chunks[i].length
  }
  return merged
}

function computeRmsDb(buf) {
  let sum = 0
  for (let i = 0; i < buf.length; i += 1) {
    const v = buf[i]
    sum += v * v
  }
  const rms = Math.sqrt(sum / Math.max(1, buf.length))
  if (rms <= 1e-6) return -100
  return 20 * Math.log10(rms)
}

function encodeWav(samples, sampleRate) {
  const numSamples = samples.length
  const bytesPerSample = 2
  const dataSize = numSamples * bytesPerSample
  const buffer = new ArrayBuffer(44 + dataSize)
  const view = new DataView(buffer)

  const writeAscii = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i))
    }
  }

  writeAscii(0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeAscii(8, 'WAVE')
  writeAscii(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * bytesPerSample, true)
  view.setUint16(32, bytesPerSample, true)
  view.setUint16(34, 16, true)
  writeAscii(36, 'data')
  view.setUint32(40, dataSize, true)

  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, Math.round(s * 32767), true)
  }

  return new Blob([buffer], { type: 'audio/wav' })
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function createNoiseBuffer(ctx, durationSeconds, shape) {
  const length = Math.floor(ctx.sampleRate * durationSeconds)
  const buffer = ctx.createBuffer(1, length, ctx.sampleRate)
  const data = buffer.getChannelData(0)

  let seed = 0x13579bdf
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0
    return (seed / 0xffffffff) * 2 - 1
  }

  if (shape === 'white') {
    for (let i = 0; i < length; i += 1) {
      data[i] = rand() * 0.5
    }
    return buffer
  }

  if (shape === 'pink') {
    let b0 = 0
    let b1 = 0
    let b2 = 0
    let b3 = 0
    let b4 = 0
    let b5 = 0
    let b6 = 0
    for (let i = 0; i < length; i += 1) {
      const white = rand()
      b0 = 0.99886 * b0 + white * 0.0555179
      b1 = 0.99332 * b1 + white * 0.0750759
      b2 = 0.96900 * b2 + white * 0.1538520
      b3 = 0.86650 * b3 + white * 0.3104856
      b4 = 0.55000 * b4 + white * 0.5329522
      b5 = -0.7616 * b5 - white * 0.0168980
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.065
      b6 = white * 0.115926
    }
    return buffer
  }

  if (shape === 'brown') {
    let last = 0
    for (let i = 0; i < length; i += 1) {
      const white = rand()
      last = (last + 0.028 * white) / 1.028
      data[i] = last * 2.1
    }
    return buffer
  }

  for (let i = 0; i < length; i += 1) {
    data[i] = rand() * 0.012
  }
  let pos = Math.floor(ctx.sampleRate * 0.08)
  while (pos < length - 2400) {
    const clickLen = 36 + Math.floor(((rand() + 1) * 0.5) * 90)
    const thumpLen = 600 + Math.floor(((rand() + 1) * 0.5) * 900)
    const amp = 0.45 + ((rand() + 1) * 0.5) * 0.45
    const thumpFreq = 180 + ((rand() + 1) * 0.5) * 190
    for (let j = 0; j < clickLen && pos + j < length; j += 1) {
      const env = Math.exp(-j / (clickLen * 0.22))
      data[pos + j] += rand() * env * amp * 1.15
    }
    const thumpOffset = pos + 65
    for (let j = 0; j < thumpLen && thumpOffset + j < length; j += 1) {
      const env = Math.exp(-j / (thumpLen * 0.2))
      const tone = Math.sin((2 * Math.PI * thumpFreq * j) / ctx.sampleRate)
      data[thumpOffset + j] += (tone * 0.65 + rand() * 0.35) * env * amp * 0.42
    }
    const gapMs = 85 + Math.pow((rand() + 1) * 0.5, 1.35) * 260
    pos += Math.floor((ctx.sampleRate * gapMs) / 1000)
  }
  return buffer
}

function createNoiseInjector(ctx) {
  const output = ctx.createGain()
  output.gain.value = 0

  const acGain = ctx.createGain()
  acGain.gain.value = 0
  const crowdGain = ctx.createGain()
  crowdGain.gain.value = 0
  const keyboardGain = ctx.createGain()
  keyboardGain.gain.value = 0
  const hissGain = ctx.createGain()
  hissGain.gain.value = 0

  const sources = []
  const startLoop = (buffer, target) => {
    const src = ctx.createBufferSource()
    src.buffer = buffer
    src.loop = true
    src.connect(target)
    src.start()
    sources.push(src)
  }

  const acFilter = ctx.createBiquadFilter()
  acFilter.type = 'lowpass'
  acFilter.frequency.value = 280
  acFilter.Q.value = 1.2
  const acRes = ctx.createBiquadFilter()
  acRes.type = 'bandpass'
  acRes.frequency.value = 118
  acRes.Q.value = 3.2
  const acResGain = ctx.createGain()
  acResGain.gain.value = 0.6
  const acBuf = createNoiseBuffer(ctx, 4, 'brown')
  const acSrc = ctx.createBufferSource()
  acSrc.buffer = acBuf
  acSrc.loop = true
  acSrc.connect(acFilter)
  acSrc.connect(acRes)
  acFilter.connect(acGain)
  acRes.connect(acResGain)
  acResGain.connect(acGain)
  acSrc.start()
  sources.push(acSrc)

  const hum60 = ctx.createOscillator()
  hum60.frequency.value = 60
  const hum120 = ctx.createOscillator()
  hum120.frequency.value = 120
  const humGain = ctx.createGain()
  humGain.gain.value = 0.08
  hum60.connect(humGain)
  hum120.connect(humGain)
  humGain.connect(acGain)
  hum60.start()
  hum120.start()
  sources.push(hum60, hum120)

  const crowdBuf = createNoiseBuffer(ctx, 4, 'pink')
  const crowdBand1 = ctx.createBiquadFilter()
  crowdBand1.type = 'bandpass'
  crowdBand1.frequency.value = 360
  crowdBand1.Q.value = 0.9
  const crowdBand2 = ctx.createBiquadFilter()
  crowdBand2.type = 'bandpass'
  crowdBand2.frequency.value = 980
  crowdBand2.Q.value = 1.1
  const crowdMod = ctx.createGain()
  crowdMod.gain.value = 0.85
  const crowdLfo = ctx.createOscillator()
  crowdLfo.frequency.value = 2.4
  const crowdLfoAmt = ctx.createGain()
  crowdLfoAmt.gain.value = 0.25
  crowdLfo.connect(crowdLfoAmt)
  crowdLfoAmt.connect(crowdMod.gain)
  crowdLfo.start()
  sources.push(crowdLfo)
  const crowdSrc = ctx.createBufferSource()
  crowdSrc.buffer = crowdBuf
  crowdSrc.loop = true
  crowdSrc.connect(crowdBand1)
  crowdSrc.connect(crowdBand2)
  crowdBand1.connect(crowdMod)
  crowdBand2.connect(crowdMod)
  crowdMod.connect(crowdGain)
  crowdSrc.start()
  sources.push(crowdSrc)

  const kbBuf = createNoiseBuffer(ctx, 8, 'keyboard')
  const kbFilter = ctx.createBiquadFilter()
  kbFilter.type = 'highpass'
  kbFilter.frequency.value = 140
  kbFilter.connect(keyboardGain)
  startLoop(kbBuf, kbFilter)

  const hissBuf = createNoiseBuffer(ctx, 4, 'white')
  const hissShelf = ctx.createBiquadFilter()
  hissShelf.type = 'highshelf'
  hissShelf.frequency.value = 1400
  hissShelf.gain.value = 6
  hissShelf.connect(hissGain)
  startLoop(hissBuf, hissShelf)

  acGain.connect(output)
  crowdGain.connect(output)
  keyboardGain.connect(output)
  hissGain.connect(output)

  const modeGains = {
    ac: acGain,
    crowd: crowdGain,
    keyboard: keyboardGain,
    hiss: hissGain,
  }
  const modeScale = {
    ac: 0.72,
    crowd: 0.88,
    keyboard: 0.65,
    hiss: 0.42,
  }

  let currentMode = 'off'
  let currentLevel = 0.42

  const apply = () => {
    const now = ctx.currentTime
    const activeGain = currentMode === 'off' ? 0 : currentLevel * currentLevel * (modeScale[currentMode] || 0.5)
    output.gain.setTargetAtTime(activeGain, now, 0.025)
    for (const [name, node] of Object.entries(modeGains)) {
      node.gain.setTargetAtTime(name === currentMode ? 1 : 0, now, 0.025)
    }
  }

  return {
    output,
    setMode(mode) {
      currentMode = mode
      apply()
    },
    setLevel(level) {
      currentLevel = Math.max(0, Math.min(1, level))
      apply()
    },
    dispose() {
      for (let i = 0; i < sources.length; i += 1) {
        try {
          sources[i].stop()
        } catch {}
        sources[i].disconnect()
      }
      output.disconnect()
    },
  }
}

let assetBytesPromise = null
function loadAssetsOnce() {
  if (assetBytesPromise) return assetBytesPromise
  const wasmUrl = `${ASSETS_BASE_URL}/${activeWasmFile}`
  const weightsUrl = `${ASSETS_BASE_URL}/${TRILL_ASSET_FILES.weights}`
  assetBytesPromise = Promise.all([
    fetch(wasmUrl).then(async (res) => {
      if (!res.ok) throw new Error(`Failed to fetch ${activeWasmFile} (${res.status})`)
      return new Uint8Array(await res.arrayBuffer())
    }),
    fetch(weightsUrl).then(async (res) => {
      if (!res.ok) throw new Error(`Failed to fetch ${TRILL_ASSET_FILES.weights} (${res.status})`)
      return new Uint8Array(await res.arrayBuffer())
    }),
  ])
    .then(async ([wasmBytes, weightsBytes]) => {
      await WebAssembly.compile(wasmBytes)
      return { wasmBytes, weightsBytes }
    })
    .catch((err) => {
      assetBytesPromise = null
      throw err
    })
  return assetBytesPromise
}

async function processWithWasm(samples48k, wasmBytes, weightsBytes, onProgress) {
  const { instance } = await WebAssembly.instantiate(wasmBytes.slice(0), {})
  const ex = instance.exports
  const hop = ex.ns_frame_size()
  const sr = ex.ns_sample_rate()
  if (sr !== SAMPLE_RATE) {
    throw new Error(`Unexpected WASM sample rate ${sr} Hz (expected ${SAMPLE_RATE} Hz)`)
  }

  const wPtr = ex.alloc(weightsBytes.length)
  if (!wPtr) throw new Error('Failed to allocate WASM weight buffer')
  new Uint8Array(ex.memory.buffer, wPtr, weightsBytes.length).set(weightsBytes)
  const engine = ex.ns_create(wPtr, weightsBytes.length)
  ex.dealloc(wPtr, weightsBytes.length)
  if (!engine) throw new Error('ns_create rejected model weights')

  const inPtr = ex.alloc(hop * 4)
  const outPtr = ex.alloc(hop * 4)
  if (!inPtr || !outPtr) {
    if (inPtr) ex.dealloc(inPtr, hop * 4)
    if (outPtr) ex.dealloc(outPtr, hop * 4)
    ex.ns_destroy(engine)
    throw new Error('Failed to allocate WASM IO buffers')
  }

  try {
    const nSamples = samples48k.length
    const nFrames = Math.max(1, Math.ceil(nSamples / hop)) + MODEL_LATENCY_FRAMES
    const padded = new Float32Array(nFrames * hop)
    padded.set(samples48k, 0)
    const enhancedFull = new Float32Array(nFrames * hop)

    let computeMs = 0
    const batchSize = 24
    for (let t = 0; t < nFrames; t += batchSize) {
      const end = Math.min(nFrames, t + batchSize)
      const chunkStart = performance.now()
      for (let f = t; f < end; f += 1) {
        const start = f * hop
        new Float32Array(ex.memory.buffer, inPtr, hop).set(padded.subarray(start, start + hop))
        ex.ns_process_frame(engine, inPtr, outPtr)
        enhancedFull.set(new Float32Array(ex.memory.buffer, outPtr, hop), start)
      }
      computeMs += performance.now() - chunkStart
      if (onProgress) onProgress(end / nFrames)
      await new Promise((resolve) => setTimeout(resolve, 0))
    }

    const cleaned = enhancedFull.subarray(OFFLINE_DELAY_SAMPLES, OFFLINE_DELAY_SAMPLES + nSamples)
    return {
      cleaned: new Float32Array(cleaned),
      computeMs,
      nFrames,
      durationSec: nSamples / sr,
    }
  } finally {
    ex.dealloc(inPtr, hop * 4)
    ex.dealloc(outPtr, hop * 4)
    ex.ns_destroy(engine)
  }
}

async function decodeTo48kMono(file) {
  const arrayBuffer = await file.arrayBuffer()
  const AudioCtx = window.AudioContext || window.webkitAudioContext
  const decodeCtx = new AudioCtx()
  try {
    const decoded = await decodeCtx.decodeAudioData(arrayBuffer)
    const srcLen = decoded.length
    const mono = new Float32Array(srcLen)
    const chCount = decoded.numberOfChannels
    const invCh = 1 / Math.max(1, chCount)
    for (let ch = 0; ch < chCount; ch += 1) {
      const data = decoded.getChannelData(ch)
      for (let i = 0; i < srcLen; i += 1) {
        mono[i] += data[i] * invCh
      }
    }

    if (decoded.sampleRate === SAMPLE_RATE) {
      return mono
    }

    const targetLen = Math.max(1, Math.ceil((srcLen / decoded.sampleRate) * SAMPLE_RATE))
    const offline = new OfflineAudioContext(1, targetLen, SAMPLE_RATE)
    const monoBuffer = offline.createBuffer(1, srcLen, decoded.sampleRate)
    monoBuffer.copyToChannel(mono, 0)
    const source = offline.createBufferSource()
    source.buffer = monoBuffer
    source.connect(offline.destination)
    source.start(0)
    const rendered = await offline.startRendering()
    return new Float32Array(rendered.getChannelData(0))
  } finally {
    void decodeCtx.close()
  }
}

class SpectrogramView {
  constructor(canvas) {
    this.canvas = canvas
    this.ctx = canvas.getContext('2d')
    this.bufferCanvas = document.createElement('canvas')
    this.bufferCtx = this.bufferCanvas.getContext('2d')
    this.width = 0
    this.height = 0
    this.dpr = 1
    this.plotW = 0
    this.columnRaw = null
    this.columnClean = null
    this.resize()
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect()
    const w = Math.max(320, Math.floor(rect.width))
    const h = Math.max(220, Math.floor(rect.height))
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (w === this.width && h === this.height && dpr === this.dpr) return

    this.width = w
    this.height = h
    this.dpr = dpr
    this.canvas.width = Math.floor(w * dpr)
    this.canvas.height = Math.floor(h * dpr)
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    this.plotW = Math.max(100, w - AXIS_WIDTH)
    this.bufferCanvas.width = this.plotW
    this.bufferCanvas.height = h
    this.bufferCtx.fillStyle = '#080a0d'
    this.bufferCtx.fillRect(0, 0, this.plotW, h)

    const halfH = Math.floor((h - 2) / 2)
    this.columnRaw = this.bufferCtx.createImageData(2, halfH)
    this.columnClean = this.bufferCtx.createImageData(2, halfH)
    this.renderOverlay()
  }

  clear() {
    this.bufferCtx.fillStyle = '#080a0d'
    this.bufferCtx.fillRect(0, 0, this.plotW, this.height)
    this.renderOverlay()
  }

  pushFrame(rawBins, cleanBins) {
    const h = this.height
    const halfH = Math.floor((h - 2) / 2)
    const step = 2
    const bctx = this.bufferCtx
    bctx.drawImage(this.bufferCanvas, step, 0, this.plotW - step, h, 0, 0, this.plotW - step, h)

    const paintColumn = (imgData, bins) => {
      const data = imgData.data
      const binCount = bins.length
      for (let y = 0; y < halfH; y += 1) {
        const freqRatio = 1 - y / Math.max(1, halfH - 1)
        const binIdx = Math.min(binCount - 1, Math.floor(freqRatio * (binCount - 1)))
        const db = bins[binIdx]
        const norm = Math.max(0, Math.min(1, (db - MIN_SPEC_DB) / (MAX_SPEC_DB - MIN_SPEC_DB)))
        const lutIdx = Math.floor(Math.pow(norm, 0.92) * 255) * 3
        const r = COLOR_LUT[lutIdx]
        const g = COLOR_LUT[lutIdx + 1]
        const b = COLOR_LUT[lutIdx + 2]
        const rowOffset = y * 8
        data[rowOffset] = r
        data[rowOffset + 1] = g
        data[rowOffset + 2] = b
        data[rowOffset + 3] = 255
        data[rowOffset + 4] = r
        data[rowOffset + 5] = g
        data[rowOffset + 6] = b
        data[rowOffset + 7] = 255
      }
    }

    paintColumn(this.columnRaw, rawBins)
    paintColumn(this.columnClean, cleanBins)
    bctx.putImageData(this.columnRaw, this.plotW - step, 0)
    bctx.putImageData(this.columnClean, this.plotW - step, halfH + 2)
    this.renderOverlay()
  }

  renderOverlay() {
    const ctx = this.ctx
    const w = this.width
    const h = this.height
    const halfH = Math.floor((h - 2) / 2)

    ctx.fillStyle = '#0a0d12'
    ctx.fillRect(0, 0, AXIS_WIDTH, h)
    ctx.drawImage(this.bufferCanvas, AXIS_WIDTH, 0)

    ctx.fillStyle = 'rgba(255,255,255,0.12)'
    ctx.fillRect(0, halfH, w, 2)

    ctx.fillStyle = '#f97316'
    ctx.fillRect(AXIS_WIDTH, 0, 2, halfH)
    ctx.fillStyle = '#10b981'
    ctx.fillRect(AXIS_WIDTH, halfH + 2, 2, halfH)

    const ticks = [24, 16, 8, 4, 0]
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.textAlign = 'right'
    ctx.textBaseline = 'middle'

    const drawHalfGuides = (topY, label, accent) => {
      for (const khz of ticks) {
        const rawY = topY + (1 - khz / 24) * (halfH - 1)
        const labelY = Math.max(topY + 7, Math.min(topY + halfH - 7, rawY))
        if (khz === 8) {
          ctx.save()
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.36)'
          ctx.setLineDash([5, 5])
          ctx.lineWidth = 1
          ctx.beginPath()
          ctx.moveTo(AXIS_WIDTH, rawY)
          ctx.lineTo(w, rawY)
          ctx.stroke()
          ctx.restore()

          const tag = '8 kHz · 16 kHz models cut off here'
          ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace'
          const tw = ctx.measureText(tag).width + 10
          ctx.fillStyle = 'rgba(8, 10, 14, 0.72)'
          ctx.fillRect(w - tw - 8, rawY - 16, tw, 14)
          ctx.fillStyle = 'rgba(243, 245, 248, 0.8)'
          ctx.textAlign = 'right'
          ctx.fillText(tag, w - 13, rawY - 9)
        } else if (khz === 16 || khz === 4) {
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)'
          ctx.lineWidth = 1
          ctx.beginPath()
          ctx.moveTo(AXIS_WIDTH, rawY)
          ctx.lineTo(w, rawY)
          ctx.stroke()
        }
        ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace'
        ctx.textAlign = 'right'
        ctx.fillStyle = khz === 8 ? '#e5e7eb' : '#667085'
        ctx.fillText(`${khz}k`, AXIS_WIDTH - 6, labelY)
      }

      ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace'
      const lw = ctx.measureText(label).width + 12
      ctx.fillStyle = 'rgba(8, 10, 14, 0.78)'
      ctx.fillRect(AXIS_WIDTH + 8, topY + 8, lw, 18)
      ctx.strokeStyle = accent
      ctx.lineWidth = 1
      ctx.strokeRect(AXIS_WIDTH + 8, topY + 8, lw, 18)
      ctx.fillStyle = accent
      ctx.textAlign = 'left'
      ctx.fillText(label, AXIS_WIDTH + 14, topY + 17)
    }

    drawHalfGuides(0, 'RAW INPUT', '#fb923c')
    drawHalfGuides(halfH + 2, 'TRILL CLEANED', '#34d399')

    ctx.strokeStyle = 'rgba(255,255,255,0.08)'
    ctx.beginPath()
    ctx.moveTo(AXIS_WIDTH + 0.5, 0)
    ctx.lineTo(AXIS_WIDTH + 0.5, h)
    ctx.stroke()
  }
}

let sharedPlaybackCtx = null
function getPlaybackCtx() {
  if (!sharedPlaybackCtx || sharedPlaybackCtx.state === 'closed') {
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    sharedPlaybackCtx = new AudioCtx()
  }
  return sharedPlaybackCtx
}

const activePlayers = new Set()

function createABPlayer(container) {
  container.innerHTML = `
    <div class="ab-header">
      <div class="ab-title-wrap">
        <span class="ab-title" data-role="title">Synced A/B Playback</span>
        <span class="ab-align-badge" data-role="align"></span>
      </div>
      <div class="ab-segmented ab-switch-big" role="group" aria-label="Compare Raw vs Trill">
        <button type="button" class="ab-opt" data-role="modeRaw" data-mode="raw">Raw</button>
        <button type="button" class="ab-opt active" data-role="modeClean" data-mode="clean">Trill</button>
      </div>
    </div>
    <div class="ab-waveform-wrap" data-role="waveWrap">
      <canvas class="ab-waveform-canvas" data-role="waveCanvas" width="900" height="152"></canvas>
    </div>
    <div class="ab-controls">
      <div class="ab-transport">
        <button type="button" class="btn btn-sm btn-accent" data-role="playBtn">Play</button>
        <button type="button" class="btn btn-sm btn-toggle" data-role="loopBtn">Loop: Off</button>
        <span class="ab-time" data-role="timeText">00:00.00 / 00:00.00</span>
      </div>
      <div class="ab-downloads">
        <button type="button" class="btn btn-sm btn-accent" data-role="dlCleanBtn">Download Clean WAV</button>
        <button type="button" class="btn btn-sm" data-role="dlRawBtn">Download Raw WAV</button>
      </div>
    </div>
  `

  const q = (role) => container.querySelector(`[data-role="${role}"]`)
  const titleEl = q('title')
  const alignEl = q('align')
  const modeRawBtn = q('modeRaw')
  const modeCleanBtn = q('modeClean')
  const waveWrap = q('waveWrap')
  const waveCanvas = q('waveCanvas')
  const playBtn = q('playBtn')
  const loopBtn = q('loopBtn')
  const timeText = q('timeText')
  const dlCleanBtn = q('dlCleanBtn')
  const dlRawBtn = q('dlRawBtn')
  const waveCtx = waveCanvas.getContext('2d')

  let rawSamples = null
  let cleanSamples = null
  let rawBuffer = null
  let cleanBuffer = null
  let duration = 0
  let baseName = 'trill-demo'
  let mode = 'clean'
  let loop = false
  let playing = false
  let offset = 0
  let startCtxTime = 0
  let rawSource = null
  let cleanSource = null
  let rawGain = null
  let cleanGain = null
  let rafId = 0
  let dragging = false
  let rawPeaks = []
  let cleanPeaks = []

  const buildPeaks = (samples, count) => {
    const out = new Float32Array(count)
    if (!samples || samples.length === 0) return out
    const step = samples.length / count
    for (let i = 0; i < count; i += 1) {
      const start = Math.floor(i * step)
      const end = Math.min(samples.length, Math.max(start + 1, Math.floor((i + 1) * step)))
      let peak = 0
      for (let j = start; j < end; j += 1) {
        const a = Math.abs(samples[j])
        if (a > peak) peak = a
      }
      out[i] = peak
    }
    return out
  }

  const drawWaveform = () => {
    const rect = waveWrap.getBoundingClientRect()
    const w = Math.max(240, Math.floor(rect.width))
    const h = Math.max(110, Math.floor(rect.height))
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    if (waveCanvas.width !== Math.floor(w * dpr) || waveCanvas.height !== Math.floor(h * dpr)) {
      waveCanvas.width = Math.floor(w * dpr)
      waveCanvas.height = Math.floor(h * dpr)
    }
    waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0)
    waveCtx.fillStyle = '#07090c'
    waveCtx.fillRect(0, 0, w, h)

    if (rawPeaks.length !== w) {
      rawPeaks = buildPeaks(rawSamples, w)
      cleanPeaks = buildPeaks(cleanSamples, w)
    }

    const midTop = h * 0.27
    const midBot = h * 0.73
    const ampMax = h * 0.21

    waveCtx.fillStyle = 'rgba(255,255,255,0.06)'
    waveCtx.fillRect(0, h / 2, w, 1)
    waveCtx.fillRect(0, midTop, w, 1)
    waveCtx.fillRect(0, midBot, w, 1)

    const rawActive = mode === 'raw'
    const cleanActive = mode === 'clean'

    for (let x = 0; x < w; x += 2) {
      const rp = Math.min(1, rawPeaks[x] * 1.15)
      const rh = Math.max(1.5, rp * ampMax)
      waveCtx.fillStyle = rawActive ? 'rgba(249, 115, 22, 0.92)' : 'rgba(249, 115, 22, 0.32)'
      waveCtx.fillRect(x, midTop - rh, 1.5, rh * 2)

      const cp = Math.min(1, cleanPeaks[x] * 1.15)
      const ch = Math.max(1.5, cp * ampMax)
      waveCtx.fillStyle = cleanActive ? 'rgba(16, 185, 129, 0.95)' : 'rgba(16, 185, 129, 0.32)'
      waveCtx.fillRect(x, midBot - ch, 1.5, ch * 2)
    }

    waveCtx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace'
    waveCtx.fillStyle = rawActive ? '#fb923c' : 'rgba(251, 146, 60, 0.5)'
    waveCtx.fillText('RAW', 9, 15)
    waveCtx.fillStyle = cleanActive ? '#34d399' : 'rgba(52, 211, 153, 0.5)'
    waveCtx.fillText('TRILL', 9, h / 2 + 15)

    const frac = duration > 0 ? Math.max(0, Math.min(1, offset / duration)) : 0
    const px = frac * w
    waveCtx.fillStyle = 'rgba(255, 255, 255, 0.08)'
    waveCtx.fillRect(0, 0, px, h)
    waveCtx.fillStyle = '#ffffff'
    waveCtx.fillRect(px - 1, 0, 2, h)
  }

  const updateTime = () => {
    timeText.textContent = `${formatTimeLong(offset)} / ${formatTimeLong(duration)}`
  }

  const stopSources = () => {
    if (rafId) {
      cancelAnimationFrame(rafId)
      rafId = 0
    }
    if (rawSource) {
      rawSource.onended = null
      try {
        rawSource.stop()
      } catch {}
      rawSource.disconnect()
      rawSource = null
    }
    if (cleanSource) {
      try {
        cleanSource.stop()
      } catch {}
      cleanSource.disconnect()
      cleanSource = null
    }
    if (rawGain) {
      rawGain.disconnect()
      rawGain = null
    }
    if (cleanGain) {
      cleanGain.disconnect()
      cleanGain = null
    }
  }

  const pause = () => {
    if (!playing) return
    const ctx = getPlaybackCtx()
    let elapsed = Math.max(0, ctx.currentTime - startCtxTime)
    if (loop && duration > 0) {
      elapsed %= duration
    } else {
      elapsed = Math.min(duration, elapsed)
    }
    offset = elapsed
    playing = false
    stopSources()
    playBtn.textContent = 'Play'
    updateTime()
    drawWaveform()
  }

  const tick = () => {
    if (!playing) return
    const ctx = getPlaybackCtx()
    const elapsed = ctx.currentTime - startCtxTime
    if (loop && duration > 0) {
      offset = elapsed % duration
    } else {
      offset = Math.min(duration, elapsed)
      if (offset >= duration) {
        playing = false
        stopSources()
        offset = 0
        playBtn.textContent = 'Play'
        updateTime()
        drawWaveform()
        return
      }
    }
    updateTime()
    drawWaveform()
    rafId = requestAnimationFrame(tick)
  }

  const startFrom = async (posSeconds) => {
    if (!rawBuffer || !cleanBuffer) return
    for (const other of activePlayers) {
      if (other !== player) other.pause()
    }
    const ctx = getPlaybackCtx()
    if (ctx.state === 'suspended') {
      await ctx.resume()
    }
    stopSources()
    offset = Math.max(0, Math.min(duration - 0.001, posSeconds))

    rawSource = ctx.createBufferSource()
    rawSource.buffer = rawBuffer
    rawSource.loop = loop

    cleanSource = ctx.createBufferSource()
    cleanSource.buffer = cleanBuffer
    cleanSource.loop = loop

    rawGain = ctx.createGain()
    cleanGain = ctx.createGain()
    rawGain.gain.value = mode === 'raw' ? 1 : 0
    cleanGain.gain.value = mode === 'clean' ? 1 : 0

    rawSource.connect(rawGain)
    cleanSource.connect(cleanGain)
    rawGain.connect(ctx.destination)
    cleanGain.connect(ctx.destination)

    const when = ctx.currentTime + 0.01
    startCtxTime = when - offset
    rawSource.start(when, offset)
    cleanSource.start(when, offset)

    playing = true
    playBtn.textContent = 'Pause'
    rafId = requestAnimationFrame(tick)
  }

  const setMode = (nextMode) => {
    mode = nextMode
    modeRawBtn.classList.toggle('active', mode === 'raw')
    modeCleanBtn.classList.toggle('active', mode === 'clean')
    if (rawGain && cleanGain) {
      const ctx = getPlaybackCtx()
      const now = ctx.currentTime
      rawGain.gain.cancelScheduledValues(now)
      cleanGain.gain.cancelScheduledValues(now)
      rawGain.gain.setValueAtTime(rawGain.gain.value, now)
      cleanGain.gain.setValueAtTime(cleanGain.gain.value, now)
      rawGain.gain.linearRampToValueAtTime(mode === 'raw' ? 1 : 0, now + 0.012)
      cleanGain.gain.linearRampToValueAtTime(mode === 'clean' ? 1 : 0, now + 0.012)
    }
    drawWaveform()
  }

  const seekFromEvent = (event) => {
    if (!duration) return
    const rect = waveWrap.getBoundingClientRect()
    const frac = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width)))
    const target = frac * duration
    if (playing) {
      void startFrom(target)
    } else {
      offset = target
      updateTime()
      drawWaveform()
    }
  }

  modeRawBtn.addEventListener('click', () => setMode('raw'))
  modeCleanBtn.addEventListener('click', () => setMode('clean'))

  playBtn.addEventListener('click', () => {
    if (playing) {
      pause()
    } else {
      void startFrom(offset >= duration - 0.02 ? 0 : offset)
    }
  })

  loopBtn.addEventListener('click', () => {
    loop = !loop
    loopBtn.classList.toggle('active', loop)
    loopBtn.textContent = loop ? 'Loop: On' : 'Loop: Off'
    if (rawSource) rawSource.loop = loop
    if (cleanSource) cleanSource.loop = loop
  })

  dlCleanBtn.addEventListener('click', () => {
    if (!cleanSamples) return
    downloadBlob(encodeWav(cleanSamples, SAMPLE_RATE), `${baseName}-trill-clean.wav`)
  })

  dlRawBtn.addEventListener('click', () => {
    if (!rawSamples) return
    downloadBlob(encodeWav(rawSamples, SAMPLE_RATE), `${baseName}-raw.wav`)
  })

  waveWrap.addEventListener('pointerdown', (event) => {
    dragging = true
    waveWrap.setPointerCapture(event.pointerId)
    seekFromEvent(event)
  })
  waveWrap.addEventListener('pointermove', (event) => {
    if (!dragging) return
    seekFromEvent(event)
  })
  waveWrap.addEventListener('pointerup', () => {
    dragging = false
  })
  waveWrap.addEventListener('pointercancel', () => {
    dragging = false
  })

  const player = {
    pause,
    redraw() {
      if (rawSamples) drawWaveform()
    },
    load({ raw, clean, title, alignLabel, fileBaseName }) {
      pause()
      rawSamples = raw
      cleanSamples = clean
      baseName = fileBaseName || 'trill-demo'
      titleEl.textContent = title || 'Synced A/B Playback'
      alignEl.textContent = alignLabel || ''
      const ctx = getPlaybackCtx()
      const len = Math.max(1, Math.min(raw.length, clean.length))
      rawBuffer = ctx.createBuffer(1, len, SAMPLE_RATE)
      cleanBuffer = ctx.createBuffer(1, len, SAMPLE_RATE)
      rawBuffer.copyToChannel(raw.subarray(0, len), 0)
      cleanBuffer.copyToChannel(clean.subarray(0, len), 0)
      duration = len / SAMPLE_RATE
      offset = 0
      rawPeaks = []
      cleanPeaks = []
      container.hidden = false
      updateTime()
      drawWaveform()
    },
  }

  activePlayers.add(player)
  return player
}

const spectrogram = new SpectrogramView(dom.spectrogramCanvas)
const micPlayer = createABPlayer(dom.micAbCard)
const filePlayer = createABPlayer(dom.fileAbCard)

let micState = {
  active: false,
  context: null,
  stream: null,
  source: null,
  rawBus: null,
  cleanBus: null,
  worklet: null,
  recorderNode: null,
  silentSink: null,
  noiseInjector: null,
  rawAnalyser: null,
  cleanAnalyser: null,
  monitorRawGain: null,
  monitorCleanGain: null,
  rafId: 0,
  timerId: 0,
  startedAt: 0,
  rawChunks: [],
  cleanChunks: [],
  monitorMode: 'clean',
  rawPeak: MIN_METER_DB,
  cleanPeak: MIN_METER_DB,
  smoothedDelta: 0,
}

let currentNoiseMode = 'off'
let currentNoiseLevel = Number(dom.noiseLevelSlider.value) / 100

function updateMonitorGains() {
  if (!micState.context || !micState.monitorRawGain || !micState.monitorCleanGain) return
  const enabled = dom.monitorToggle.checked
  const now = micState.context.currentTime
  const rawTarget = enabled && micState.monitorMode === 'raw' ? 1 : 0
  const cleanTarget = enabled && micState.monitorMode === 'clean' ? 1 : 0
  micState.monitorRawGain.gain.setTargetAtTime(rawTarget, now, 0.015)
  micState.monitorCleanGain.gain.setTargetAtTime(cleanTarget, now, 0.015)
}

function setLiveMonitorMode(nextMode) {
  micState.monitorMode = nextMode
  dom.liveModeRawBtn.classList.toggle('active', nextMode === 'raw')
  dom.liveModeCleanBtn.classList.toggle('active', nextMode === 'clean')
  updateMonitorGains()
}

function resetMeters() {
  dom.rawMeterFill.style.height = '0%'
  dom.rawMeterPeak.style.bottom = '0%'
  dom.rawDbText.textContent = '−∞ dB'
  dom.cleanMeterFill.style.height = '0%'
  dom.cleanMeterPeak.style.bottom = '0%'
  dom.cleanDbText.textContent = '−∞ dB'
  dom.suppressionValue.textContent = '−0.0 dB'
  dom.suppressionBar.style.width = '0%'
  micState.rawPeak = MIN_METER_DB
  micState.cleanPeak = MIN_METER_DB
  micState.smoothedDelta = 0
}

function setMicUiActive(active) {
  dom.micToggleBtn.dataset.recording = active ? 'true' : 'false'
  dom.micToggleLabel.textContent = active ? 'Stop' : 'Start Mic & Record'
  dom.recIndicator.dataset.active = active ? 'true' : 'false'
}

async function startMic() {
  clearError()
  micPlayer.pause()
  filePlayer.pause()

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError('Microphone capture is not supported in this browser or context (HTTPS or localhost required).')
    return
  }

  dom.micToggleBtn.disabled = true
  dom.micToggleLabel.textContent = 'Starting...'

  let ctx = null
  let stream = null
  let worklet = null
  let recorderNode = null
  let noiseInjector = null

  try {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      })
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext
    ctx = new AudioCtx({ sampleRate: SAMPLE_RATE })
    if (ctx.state === 'suspended') {
      await ctx.resume()
    }
    if (ctx.sampleRate !== SAMPLE_RATE) {
      throw new Error(
        `AudioContext opened at ${ctx.sampleRate} Hz, but Trill requires ${SAMPLE_RATE} Hz.`,
      )
    }

    setEngineStatus('loading', 'Initializing...')
    const [, loadedWorklet] = await Promise.all([
      ctx.audioWorklet.addModule(RECORDER_WORKLET_URL),
      createTrillWorklet(ctx, { baseUrl: ASSETS_BASE_URL, bypassUntilReady: false }),
    ])
    worklet = loadedWorklet
    await worklet.ready
    setEngineStatus('ready', 'Ready')

    const source = ctx.createMediaStreamSource(stream)
    const rawBus = ctx.createGain()
    const cleanBus = ctx.createGain()
    const rawAnalyser = ctx.createAnalyser()
    const cleanAnalyser = ctx.createAnalyser()
    rawAnalyser.fftSize = 2048
    cleanAnalyser.fftSize = 2048
    rawAnalyser.smoothingTimeConstant = 0.12
    cleanAnalyser.smoothingTimeConstant = 0.12

    const monitorRawGain = ctx.createGain()
    const monitorCleanGain = ctx.createGain()
    monitorRawGain.gain.value = 0
    monitorCleanGain.gain.value = 0

    const silentSink = ctx.createGain()
    silentSink.gain.value = 0

    recorderNode = new AudioWorkletNode(ctx, RECORDER_PROCESSOR_NAME, {
      numberOfInputs: 2,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    })

    noiseInjector = createNoiseInjector(ctx)
    noiseInjector.setMode(currentNoiseMode)
    noiseInjector.setLevel(currentNoiseLevel)

    source.connect(rawBus)
    noiseInjector.output.connect(rawBus)
    rawBus.connect(rawAnalyser)
    rawBus.connect(worklet.node)
    worklet.node.connect(cleanBus)
    cleanBus.connect(cleanAnalyser)

    rawBus.connect(recorderNode, 0, 0)
    cleanBus.connect(recorderNode, 0, 1)
    recorderNode.connect(silentSink)
    silentSink.connect(ctx.destination)

    rawBus.connect(monitorRawGain)
    cleanBus.connect(monitorCleanGain)
    monitorRawGain.connect(ctx.destination)
    monitorCleanGain.connect(ctx.destination)

    const rawChunks = []
    const cleanChunks = []
    recorderNode.port.onmessage = (event) => {
      const data = event.data
      if (data && data.type === 'chunk') {
        rawChunks.push(data.raw)
        cleanChunks.push(data.clean)
      }
    }

    micState = {
      ...micState,
      active: true,
      context: ctx,
      stream,
      source,
      rawBus,
      cleanBus,
      worklet,
      recorderNode,
      silentSink,
      noiseInjector,
      rawAnalyser,
      cleanAnalyser,
      monitorRawGain,
      monitorCleanGain,
      startedAt: performance.now(),
      rawChunks,
      cleanChunks,
      rawPeak: MIN_METER_DB,
      cleanPeak: MIN_METER_DB,
      smoothedDelta: 0,
    }

    updateMonitorGains()
    spectrogram.clear()
    recorderNode.port.postMessage({ type: 'start' })

    const rawFreq = new Float32Array(rawAnalyser.frequencyBinCount)
    const cleanFreq = new Float32Array(cleanAnalyser.frequencyBinCount)
    const rawTime = new Float32Array(rawAnalyser.fftSize)
    const cleanTime = new Float32Array(cleanAnalyser.fftSize)

    const renderLoop = () => {
      if (!micState.active) return
      rawAnalyser.getFloatFrequencyData(rawFreq)
      cleanAnalyser.getFloatFrequencyData(cleanFreq)
      spectrogram.pushFrame(rawFreq, cleanFreq)

      rawAnalyser.getFloatTimeDomainData(rawTime)
      cleanAnalyser.getFloatTimeDomainData(cleanTime)
      const inDb = computeRmsDb(rawTime)
      const outDb = computeRmsDb(cleanTime)

      const rawPct = Math.max(0, Math.min(100, ((inDb - MIN_METER_DB) / -MIN_METER_DB) * 100))
      const cleanPct = Math.max(0, Math.min(100, ((outDb - MIN_METER_DB) / -MIN_METER_DB) * 100))

      micState.rawPeak = Math.max(inDb, micState.rawPeak - 0.65)
      micState.cleanPeak = Math.max(outDb, micState.cleanPeak - 0.65)
      const rawPeakPct = Math.max(0, Math.min(100, ((micState.rawPeak - MIN_METER_DB) / -MIN_METER_DB) * 100))
      const cleanPeakPct = Math.max(0, Math.min(100, ((micState.cleanPeak - MIN_METER_DB) / -MIN_METER_DB) * 100))

      dom.rawMeterFill.style.height = `${rawPct.toFixed(1)}%`
      dom.rawMeterPeak.style.bottom = `${rawPeakPct.toFixed(1)}%`
      dom.rawDbText.textContent = formatDb(inDb)

      dom.cleanMeterFill.style.height = `${cleanPct.toFixed(1)}%`
      dom.cleanMeterPeak.style.bottom = `${cleanPeakPct.toFixed(1)}%`
      dom.cleanDbText.textContent = formatDb(outDb)

      const targetDelta = inDb > -56 ? Math.max(0, inDb - outDb) : 0
      micState.smoothedDelta = micState.smoothedDelta * 0.8 + targetDelta * 0.2
      dom.suppressionValue.textContent = `−${micState.smoothedDelta.toFixed(1)} dB`
      dom.suppressionBar.style.width = `${Math.min(100, (micState.smoothedDelta / 30) * 100).toFixed(1)}%`

      micState.rafId = requestAnimationFrame(renderLoop)
    }

    micState.timerId = window.setInterval(() => {
      if (!micState.active) return
      dom.recTimer.textContent = formatTimer((performance.now() - micState.startedAt) / 1000)
    }, 100)
    micState.rafId = requestAnimationFrame(renderLoop)

    setMicUiActive(true)
  } catch (err) {
    if (noiseInjector) noiseInjector.dispose()
    if (recorderNode) {
      recorderNode.port.postMessage({ type: 'dispose' })
      recorderNode.disconnect()
    }
    if (worklet) worklet.dispose()
    if (stream) {
      for (const track of stream.getTracks()) track.stop()
    }
    if (ctx) void ctx.close()
    setMicUiActive(false)
    showError(err && err.message ? err.message : 'Unable to start microphone studio.')
    void loadAssetsOnce().then(() => setEngineStatus('ready', 'Ready')).catch(() => {})
  } finally {
    dom.micToggleBtn.disabled = false
  }
}

async function stopMic() {
  if (!micState.active) return
  micState.active = false
  dom.micToggleBtn.disabled = true
  cancelAnimationFrame(micState.rafId)
  clearInterval(micState.timerId)

  const {
    context,
    stream,
    source,
    rawBus,
    cleanBus,
    worklet,
    recorderNode,
    silentSink,
    noiseInjector,
    rawChunks,
    cleanChunks,
  } = micState

  await new Promise((resolve) => {
    const fallback = setTimeout(resolve, 250)
    const prev = recorderNode.port.onmessage
    recorderNode.port.onmessage = (event) => {
      if (prev) prev(event)
      if (event.data && event.data.type === 'stopped') {
        clearTimeout(fallback)
        resolve()
      }
    }
    recorderNode.port.postMessage({ type: 'stop' })
  })

  recorderNode.port.postMessage({ type: 'dispose' })
  if (noiseInjector) noiseInjector.dispose()
  if (source) source.disconnect()
  if (rawBus) rawBus.disconnect()
  if (cleanBus) cleanBus.disconnect()
  if (worklet) worklet.dispose()
  recorderNode.disconnect()
  if (silentSink) silentSink.disconnect()
  if (stream) {
    for (const track of stream.getTracks()) track.stop()
  }
  if (context) {
    void context.close()
  }

  micState.context = null
  micState.stream = null
  micState.worklet = null
  micState.recorderNode = null
  micState.noiseInjector = null
  micState.monitorRawGain = null
  micState.monitorCleanGain = null

  setMicUiActive(false)
  resetMeters()
  dom.micToggleBtn.disabled = false

  const rawFull = concatChunks(rawChunks)
  const cleanFull = concatChunks(cleanChunks)
  if (rawFull.length === 0) return

  let rawAligned = rawFull
  let cleanAligned = cleanFull
  let alignLabel = 'untrimmed · short take'
  if (rawFull.length > WORKLET_DELAY_SAMPLES && cleanFull.length > WORKLET_DELAY_SAMPLES) {
    const usable = Math.min(rawFull.length, cleanFull.length) - WORKLET_DELAY_SAMPLES
    rawAligned = rawFull.subarray(0, usable)
    cleanAligned = cleanFull.subarray(WORKLET_DELAY_SAMPLES, WORKLET_DELAY_SAMPLES + usable)
    alignLabel = 'aligned · −40 ms (1920 smp)'
  }

  micPlayer.load({
    raw: rawAligned,
    clean: cleanAligned,
    title: 'Live Recording — Synced A/B',
    alignLabel,
    fileBaseName: 'trill-mic-take',
  })
}

async function handleAudioFile(file) {
  if (!file) return
  clearError()
  filePlayer.pause()

  dom.fileProgress.hidden = false
  dom.fileSpeedBanner.hidden = true
  dom.fileProgressLabel.textContent = `Decoding ${file.name} and resampling to 48 kHz...`
  dom.fileProgressPct.textContent = '0%'
  dom.fileProgressFill.style.width = '5%'

  try {
    const [raw48k, assets] = await Promise.all([decodeTo48kMono(file), loadAssetsOnce()])
    dom.fileProgressLabel.textContent = `Running ${activeWasmFile} frame-by-frame...`

    const result = await processWithWasm(raw48k, assets.wasmBytes, assets.weightsBytes, (frac) => {
      const pct = Math.round(frac * 100)
      dom.fileProgressPct.textContent = `${pct}%`
      dom.fileProgressFill.style.width = `${Math.max(5, pct)}%`
    })

    const computeSec = result.computeMs / 1000
    const rtx = computeSec > 0 ? result.durationSec / computeSec : 0
    const msPerFrame = result.nFrames > 0 ? result.computeMs / result.nFrames : 0

    dom.fileProgress.hidden = true
    dom.fileSpeedBanner.hidden = false
    dom.fileSpeedPrimary.textContent = `Processed ${result.durationSec.toFixed(2)}s in ${computeSec.toFixed(2)}s — ${rtx.toFixed(1)}× real time · ${msPerFrame.toFixed(2)} ms/frame`
    dom.fileSpeedMeta.textContent = `${activeWasmFile} · ${result.nFrames} frames · 48 kHz mono`

    const baseName = file.name.replace(/\.[^.]+$/, '') || 'audio'
    filePlayer.load({
      raw: raw48k,
      clean: result.cleaned,
      title: `${file.name} — Synced A/B`,
      alignLabel: 'aligned · −30 ms (1440 smp)',
      fileBaseName: baseName,
    })
  } catch (err) {
    dom.fileProgress.hidden = true
    showError(err && err.message ? err.message : 'Failed to process audio file.')
  }
}

dom.backendPill.dataset.simd = useSimd ? 'true' : 'false'
dom.backendText.textContent = useSimd ? 'WASM SIMD' : 'WASM Scalar'

dom.dismissErrorBtn.addEventListener('click', clearError)

dom.micToggleBtn.addEventListener('click', () => {
  if (micState.active) {
    void stopMic()
  } else {
    void startMic()
  }
})

dom.monitorToggle.addEventListener('change', updateMonitorGains)
dom.liveModeRawBtn.addEventListener('click', () => setLiveMonitorMode('raw'))
dom.liveModeCleanBtn.addEventListener('click', () => setLiveMonitorMode('clean'))

dom.noiseTypeGroup.addEventListener('click', (event) => {
  const btn = event.target.closest('.seg-btn')
  if (!btn) return
  currentNoiseMode = btn.dataset.noise || 'off'
  for (const el of dom.noiseTypeGroup.querySelectorAll('.seg-btn')) {
    el.classList.toggle('active', el === btn)
  }
  if (micState.noiseInjector) {
    micState.noiseInjector.setMode(currentNoiseMode)
  }
})

dom.noiseLevelSlider.addEventListener('input', () => {
  const val = Number(dom.noiseLevelSlider.value)
  currentNoiseLevel = val / 100
  dom.noiseLevelReadout.textContent = `${val}%`
  if (micState.noiseInjector) {
    micState.noiseInjector.setLevel(currentNoiseLevel)
  }
})

dom.dropzone.addEventListener('click', () => dom.fileInput.click())
dom.dropzone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault()
    dom.fileInput.click()
  }
})

dom.fileInput.addEventListener('change', () => {
  const file = dom.fileInput.files && dom.fileInput.files[0]
  if (file) void handleAudioFile(file)
  dom.fileInput.value = ''
})

for (const evName of ['dragenter', 'dragover']) {
  dom.dropzone.addEventListener(evName, (event) => {
    event.preventDefault()
    dom.dropzone.classList.add('dragging')
  })
}

for (const evName of ['dragleave', 'drop']) {
  dom.dropzone.addEventListener(evName, (event) => {
    event.preventDefault()
    dom.dropzone.classList.remove('dragging')
  })
}

dom.dropzone.addEventListener('drop', (event) => {
  const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0]
  if (file) void handleAudioFile(file)
})

window.addEventListener('resize', () => {
  spectrogram.resize()
  micPlayer.redraw()
  filePlayer.redraw()
})

loadAssetsOnce()
  .then(() => {
    setEngineStatus('ready', 'Ready')
  })
  .catch((err) => {
    setEngineStatus('error', 'Load Error')
    showError(err && err.message ? err.message : 'Failed to preload Trill WASM assets.')
  })
