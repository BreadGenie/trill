import { createTrillWorklet, supportsWasmSimd, TRILL_ASSET_FILES } from '../dist/index.js'

const SAMPLE_RATE = 48000
const HOP_SIZE = 480
const MODEL_LATENCY_FRAMES = 3
const WORKLET_DELAY_SAMPLES = 4 * HOP_SIZE
const OFFLINE_DELAY_SAMPLES = MODEL_LATENCY_FRAMES * HOP_SIZE
const CROSSFADE_SECONDS = 0.012
const RECORDER_PROCESSOR_NAME = 'trill-demo-recorder'
const ASSETS_BASE_URL = new URL('../assets/', import.meta.url).href.replace(/\/+$/, '')
const RECORDER_WORKLET_URL = new URL('./recorder-worklet.js', import.meta.url).href

const BAR_WIDTH = 2
const BAR_PITCH = 3
const LIVE_NOISE_WINDOW = 96
const POWER_FRAME = 2 * HOP_SIZE

const useSimd = supportsWasmSimd()
const activeWasmFile = useSimd ? TRILL_ASSET_FILES.simdWasm : TRILL_ASSET_FILES.scalarWasm
const engineLabel = useSimd ? 'SIMD' : 'Scalar'

const byId = (id) => document.getElementById(id)
const dom = {
  status: byId('status'),
  themeToggle: byId('themeToggle'),
  micCard: byId('micCard'),
  micHint: byId('micHint'),
  micError: byId('micError'),
  captureControls: byId('captureControls'),
  reviewControls: byId('reviewControls'),
  recordBtn: byId('recordBtn'),
  recordLabel: byId('recordLabel'),
  recordTimer: byId('recordTimer'),
  recordAgainBtn: byId('recordAgainBtn'),
  monitorBtn: byId('monitorBtn'),
  noiseTabs: byId('noiseTabs'),
  noiseLevel: byId('noiseLevel'),
  drop: byId('drop'),
  dropText: byId('dropText'),
  chooseBtn: byId('chooseBtn'),
  fileInput: byId('fileInput'),
  fileError: byId('fileError'),
  fileCard: byId('fileCard'),
}

function setStatus(state, text) {
  dom.status.dataset.state = state
  dom.status.textContent = text
}

function setError(element, message) {
  element.textContent = message
  element.hidden = !message
}

function formatTime(seconds) {
  const whole = Math.floor(Math.max(0, seconds))
  return `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`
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

function peakOf(samples, start, end) {
  let peak = 0
  for (let i = start; i < end; i += 1) {
    const value = Math.abs(samples[i])
    if (value > peak) peak = value
  }
  return peak
}

function powerOf(samples, start, end) {
  let sum = 0
  for (let i = start; i < end; i += 1) sum += samples[i] * samples[i]
  return sum / Math.max(1, end - start)
}

function framePowers(samples) {
  const powers = []
  for (let start = 0; start + POWER_FRAME <= samples.length; start += POWER_FRAME) {
    powers.push(powerOf(samples, start, start + POWER_FRAME))
  }
  return powers
}

function noiseReductionDb(rawPowers, cleanPowers) {
  const count = Math.min(rawPowers.length, cleanPowers.length)
  const frames = []
  for (let i = 0; i < count; i += 1) {
    if (rawPowers[i] > 1e-8) frames.push([rawPowers[i], cleanPowers[i]])
  }
  if (frames.length < 10) return 0
  frames.sort((a, b) => a[0] - b[0])
  const quiet = frames.slice(0, Math.ceil(frames.length * 0.2))
  let raw = 0
  let clean = 0
  for (const [rawPower, cleanPower] of quiet) {
    raw += rawPower
    clean += cleanPower
  }
  return Math.max(0, Math.min(60, 10 * Math.log10(raw / Math.max(clean, 1e-12))))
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

  acGain.connect(output)
  crowdGain.connect(output)
  keyboardGain.connect(output)

  const modeGains = {
    ac: acGain,
    crowd: crowdGain,
    keyboard: keyboardGain,
  }
  const modeScale = {
    ac: 0.72,
    crowd: 0.88,
    keyboard: 0.65,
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

function drawTracks(canvas, { raw, clean, count, emphasis, playhead }) {
  const width = canvas.clientWidth
  const height = canvas.clientHeight
  if (width === 0 || height === 0) return
  const dpr = window.devicePixelRatio || 1
  const pixelWidth = Math.round(width * dpr)
  const pixelHeight = Math.round(height * dpr)
  if (canvas.width !== pixelWidth) canvas.width = pixelWidth
  if (canvas.height !== pixelHeight) canvas.height = pixelHeight

  const styles = getComputedStyle(canvas)
  const color = (name) => styles.getPropertyValue(name).trim()
  const ctx = canvas.getContext('2d')
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, width, height)

  let reference = 0.1
  for (let i = 0; i < raw.length; i += 1) {
    reference = Math.max(reference, raw[i], clean[i])
  }
  const laneHeight = height / 2
  const amplitude = laneHeight / 2 - 10
  const drawLane = (peaks, middle, fill, idleFill) => {
    const offset = count - peaks.length
    for (let i = 0; i < count; i += 1) {
      const peak = i >= offset ? peaks[i - offset] : 0
      const half = Math.max(1, Math.pow(peak / reference, 0.7) * amplitude)
      ctx.fillStyle = i >= offset ? fill : idleFill
      ctx.fillRect(i * BAR_PITCH, middle - half, BAR_WIDTH, half * 2)
    }
  }
  const idle = color('--wave-raw-idle')
  drawLane(raw, laneHeight / 2, color(emphasis === 'clean' ? '--wave-raw-idle' : '--wave-raw'), idle)
  drawLane(
    clean,
    laneHeight * 1.5,
    color(emphasis === 'raw' ? '--wave-clean-idle' : '--wave-clean'),
    idle,
  )

  if (playhead !== undefined) {
    ctx.fillStyle = color('--playhead')
    ctx.fillRect(Math.min(width - 1, Math.round(playhead * (count * BAR_PITCH - 1))), 0, 1, height)
  }
}

function barCount(canvas) {
  return Math.max(1, Math.floor((canvas.clientWidth - 12) / BAR_PITCH))
}

function setActiveTrack(card, track) {
  for (const label of card.querySelectorAll('[data-track]')) {
    label.classList.toggle('active', track === 'both' || label.dataset.track === track)
  }
}

let playbackContext = null
function getPlaybackContext() {
  if (!playbackContext) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    playbackContext = new AudioCtx()
  }
  return playbackContext
}

const players = []

function pauseAllPlayers() {
  for (const player of players) player.pause()
}

function createPlayer(card) {
  const role = (name) => card.querySelector(`[data-role="${name}"]`)
  const canvas = role('canvas')
  const playBtn = role('play')
  const playIcon = playBtn.querySelector('use')
  const playLabel = playBtn.querySelector('span')
  const downloadBtn = role('download')
  const timeText = role('time')
  const sourceInputs = card.querySelectorAll('input[type="radio"][name$="-source"]')

  let take = null
  let voices = null
  let source = 'clean'
  let position = 0
  let startedAt = 0
  let playing = false
  let resumeAfterDrag = false
  let dragging = false
  let playRequest = 0
  let animationFrame = 0
  let peaks = null

  const buildPeaks = (samples, count) => {
    const out = new Float32Array(count)
    const step = samples.length / count
    for (let i = 0; i < count; i += 1) {
      out[i] = peakOf(samples, Math.floor(i * step), Math.floor((i + 1) * step))
    }
    return out
  }

  const render = () => {
    if (!take) return
    const count = barCount(canvas)
    if (!peaks || peaks.count !== count) {
      peaks = { count, raw: buildPeaks(take.raw, count), clean: buildPeaks(take.clean, count) }
    }
    drawTracks(canvas, { ...peaks, emphasis: source, playhead: position / take.duration })
    const label = `${formatTime(position)} / ${formatTime(take.duration)}`
    if (timeText.textContent !== label) {
      timeText.textContent = label
      canvas.setAttribute('aria-valuenow', position.toFixed(1))
      canvas.setAttribute('aria-valuetext', label)
    }
  }

  const setPlaying = (next) => {
    playing = next
    playIcon.setAttribute('href', next ? '#icon-pause' : '#icon-play')
    playLabel.textContent = next ? 'Pause' : 'Play'
  }

  const stopVoices = () => {
    cancelAnimationFrame(animationFrame)
    if (!voices) return
    const now = playbackContext.currentTime
    for (const { node, gain } of Object.values(voices)) {
      gain.gain.cancelScheduledValues(now)
      gain.gain.setValueAtTime(gain.gain.value, now)
      gain.gain.linearRampToValueAtTime(0, now + CROSSFADE_SECONDS)
      node.onended = () => gain.disconnect()
      node.stop(now + CROSSFADE_SECONDS)
    }
    voices = null
  }

  const currentPosition = () =>
    Math.max(position, Math.min(take.duration, playbackContext.currentTime - startedAt))

  const tick = () => {
    if (!playing) return
    position = currentPosition()
    if (position >= take.duration) {
      stopVoices()
      setPlaying(false)
      position = 0
    } else {
      animationFrame = requestAnimationFrame(tick)
    }
    render()
  }

  const pause = () => {
    playRequest += 1
    if (!playing) return
    if (voices) position = currentPosition()
    stopVoices()
    setPlaying(false)
    render()
  }

  const play = async () => {
    if (!take || playing) return
    pauseAllPlayers()
    const request = (playRequest += 1)
    const ctx = getPlaybackContext()
    if (ctx.state !== 'running') await ctx.resume()
    if (request !== playRequest) return

    const when = ctx.currentTime + 0.01
    voices = {}
    for (const name of ['raw', 'clean']) {
      const node = ctx.createBufferSource()
      const gain = ctx.createGain()
      node.buffer = take.buffers[name]
      gain.gain.setValueAtTime(0, when)
      gain.gain.linearRampToValueAtTime(name === source ? 1 : 0, when + CROSSFADE_SECONDS)
      node.connect(gain).connect(ctx.destination)
      node.start(when, position)
      voices[name] = { node, gain }
    }
    startedAt = when - position
    setPlaying(true)
    animationFrame = requestAnimationFrame(tick)
  }

  const setSource = (next) => {
    source = next
    if (voices) {
      const now = playbackContext.currentTime
      for (const [name, { gain }] of Object.entries(voices)) {
        gain.gain.cancelScheduledValues(now)
        gain.gain.setValueAtTime(gain.gain.value, now)
        gain.gain.linearRampToValueAtTime(name === source ? 1 : 0, now + CROSSFADE_SECONDS)
      }
    }
    downloadBtn.title = `Download the ${source === 'raw' ? 'original' : 'Trill'} version`
    setActiveTrack(card, source)
    render()
  }

  const seek = (seconds) => {
    const wasPlaying = playing
    pause()
    position = Math.max(0, Math.min(take.duration - 0.01, seconds))
    render()
    if (wasPlaying) void play()
  }

  const scrub = (event) => {
    const bounds = canvas.getBoundingClientRect()
    seek(((event.clientX - bounds.left) / (barCount(canvas) * BAR_PITCH)) * take.duration)
  }

  const endScrub = () => {
    if (!dragging) return
    dragging = false
    if (resumeAfterDrag) void play()
  }

  playBtn.addEventListener('click', () => {
    if (playing) pause()
    else void play()
  })
  for (const input of sourceInputs) {
    input.addEventListener('change', () => setSource(input.value))
  }
  downloadBtn.addEventListener('click', () => {
    const suffix = source === 'raw' ? 'original' : 'trill'
    downloadBlob(encodeWav(take[source], SAMPLE_RATE), `${take.name}-${suffix}.wav`)
  })
  canvas.addEventListener('pointerdown', (event) => {
    if (!take || event.button !== 0) return
    dragging = true
    resumeAfterDrag = playing
    pause()
    canvas.setPointerCapture(event.pointerId)
    scrub(event)
  })
  canvas.addEventListener('pointermove', (event) => {
    if (dragging) scrub(event)
  })
  canvas.addEventListener('pointerup', endScrub)
  canvas.addEventListener('pointercancel', endScrub)
  canvas.addEventListener('keydown', (event) => {
    if (!take) return
    const steps = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }
    if (event.key in steps) seek(position + steps[event.key])
    else if (event.key === 'Home') seek(0)
    else if (event.key === 'End') seek(take.duration)
    else if (event.key === ' ') playBtn.click()
    else return
    event.preventDefault()
  })

  const player = {
    pause,
    render,
    get loaded() {
      return take !== null
    },
    load({ raw, clean, name }) {
      pause()
      const ctx = getPlaybackContext()
      const length = Math.min(raw.length, clean.length)
      const buffers = {}
      for (const [track, samples] of [['raw', raw], ['clean', clean]]) {
        buffers[track] = ctx.createBuffer(1, length, SAMPLE_RATE)
        buffers[track].copyToChannel(samples.subarray(0, length), 0)
      }
      take = { raw, clean, name, buffers, duration: length / SAMPLE_RATE }
      position = 0
      peaks = null
      timeText.textContent = ''
      canvas.tabIndex = 0
      canvas.setAttribute('role', 'slider')
      canvas.setAttribute('aria-label', 'Playback position')
      canvas.setAttribute('aria-valuemin', '0')
      canvas.setAttribute('aria-valuemax', take.duration.toFixed(1))
      setSource(source)
    },
    unload() {
      pause()
      take = null
      timeText.textContent = ''
      canvas.removeAttribute('tabindex')
      canvas.removeAttribute('role')
      setActiveTrack(card, 'both')
    },
  }
  players.push(player)
  return player
}

const micPlayer = createPlayer(dom.micCard)
const filePlayer = createPlayer(dom.fileCard)
const micCanvas = dom.micCard.querySelector('canvas')
const micReadout = dom.micCard.querySelector('[data-role="readout"]')
const fileReadout = dom.fileCard.querySelector('[data-role="readout"]')

const noise = { mode: 'off', level: Number(dom.noiseLevel.value) / 100 }
let engineReadout = '48 kHz'
let monitoring = false
let session = null
let live = { raw: [], clean: [], rawPowers: [], cleanPowers: [] }

function renderMic() {
  if (micPlayer.loaded) {
    micPlayer.render()
    return
  }
  const count = barCount(micCanvas)
  drawTracks(micCanvas, { raw: live.raw.slice(-count), clean: live.clean.slice(-count), count })
}

function micReadoutText(reductionDb) {
  if (reductionDb < 1) return engineReadout
  return `${engineReadout} · −${Math.round(reductionDb)} dB background noise`
}

function setMicView(view) {
  const recording = view === 'recording'
  dom.captureControls.hidden = view === 'review'
  dom.reviewControls.hidden = view !== 'review'
  dom.micHint.hidden = view !== 'idle'
  dom.recordBtn.disabled = view === 'busy'
  dom.recordLabel.textContent = recording ? 'Stop' : 'Record'
  dom.recordTimer.hidden = !recording
  if (recording) dom.recordTimer.textContent = formatTime(0)
}

function updateMonitor() {
  dom.monitorBtn.setAttribute('aria-pressed', String(monitoring))
  if (session) {
    session.monitorGain.gain.setTargetAtTime(monitoring ? 1 : 0, session.context.currentTime, 0.015)
  }
}

function describeMicError(error) {
  if (error.name === 'NotAllowedError') {
    return 'Microphone access is blocked. Allow it in your browser’s site settings, then try again.'
  }
  if (error.name === 'NotFoundError') return 'No microphone found. Connect one, then try again.'
  if (error.name === 'NotReadableError') {
    return 'The microphone is in use by another app. Close it, then try again.'
  }
  return `Couldn’t start recording. ${error.message || ''}`.trim()
}

async function openMicrophone() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('This browser can only record on HTTPS or localhost.')
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      },
    })
  } catch (error) {
    if (error.name !== 'OverconstrainedError') throw error
    return navigator.mediaDevices.getUserMedia({ audio: true })
  }
}

function closeSession({ context, stream, worklet, recorder, injector }) {
  if (recorder) {
    recorder.port.postMessage({ type: 'dispose' })
    recorder.disconnect()
  }
  if (injector) injector.dispose()
  if (worklet) worklet.dispose()
  if (stream) {
    for (const track of stream.getTracks()) {
      track.onended = null
      track.stop()
    }
  }
  if (context) void context.close()
}

function onRecordedChunk(raw, clean) {
  live.raw.push(peakOf(raw, 0, raw.length))
  live.clean.push(peakOf(clean, 0, clean.length))
  live.rawPowers.push(powerOf(raw, 0, raw.length))
  live.cleanPowers.push(powerOf(clean, 0, clean.length))
  renderMic()

  const elapsed = formatTime((session.rawChunks.length * raw.length) / SAMPLE_RATE)
  if (dom.recordTimer.textContent === elapsed) return
  dom.recordTimer.textContent = elapsed
  micReadout.textContent = micReadoutText(
    noiseReductionDb(
      live.rawPowers.slice(-LIVE_NOISE_WINDOW - 1, -1),
      live.cleanPowers.slice(-LIVE_NOISE_WINDOW),
    ),
  )
}

async function startRecording() {
  setError(dom.micError, '')
  pauseAllPlayers()
  dom.recordAgainBtn.disabled = true
  if (!micPlayer.loaded) setMicView('busy')

  const next = { rawChunks: [], cleanChunks: [] }
  try {
    next.stream = await openMicrophone()
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    const context = new AudioCtx({ sampleRate: SAMPLE_RATE })
    next.context = context
    if (context.state === 'suspended') await context.resume()
    if (context.sampleRate !== SAMPLE_RATE) {
      throw new Error(`Trill needs 48 kHz audio, but this device opened at ${context.sampleRate} Hz.`)
    }

    const [, worklet] = await Promise.all([
      context.audioWorklet.addModule(RECORDER_WORKLET_URL),
      createTrillWorklet(context, { baseUrl: ASSETS_BASE_URL, bypassUntilReady: false }),
    ])
    next.worklet = worklet
    await worklet.ready

    next.recorder = new AudioWorkletNode(context, RECORDER_PROCESSOR_NAME, {
      numberOfInputs: 2,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    })
    next.injector = createNoiseInjector(context)
    next.injector.setMode(noise.mode)
    next.injector.setLevel(noise.level)
    next.monitorGain = context.createGain()
    next.monitorGain.gain.value = 0

    const rawBus = context.createGain()
    rawBus.channelCount = 1
    rawBus.channelCountMode = 'explicit'
    context.createMediaStreamSource(next.stream).connect(rawBus)
    next.injector.output.connect(rawBus)
    rawBus.connect(worklet.node)
    rawBus.connect(next.recorder, 0, 0)
    worklet.node.connect(next.recorder, 0, 1)
    worklet.node.connect(next.monitorGain)
    next.monitorGain.connect(context.destination)
    next.recorder.connect(context.destination)

    next.recorder.port.onmessage = (event) => {
      if (event.data?.type !== 'chunk') return
      const { raw, clean } = event.data
      next.rawChunks.push(raw)
      next.cleanChunks.push(clean)
      if (session === next) onRecordedChunk(raw, clean)
    }
    for (const track of next.stream.getTracks()) track.onended = () => void stopRecording()

    const refocus = document.activeElement === document.body || document.activeElement === dom.recordAgainBtn
    session = next
    live = { raw: [], clean: [], rawPowers: [], cleanPowers: [] }
    micPlayer.unload()
    micReadout.textContent = engineReadout
    setMicView('recording')
    if (refocus) dom.recordBtn.focus({ preventScroll: true })
    updateMonitor()
    renderMic()
    next.recorder.port.postMessage({ type: 'start' })
  } catch (error) {
    session = null
    closeSession(next)
    setMicView(micPlayer.loaded ? 'review' : 'idle')
    setError(dom.micError, describeMicError(error))
  } finally {
    dom.recordAgainBtn.disabled = false
  }
}

async function stopRecording() {
  if (!session) return
  const finished = session
  session = null
  setMicView('busy')

  await new Promise((resolve) => {
    const fallback = setTimeout(resolve, 250)
    const collect = finished.recorder.port.onmessage
    finished.recorder.port.onmessage = (event) => {
      collect(event)
      if (event.data?.type !== 'stopped') return
      clearTimeout(fallback)
      resolve()
    }
    finished.recorder.port.postMessage({ type: 'stop' })
  })
  closeSession(finished)

  const raw = concatChunks(finished.rawChunks)
  const clean = concatChunks(finished.cleanChunks)
  const usable = Math.min(raw.length, clean.length) - WORKLET_DELAY_SAMPLES
  if (usable < SAMPLE_RATE / 10) {
    live = { raw: [], clean: [], rawPowers: [], cleanPowers: [] }
    setMicView('idle')
    renderMic()
    setError(dom.micError, 'That was too short to compare. Record for at least a second.')
    return
  }

  const take = {
    raw: raw.subarray(0, usable),
    clean: clean.subarray(WORKLET_DELAY_SAMPLES, WORKLET_DELAY_SAMPLES + usable),
  }
  setMicView('review')
  micPlayer.load({ ...take, name: 'recording' })
  micReadout.textContent = micReadoutText(
    noiseReductionDb(framePowers(take.raw), framePowers(take.clean)),
  )
  dom.reviewControls.querySelector('[data-role="play"]').focus({ preventScroll: true })
}

const dropPrompt = dom.dropText.innerHTML
let processingFile = false

async function processFile(file) {
  if (!file || processingFile) return
  processingFile = true
  dom.chooseBtn.disabled = true
  setError(dom.fileError, '')
  filePlayer.pause()
  dom.dropText.textContent = `Reading ${file.name}`

  try {
    const [raw, assets] = await Promise.all([
      decodeTo48kMono(file).catch(() => {
        throw new Error(`Couldn’t read ${file.name}. Try a WAV, MP3 or M4A file.`)
      }),
      loadAssetsOnce(),
    ])
    const result = await processWithWasm(raw, assets.wasmBytes, assets.weightsBytes, (fraction) => {
      dom.dropText.textContent = `Processing ${file.name} · ${Math.round(fraction * 100)}%`
    })
    const seconds = result.computeMs / 1000
    const speed = result.durationSec / Math.max(seconds, 0.001)
    dom.fileCard.hidden = false
    filePlayer.load({ raw, clean: result.cleaned, name: file.name.replace(/\.[^.]+$/, '') || 'audio' })
    fileReadout.textContent = `${result.durationSec.toFixed(1)} s processed in ${seconds.toFixed(2)} s · ${speed.toFixed(1)}× real-time · ${(result.computeMs / result.nFrames).toFixed(2)} ms/frame`
    dom.dropText.textContent = file.name
  } catch (error) {
    dom.dropText.innerHTML = dropPrompt
    dom.fileCard.hidden = true
    setError(dom.fileError, error.message || 'Couldn’t process that file.')
  } finally {
    processingFile = false
    dom.chooseBtn.disabled = false
  }
}

async function prepareEngine() {
  try {
    const { wasmBytes, weightsBytes } = await loadAssetsOnce()
    const probe = new Float32Array(SAMPLE_RATE / 2)
    for (let i = 0; i < probe.length; i += 1) probe[i] = (Math.random() - 0.5) * 0.02
    await processWithWasm(probe, wasmBytes, weightsBytes)
    const { computeMs, nFrames } = await processWithWasm(probe, wasmBytes, weightsBytes)
    engineReadout = `48 kHz · ${(computeMs / nFrames).toFixed(1)} ms/frame`
    if (!session && !micPlayer.loaded) micReadout.textContent = engineReadout
    setStatus('ready', `Ready · ${engineLabel}`)
  } catch {
    setStatus('error', 'Couldn’t load')
    setError(dom.micError, 'Couldn’t load the Trill engine. Check your connection, then reload the page.')
  }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme
  const dark = theme === 'dark'
  dom.themeToggle.setAttribute('aria-label', dark ? 'Use light theme' : 'Use dark theme')
  dom.themeToggle.querySelector('use').setAttribute('href', dark ? '#icon-sun' : '#icon-moon')
  renderMic()
  filePlayer.render()
}

function readSavedTheme() {
  try {
    return localStorage.getItem('trill-theme') === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

dom.themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
  applyTheme(next)
  try {
    localStorage.setItem('trill-theme', next)
  } catch {}
})

dom.recordBtn.addEventListener('click', () => void (session ? stopRecording() : startRecording()))
dom.recordAgainBtn.addEventListener('click', () => void startRecording())
dom.monitorBtn.addEventListener('click', () => {
  monitoring = !monitoring
  updateMonitor()
})

dom.noiseTabs.addEventListener('change', (event) => {
  noise.mode = event.target.value
  dom.noiseLevel.hidden = noise.mode === 'off'
  if (session) session.injector.setMode(noise.mode)
})
dom.noiseLevel.addEventListener('input', () => {
  noise.level = Number(dom.noiseLevel.value) / 100
  dom.noiseLevel.style.setProperty('--fill', `${dom.noiseLevel.value}%`)
  if (session) session.injector.setLevel(noise.level)
})

dom.chooseBtn.addEventListener('click', () => dom.fileInput.click())
dom.fileInput.addEventListener('change', () => {
  void processFile(dom.fileInput.files[0])
  dom.fileInput.value = ''
})
window.addEventListener('dragover', (event) => {
  event.preventDefault()
  dom.drop.classList.add('dragging')
})
window.addEventListener('dragleave', (event) => {
  if (!event.relatedTarget) dom.drop.classList.remove('dragging')
})
window.addEventListener('drop', (event) => {
  event.preventDefault()
  dom.drop.classList.remove('dragging')
  void processFile(event.dataTransfer.files[0])
})

new ResizeObserver(renderMic).observe(micCanvas)
new ResizeObserver(() => filePlayer.render()).observe(dom.fileCard.querySelector('canvas'))

setActiveTrack(dom.micCard, 'both')
applyTheme(readSavedTheme())
void prepareEngine()
