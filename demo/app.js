import { createSpeakerEnroller, createTrillWorklet } from '../dist/index.js'

const SAMPLE_RATE = 48000
const HOP_SIZE = 480
const WORKLET_DELAY_SAMPLES = 4 * HOP_SIZE
const CROSSFADE_SECONDS = 0.012
const ENROLL_MAX_SECONDS = 4.5
const RECORDER_PROCESSOR_NAME = 'trill-demo-recorder'
const ASSETS_BASE_URL = new URL('../assets/', import.meta.url).href.replace(/\/+$/, '')
const RECORDER_WORKLET_URL = new URL('./recorder-worklet.js', import.meta.url).href

const MODELS = {
  standard: { weightsFile: 'trill_v5.sflt', supportsVoiceLock: false, supportsAec: false },
  preview: { weightsFile: 'trill_v6_m4.sflt', supportsVoiceLock: true, supportsAec: true },
}
const TRACKS = ['raw', 'standard', 'preview']

const LIVE_ECHO_GAIN = 0.75
const LIVE_ECHO_SAMPLE_FILE = 'echo-far.flac'

const MENU_WIDTH = 176
const BAR_WIDTH = 2
const BAR_PITCH = 3
const LIVE_NOISE_WINDOW = 96
const POWER_FRAME = 2 * HOP_SIZE
const CALLER_AUDIBLE_PEAK = 0.01
const MIN_VOICE_LEVEL = 0.003
const MAX_VOICE_LEVEL = 0.15

const byId = (id) => document.getElementById(id)
const dom = {
  themeToggle: byId('themeToggle'),
  voiceBtn: byId('voiceBtn'),
  enrollStopBtn: byId('enrollStopBtn'),
  voiceStatus: byId('voiceStatus'),
  moreBtn: byId('moreBtn'),
  moreMenu: byId('moreMenu'),
  downloadBtn: byId('downloadBtn'),
  recordAgainBtn: byId('recordAgainBtn'),
  moreSamplesBtn: byId('moreSamplesBtn'),
  openFileBtn: byId('openFileBtn'),
  reviewActions: byId('reviewActions'),
  enrollTimer: byId('enrollTimer'),
  player: byId('player'),
  error: byId('error'),
  recordBtn: byId('recordBtn'),
  recordLabel: byId('recordLabel'),
  noiseBtn: byId('noiseBtn'),
  noiseLabel: byId('noiseLabel'),
  noiseMenu: byId('noiseMenu'),
  samplesBtn: byId('samplesBtn'),
  samplesMenu: byId('samplesMenu'),
  drop: byId('drop'),
  fileInput: byId('fileInput'),
}

function setError(message) {
  dom.error.textContent = message
  dom.error.hidden = !message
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
  const reductions = quiet
    .map(([raw, clean]) => 10 * Math.log10(raw / Math.max(clean, 1e-12)))
    .sort((a, b) => a - b)
  return Math.max(0, Math.min(60, reductions[Math.floor(reductions.length / 2)]))
}

function echoReductionDb(rawPowers, cleanPowers, farPowers, { skipFrames = Math.floor((0.6 * SAMPLE_RATE) / POWER_FRAME) } = {}) {
  const count = Math.min(rawPowers.length, cleanPowers.length, farPowers.length)
  const frames = []
  for (let i = skipFrames; i < count; i += 1) {
    if (farPowers[i] > 1e-4 && rawPowers[i] > 1e-6) {
      frames.push([rawPowers[i], cleanPowers[i], cleanPowers[i] / rawPowers[i]])
    }
  }
  if (frames.length < 10) return 0
  // Isolate far-end-only / pause frames where echo attenuation is directly observable.
  frames.sort((a, b) => a[2] - b[2])
  const farOnly = frames.slice(0, Math.ceil(frames.length * 0.25))
  const reductions = farOnly
    .map(([raw, clean]) => 10 * Math.log10(raw / Math.max(clean, 1e-12)))
    .sort((a, b) => a - b)
  return Math.max(0, Math.min(60, reductions[Math.floor(reductions.length / 2)]))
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
    ac: 4,
    crowd: 5,
    keyboard: 9,
  }

  let currentMode = 'off'
  let voiceLevel = MIN_VOICE_LEVEL

  const apply = () => {
    const now = ctx.currentTime
    const activeGain = (modeScale[currentMode] ?? 0) * voiceLevel
    output.gain.setTargetAtTime(activeGain, now, 0.15)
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
    followVoice(level) {
      voiceLevel = Math.min(MAX_VOICE_LEVEL, Math.max(MIN_VOICE_LEVEL, level, voiceLevel * 0.998))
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

async function processSamples(samples, model, speakerEmbedding = null, farEnd = null) {
  const useAec = Boolean(model.supportsAec && farEnd)
  const context = new OfflineAudioContext(1, samples.length + WORKLET_DELAY_SAMPLES, SAMPLE_RATE)
  const worklet = await createTrillWorklet(context, {
    baseUrl: ASSETS_BASE_URL,
    weightsFile: model.weightsFile,
    speakerEmbedding: model.supportsVoiceLock ? speakerEmbedding : null,
    enableAec: useAec,
  })
  await worklet.ready
  const micBuffer = context.createBuffer(1, samples.length, SAMPLE_RATE)
  micBuffer.copyToChannel(samples, 0)
  const micSource = context.createBufferSource()
  micSource.buffer = micBuffer

  if (useAec) {
    const farAligned = new Float32Array(samples.length)
    farAligned.set(farEnd.subarray(0, Math.min(farEnd.length, samples.length)))
    const farBuffer = context.createBuffer(1, samples.length, SAMPLE_RATE)
    farBuffer.copyToChannel(farAligned, 0)
    const farSource = context.createBufferSource()
    farSource.buffer = farBuffer
    micSource.connect(worklet.node, 0, 0)
    farSource.connect(worklet.node, 0, 1)
    worklet.node.connect(context.destination)
    micSource.start(0)
    farSource.start(0)
  } else {
    micSource.connect(worklet.node).connect(context.destination)
    micSource.start(0)
  }

  const rendered = await context.startRendering()
  worklet.dispose()
  return rendered.getChannelData(0).slice(WORKLET_DELAY_SAMPLES)
}

async function decodeTo48kMono(arrayBuffer) {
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

async function decodeTo48kStereoPair(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext
  const decodeCtx = new AudioCtx()
  try {
    const decoded = await decodeCtx.decodeAudioData(arrayBuffer)
    if (decoded.numberOfChannels < 2) {
      throw new Error('Echo sample requires 2 channels (original + caller).')
    }
    const srcLen = decoded.length
    const left = new Float32Array(decoded.getChannelData(0))
    const right = new Float32Array(decoded.getChannelData(1))
    if (decoded.sampleRate === SAMPLE_RATE) {
      return { mic: left, farEnd: right }
    }
    const targetLen = Math.max(1, Math.ceil((srcLen / decoded.sampleRate) * SAMPLE_RATE))
    const offline = new OfflineAudioContext(2, targetLen, SAMPLE_RATE)
    const stereoBuffer = offline.createBuffer(2, srcLen, decoded.sampleRate)
    stereoBuffer.copyToChannel(left, 0)
    stereoBuffer.copyToChannel(right, 1)
    const source = offline.createBufferSource()
    source.buffer = stereoBuffer
    source.connect(offline.destination)
    source.start(0)
    const rendered = await offline.startRendering()
    return {
      mic: new Float32Array(rendered.getChannelData(0)),
      farEnd: new Float32Array(rendered.getChannelData(1)),
    }
  } finally {
    void decodeCtx.close()
  }
}

let liveEchoRefPromise = null
function getLiveEchoReference() {
  if (!liveEchoRefPromise) {
    liveEchoRefPromise = fetch(new URL(`./samples/${LIVE_ECHO_SAMPLE_FILE}`, import.meta.url))
      .then((response) => {
        if (!response.ok) throw new Error(`Echo reference request failed with ${response.status}`)
        return response.arrayBuffer()
      })
      .then(decodeTo48kStereoPair)
      .then(({ farEnd }) => farEnd)
      .catch((err) => {
        liveEchoRefPromise = null
        throw err
      })
  }
  return liveEchoRefPromise
}

function drawTracks(canvas, { lanes, kept, count, emphasis, playhead }) {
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
  for (const [, peaks] of lanes) {
    for (let i = 0; i < peaks.length; i += 1) reference = Math.max(reference, peaks[i])
  }
  const laneHeight = height / lanes.length
  const amplitude = laneHeight / 2 - 8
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
  lanes.forEach(([track, peaks], index) => {
    const middle = laneHeight * (index + 0.5)
    const quiet = emphasis && emphasis !== track ? '-idle' : ''
    const fill = color(`--wave-${track === 'raw' ? 'raw' : 'clean'}${quiet}`)
    if (track === 'raw' && kept) {
      // Echo that Preview removed takes the caller's colour.
      drawLane(peaks, middle, color(`--wave-far${quiet}`), idle)
      drawLane(kept, middle, fill, idle)
    } else {
      drawLane(peaks, middle, fill, idle)
    }
  })

  if (playhead !== undefined) {
    ctx.fillStyle = color('--playhead')
    ctx.fillRect(Math.min(width - 1, Math.round(playhead * (count * BAR_PITCH - 1))), 0, 1, height)
  }
}

// What remains of each original peak while the caller is audible. Elsewhere anything removed is noise, not echo.
function keptPeaks({ far, raw, clean }, lag = 0) {
  return raw.map((peak, i) => {
    const callerAudible = Math.max(far[i], far[i - 1] ?? 0) > CALLER_AUDIBLE_PEAK
    return callerAudible ? Math.min(peak, clean[i + lag] ?? peak) : peak
  })
}

function barCount(canvas) {
  return Math.max(1, Math.floor(canvas.clientWidth / BAR_PITCH))
}

function setActiveTrack(card, track) {
  for (const label of card.querySelectorAll('[data-track]')) {
    label.classList.toggle('active', track === 'all' || label.dataset.track === track)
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

function createPlayer(card) {
  const role = (name) => card.querySelector(`[data-role="${name}"]`)
  const canvas = role('canvas')
  const playBtn = role('play')
  const playIcon = playBtn.querySelector('use')
  const playLabel = playBtn.querySelector('span')
  const timeText = role('time')
  const sourceInputs = card.querySelectorAll('input[type="radio"][name="source"]')

  let take = null
  let voices = null
  let source = 'standard'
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
      const raw = buildPeaks(take.raw, count)
      const preview = buildPeaks(take.preview, count)
      peaks = {
        count,
        lanes: [['raw', raw], ['standard', buildPeaks(take.standard, count)], ['preview', preview]],
        kept: take.far ? keptPeaks({ far: buildPeaks(take.far, count), raw, clean: preview }) : null,
      }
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
    const request = (playRequest += 1)
    const ctx = getPlaybackContext()
    if (ctx.state !== 'running') await ctx.resume()
    if (request !== playRequest) return

    const when = ctx.currentTime + 0.01
    voices = {}
    for (const name of TRACKS) {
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
    setActiveTrack(card, source)
    readout.textContent = take.readouts[source]
    render()
  }

  const selectSource = (next) => {
    for (const input of sourceInputs) input.checked = input.value === next
    setSource(next)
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
  dom.downloadBtn.addEventListener('click', () => {
    dom.moreMenu.hidePopover()
    const suffix = source === 'raw' ? 'original' : `trill-${source}`
    downloadBlob(encodeWav(take[source], SAMPLE_RATE), `${take.name}-${suffix}.wav`)
  })
  canvas.addEventListener('pointerdown', (event) => {
    if (!take || event.button !== 0) return
    dragging = true
    resumeAfterDrag = playing
    pause()
    canvas.setPointerCapture(event.pointerId)
    // Clicking a waveform listens to that waveform.
    const bounds = canvas.getBoundingClientRect()
    const lane = Math.floor(((event.clientY - bounds.top) / bounds.height) * TRACKS.length)
    selectSource(TRACKS[Math.max(0, Math.min(TRACKS.length - 1, lane))])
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
    load(next) {
      pause()
      const ctx = getPlaybackContext()
      const length = Math.min(next.raw.length, next.standard.length, next.preview.length, next.far?.length ?? Infinity)
      const buffers = {}
      for (const track of TRACKS) {
        buffers[track] = ctx.createBuffer(1, length, SAMPLE_RATE)
        buffers[track].copyToChannel(next[track].subarray(0, length), 0)
      }
      take = { ...next, buffers, duration: length / SAMPLE_RATE }
      position = 0
      peaks = null
      timeText.textContent = ''
      for (const input of sourceInputs) input.disabled = false
      canvas.tabIndex = 0
      canvas.setAttribute('role', 'slider')
      canvas.setAttribute('aria-label', 'Playback position')
      canvas.setAttribute('aria-valuemin', '0')
      canvas.setAttribute('aria-valuemax', take.duration.toFixed(1))
      selectSource(next.source ?? source)
    },
    unload() {
      pause()
      take = null
      timeText.textContent = ''
      for (const input of sourceInputs) input.disabled = true
      canvas.removeAttribute('tabindex')
      for (const name of ['role', 'aria-label', 'aria-valuemin', 'aria-valuemax', 'aria-valuenow', 'aria-valuetext']) {
        canvas.removeAttribute(name)
      }
      setActiveTrack(card, 'all')
    },
  }
  return player
}

const player = createPlayer(dom.player)
const canvas = dom.player.querySelector('canvas')
const readout = dom.player.querySelector('[data-role="readout"]')
const timeText = dom.player.querySelector('[data-role="time"]')
const playBtn = dom.player.querySelector('[data-role="play"]')
const standardLane = dom.player.querySelector('.lane[data-track="standard"]')

let noiseMode = 'ac'
let session = null
let enrollSession = null
let enrolledVoice = null
let enrollerPromise = null
let currentTake = null
let busy = false
let reprocessRequest = 0
const emptyLive = () => ({ far: null, raw: [], clean: [], farPowers: [], rawPowers: [], cleanPowers: [] })
let live = emptyLive()

function activeEmbedding() {
  return enrolledVoice ? enrolledVoice.embedding : null
}

function getEnroller() {
  if (!enrollerPromise) {
    enrollerPromise = createSpeakerEnroller({ baseUrl: ASSETS_BASE_URL }).catch((err) => {
      enrollerPromise = null
      throw err
    })
  }
  return enrollerPromise
}

function renderCard() {
  if (player.loaded) {
    player.render()
    return
  }
  const count = barCount(canvas)
  const raw = live.raw.slice(-count)
  const clean = live.clean.slice(-count)
  drawTracks(canvas, {
    // Only Preview runs live, Standard is rendered once recording stops.
    lanes: session ? [['raw', raw], ['preview', clean]] : TRACKS.map((track) => [track, []]),
    // Live output trails the microphone by about one chunk.
    kept: live.far ? keptPeaks({ far: live.far.slice(-count), raw, clean }, 1) : null,
    count,
  })
}

function readoutText(reductionDb, { hasFar = false } = {}) {
  if (reductionDb < 1) return ''
  return `−${Math.round(reductionDb)} dB ${hasFar ? 'echo' : 'noise'}`
}

function setNoiseMode(mode) {
  noiseMode = mode
  for (const button of noiseButtons) {
    const selected = button.dataset.noise === mode
    button.setAttribute('aria-checked', String(selected))
    if (selected) dom.noiseLabel.textContent = `Noise: ${button.textContent}`
  }
}

function updateVoiceUi() {
  const locked = enrolledVoice !== null
  dom.enrollStopBtn.hidden = enrollSession === null
  dom.voiceBtn.setAttribute('aria-checked', String(locked))
  dom.voiceStatus.hidden = !locked
}

function setEnrollCountdown(elapsed) {
  dom.enrollTimer.textContent = String(Math.max(1, Math.ceil(ENROLL_MAX_SECONDS - elapsed)))
}

const sampleButtons = dom.samplesMenu.querySelectorAll('[data-sample]')
const noiseButtons = dom.noiseMenu.querySelectorAll('[data-noise]')

function setView(view) {
  const recording = view === 'recording'
  const review = view === 'review'
  const isBusy = view === 'busy' || busy
  const locked = isBusy || enrollSession !== null
  dom.recordBtn.disabled = locked
  playBtn.disabled = locked
  dom.samplesBtn.disabled = locked
  dom.drop.disabled = recording || locked
  dom.noiseBtn.disabled = locked
  dom.recordAgainBtn.disabled = locked
  dom.moreBtn.disabled = locked
  dom.recordLabel.textContent = recording ? 'Stop' : 'Record'
  readout.setAttribute('aria-live', recording ? 'off' : 'polite')
  // Busy is brief: keep the layout of whichever view it interrupts.
  if (view === 'busy') return
  dom.recordBtn.hidden = review
  dom.samplesBtn.hidden = review || recording
  dom.noiseBtn.hidden = !recording
  playBtn.hidden = !review
  dom.reviewActions.hidden = !review
  dom.drop.hidden = review || recording
  standardLane.hidden = recording
}

function describeMicError(error) {
  if (error.name === 'NotAllowedError') {
    return 'Microphone access is blocked.'
  }
  if (error.name === 'NotFoundError') return 'No microphone found.'
  if (error.name === 'NotReadableError') {
    return 'The microphone is in use by another app.'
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
        autoGainControl: true,
        channelCount: 1,
      },
    })
  } catch (error) {
    if (error.name !== 'OverconstrainedError') throw error
    return navigator.mediaDevices.getUserMedia({ audio: true })
  }
}

function closeSession({ context, stream, worklet, recorder, injector, farSource, farGain }) {
  if (farSource) {
    try {
      farSource.stop()
    } catch {}
    farSource.disconnect()
  }
  if (farGain) farGain.disconnect()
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

function onRecordedChunk(raw, clean, far = null) {
  if (far && live.far) {
    live.far.push(peakOf(far, 0, far.length))
    live.farPowers.push(powerOf(far, 0, far.length))
  }
  live.raw.push(peakOf(raw, 0, raw.length))
  live.clean.push(peakOf(clean, 0, clean.length))
  live.rawPowers.push(powerOf(raw, 0, raw.length))
  live.cleanPowers.push(powerOf(clean, 0, clean.length))
  renderCard()

  const elapsed = formatTime((session.rawChunks.length * raw.length) / SAMPLE_RATE)
  if (timeText.textContent === elapsed) return
  timeText.textContent = elapsed
  if (session.usedEcho && live.far) {
    readout.textContent = readoutText(
      echoReductionDb(
        live.rawPowers.slice(-LIVE_NOISE_WINDOW - 1, -1),
        live.cleanPowers.slice(-LIVE_NOISE_WINDOW),
        live.farPowers.slice(-LIVE_NOISE_WINDOW - 1, -1),
        { skipFrames: 0 },
      ),
      { hasFar: true },
    )
  } else {
    readout.textContent = readoutText(
      noiseReductionDb(
        live.rawPowers.slice(-LIVE_NOISE_WINDOW - 1, -1),
        live.cleanPowers.slice(-LIVE_NOISE_WINDOW),
      ),
    )
  }
}

async function startRecording() {
  if (busy || session || enrollSession) return
  busy = true
  setError('')
  player.pause()
  setView('busy')

  const next = { rawChunks: [], cleanChunks: [], farChunks: [], usedEcho: false }
  try {
    // Load echo reference before requesting microphone so a fetch failure never leaks a stream.
    const echoRefPcm = await (noiseMode === 'echo'
      ? getLiveEchoReference()
      : getLiveEchoReference().catch(() => null))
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
      createTrillWorklet(context, {
        baseUrl: ASSETS_BASE_URL,
        weightsFile: MODELS.preview.weightsFile,
        speakerEmbedding: activeEmbedding(),
        enableAec: true,
        bypassUntilReady: false,
      }),
    ])
    next.worklet = worklet
    await worklet.ready

    next.recorder = new AudioWorkletNode(context, RECORDER_PROCESSOR_NAME, {
      numberOfInputs: 3,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { recordFar: true },
    })
    next.injector = createNoiseInjector(context)
    const echoActive = noiseMode === 'echo'
    next.usedEcho = echoActive
    next.injector.setMode(echoActive ? 'off' : noiseMode)

    const rawBus = context.createGain()
    rawBus.channelCount = 1
    rawBus.channelCountMode = 'explicit'
    const microphone = context.createMediaStreamSource(next.stream)
    microphone.connect(rawBus)
    const voiceMeter = context.createAnalyser()
    const voiceSamples = new Float32Array(voiceMeter.fftSize)
    microphone.connect(voiceMeter)
    next.injector.output.connect(rawBus)
    rawBus.connect(worklet.node, 0, 0)
    rawBus.connect(next.recorder, 0, 0)
    worklet.node.connect(next.recorder, 0, 1)
    next.recorder.connect(context.destination)

    if (echoRefPcm) {
      const farBuffer = context.createBuffer(1, echoRefPcm.length, SAMPLE_RATE)
      farBuffer.copyToChannel(echoRefPcm, 0)
      const farSource = context.createBufferSource()
      farSource.buffer = farBuffer
      farSource.loop = true
      const farGain = context.createGain()
      farGain.gain.value = echoActive ? LIVE_ECHO_GAIN : 0
      farSource.connect(farGain)
      farGain.connect(context.destination)
      farGain.connect(worklet.node, 0, 1)
      farGain.connect(next.recorder, 0, 2)
      farSource.start()
      next.farSource = farSource
      next.farGain = farGain
    }

    next.recorder.port.onmessage = (event) => {
      if (event.data?.type !== 'chunk') return
      const { raw, clean, far } = event.data
      next.rawChunks.push(raw)
      next.cleanChunks.push(clean)
      if (far) next.farChunks.push(far)
      if (session !== next) return
      voiceMeter.getFloatTimeDomainData(voiceSamples)
      next.injector.followVoice(Math.sqrt(powerOf(voiceSamples, 0, voiceSamples.length)))
      onRecordedChunk(raw, clean, far || null)
    }
    for (const track of next.stream.getTracks()) track.onended = () => void stopRecording()

    const refocus = document.activeElement === document.body
    busy = false
    session = next
    currentTake = null
    live = { ...emptyLive(), far: echoActive ? [] : null }
    player.unload()
    readout.textContent = ''
    timeText.textContent = formatTime(0)
    setView('recording')
    if (refocus) dom.recordBtn.focus({ preventScroll: true })
    renderCard()
    next.recorder.port.postMessage({ type: 'start' })
  } catch (error) {
    busy = false
    session = null
    closeSession(next)
    setView(player.loaded ? 'review' : 'idle')
    setError(describeMicError(error))
  }
}

async function stopRecording() {
  if (!session || busy) return
  busy = true
  const finished = session
  setView('busy')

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
  const far = finished.usedEcho && finished.farChunks.length > 0 ? concatChunks(finished.farChunks) : null
  const usable = Math.min(raw.length, clean.length, far ? far.length : Infinity) - WORKLET_DELAY_SAMPLES
  if (usable < SAMPLE_RATE / 10) {
    busy = false
    session = null
    clearPlayer()
    setError('Too short. Record at least a second.')
    return
  }

  const take = {
    raw: raw.subarray(0, usable),
    preview: clean.subarray(WORKLET_DELAY_SAMPLES, WORKLET_DELAY_SAMPLES + usable),
    far: far ? far.subarray(0, usable) : null,
    name: 'recording',
    source: 'preview',
  }
  readout.textContent = 'Processing'
  try {
    take.standard = await processSamples(take.raw, MODELS.standard)
    busy = false
    session = null
    showTake(take)
  } catch (error) {
    busy = false
    session = null
    clearPlayer()
    setError(error.message || 'Couldn’t process that recording.')
  }
}

function clearPlayer() {
  player.unload()
  currentTake = null
  live = emptyLive()
  readout.textContent = ''
  setView('idle')
  renderCard()
}

function takeReadout(take, track) {
  // Restoration clips are about what comes back, not how much noise goes.
  if (track === 'raw' || take.kind === 'restoration') return ''
  if (!take.far) return readoutText(noiseReductionDb(framePowers(take.raw), framePowers(take[track])))
  // Standard has no echo canceller, so a figure would only measure its noise filter.
  if (track === 'standard') return ''
  return readoutText(
    echoReductionDb(framePowers(take.raw), framePowers(take[track]), framePowers(take.far)),
    { hasFar: true },
  )
}

function showTake(take, { focusPlay = true } = {}) {
  currentTake = take
  take.readouts = Object.fromEntries(TRACKS.map((track) => [track, takeReadout(take, track)]))
  setView('review')
  player.load(take)
  if (focusPlay) playBtn.focus({ preventScroll: true })
}

// Only Preview knows voices, so a voice change re-renders that track alone.
async function reprocessCurrentTake(prevVoice) {
  if (!currentTake || busy || session || enrollSession) return
  const snapshot = currentTake
  const request = (reprocessRequest += 1)
  busy = true
  setError('')
  player.pause()
  setView('review')
  const prevReadout = readout.textContent
  readout.textContent = 'Processing'
  try {
    const preview = await processSamples(snapshot.raw, MODELS.preview, activeEmbedding(), snapshot.far)
    if (request !== reprocessRequest) return
    busy = false
    showTake({ ...snapshot, preview, source: 'preview' }, { focusPlay: false })
  } catch (error) {
    if (request !== reprocessRequest) return
    busy = false
    enrolledVoice = prevVoice
    updateVoiceUi()
    readout.textContent = prevReadout
    setView('review')
    setError(error.message || 'Couldn’t switch voice.')
  }
}

async function startVoiceEnrollment() {
  if (busy || session || enrollSession) return
  busy = true
  setError('')
  player.pause()
  setView(player.loaded ? 'review' : 'busy')

  const next = { chunks: [], autoStopTimer: 0 }
  try {
    // Load speaker encoder before requesting microphone so a fetch/init failure never leaks a stream.
    await getEnroller()
    next.stream = await openMicrophone()
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    const context = new AudioCtx({ sampleRate: SAMPLE_RATE })
    next.context = context
    if (context.state === 'suspended') await context.resume()
    if (context.sampleRate !== SAMPLE_RATE) {
      throw new Error(`Voice enrollment needs 48 kHz audio, got ${context.sampleRate} Hz.`)
    }

    await context.audioWorklet.addModule(RECORDER_WORKLET_URL)
    next.recorder = new AudioWorkletNode(context, RECORDER_PROCESSOR_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    })
    const mic = context.createMediaStreamSource(next.stream)
    mic.connect(next.recorder)
    next.recorder.connect(context.destination)

    next.recorder.port.onmessage = (event) => {
      if (event.data?.type !== 'chunk') return
      next.chunks.push(event.data.raw)
      if (enrollSession !== next) return
      const sec = next.chunks.reduce((a, c) => a + c.length, 0) / SAMPLE_RATE
      setEnrollCountdown(sec)
      if (sec >= ENROLL_MAX_SECONDS) {
        void stopVoiceEnrollment()
      }
    }
    for (const track of next.stream.getTracks()) track.onended = () => void stopVoiceEnrollment()

    busy = false
    enrollSession = next
    setEnrollCountdown(0)
    updateVoiceUi()
    setView(player.loaded ? 'review' : 'idle')
    if (document.activeElement === document.body) dom.enrollStopBtn.focus({ preventScroll: true })
    next.recorder.port.postMessage({ type: 'start' })
    next.autoStopTimer = setTimeout(() => void stopVoiceEnrollment(), (ENROLL_MAX_SECONDS + 0.5) * 1000)
  } catch (error) {
    busy = false
    enrollSession = null
    closeSession(next)
    updateVoiceUi()
    setView(player.loaded ? 'review' : 'idle')
    setError(describeMicError(error))
  }
}

async function stopVoiceEnrollment() {
  if (!enrollSession || busy) return
  busy = true
  const finished = enrollSession
  enrollSession = null
  clearTimeout(finished.autoStopTimer)
  setView(player.loaded ? 'review' : 'busy')
  updateVoiceUi()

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

  const prevVoice = enrolledVoice
  try {
    const pcm = concatChunks(finished.chunks)
    const enroller = await getEnroller()
    const embedding = enroller.enroll(pcm)
    enrolledVoice = { embedding }
    busy = false
    updateVoiceUi()
    setView(player.loaded ? 'review' : 'idle')
    await reprocessCurrentTake(prevVoice)
  } catch (error) {
    busy = false
    updateVoiceUi()
    setView(player.loaded ? 'review' : 'idle')
    setError(error.message || 'Voice enrollment failed. Speak clearly for 2–4 seconds.')
  }
}

async function clearVoiceEnrollment() {
  if (!enrolledVoice || busy || enrollSession) return
  const prevVoice = enrolledVoice
  enrolledVoice = null
  updateVoiceUi()
  await reprocessCurrentTake(prevVoice)
}

async function loadAudio({ read, label, name, kind }) {
  if (busy || session || enrollSession) return
  const request = (reprocessRequest += 1)
  busy = true
  setError('')
  player.pause()
  const prevReadout = readout.textContent
  readout.textContent = 'Processing'
  setView(player.loaded ? 'review' : 'busy')

  try {
    let raw
    let far = null
    if (kind === 'aec') {
      const pair = await read()
        .then(decodeTo48kStereoPair)
        .catch(() => {
          throw new Error(`Couldn’t read ${label}.`)
        })
      raw = pair.mic
      far = pair.farEnd
    } else {
      raw = await read()
        .then(decodeTo48kMono)
        .catch(() => {
          throw new Error(`Couldn’t read ${label}.`)
        })
    }
    const standard = await processSamples(raw, MODELS.standard)
    const preview = await processSamples(raw, MODELS.preview, activeEmbedding(), far)
    if (request !== reprocessRequest) return
    busy = false
    // Open on the version made for this kind of clip.
    showTake({ raw, standard, preview, far, name, kind, source: kind ? 'preview' : 'standard' })
  } catch (error) {
    if (request !== reprocessRequest) return
    busy = false
    readout.textContent = prevReadout
    setView(player.loaded ? 'review' : 'idle')
    setError(error.message || 'Couldn’t process that file.')
  } finally {
    if (request === reprocessRequest) {
      busy = false
      setView(player.loaded ? 'review' : 'idle')
    }
  }
}

function processFile(file) {
  if (!file) return
  void loadAudio({
    read: () => file.arrayBuffer(),
    label: file.name,
    name: file.name.replace(/\.[^.]+$/, '') || 'audio',
  })
}

function processSample(button) {
  const sample = button.dataset.sample
  const file = button.dataset.file || `${sample}.mp3`
  const kind = button.dataset.kind || null
  void loadAudio({
    read: async () => {
      const response = await fetch(new URL(`./samples/${file}`, import.meta.url))
      if (!response.ok) throw new Error(`Sample request failed with ${response.status}`)
      return response.arrayBuffer()
    },
    label: `the ${button.textContent} sample`,
    name: sample,
    kind,
  })
}

function applyTheme(theme) {
  const root = document.documentElement
  // Swap colours in one frame: fading buttons would lag behind the page.
  root.classList.add('theme-switching')
  root.dataset.theme = theme
  getComputedStyle(dom.recordBtn).backgroundColor
  requestAnimationFrame(() => root.classList.remove('theme-switching'))
  const dark = theme === 'dark'
  dom.themeToggle.setAttribute('aria-label', dark ? 'Use light theme' : 'Use dark theme')
  dom.themeToggle.querySelector('use').setAttribute('href', dark ? '#icon-sun' : '#icon-moon')
  renderCard()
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
dom.moreSamplesBtn.addEventListener('click', () => {
  dom.moreMenu.hidePopover()
  dom.samplesMenu.showPopover()
})
dom.openFileBtn.addEventListener('click', () => {
  dom.moreMenu.hidePopover()
  dom.fileInput.click()
})

dom.voiceBtn.addEventListener('click', () => {
  dom.moreMenu.hidePopover()
  void (enrolledVoice ? clearVoiceEnrollment() : startVoiceEnrollment())
})
dom.enrollStopBtn.addEventListener('click', () => void stopVoiceEnrollment())

function changeNoise(mode) {
  setNoiseMode(mode)
  if (!session) return
  const echoActive = noiseMode === 'echo'
  session.injector.setMode(echoActive ? 'off' : noiseMode)
  if (session.farGain) {
    const now = session.context.currentTime
    session.farGain.gain.setTargetAtTime(echoActive ? LIVE_ECHO_GAIN : 0, now, 0.025)
  }
  if (echoActive && !session.usedEcho) {
    session.usedEcho = true
    live.far = new Array(live.raw.length).fill(0)
    live.farPowers = new Array(live.rawPowers.length).fill(0)
    renderCard()
  }
}

for (const button of noiseButtons) {
  button.addEventListener('click', () => {
    dom.noiseMenu.hidePopover()
    changeNoise(button.dataset.noise)
  })
}
for (const button of sampleButtons) {
  button.addEventListener('click', () => {
    dom.samplesMenu.hidePopover()
    processSample(button)
  })
}
function setupMenu(menu, getAnchor, allItems) {
  const visibleItems = () => [...allItems].filter((item) => !item.hidden)
  menu.addEventListener('beforetoggle', (event) => {
    if (event.newState !== 'open') return
    const { trigger, align } = getAnchor()
    const bounds = trigger.getBoundingClientRect()
    menu.style.top = `${bounds.bottom + window.scrollY + 4}px`
    const viewport = document.documentElement.clientWidth
    const inset = align === 'left' ? bounds.left : viewport - bounds.right
    menu.style[align === 'left' ? 'right' : 'left'] = 'auto'
    menu.style[align] = `${Math.max(0, Math.min(inset, viewport - MENU_WIDTH - 16))}px`
  })
  menu.addEventListener('toggle', (event) => {
    if (event.newState !== 'open') return
    const selected = menu.querySelector('[role="menuitemradio"][aria-checked="true"]')
    ;(selected || visibleItems()[0]).focus()
  })
  menu.addEventListener('keydown', (event) => {
    const items = visibleItems()
    const current = items.indexOf(document.activeElement)
    const last = items.length - 1
    const targets = {
      ArrowDown: current === last ? 0 : current + 1,
      ArrowUp: current <= 0 ? last : current - 1,
      Home: 0,
      End: last,
    }
    if (event.key === 'Tab') menu.hidePopover()
    if (!(event.key in targets)) return
    event.preventDefault()
    items[targets[event.key]].focus()
  })
}

const underMore = { trigger: dom.moreBtn, align: 'right' }
setupMenu(dom.noiseMenu, () => ({ trigger: dom.noiseBtn, align: 'left' }), noiseButtons)
// With a clip loaded, Samples lives under the More button.
setupMenu(
  dom.samplesMenu,
  () => (dom.samplesBtn.hidden ? underMore : { trigger: dom.samplesBtn, align: 'left' }),
  sampleButtons,
)
setupMenu(dom.moreMenu, () => underMore, dom.moreMenu.querySelectorAll('button'))

dom.drop.addEventListener('click', () => dom.fileInput.click())
dom.fileInput.addEventListener('change', () => {
  processFile(dom.fileInput.files[0])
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
  processFile(event.dataTransfer.files[0])
})

new ResizeObserver(renderCard).observe(canvas)

setActiveTrack(dom.player, 'all')
updateVoiceUi()
applyTheme(readSavedTheme())
