import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const ASSETS_DIR = resolve(HERE, '../assets')
const DEFAULT_WASM = join(ASSETS_DIR, 'trill_simd.wasm')
const DEFAULT_WEIGHTS = join(ASSETS_DIR, 'trill_v5.sflt')

function parseArgs(argv) {
  const args = {
    wasm: DEFAULT_WASM,
    weights: DEFAULT_WEIGHTS,
  }
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i]
    if (!key.startsWith('--')) continue
    const name = key.slice(2)
    if (name === 'int16') {
      args.int16 = true
      continue
    }
    if (i + 1 >= argv.length) {
      throw new Error(`Missing value for ${key}`)
    }
    args[name] = argv[i + 1]
    i += 1
  }
  for (const required of ['in', 'out']) {
    if (!args[required]) {
      throw new Error(`Missing required argument --${required}`)
    }
  }
  return args
}

function readWavMono(path) {
  const buf = readFileSync(path)
  if (buf.length < 44) throw new Error(`Invalid WAV (too short): ${path}`)
  if (buf.subarray(0, 4).toString('ascii') !== 'RIFF') {
    throw new Error(`Not a RIFF file: ${path}`)
  }
  if (buf.subarray(8, 12).toString('ascii') !== 'WAVE') {
    throw new Error(`Not a WAVE file: ${path}`)
  }
  let pos = 12
  let audioFormat = 0
  let numChannels = 0
  let sampleRate = 0
  let bitsPerSample = 0
  let dataStart = 0
  let dataSize = 0
  while (pos + 8 <= buf.length) {
    const id = buf.subarray(pos, pos + 4).toString('ascii')
    const size = buf.readUInt32LE(pos + 4)
    const body = pos + 8
    if (id === 'fmt ') {
      audioFormat = buf.readUInt16LE(body)
      numChannels = buf.readUInt16LE(body + 2)
      sampleRate = buf.readUInt32LE(body + 4)
      bitsPerSample = buf.readUInt16LE(body + 14)
    } else if (id === 'data') {
      dataStart = body
      dataSize = size
      break
    }
    pos = body + size + (size & 1)
  }
  if (!numChannels || !sampleRate || !bitsPerSample || !dataStart) {
    throw new Error(`Missing fmt or data chunk in WAV: ${path}`)
  }
  if (dataStart + dataSize > buf.length) {
    dataSize = buf.length - dataStart
  }
  const bytesPerSample = bitsPerSample / 8
  const frameStride = bytesPerSample * numChannels
  const numFrames = Math.floor(dataSize / frameStride)
  const samples = new Float32Array(numFrames)
  const invCh = 1 / numChannels

  for (let i = 0; i < numFrames; i += 1) {
    let sum = 0
    const base = dataStart + i * frameStride
    for (let ch = 0; ch < numChannels; ch += 1) {
      const p = base + ch * bytesPerSample
      if (audioFormat === 3 && bitsPerSample === 32) {
        sum += buf.readFloatLE(p)
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        sum += buf.readInt16LE(p) / 32768
      } else if (audioFormat === 1 && bitsPerSample === 24) {
        let v = buf[p] | (buf[p + 1] << 8) | (buf[p + 2] << 16)
        if (v & 0x800000) v -= 0x1000000
        sum += v / 8388608
      } else if (audioFormat === 1 && bitsPerSample === 32) {
        sum += buf.readInt32LE(p) / 2147483648
      } else {
        throw new Error(`Unsupported WAV format=${audioFormat}, bits=${bitsPerSample}`)
      }
    }
    samples[i] = sum * invCh
  }
  return { sampleRate, samples }
}

function writeWavMono(path, sampleRate, samples, asInt16) {
  const numSamples = samples.length
  const audioFormat = asInt16 ? 1 : 3
  const bitsPerSample = asInt16 ? 16 : 32
  const bytesPerSample = bitsPerSample / 8
  const dataSize = numSamples * bytesPerSample
  const buf = Buffer.allocUnsafe(44 + dataSize)
  buf.write('RIFF', 0, 'ascii')
  buf.writeUInt32LE(36 + dataSize, 4)
  buf.write('WAVE', 8, 'ascii')
  buf.write('fmt ', 12, 'ascii')
  buf.writeUInt32LE(16, 16)
  buf.writeUInt16LE(audioFormat, 20)
  buf.writeUInt16LE(1, 22)
  buf.writeUInt32LE(sampleRate, 24)
  buf.writeUInt32LE(sampleRate * bytesPerSample, 28)
  buf.writeUInt16LE(bytesPerSample, 32)
  buf.writeUInt16LE(bitsPerSample, 34)
  buf.write('data', 36, 'ascii')
  buf.writeUInt32LE(dataSize, 40)

  if (asInt16) {
    for (let i = 0; i < numSamples; i += 1) {
      const clamped = Math.max(-1, Math.min(1, samples[i]))
      buf.writeInt16LE(Math.round(clamped * 32767), 44 + i * 2)
    }
  } else {
    for (let i = 0; i < numSamples; i += 1) {
      buf.writeFloatLE(samples[i], 44 + i * 4)
    }
  }
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, buf)
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const wasmBytes = readFileSync(args.wasm)
  const weightsBytes = readFileSync(args.weights)
  const wav = readWavMono(args.in)

  const { instance } = await WebAssembly.instantiate(wasmBytes, {})
  const ex = instance.exports
  const hop = ex.ns_frame_size()
  const sr = ex.ns_sample_rate()
  if (wav.sampleRate !== sr) {
    throw new Error(`Expected ${sr} Hz WAV, got ${wav.sampleRate} Hz`)
  }

  const wPtr = ex.alloc(weightsBytes.length)
  if (!wPtr) throw new Error('Failed to allocate weight buffer')
  new Uint8Array(ex.memory.buffer, wPtr, weightsBytes.length).set(weightsBytes)
  const engine = ex.ns_create(wPtr, weightsBytes.length)
  ex.dealloc(wPtr, weightsBytes.length)
  if (!engine) throw new Error('ns_create returned null')

  const inPtr = ex.alloc(hop * 4)
  const outPtr = ex.alloc(hop * 4)
  if (!inPtr || !outPtr) {
    ex.ns_destroy(engine)
    throw new Error('Failed to allocate IO buffers')
  }

  try {
    const nSamples = wav.samples.length
    const latencyFrames = 3
    const nFrames = Math.max(1, Math.ceil(nSamples / hop)) + latencyFrames
    const padded = new Float32Array(nFrames * hop)
    padded.set(wav.samples, 0)
    const enhancedFull = new Float32Array(nFrames * hop)

    for (let t = 0; t < nFrames; t += 1) {
      const start = t * hop
      new Float32Array(ex.memory.buffer, inPtr, hop).set(padded.subarray(start, start + hop))
      ex.ns_process_frame(engine, inPtr, outPtr)
      enhancedFull.set(new Float32Array(ex.memory.buffer, outPtr, hop), start)
    }

    const overlap = latencyFrames * hop
    const output = enhancedFull.subarray(overlap, overlap + nSamples)
    writeWavMono(args.out, sr, output, Boolean(args.int16))
  } finally {
    ex.dealloc(inPtr, hop * 4)
    ex.dealloc(outPtr, hop * 4)
    ex.ns_destroy(engine)
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
