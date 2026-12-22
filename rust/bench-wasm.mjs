import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { performance } from 'node:perf_hooks'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'

const HERE = dirname(fileURLToPath(import.meta.url))
const ASSETS_DIR = resolve(HERE, '../assets')
const DEFAULT_GOLDEN_DIR = '/tmp/ns-golden-v5'
const DEFAULT_WEIGHTS = join(ASSETS_DIR, 'trill_v5.sflt')
const WARMUP_FRAMES = 200
const BENCH_FRAMES = 500
const FRAME_MS = 10.0
const MAX_PARITY_ERR = 1e-4

function parseArgs(argv) {
  let goldenDir = DEFAULT_GOLDEN_DIR
  let weightsPath = DEFAULT_WEIGHTS
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--golden-dir' && i + 1 < argv.length) {
      goldenDir = argv[i + 1]
      i += 1
    } else if (argv[i].startsWith('--golden-dir=')) {
      goldenDir = argv[i].slice('--golden-dir='.length)
    } else if (argv[i] === '--weights' && i + 1 < argv.length) {
      weightsPath = argv[i + 1]
      i += 1
    } else if (argv[i].startsWith('--weights=')) {
      weightsPath = argv[i].slice('--weights='.length)
    }
  }
  return { goldenDir, weightsPath }
}

function readGolden(path) {
  const buf = readFileSync(path)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const magic = buf.subarray(0, 4).toString('ascii')
  if (magic !== 'ERGV') {
    throw new Error(`Invalid golden magic: ${magic}`)
  }
  const version = view.getUint32(4, true)
  if (version !== 5) {
    throw new Error(`Unsupported golden version: ${version}`)
  }
  const numFrames = view.getUint32(8, true)
  const hopLen = view.getUint32(12, true)
  const sampleRate = view.getUint32(16, true)
  const nPcm = numFrames * hopLen
  const readF32 = (byteOffset, count) => {
    const out = new Float32Array(count)
    for (let i = 0; i < count; i += 1) {
      out[i] = view.getFloat32(byteOffset + i * 4, true)
    }
    return out
  }
  const off = 24
  const inputPcm = readF32(off, nPcm)
  const outPcm = readF32(off + nPcm * 4, nPcm)
  return { numFrames, hopLen, sampleRate, inputPcm, outPcm }
}

function maxAbsErr(a, b) {
  if (a.length !== b.length) {
    throw new Error(`Length mismatch: ${a.length} vs ${b.length}`)
  }
  let maxErr = 0
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i])
    if (d > maxErr) maxErr = d
  }
  return maxErr
}

async function instantiateEngine(wasmBytes, weightsBytes) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {})
  const ex = instance.exports
  const hopLen = ex.ns_frame_size()
  const sampleRate = ex.ns_sample_rate()
  const wPtr = ex.alloc(weightsBytes.length)
  if (!wPtr) throw new Error('WASM alloc failed for weights')
  new Uint8Array(ex.memory.buffer, wPtr, weightsBytes.length).set(weightsBytes)
  const engine = ex.ns_create(wPtr, weightsBytes.length)
  ex.dealloc(wPtr, weightsBytes.length)
  if (!engine) throw new Error('ns_create returned null')
  const inPtr = ex.alloc(hopLen * 4)
  const outPtr = ex.alloc(hopLen * 4)
  if (!inPtr || !outPtr) throw new Error('WASM alloc failed for IO buffers')

  return {
    ex,
    engine,
    hopLen,
    sampleRate,
    inPtr,
    outPtr,
    inView() {
      return new Float32Array(ex.memory.buffer, inPtr, hopLen)
    },
    outView() {
      return new Float32Array(ex.memory.buffer, outPtr, hopLen)
    },
    reset() {
      ex.ns_reset(engine)
    },
    processFrame(src, dst) {
      this.inView().set(src)
      ex.ns_process_frame(engine, inPtr, outPtr)
      dst.set(this.outView())
    },
    dispose() {
      ex.dealloc(inPtr, hopLen * 4)
      ex.dealloc(outPtr, hopLen * 4)
      ex.ns_destroy(engine)
    },
  }
}

async function runVariant(label, wasmFile, golden, weightsBytes, weightsGzLen) {
  const wasmPath = join(ASSETS_DIR, wasmFile)
  const wasmBytes = readFileSync(wasmPath)
  const wasmGz = gzipSync(wasmBytes, { level: 9 })
  console.log(`\n=== ${label} (${wasmFile}) ===`)
  console.log(
    `WASM size: raw=${(wasmBytes.length / 1024).toFixed(2)} KB (${wasmBytes.length} B), gzip=${(wasmGz.length / 1024).toFixed(2)} KB (${wasmGz.length} B)`,
  )

  const eng = await instantiateEngine(wasmBytes, weightsBytes)
  try {
    if (eng.hopLen !== golden.hopLen || eng.sampleRate !== golden.sampleRate) {
      throw new Error(
        `Config mismatch: got (${eng.hopLen}, ${eng.sampleRate}), expected (${golden.hopLen}, ${golden.sampleRate})`,
      )
    }
    const out = new Float32Array(golden.numFrames * eng.hopLen)
    const frameOut = new Float32Array(eng.hopLen)
    for (let t = 0; t < golden.numFrames; t += 1) {
      const start = t * eng.hopLen
      eng.processFrame(golden.inputPcm.subarray(start, start + eng.hopLen), frameOut)
      out.set(frameOut, start)
    }
    const err = maxAbsErr(out, golden.outPcm)
    console.log(
      `  parity max_abs_err=${err.toExponential(3)} (limit ${MAX_PARITY_ERR.toExponential(1)})`,
    )
    if (err >= MAX_PARITY_ERR) {
      throw new Error(`${label} parity failed: ${err}`)
    }

    eng.reset()
    const out2 = new Float32Array(golden.numFrames * eng.hopLen)
    for (let t = 0; t < golden.numFrames; t += 1) {
      const start = t * eng.hopLen
      eng.processFrame(golden.inputPcm.subarray(start, start + eng.hopLen), frameOut)
      out2.set(frameOut, start)
    }
    const resetErr = maxAbsErr(out, out2)
    console.log(`  reset_err=${resetErr}`)
    if (resetErr !== 0) {
      throw new Error(`${label} reset() was not bit-identical`)
    }

    const memBytes = eng.ex.memory.buffer.byteLength
    const benchIn = golden.inputPcm.subarray(0, eng.hopLen)
    eng.inView().set(benchIn)
    for (let i = 0; i < WARMUP_FRAMES; i += 1) {
      eng.ex.ns_process_frame(eng.engine, eng.inPtr, eng.outPtr)
    }
    const samples = []
    for (let i = 0; i < BENCH_FRAMES; i += 1) {
      const f0 = performance.now()
      eng.ex.ns_process_frame(eng.engine, eng.inPtr, eng.outPtr)
      samples.push(performance.now() - f0)
    }
    const elapsedMs = samples.reduce((a, b) => a + b, 0)
    const msPerFrame = elapsedMs / BENCH_FRAMES
    const sorted = [...samples].sort((a, b) => a - b)
    const p50 = sorted[Math.floor(sorted.length * 0.5)]
    const p95 = sorted[Math.floor(sorted.length * 0.95)]
    const rtf = msPerFrame / FRAME_MS
    const totalRawKb = (wasmBytes.length + weightsBytes.length) / 1024
    const totalGzKb = (wasmGz.length + weightsGzLen) / 1024
    console.log(
      `  speed: mean=${msPerFrame.toFixed(4)} p50=${p50.toFixed(4)} p95=${p95.toFixed(4)} ms/frame, RTF=${rtf.toFixed(4)}, linear_mem=${(memBytes / (1024 * 1024)).toFixed(2)} MB`,
    )
    console.log(
      `  total_payload: raw=${totalRawKb.toFixed(2)} KB (${(totalRawKb / 1024).toFixed(3)} MB), gzip=${totalGzKb.toFixed(2)} KB (${(totalGzKb / 1024).toFixed(3)} MB)`,
    )
    return {
      label,
      msPerFrame,
      rtf,
      err,
      resetErr,
      wasmBytes: wasmBytes.length,
      wasmGz: wasmGz.length,
    }
  } finally {
    eng.dispose()
  }
}

async function main() {
  const { goldenDir, weightsPath } = parseArgs(process.argv.slice(2))
  const golden = readGolden(join(goldenDir, 'golden_vectors.bin'))
  const weightsBytes = readFileSync(weightsPath)
  const weightsGzLen = gzipSync(weightsBytes, { level: 9 }).length
  console.log(
    `Weights (${weightsPath}): raw=${weightsBytes.length} B (${(weightsBytes.length / (1024 * 1024)).toFixed(3)} MB), gzip=${weightsGzLen} B (${(weightsGzLen / (1024 * 1024)).toFixed(3)} MB)`,
  )
  await runVariant('SIMD', 'trill_simd.wasm', golden, weightsBytes, weightsGzLen)
  await runVariant('Scalar', 'trill_scalar.wasm', golden, weightsBytes, weightsGzLen)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
