const PROCESSOR_NAME = 'trill-noise-suppression'
const DEFAULT_FRAME_SIZE = 480
const RING_CAPACITY = 2048
const ENGINE_DELAY_FRAMES = 3
const LEVEL_TARGET = 10 ** (-20 / 20)
const LEVEL_FLOOR = 10 ** (-60 / 20)
const LEVEL_RELEASE_DB_PER_SECOND = 3

class InputLeveler {
  constructor(frameSize, frameRate) {
    this.frameSize = frameSize
    this.release = 10 ** (-LEVEL_RELEASE_DB_PER_SECOND / 20 / frameRate)
    this.gains = new Float64Array(ENGINE_DELAY_FRAMES + 2)
    this.reset()
  }

  reset() {
    this.level = LEVEL_FLOOR
    this.started = false
    this.gains.fill(1)
  }

  boost(frame) {
    const { frameSize, gains } = this
    let energy = 0
    for (let i = 0; i < frameSize; i += 1) energy += frame[i] * frame[i]
    const rms = Math.sqrt(energy / frameSize)
    if (rms > LEVEL_FLOOR) this.level = Math.max(rms, this.level * this.release)
    const gain = Math.max(1, LEVEL_TARGET / this.level)

    gains.copyWithin(0, 1)
    gains[gains.length - 1] = gain
    if (!this.started) {
      gains.fill(gain)
      this.started = true
    }
    const from = gains[gains.length - 2]
    const step = (gain - from) / frameSize
    for (let i = 0; i < frameSize; i += 1) frame[i] *= from + step * (i + 1)
  }

  restore(frame) {
    const { frameSize, gains } = this
    const from = gains[0]
    const step = (gains[1] - from) / frameSize
    for (let i = 0; i < frameSize; i += 1) frame[i] /= from + step * (i + 1)
  }
}

function toUint8Array(value) {
  if (value instanceof Uint8Array) return value
  if (value instanceof ArrayBuffer) return new Uint8Array(value)
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
  }
  return null
}

class TrillNoiseSuppressionProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super()
    const opts = options && options.processorOptions ? options.processorOptions : {}
    this.bypassUntilReady = opts.bypassUntilReady !== false
    this.ready = false
    this.disposed = false
    this.initializing = false

    this.exports = null
    this.engine = 0
    this.inPtr = 0
    this.outPtr = 0
    this.frameSize = DEFAULT_FRAME_SIZE
    this.wasmSampleRate = 48000
    this.cachedBuffer = null
    this.inWasmView = null
    this.outWasmView = null
    this.leveler = null

    this.inRing = new Float32Array(RING_CAPACITY)
    this.outRing = new Float32Array(RING_CAPACITY)
    this.inRead = 0
    this.inWrite = 0
    this.inCount = 0
    this.outRead = 0
    this.outWrite = 0
    this.outCount = 0

    this.port.onmessage = (event) => {
      const data = event.data
      if (!data || typeof data !== 'object') return
      if (data.type === 'dispose') {
        this.dispose()
        return
      }
      if (data.type === 'reset') {
        this.reset()
        return
      }
      if (data.type === 'init') {
        this.initialize(data.wasmBytes, data.weightsBytes)
      }
    }

    if (opts.wasmBytes && opts.weightsBytes) {
      this.initialize(opts.wasmBytes, opts.weightsBytes)
    }
  }

  async initialize(rawWasm, rawWeights) {
    if (this.disposed || this.initializing || this.ready) return
    const wasmBytes = toUint8Array(rawWasm)
    const weightsBytes = toUint8Array(rawWeights)
    if (!wasmBytes || !weightsBytes || wasmBytes.length === 0 || weightsBytes.length === 0) {
      this.port.postMessage({ type: 'error', message: 'Missing WASM or weights bytes' })
      return
    }
    this.initializing = true
    try {
      const { instance } = await WebAssembly.instantiate(wasmBytes, {})
      if (this.disposed) return
      const ex = instance.exports
      const frameSize = ex.ns_frame_size()
      const wasmSampleRate = ex.ns_sample_rate()
      if (typeof sampleRate === 'number' && sampleRate !== wasmSampleRate) {
        throw new Error(
          `Sample rate mismatch: AudioContext is ${sampleRate}Hz, model requires ${wasmSampleRate}Hz`,
        )
      }

      const wPtr = ex.alloc(weightsBytes.length)
      if (!wPtr) throw new Error('Failed to allocate WASM weights buffer')
      new Uint8Array(ex.memory.buffer, wPtr, weightsBytes.length).set(weightsBytes)
      const engine = ex.ns_create(wPtr, weightsBytes.length)
      ex.dealloc(wPtr, weightsBytes.length)
      if (!engine) throw new Error('ns_create rejected model weights')

      const inPtr = ex.alloc(frameSize * 4)
      const outPtr = ex.alloc(frameSize * 4)
      if (!inPtr || !outPtr) {
        if (inPtr) ex.dealloc(inPtr, frameSize * 4)
        if (outPtr) ex.dealloc(outPtr, frameSize * 4)
        ex.ns_destroy(engine)
        throw new Error('Failed to allocate WASM IO buffers')
      }

      this.exports = ex
      this.engine = engine
      this.inPtr = inPtr
      this.outPtr = outPtr
      this.frameSize = frameSize
      this.wasmSampleRate = wasmSampleRate
      this.leveler = new InputLeveler(frameSize, wasmSampleRate / frameSize)
      this.syncViews()
      this.resetRings()
      this.ready = true
      this.port.postMessage({
        type: 'ready',
        modelDetails: {
          frameSize,
          sampleRate: wasmSampleRate,
          weightsBytes: weightsBytes.length,
        },
      })
    } catch (err) {
      this.port.postMessage({
        type: 'error',
        message: err && err.message ? String(err.message) : 'Failed to initialize WASM engine',
      })
    } finally {
      this.initializing = false
    }
  }

  syncViews() {
    const buf = this.exports.memory.buffer
    if (buf !== this.cachedBuffer) {
      this.cachedBuffer = buf
      this.inWasmView = new Float32Array(buf, this.inPtr, this.frameSize)
      this.outWasmView = new Float32Array(buf, this.outPtr, this.frameSize)
    }
  }

  resetRings() {
    const prefill = Math.min(this.frameSize, RING_CAPACITY)
    this.inRead = 0
    this.inWrite = 0
    this.inCount = 0
    this.outRing.fill(0)
    this.outRead = 0
    this.outWrite = prefill === RING_CAPACITY ? 0 : prefill
    this.outCount = prefill
  }

  reset() {
    this.resetRings()
    if (this.ready && !this.disposed && this.engine) {
      this.exports.ns_reset(this.engine)
      this.leveler.reset()
    }
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    this.ready = false
    if (this.exports && this.engine) {
      if (this.inPtr) this.exports.dealloc(this.inPtr, this.frameSize * 4)
      if (this.outPtr) this.exports.dealloc(this.outPtr, this.frameSize * 4)
      this.exports.ns_destroy(this.engine)
    }
    this.exports = null
    this.engine = 0
    this.inPtr = 0
    this.outPtr = 0
    this.cachedBuffer = null
    this.inWasmView = null
    this.outWasmView = null
  }

  process(inputs, outputs) {
    if (this.disposed) return false
    const output = outputs[0]
    if (!output || output.length === 0) return true
    const outChannel = output[0]
    const input = inputs[0]
    const inChannel = input && input.length > 0 ? input[0] : null
    const blockLen = outChannel.length

    if (!this.ready) {
      if (this.bypassUntilReady && inChannel && inChannel.length > 0) {
        if (inChannel.length === blockLen) {
          outChannel.set(inChannel)
        } else {
          const copyLen = Math.min(inChannel.length, blockLen)
          outChannel.set(inChannel.subarray(0, copyLen))
          outChannel.fill(0, copyLen)
        }
      } else {
        outChannel.fill(0)
      }
      for (let ch = 1; ch < output.length; ch += 1) {
        output[ch].set(outChannel)
      }
      return true
    }

    const inRing = this.inRing
    const outRing = this.outRing
    let inWrite = this.inWrite
    let inCount = this.inCount
    const copyLen = inChannel ? Math.min(inChannel.length, blockLen) : 0
    for (let i = 0; i < copyLen; i += 1) {
      if (inCount < RING_CAPACITY) {
        inRing[inWrite] = inChannel[i]
        inWrite += 1
        if (inWrite === RING_CAPACITY) inWrite = 0
        inCount += 1
      }
    }
    for (let i = copyLen; i < blockLen; i += 1) {
      if (inCount < RING_CAPACITY) {
        inRing[inWrite] = 0
        inWrite += 1
        if (inWrite === RING_CAPACITY) inWrite = 0
        inCount += 1
      }
    }
    this.inWrite = inWrite
    this.inCount = inCount

    const frameSize = this.frameSize
    let inRead = this.inRead
    let outWrite = this.outWrite
    let outCount = this.outCount

    while (this.inCount >= frameSize && outCount + frameSize <= RING_CAPACITY) {
      this.syncViews()
      const inWasm = this.inWasmView
      for (let i = 0; i < frameSize; i += 1) {
        inWasm[i] = inRing[inRead]
        inRead += 1
        if (inRead === RING_CAPACITY) inRead = 0
      }
      this.inCount -= frameSize
      this.inRead = inRead

      this.leveler.boost(inWasm)
      this.exports.ns_process_frame(this.engine, this.inPtr, this.outPtr)

      this.syncViews()
      const outWasm = this.outWasmView
      this.leveler.restore(outWasm)
      for (let i = 0; i < frameSize; i += 1) {
        outRing[outWrite] = outWasm[i]
        outWrite += 1
        if (outWrite === RING_CAPACITY) outWrite = 0
      }
      outCount += frameSize
      this.outWrite = outWrite
      this.outCount = outCount
    }

    let outRead = this.outRead
    for (let i = 0; i < blockLen; i += 1) {
      if (outCount > 0) {
        outChannel[i] = outRing[outRead]
        outRead += 1
        if (outRead === RING_CAPACITY) outRead = 0
        outCount -= 1
      } else {
        outChannel[i] = 0
      }
    }
    this.outRead = outRead
    this.outCount = outCount
    for (let ch = 1; ch < output.length; ch += 1) {
      output[ch].set(outChannel)
    }

    return true
  }
}

registerProcessor(PROCESSOR_NAME, TrillNoiseSuppressionProcessor)
