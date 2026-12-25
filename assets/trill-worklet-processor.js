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
    this.enableAec = Boolean(opts.enableAec)
    this.ready = false
    this.disposed = false
    this.initializing = false

    this.exports = null
    this.engine = 0
    this.inPtr = 0
    this.farPtr = 0
    this.outPtr = 0
    this.frameSize = DEFAULT_FRAME_SIZE
    this.wasmSampleRate = 48000
    this.cachedBuffer = null
    this.inWasmView = null
    this.farWasmView = null
    this.outWasmView = null
    this.leveler = null
    this.hasPendingSpeakerEmbedding = false
    this.pendingSpeakerEmbedding = null
    this.pendingSpeakerRequestId = null

    this.inRing = new Float32Array(RING_CAPACITY)
    this.farRing = this.enableAec ? new Float32Array(RING_CAPACITY) : null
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
      if (data.type === 'set-speaker-embedding') {
        this.setSpeakerEmbedding(data.embedding, data.requestId)
        return
      }
      if (data.type === 'init') {
        this.initialize(data.wasmBytes, data.weightsBytes, data.speakerEmbedding)
      }
    }

    if (opts.wasmBytes && opts.weightsBytes) {
      this.initialize(opts.wasmBytes, opts.weightsBytes, opts.speakerEmbedding)
    }
  }

  postSpeakerResult(requestId, ok, active, error) {
    if (requestId === undefined || requestId === null) return
    this.port.postMessage({
      type: 'speaker-embedding-result',
      requestId,
      ok,
      active,
      ...(error ? { error } : {}),
    })
  }

  setSpeakerEmbedding(rawEmb, requestId) {
    if (this.disposed) {
      this.postSpeakerResult(requestId, false, false, 'Trill worklet has been disposed')
      return
    }
    if (!this.ready || !this.engine || !this.exports) {
      if (this.hasPendingSpeakerEmbedding && this.pendingSpeakerRequestId !== null) {
        this.postSpeakerResult(
          this.pendingSpeakerRequestId,
          false,
          false,
          'Superseded by a newer speaker embedding update',
        )
      }
      this.hasPendingSpeakerEmbedding = true
      this.pendingSpeakerEmbedding = rawEmb ?? null
      this.pendingSpeakerRequestId = requestId ?? null
      return
    }
    if (!rawEmb) {
      if (typeof this.exports.ns_clear_speaker_embedding === 'function') {
        this.exports.ns_clear_speaker_embedding(this.engine)
      }
      this.postSpeakerResult(requestId, true, false)
      return true
    }
    const emb = rawEmb instanceof Float32Array ? rawEmb : new Float32Array(rawEmb)
    if (emb.length === 0 || typeof this.exports.ns_set_speaker_embedding !== 'function') {
      if (typeof this.exports.ns_clear_speaker_embedding === 'function') {
        this.exports.ns_clear_speaker_embedding(this.engine)
      }
      this.postSpeakerResult(
        requestId,
        false,
        false,
        'WASM engine does not support speaker embeddings',
      )
      return false
    }
    const byteLen = emb.length * 4
    const ptr = this.exports.alloc(byteLen)
    if (!ptr) {
      if (typeof this.exports.ns_clear_speaker_embedding === 'function') {
        this.exports.ns_clear_speaker_embedding(this.engine)
      }
      this.postSpeakerResult(requestId, false, false, 'Failed to allocate WASM embedding buffer')
      return false
    }
    new Float32Array(this.exports.memory.buffer, ptr, emb.length).set(emb)
    const ok = this.exports.ns_set_speaker_embedding(this.engine, ptr, emb.length) === 1
    this.exports.dealloc(ptr, byteLen)
    this.syncViews()
    if (!ok) {
      if (typeof this.exports.ns_clear_speaker_embedding === 'function') {
        this.exports.ns_clear_speaker_embedding(this.engine)
      }
      this.postSpeakerResult(
        requestId,
        false,
        false,
        'Engine rejected speaker embedding (invalid values/norm or model lacks FLAG_SPEAKER_FILM)',
      )
      return false
    }
    this.postSpeakerResult(requestId, true, true)
    return true
  }

  async initialize(rawWasm, rawWeights, initialSpeakerEmbedding) {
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
      let farPtr = 0
      if (this.enableAec) {
        if (typeof ex.ns_process_frame_aec !== 'function') {
          if (inPtr) ex.dealloc(inPtr, frameSize * 4)
          if (outPtr) ex.dealloc(outPtr, frameSize * 4)
          ex.ns_destroy(engine)
          throw new Error('WASM binary does not support AEC (missing ns_process_frame_aec)')
        }
        farPtr = ex.alloc(frameSize * 4)
      }
      if (!inPtr || !outPtr || (this.enableAec && !farPtr)) {
        if (inPtr) ex.dealloc(inPtr, frameSize * 4)
        if (farPtr) ex.dealloc(farPtr, frameSize * 4)
        if (outPtr) ex.dealloc(outPtr, frameSize * 4)
        ex.ns_destroy(engine)
        throw new Error('Failed to allocate WASM IO buffers')
      }

      this.exports = ex
      this.engine = engine
      this.inPtr = inPtr
      this.farPtr = farPtr
      this.outPtr = outPtr
      this.frameSize = frameSize
      this.wasmSampleRate = wasmSampleRate
      this.leveler = new InputLeveler(frameSize, wasmSampleRate / frameSize)
      this.syncViews()
      this.resetRings()
      this.ready = true
      if (this.hasPendingSpeakerEmbedding) {
        const emb = this.pendingSpeakerEmbedding
        const reqId = this.pendingSpeakerRequestId
        this.hasPendingSpeakerEmbedding = false
        this.pendingSpeakerEmbedding = null
        this.pendingSpeakerRequestId = null
        this.setSpeakerEmbedding(emb, reqId)
      } else if (initialSpeakerEmbedding) {
        const applied = this.setSpeakerEmbedding(initialSpeakerEmbedding, null)
        if (!applied) {
          throw new Error(
            'Initial speaker embedding rejected (invalid values/norm or model lacks FLAG_SPEAKER_FILM)',
          )
        }
      }
      const hasNeuralAec =
        typeof ex.ns_has_aec === 'function' ? ex.ns_has_aec(engine) === 1 : false
      this.port.postMessage({
        type: 'ready',
        modelDetails: {
          frameSize,
          sampleRate: wasmSampleRate,
          weightsBytes: weightsBytes.length,
          ...(this.enableAec ? { aecEnabled: true, hasNeuralAec } : {}),
        },
      })
    } catch (err) {
      const msg = err && err.message ? String(err.message) : 'Failed to initialize WASM engine'
      this.ready = false
      if (this.exports && this.engine) {
        if (this.inPtr) this.exports.dealloc(this.inPtr, this.frameSize * 4)
        if (this.farPtr) this.exports.dealloc(this.farPtr, this.frameSize * 4)
        if (this.outPtr) this.exports.dealloc(this.outPtr, this.frameSize * 4)
        this.exports.ns_destroy(this.engine)
        this.engine = 0
        this.inPtr = 0
        this.farPtr = 0
        this.outPtr = 0
      }
      this.port.postMessage({
        type: 'error',
        message: msg,
      })
      if (this.hasPendingSpeakerEmbedding) {
        const reqId = this.pendingSpeakerRequestId
        this.hasPendingSpeakerEmbedding = false
        this.pendingSpeakerEmbedding = null
        this.pendingSpeakerRequestId = null
        this.postSpeakerResult(reqId, false, false, msg)
      }
    } finally {
      this.initializing = false
    }
  }

  syncViews() {
    const buf = this.exports.memory.buffer
    if (buf !== this.cachedBuffer) {
      this.cachedBuffer = buf
      this.inWasmView = new Float32Array(buf, this.inPtr, this.frameSize)
      this.farWasmView = this.farPtr ? new Float32Array(buf, this.farPtr, this.frameSize) : null
      this.outWasmView = new Float32Array(buf, this.outPtr, this.frameSize)
    }
  }

  resetRings() {
    const prefill = Math.min(this.frameSize, RING_CAPACITY)
    this.inRead = 0
    this.inWrite = 0
    this.inCount = 0
    if (this.farRing) this.farRing.fill(0)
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
      if (this.farPtr) this.exports.dealloc(this.farPtr, this.frameSize * 4)
      if (this.outPtr) this.exports.dealloc(this.outPtr, this.frameSize * 4)
      this.exports.ns_destroy(this.engine)
    }
    this.exports = null
    this.engine = 0
    this.inPtr = 0
    this.farPtr = 0
    this.outPtr = 0
    this.cachedBuffer = null
    this.inWasmView = null
    this.farWasmView = null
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
    const farRing = this.farRing
    const outRing = this.outRing
    const farInput = this.enableAec && inputs.length > 1 ? inputs[1] : null
    const farChannel = farInput && farInput.length > 0 ? farInput[0] : null
    let inWrite = this.inWrite
    let inCount = this.inCount
    const copyLen = inChannel ? Math.min(inChannel.length, blockLen) : 0
    const farCopyLen = farChannel ? Math.min(farChannel.length, blockLen) : 0
    for (let i = 0; i < blockLen; i += 1) {
      if (inCount < RING_CAPACITY) {
        inRing[inWrite] = i < copyLen ? inChannel[i] : 0
        if (farRing) {
          farRing[inWrite] = i < farCopyLen ? farChannel[i] : 0
        }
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
      if (this.enableAec && farRing) {
        const farWasm = this.farWasmView
        for (let i = 0; i < frameSize; i += 1) {
          inWasm[i] = inRing[inRead]
          farWasm[i] = farRing[inRead]
          inRead += 1
          if (inRead === RING_CAPACITY) inRead = 0
        }
        this.inCount -= frameSize
        this.inRead = inRead

        // In AEC mode, leveling runs downstream of Linear PBFDAF inside Rust.
        this.exports.ns_process_frame_aec(this.engine, this.inPtr, this.farPtr, this.outPtr)

        this.syncViews()
        const outWasm = this.outWasmView
        for (let i = 0; i < frameSize; i += 1) {
          outRing[outWrite] = outWasm[i]
          outWrite += 1
          if (outWrite === RING_CAPACITY) outWrite = 0
        }
      } else {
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
