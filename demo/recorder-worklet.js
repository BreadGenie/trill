const PROCESSOR_NAME = 'trill-demo-recorder'
const BATCH_SIZE = 2048

class TrillDemoRecorderProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super()
    this.recording = false
    this.disposed = false
    this.recordFar = Boolean(options && options.processorOptions && options.processorOptions.recordFar)
    this.rawBatch = new Float32Array(BATCH_SIZE)
    this.cleanBatch = new Float32Array(BATCH_SIZE)
    this.farBatch = this.recordFar ? new Float32Array(BATCH_SIZE) : null
    this.offset = 0

    this.port.onmessage = (event) => {
      const data = event.data
      if (!data || typeof data !== 'object') return
      if (data.type === 'start') {
        this.offset = 0
        this.rawBatch = new Float32Array(BATCH_SIZE)
        this.cleanBatch = new Float32Array(BATCH_SIZE)
        this.farBatch = this.recordFar ? new Float32Array(BATCH_SIZE) : null
        this.recording = true
        return
      }
      if (data.type === 'stop') {
        this.recording = false
        this.flush()
        this.port.postMessage({ type: 'stopped' })
        return
      }
      if (data.type === 'dispose') {
        this.recording = false
        this.disposed = true
      }
    }
  }

  flush() {
    if (this.offset === 0) return
    const raw = this.rawBatch.slice(0, this.offset)
    const clean = this.cleanBatch.slice(0, this.offset)
    if (this.recordFar && this.farBatch) {
      const far = this.farBatch.slice(0, this.offset)
      this.port.postMessage({ type: 'chunk', raw, clean, far }, [raw.buffer, clean.buffer, far.buffer])
      this.farBatch = new Float32Array(BATCH_SIZE)
    } else {
      this.port.postMessage({ type: 'chunk', raw, clean }, [raw.buffer, clean.buffer])
    }
    this.rawBatch = new Float32Array(BATCH_SIZE)
    this.cleanBatch = new Float32Array(BATCH_SIZE)
    this.offset = 0
  }

  process(inputs, outputs) {
    if (this.disposed) return false

    const out = outputs[0]
    if (out && out.length > 0) {
      for (let ch = 0; ch < out.length; ch += 1) {
        out[ch].fill(0)
      }
    }

    if (!this.recording) return true

    const rawIn = inputs[0] && inputs[0].length > 0 ? inputs[0][0] : null
    const cleanIn = inputs[1] && inputs[1].length > 0 ? inputs[1][0] : null
    const farIn = this.recordFar && inputs[2] && inputs[2].length > 0 ? inputs[2][0] : null
    const blockLen = Math.max(
      rawIn ? rawIn.length : 0,
      cleanIn ? cleanIn.length : 0,
      farIn ? farIn.length : 0,
      out && out[0] ? out[0].length : 0,
      128,
    )

    let idx = 0
    while (idx < blockLen) {
      const remaining = BATCH_SIZE - this.offset
      const take = Math.min(remaining, blockLen - idx)
      if (rawIn) {
        this.rawBatch.set(rawIn.subarray(idx, idx + take), this.offset)
      } else {
        this.rawBatch.fill(0, this.offset, this.offset + take)
      }
      if (cleanIn) {
        this.cleanBatch.set(cleanIn.subarray(idx, idx + take), this.offset)
      } else {
        this.cleanBatch.fill(0, this.offset, this.offset + take)
      }
      if (this.recordFar && this.farBatch) {
        if (farIn) {
          this.farBatch.set(farIn.subarray(idx, idx + take), this.offset)
        } else {
          this.farBatch.fill(0, this.offset, this.offset + take)
        }
      }
      this.offset += take
      idx += take

      if (this.offset === BATCH_SIZE) {
        const raw = this.rawBatch
        const clean = this.cleanBatch
        if (this.recordFar && this.farBatch) {
          const far = this.farBatch
          this.port.postMessage({ type: 'chunk', raw, clean, far }, [raw.buffer, clean.buffer, far.buffer])
          this.farBatch = new Float32Array(BATCH_SIZE)
        } else {
          this.port.postMessage({ type: 'chunk', raw, clean }, [raw.buffer, clean.buffer])
        }
        this.rawBatch = new Float32Array(BATCH_SIZE)
        this.cleanBatch = new Float32Array(BATCH_SIZE)
        this.offset = 0
      }
    }

    return true
  }
}

registerProcessor(PROCESSOR_NAME, TrillDemoRecorderProcessor)
