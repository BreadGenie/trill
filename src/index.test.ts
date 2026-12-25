import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import vm from 'node:vm'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  TRILL_ASSET_FILES,
  TRILL_PROCESSOR_NAME,
  type AudioWorkletCapableContext,
  supportsWasmSimd,
} from './index'

const HERE = dirname(fileURLToPath(import.meta.url))
const ASSETS_DIR = resolve(HERE, '../assets')
const GOLDEN_PATH = '/tmp/ns-golden-v5/golden_vectors.bin'

const wasmPayload = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0])
const weightsPayload = new Uint8Array([1, 2, 3, 4, 5, 6])

class FakeMessagePort {
  posted: unknown[] = []
  started = false
  private listeners = new Map<string, Set<(event: MessageEvent) => void>>()

  addEventListener(type: string, listener: (event: MessageEvent) => void) {
    const set = this.listeners.get(type) ?? new Set()
    set.add(listener)
    this.listeners.set(type, set)
  }

  removeEventListener(type: string, listener: (event: MessageEvent) => void) {
    this.listeners.get(type)?.delete(listener)
  }

  start() {
    this.started = true
  }

  postMessage(message: unknown) {
    this.posted.push(message)
  }

  emitMessage(data: unknown) {
    const event = new MessageEvent('message', { data })
    for (const listener of this.listeners.get('message') ?? []) {
      listener(event)
    }
  }
}

class FakeAudioWorkletNode {
  static instances: FakeAudioWorkletNode[] = []
  port = new FakeMessagePort()
  disconnected = false
  connectedTo: unknown[] = []
  private listeners = new Map<string, Set<() => void>>()

  constructor(
    public context: BaseAudioContext,
    public name: string,
    public options: AudioWorkletNodeOptions,
  ) {
    FakeAudioWorkletNode.instances.push(this)
  }

  addEventListener(type: string, listener: () => void) {
    const set = this.listeners.get(type) ?? new Set()
    set.add(listener)
    this.listeners.set(type, set)
  }

  removeEventListener(type: string, listener: () => void) {
    this.listeners.get(type)?.delete(listener)
  }

  emitError() {
    for (const listener of this.listeners.get('processorerror') ?? []) {
      listener()
    }
  }

  connect(target: unknown) {
    this.connectedTo.push(target)
    return target
  }

  disconnect() {
    this.disconnected = true
  }
}

function makeContext() {
  const addModule = vi.fn(async () => {})
  const context = {
    audioWorklet: { addModule },
  } as unknown as AudioWorkletCapableContext
  return { context, addModule }
}

function makeStreamContext() {
  const addModule = vi.fn(async () => {})
  const sourceDisconnect = vi.fn()
  const sourceConnect = vi.fn()
  const destinationDisconnect = vi.fn()
  const destinationStream = { id: 'trill-output-stream' } as unknown as MediaStream
  const close = vi.fn(async () => {})
  const context = {
    audioWorklet: { addModule },
    createMediaStreamSource: vi.fn(() => ({
      connect: sourceConnect,
      disconnect: sourceDisconnect,
    })),
    createMediaStreamDestination: vi.fn(() => ({
      stream: destinationStream,
      disconnect: destinationDisconnect,
    })),
    close,
  } as unknown as AudioContext
  return {
    context,
    addModule,
    sourceConnect,
    sourceDisconnect,
    destinationDisconnect,
    destinationStream,
    close,
  }
}

function responseFor(bytes: Uint8Array, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    arrayBuffer: async () => bytes.slice().buffer,
  } as unknown as Response
}

async function loadSdk() {
  vi.resetModules()
  return import('./index')
}

interface WorkletProcessorInstance {
  port: {
    onmessage: ((event: { data: unknown }) => void) | null
    postMessage(message: unknown): void
  }
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean
}

function loadProcessorInVm(sampleRateValue: number) {
  const processorSource = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.worklet), 'utf8')
  const registered = new Map<string, new (options?: unknown) => WorkletProcessorInstance>()
  const messages: unknown[] = []

  class MockAudioWorkletProcessor {
    port = {
      onmessage: null as ((event: { data: unknown }) => void) | null,
      postMessage(message: unknown) {
        messages.push(message)
      },
    }
  }

  vm.runInNewContext(processorSource, {
    AudioWorkletProcessor: MockAudioWorkletProcessor,
    registerProcessor(name: string, ctor: new (options?: unknown) => WorkletProcessorInstance) {
      registered.set(name, ctor)
    },
    sampleRate: sampleRateValue,
    WebAssembly,
    Uint8Array,
    Float32Array,
    ArrayBuffer,
  })

  const ProcessorCtor = registered.get(TRILL_PROCESSOR_NAME)
  if (!ProcessorCtor) {
    throw new Error(`Processor ${TRILL_PROCESSOR_NAME} was not registered`)
  }
  return { ProcessorCtor, messages }
}

async function waitForProcessorEvent(messages: unknown[], count = 1): Promise<Record<string, unknown>> {
  for (let i = 0; i < 200; i += 1) {
    if (messages.length >= count) {
      return messages[count - 1] as Record<string, unknown>
    }
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 5))
  }
  throw new Error('Timed out waiting for processor message')
}

function readGolden(path: string) {
  const buf = readFileSync(path)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const magic = buf.subarray(0, 4).toString('ascii')
  if (magic !== 'ERGV') throw new Error(`Invalid golden magic: ${magic}`)
  const version = view.getUint32(4, true)
  if (version !== 5) throw new Error(`Unsupported golden version: ${version}`)
  const numFrames = view.getUint32(8, true)
  const hopLen = view.getUint32(12, true)
  const sampleRate = view.getUint32(16, true)
  const nPcm = numFrames * hopLen
  const readF32 = (byteOffset: number, count: number) => {
    const out = new Float32Array(count)
    for (let i = 0; i < count; i += 1) {
      out[i] = view.getFloat32(byteOffset + i * 4, true)
    }
    return out
  }
  const inputPcm = readF32(24, nPcm)
  const outPcm = readF32(24 + nPcm * 4, nPcm)
  return { numFrames, hopLen, sampleRate, inputPcm, outPcm }
}

function runThroughBlocks(processor: WorkletProcessorInstance, inputPcm: Float32Array): Float32Array {
  const blockSize = 128
  const output = new Float32Array(inputPcm.length)
  const inBlock = new Float32Array(blockSize)
  const outBlock = new Float32Array(blockSize)
  for (let off = 0; off < inputPcm.length; off += blockSize) {
    inBlock.fill(0)
    const len = Math.min(blockSize, inputPcm.length - off)
    inBlock.set(inputPcm.subarray(off, off + len))
    outBlock.fill(0)
    const keepAlive = processor.process([[inBlock]], [[outBlock]])
    expect(keepAlive).toBe(true)
    output.set(outBlock.subarray(0, len), off)
  }
  return output
}

function maxAbsErr(a: Float32Array, b: Float32Array): number {
  let maxErr = 0
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i])
    if (d > maxErr) maxErr = d
  }
  return maxErr
}

function synthesizeVoice(seconds: number, peak: number): Float32Array {
  const voice = new Float32Array(48000 * seconds)
  let phase = 0
  for (let i = 0; i < voice.length; i += 1) {
    const time = i / 48000
    phase += (2 * Math.PI * (130 + 25 * Math.sin(2 * Math.PI * 0.7 * time))) / 48000
    const syllable = Math.max(0, Math.sin(2 * Math.PI * 2.5 * time)) ** 0.5
    let sample = 0
    for (let harmonic = 1; harmonic <= 25; harmonic += 1) {
      sample += Math.sin(phase * harmonic) / harmonic
    }
    voice[i] = sample * syllable * peak * 0.5
  }
  return voice
}

function levelDb(samples: Float32Array): number {
  let energy = 0
  for (const sample of samples) energy += sample * sample
  return 10 * Math.log10(energy / samples.length + 1e-15)
}

beforeEach(() => {
  FakeAudioWorkletNode.instances = []
  vi.stubGlobal('AudioWorkletNode', FakeAudioWorkletNode)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('supportsWasmSimd', () => {
  it('returns true when WebAssembly.validate accepts SIMD probe', () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    expect(supportsWasmSimd()).toBe(true)
  })

  it('returns false when WebAssembly.validate rejects SIMD probe', () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(false)
    expect(supportsWasmSimd()).toBe(false)
  })
})

describe('createTrillWorklet', () => {
  it('selects SIMD WASM, clones buffers, caches fetches, and supports reset/dispose', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    const fetchMock = vi.fn(async (url: string) =>
      url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
    )
    vi.stubGlobal('fetch', fetchMock)

    const { createTrillWorklet } = await loadSdk()
    const { context, addModule } = makeContext()

    const first = await createTrillWorklet(context, {
      baseUrl: '/static/trill/',
      bypassUntilReady: false,
    })
    expect(first.processorName).toBe(TRILL_PROCESSOR_NAME)
    expect(first.moduleUrl).toBe('/static/trill/trill-worklet-processor.js')
    expect(addModule).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls.map((call) => call[0]).sort()).toEqual([
      '/static/trill/trill_simd.wasm',
      '/static/trill/trill_v5.sflt',
    ])

    const node1 = FakeAudioWorkletNode.instances[0]
    expect(node1.name).toBe(TRILL_PROCESSOR_NAME)
    expect(node1.port.started).toBe(true)
    expect(node1.options.processorOptions.bypassUntilReady).toBe(false)
    expect(new Uint8Array(node1.options.processorOptions.wasmBytes)).toEqual(wasmPayload)
    expect(new Uint8Array(node1.options.processorOptions.weightsBytes)).toEqual(weightsPayload)

    node1.port.emitMessage({
      type: 'ready',
      modelDetails: { frameSize: 480, sampleRate: 48000, weightsBytes: weightsPayload.length },
    })
    await expect(first.ready).resolves.toEqual({
      type: 'ready',
      modelDetails: { frameSize: 480, sampleRate: 48000, weightsBytes: weightsPayload.length },
    })

    const second = await createTrillWorklet(context, {
      moduleUrl: '/static/trill/trill-worklet-processor.js',
    })
    expect(addModule).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenCalledTimes(2)
    const node2 = FakeAudioWorkletNode.instances[1]
    expect(node2.options.processorOptions.wasmBytes).not.toBe(
      node1.options.processorOptions.wasmBytes,
    )
    expect(node2.options.processorOptions.weightsBytes).not.toBe(
      node1.options.processorOptions.weightsBytes,
    )
    expect(node2.options.processorOptions.bypassUntilReady).toBe(true)

    first.reset()
    first.dispose()
    expect(node1.port.posted).toEqual([{ type: 'reset' }, { type: 'dispose' }])
    expect(node1.disconnected).toBe(true)
    second.dispose()
  })

  it('falls back to scalar WASM when SIMD validation fails', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(false)
    const fetchMock = vi.fn(async (url: string) =>
      url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
    )
    vi.stubGlobal('fetch', fetchMock)

    const { createTrillWorklet } = await loadSdk()
    const { context } = makeContext()

    const handle = await createTrillWorklet(context, { baseUrl: '/scalar-test' })
    expect(fetchMock.mock.calls.map((call) => call[0]).sort()).toEqual([
      '/scalar-test/trill_scalar.wasm',
      '/scalar-test/trill_v5.sflt',
    ])
    handle.dispose()
  })

  it('clears cached fetch failure so a retry succeeds', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    let wasmAttempts = 0
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith('.wasm')) {
        wasmAttempts += 1
        if (wasmAttempts === 1) return responseFor(new Uint8Array(), 503)
        return responseFor(wasmPayload)
      }
      return responseFor(weightsPayload)
    })
    vi.stubGlobal('fetch', fetchMock)

    const { createTrillWorklet } = await loadSdk()
    const { context } = makeContext()

    await expect(createTrillWorklet(context, { baseUrl: '/retry-test' })).rejects.toThrow('503')

    const handle = await createTrillWorklet(context, { baseUrl: '/retry-test' })
    expect(wasmAttempts).toBe(2)
    handle.dispose()
  })

  it('rejects ready on worklet error message, processorerror, and timeout', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) =>
        url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
      ),
    )

    const { createTrillWorklet } = await loadSdk()
    const { context } = makeContext()

    const first = await createTrillWorklet(context, { baseUrl: '/err-test' })
    FakeAudioWorkletNode.instances[0].port.emitMessage({
      type: 'error',
      message: 'Sample rate mismatch',
    })
    await expect(first.ready).rejects.toThrow('Sample rate mismatch')

    const second = await createTrillWorklet(context, { baseUrl: '/err-test' })
    FakeAudioWorkletNode.instances[1].emitError()
    await expect(second.ready).rejects.toThrow('AudioWorklet processor failed')

    const third = await createTrillWorklet(context, {
      baseUrl: '/err-test',
      readyTimeoutMs: 15,
    })
    await expect(third.ready).rejects.toThrow('Timed out')
  })
})

describe('trill', () => {
  it('wires MediaStream through worklet and closes owned AudioContext on dispose', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) =>
        url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
      ),
    )

    const owned = makeStreamContext()
    const AudioContextSpy = vi.fn(() => owned.context)
    vi.stubGlobal('AudioContext', AudioContextSpy)

    const { trill } = await loadSdk()
    const inputStream = { id: 'mic-stream' } as unknown as MediaStream

    const promise = trill(inputStream, { baseUrl: '/stream-test' })
    await vi.waitFor(() => {
      expect(FakeAudioWorkletNode.instances.length).toBe(1)
    })
    FakeAudioWorkletNode.instances[0].port.emitMessage({ type: 'ready' })
    const handle = await promise

    expect(AudioContextSpy).toHaveBeenCalledWith({ sampleRate: 48000 })
    expect(owned.sourceConnect).toHaveBeenCalledWith(FakeAudioWorkletNode.instances[0])
    expect(FakeAudioWorkletNode.instances[0].connectedTo).toHaveLength(1)
    expect(handle.stream).toBe(owned.destinationStream)

    handle.dispose()
    expect(owned.sourceDisconnect).toHaveBeenCalledTimes(1)
    expect(FakeAudioWorkletNode.instances[0].disconnected).toBe(true)
    expect(owned.destinationDisconnect).toHaveBeenCalledTimes(1)
    expect(owned.close).toHaveBeenCalledTimes(1)
  })

  it('reuses caller-provided AudioContext without closing it on dispose', async () => {
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) =>
        url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
      ),
    )

    const caller = makeStreamContext()
    const { trill } = await loadSdk()
    const inputStream = { id: 'mic-stream' } as unknown as MediaStream

    const promise = trill(inputStream, { baseUrl: '/caller-ctx', context: caller.context })
    await vi.waitFor(() => {
      expect(FakeAudioWorkletNode.instances.length).toBe(1)
    })
    FakeAudioWorkletNode.instances[0].port.emitMessage({ type: 'ready' })
    const handle = await promise

    expect(handle.context).toBe(caller.context)
    handle.dispose()
    expect(caller.close).not.toHaveBeenCalled()
  })
})

describe('AudioWorkletProcessor E2E', () => {
  const weightsBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.weights))

  for (const variant of [
    { label: 'SIMD', file: TRILL_ASSET_FILES.simdWasm },
    { label: 'Scalar', file: TRILL_ASSET_FILES.scalarWasm },
  ]) {
    it(`processes 128-sample blocks deterministically with ${variant.label} WASM`, async () => {
      const wasmBytes = readFileSync(join(ASSETS_DIR, variant.file))
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const processor = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: weightsBytes.slice().buffer,
          bypassUntilReady: false,
        },
      })

      const readyMsg = await waitForProcessorEvent(messages)
      expect(readyMsg.type).toBe('ready')
      expect(readyMsg.modelDetails).toEqual({
        frameSize: 480,
        sampleRate: 48000,
        weightsBytes: weightsBytes.length,
      })

      const frameSize = 480
      const hasGolden = existsSync(GOLDEN_PATH)
      const golden = hasGolden ? readGolden(GOLDEN_PATH) : null
      const inputPcm = golden
        ? golden.inputPcm
        : Float32Array.from({ length: frameSize * 12 }, (_, i) => Math.sin(i * 0.05) * 0.25)

      const firstRun = runThroughBlocks(processor, inputPcm)
      const delayed = firstRun.subarray(frameSize)
      expect(delayed.length).toBe(inputPcm.length - frameSize)

      let energy = 0
      for (let i = 0; i < delayed.length; i += 1) {
        expect(Number.isFinite(delayed[i])).toBe(true)
        energy += delayed[i] * delayed[i]
      }
      expect(energy).toBeGreaterThan(0)

      if (golden) {
        const expected = golden.outPcm.subarray(0, delayed.length)
        expect(maxAbsErr(delayed, expected)).toBeLessThan(1e-4)
      }

      processor.port.onmessage?.({ data: { type: 'reset' } })
      const secondRun = runThroughBlocks(processor, inputPcm)
      expect(maxAbsErr(firstRun, secondRun)).toBe(0)

      processor.port.onmessage?.({ data: { type: 'dispose' } })
      expect(processor.process([[new Float32Array(128)]], [[new Float32Array(128)]])).toBe(false)
    })
  }

  it.each([0.3, 0.01, 0.003])('keeps a voice peaking at %f audible at its own level', async (peak) => {
    const { ProcessorCtor, messages } = loadProcessorInVm(48000)
    const processor = new ProcessorCtor({
      processorOptions: {
        wasmBytes: readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm)).slice().buffer,
        weightsBytes: weightsBytes.slice().buffer,
      },
    })
    await waitForProcessorEvent(messages)

    const voice = synthesizeVoice(4, peak)
    const cleaned = runThroughBlocks(processor, voice)

    expect(Math.abs(levelDb(cleaned) - levelDb(voice))).toBeLessThan(6)
  })

  it('reports sample-rate mismatch error when AudioContext is 44100 Hz', async () => {
    const wasmBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm))
    const { ProcessorCtor, messages } = loadProcessorInVm(44100)
    new ProcessorCtor({
      processorOptions: {
        wasmBytes: wasmBytes.slice().buffer,
        weightsBytes: weightsBytes.slice().buffer,
      },
    })

    const errMsg = await waitForProcessorEvent(messages)
    expect(errMsg.type).toBe('error')
    expect(String(errMsg.message)).toContain('44100Hz')
    expect(String(errMsg.message)).toContain('48000Hz')
  })

  it('enrolls speech with createSpeakerEnroller and rejects silence, short, or NaN PCM', async () => {
    const wasmBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm))
    const spkWeights = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.speakerEncoderWeights))
    vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) =>
        url.endsWith('.wasm') ? responseFor(wasmBytes) : responseFor(spkWeights),
      ),
    )

    const { createSpeakerEnroller } = await loadSdk()
    const enroller = await createSpeakerEnroller({ baseUrl: '/spk-test' })
    expect(enroller.embeddingDim).toBe(128)

    expect(() => enroller.enroll(new Float32Array(48000))).toThrow(/insufficient active speech/i)
    expect(() => enroller.enroll(new Float32Array(4800).fill(0.1))).toThrow(/at least 0\.5 seconds/i)
    const badPcm = synthesizeVoice(1, 0.2)
    badPcm[100] = Number.NaN
    expect(() => enroller.enroll(badPcm)).toThrow(/non-finite/i)

    const emb = enroller.enroll(synthesizeVoice(1.5, 0.2))
    expect(emb.length).toBe(128)
    let normSq = 0
    for (let i = 0; i < emb.length; i += 1) {
      expect(Number.isFinite(emb[i])).toBe(true)
      normSq += emb[i] * emb[i]
    }
    expect(Math.abs(Math.sqrt(normSq) - 1)).toBeLessThan(1e-4)
    enroller.dispose()
  })

  it('acknowledges speaker embeddings on M2, rejects on v5/NaN without poisoning, and honors clear-during-init', async () => {
    const wasmBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm))
    const m2Weights = readFileSync(join(ASSETS_DIR, 'trill_v6_m2.sflt'))
    const validEmb = new Float32Array(128)
    validEmb[0] = 1

    // 1. Default v5 weights must reject speaker embedding with ok=false.
    {
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const procV5 = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: weightsBytes.slice().buffer,
        },
      })
      await waitForProcessorEvent(messages)
      procV5.port.onmessage?.({
        data: { type: 'set-speaker-embedding', requestId: 1, embedding: validEmb },
      })
      const res = messages.find((m) => m.type === 'speaker-embedding-result' && m.requestId === 1)
      expect(res?.ok).toBe(false)
      expect(res?.active).toBe(false)
      procV5.port.onmessage?.({ data: { type: 'dispose' } })
    }

    // 2. M2 weights: clear sent during async init overrides initialSpeakerEmbedding; NaN rejects without poisoning.
    {
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const procM2 = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: m2Weights.slice().buffer,
          speakerEmbedding: validEmb,
        },
      })
      // Immediately clear before ready resolves -> must override initialSpeakerEmbedding!
      procM2.port.onmessage?.({
        data: { type: 'set-speaker-embedding', requestId: 2, embedding: null },
      })
      await waitForProcessorEvent(messages)
      const clearRes = messages.find(
        (m) => m.type === 'speaker-embedding-result' && m.requestId === 2,
      )
      expect(clearRes?.ok).toBe(true)
      expect(clearRes?.active).toBe(false)

      // Set valid embedding -> acks ok=true, active=true
      procM2.port.onmessage?.({
        data: { type: 'set-speaker-embedding', requestId: 3, embedding: validEmb },
      })
      const okRes = messages.find((m) => m.type === 'speaker-embedding-result' && m.requestId === 3)
      expect(okRes?.ok).toBe(true)
      expect(okRes?.active).toBe(true)

      // Attempt NaN replacement -> rejects ok=false, clears stale speaker, audio stays finite
      const nanEmb = new Float32Array(128)
      nanEmb[0] = Number.NaN
      procM2.port.onmessage?.({
        data: { type: 'set-speaker-embedding', requestId: 4, embedding: nanEmb },
      })
      const badRes = messages.find(
        (m) => m.type === 'speaker-embedding-result' && m.requestId === 4,
      )
      expect(badRes?.ok).toBe(false)
      expect(badRes?.active).toBe(false)

      const out = runThroughBlocks(procM2, synthesizeVoice(0.5, 0.2))
      for (let i = 0; i < out.length; i += 1) {
        expect(Number.isFinite(out[i])).toBe(true)
      }
      procM2.port.onmessage?.({ data: { type: 'dispose' } })
    }

    // 3. Invalid initial speakerEmbedding (v5 weights or NaN on M2) must fail initialization (not emit ready).
    {
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: weightsBytes.slice().buffer,
          speakerEmbedding: validEmb,
        },
      })
      const evt = await waitForProcessorEvent(messages)
      expect(evt.type).toBe('error')
      expect(String(evt.message)).toMatch(/initial speaker embedding rejected/i)
    }
    {
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const nanEmb = new Float32Array(128)
      nanEmb[0] = Number.NaN
      new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: m2Weights.slice().buffer,
          speakerEmbedding: nanEmb,
        },
      })
      const evt = await waitForProcessorEvent(messages)
      expect(evt.type).toBe('error')
      expect(String(evt.message)).toMatch(/initial speaker embedding rejected/i)
    }

    // 4. Pending setSpeakerEmbedding request must reject when worklet initialization fails.
    {
      const { ProcessorCtor, messages } = loadProcessorInVm(44100)
      const procBadSr = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: m2Weights.slice().buffer,
        },
      })
      procBadSr.port.onmessage?.({
        data: { type: 'set-speaker-embedding', requestId: 9, embedding: validEmb },
      })
      const evt = await waitForProcessorEvent(messages)
      expect(evt.type).toBe('error')
      const res = messages.find((m) => m.type === 'speaker-embedding-result' && m.requestId === 9)
      expect(res?.ok).toBe(false)
    }

    // 5. Public SDK setSpeakerEmbedding promise rejects on ready failure instead of hanging.
    {
      vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
      vi.stubGlobal(
        'fetch',
        vi.fn(async (url: string) =>
          url.endsWith('.wasm') ? responseFor(wasmBytes) : responseFor(weightsBytes),
        ),
      )
      const { createTrillWorklet } = await loadSdk()
      const handle = await createTrillWorklet(makeStreamContext().context, {
        baseUrl: '/init-err-test',
        speakerEmbedding: validEmb,
      })
      const setterPromise = handle.setSpeakerEmbedding(validEmb)
      const instance = FakeAudioWorkletNode.instances.at(-1)!
      instance.port.emitMessage({ type: 'error', message: 'Initial speaker embedding rejected' })
      await expect(handle.ready).rejects.toThrow(/initial speaker embedding rejected/i)
      await expect(setterPromise).rejects.toThrow(/initial speaker embedding rejected/i)
      await expect(handle.setSpeakerEmbedding(validEmb)).rejects.toThrow(
        /initial speaker embedding rejected/i,
      )
    }
  })

  it('supports 2-input AEC mode in SDK and AudioWorklet (echo cancellation, disconnected far-end zero-fill, reset)', async () => {
    // 1. SDK configures 2 inputs when enableAec/farEndStream is requested, keeping 1-input default.
    {
      vi.spyOn(WebAssembly, 'validate').mockReturnValue(true)
      vi.stubGlobal(
        'fetch',
        vi.fn(async (url: string) =>
          url.endsWith('.wasm') ? responseFor(wasmPayload) : responseFor(weightsPayload),
        ),
      )
      const { trill } = await loadSdk()
      const owned = makeStreamContext()
      const micStream = { id: 'mic' } as unknown as MediaStream
      const farStream = { id: 'far' } as unknown as MediaStream

      const promise = trill(micStream, {
        baseUrl: '/aec-sdk-test',
        context: owned.context,
        farEndStream: farStream,
      })
      await vi.waitFor(() => {
        expect(FakeAudioWorkletNode.instances.length).toBeGreaterThan(0)
      })
      const node = FakeAudioWorkletNode.instances.at(-1)!
      expect(node.options.numberOfInputs).toBe(2)
      expect(node.options.processorOptions.enableAec).toBe(true)
      node.port.emitMessage({
        type: 'ready',
        modelDetails: { frameSize: 480, sampleRate: 48000, weightsBytes: 6, aecEnabled: true },
      })
      const handle = await promise
      expect(owned.sourceConnect).toHaveBeenCalledWith(node, 0, 0)
      expect(owned.sourceConnect).toHaveBeenCalledWith(node, 0, 1)
      handle.dispose()
      expect(owned.sourceDisconnect).toHaveBeenCalledTimes(2)
    }

    // 2. Worklet E2E with real SIMD WASM in 2-input AEC mode: suppresses delayed echo, stays finite when far input disconnects.
    {
      const wasmBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm))
      const m3Weights = readFileSync(join(ASSETS_DIR, 'trill_v6_m3.sflt'))
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const proc = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: m3Weights.slice().buffer,
          enableAec: true,
          bypassUntilReady: false,
        },
      })
      const readyMsg = await waitForProcessorEvent(messages)
      expect(readyMsg.type).toBe('ready')
      expect((readyMsg.modelDetails as Record<string, unknown>).aecEnabled).toBe(true)

      // 2.5s far-end voice echoed into mic at 40 ms delay (1920 samples), gain 0.6
      const farPcm = synthesizeVoice(2.5, 0.25)
      const delay = 1920
      const micPcm = new Float32Array(farPcm.length)
      for (let i = delay; i < micPcm.length; i += 1) {
        micPcm[i] = farPcm[i - delay] * 0.6
      }

      const runPaired = (mic: Float32Array, far: Float32Array | null) => {
        const blockSize = 128
        const out = new Float32Array(mic.length)
        const mBlk = new Float32Array(blockSize)
        const fBlk = new Float32Array(blockSize)
        const oBlk = new Float32Array(blockSize)
        for (let off = 0; off < mic.length; off += blockSize) {
          mBlk.fill(0)
          fBlk.fill(0)
          const len = Math.min(blockSize, mic.length - off)
          mBlk.set(mic.subarray(off, off + len))
          if (far) fBlk.set(far.subarray(off, off + len))
          oBlk.fill(0)
          const keepAlive = far
            ? proc.process([[mBlk], [fBlk]], [[oBlk]])
            : proc.process([[mBlk], []], [[oBlk]])
          expect(keepAlive).toBe(true)
          out.set(oBlk.subarray(0, len), off)
        }
        return out
      }

      const out1 = runPaired(micPcm, farPcm)
      const tailStart = Math.floor(48000 * 1.5)
      const erleDb = levelDb(micPcm.subarray(tailStart)) - levelDb(out1.subarray(tailStart))
      expect(erleDb).toBeGreaterThan(15)

      // Disconnected far-end input ([]) must zero-fill cleanly and remain finite
      const outNoFar = runPaired(synthesizeVoice(0.3, 0.2), null)
      for (let i = 0; i < outNoFar.length; i += 1) {
        expect(Number.isFinite(outNoFar[i])).toBe(true)
      }

      // Reset determinism
      proc.port.onmessage?.({ data: { type: 'reset' } })
      const out2 = runPaired(micPcm.subarray(0, 4800), farPcm.subarray(0, 4800))
      proc.port.onmessage?.({ data: { type: 'reset' } })
      const out3 = runPaired(micPcm.subarray(0, 4800), farPcm.subarray(0, 4800))
      expect(maxAbsErr(out2, out3)).toBe(0)

      proc.port.onmessage?.({ data: { type: 'dispose' } })
    }

    // 3. Worklet E2E with shipped M4 (`trill_v6_m4.sflt`, FLAG_AEC = 0x10, 0x1E, 119 tensors) verifies hasNeuralAec === true and real hybrid neural echo cancellation.
    {
      const wasmBytes = readFileSync(join(ASSETS_DIR, TRILL_ASSET_FILES.simdWasm))
      const m4Weights = readFileSync(join(ASSETS_DIR, 'trill_v6_m4.sflt'))
      const { ProcessorCtor, messages } = loadProcessorInVm(48000)
      const procM4 = new ProcessorCtor({
        processorOptions: {
          wasmBytes: wasmBytes.slice().buffer,
          weightsBytes: m4Weights.slice().buffer,
          enableAec: true,
          bypassUntilReady: false,
        },
      })
      const readyMsg = await waitForProcessorEvent(messages)
      expect(readyMsg.type).toBe('ready')
      expect((readyMsg.modelDetails as Record<string, unknown>).aecEnabled).toBe(true)
      expect((readyMsg.modelDetails as Record<string, unknown>).hasNeuralAec).toBe(true)

      const far = synthesizeVoice(2.0, 0.25)
      const delay = 1920 // 40 ms
      const mic = new Float32Array(far.length)
      for (let i = delay; i < mic.length; i += 1) mic[i] = far[i - delay] * 0.6
      const out = new Float32Array(mic.length)
      const mBlk = new Float32Array(128)
      const fBlk = new Float32Array(128)
      const oBlk = new Float32Array(128)
      for (let off = 0; off < mic.length; off += 128) {
        const len = Math.min(128, mic.length - off)
        mBlk.fill(0)
        fBlk.fill(0)
        mBlk.set(mic.subarray(off, off + len))
        fBlk.set(far.subarray(off, off + len))
        oBlk.fill(0)
        procM4.process([[mBlk], [fBlk]], [[oBlk]])
        for (let i = 0; i < 128; i += 1) expect(Number.isFinite(oBlk[i])).toBe(true)
        out.set(oBlk.subarray(0, len), off)
      }
      const tailStart = Math.floor(48000 * 1.2)
      const erleDb = levelDb(mic.subarray(tailStart)) - levelDb(out.subarray(tailStart))
      expect(erleDb).toBeGreaterThan(25)
      procM4.port.onmessage?.({ data: { type: 'dispose' } })
    }
  })
})
