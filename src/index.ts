export const TRILL_PROCESSOR_NAME = 'trill-noise-suppression'

export const TRILL_ASSET_FILES = {
  worklet: 'trill-worklet-processor.js',
  simdWasm: 'trill_simd.wasm',
  scalarWasm: 'trill_scalar.wasm',
  weights: 'trill_v5.sflt',
  speakerEncoderWeights: 'trill_spkenc.sflt',
} as const

const DEFAULT_BASE_URL = '/trill'
const DEFAULT_READY_TIMEOUT_MS = 30_000

const SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x08, 0x01, 0x06, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x0b,
])

export interface AudioWorkletCapableContext extends BaseAudioContext {
  readonly audioWorklet: AudioWorklet
}

export interface TrillWorkletOptions {
  baseUrl?: string
  moduleUrl?: string
  weightsFile?: string
  speakerEmbedding?: Float32Array | null
  enableAec?: boolean
  bypassUntilReady?: boolean
  readyTimeoutMs?: number
}

export interface TrillModelDetails {
  frameSize: number
  sampleRate: number
  weightsBytes: number
  aecEnabled?: boolean
  hasNeuralAec?: boolean
}

export interface TrillWorkletReadyMessage {
  type: 'ready'
  modelDetails?: TrillModelDetails
}

export interface TrillWorkletHandle {
  node: AudioWorkletNode
  ready: Promise<TrillWorkletReadyMessage>
  moduleUrl: string
  processorName: string
  setSpeakerEmbedding(embedding: Float32Array | null): Promise<void>
  reset(): void
  dispose(): void
}

export interface TrillSpeakerEnrollerOptions {
  baseUrl?: string
  wasmUrl?: string
  weightsUrl?: string
}

export interface TrillSpeakerEnroller {
  readonly embeddingDim: number
  enroll(pcm48k: Float32Array): Float32Array
  dispose(): void
}

export interface TrillStreamOptions extends TrillWorkletOptions {
  context?: AudioContext
  farEndStream?: MediaStream | null
}

export interface TrillStreamHandle {
  stream: MediaStream
  worklet: TrillWorkletHandle
  context: AudioContext
  dispose(): void
}

const moduleLoadCache = new WeakMap<AudioWorkletCapableContext, Map<string, Promise<void>>>()
const assetCache = new Map<string, Promise<Uint8Array>>()

export function supportsWasmSimd(): boolean {
  return (
    typeof WebAssembly === 'object' &&
    typeof WebAssembly.validate === 'function' &&
    WebAssembly.validate(SIMD_PROBE_BYTES)
  )
}

function normalizeBaseUrl(url: string): string {
  return url.replace(/\/+$/, '')
}

function resolveAssetBaseUrl(moduleUrl: string): string {
  const slashIndex = moduleUrl.lastIndexOf('/')
  return slashIndex >= 0 ? moduleUrl.slice(0, slashIndex) : DEFAULT_BASE_URL
}

function fetchBinaryOnce(url: string): Promise<Uint8Array> {
  const cached = assetCache.get(url)
  if (cached) return cached
  const pending = fetch(url)
    .then(async (response) => {
      if (!response.ok) {
        throw new Error(`Failed to fetch trill asset (${response.status}): ${url}`)
      }
      return new Uint8Array(await response.arrayBuffer())
    })
    .catch((err) => {
      assetCache.delete(url)
      throw err
    })
  assetCache.set(url, pending)
  return pending
}

function cloneToArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength)
  copy.set(bytes)
  return copy.buffer
}

function addModuleOnce(context: AudioWorkletCapableContext, moduleUrl: string): Promise<void> {
  let byUrl = moduleLoadCache.get(context)
  if (!byUrl) {
    byUrl = new Map()
    moduleLoadCache.set(context, byUrl)
  }
  let pending = byUrl.get(moduleUrl)
  if (pending) return pending
  pending = context.audioWorklet.addModule(moduleUrl).catch((err) => {
    byUrl.delete(moduleUrl)
    throw err
  })
  byUrl.set(moduleUrl, pending)
  return pending
}

function waitForReady(
  node: AudioWorkletNode,
  timeoutMs: number,
): Promise<TrillWorkletReadyMessage> {
  return new Promise((resolve, reject) => {
    const timer = globalThis.setTimeout(() => {
      cleanup()
      reject(new Error('Timed out waiting for the trill worklet to initialize.'))
    }, timeoutMs)

    const onMessage = (event: MessageEvent) => {
      const data: unknown = event.data
      if (!data || typeof data !== 'object' || !('type' in data)) return
      if (data.type === 'ready') {
        cleanup()
        resolve({ ...(data as TrillWorkletReadyMessage), type: 'ready' })
        return
      }
      if (data.type === 'error') {
        cleanup()
        reject(
          new Error(
            'message' in data && typeof data.message === 'string' && data.message
              ? data.message
              : 'Trill worklet error',
          ),
        )
      }
    }

    const onProcessorError = () => {
      cleanup()
      reject(new Error('The trill AudioWorklet processor failed.'))
    }

    const cleanup = () => {
      globalThis.clearTimeout(timer)
      node.port.removeEventListener('message', onMessage)
      node.removeEventListener('processorerror', onProcessorError)
    }

    node.port.addEventListener('message', onMessage)
    node.port.start()
    node.addEventListener('processorerror', onProcessorError)
  })
}

export async function createTrillWorklet(
  context: AudioWorkletCapableContext,
  options: TrillWorkletOptions = {},
): Promise<TrillWorkletHandle> {
  const normalizedBase = options.baseUrl ? normalizeBaseUrl(options.baseUrl) : undefined
  const moduleUrl =
    options.moduleUrl ?? `${normalizedBase ?? DEFAULT_BASE_URL}/${TRILL_ASSET_FILES.worklet}`
  const assetBaseUrl = normalizedBase ?? resolveAssetBaseUrl(moduleUrl)
  const wasmFile = supportsWasmSimd() ? TRILL_ASSET_FILES.simdWasm : TRILL_ASSET_FILES.scalarWasm
  const readyTimeoutMs = options.readyTimeoutMs ?? DEFAULT_READY_TIMEOUT_MS
  const bypassUntilReady = options.bypassUntilReady ?? true
  const enableAec = options.enableAec ?? false

  const weightsFile = options.weightsFile ?? TRILL_ASSET_FILES.weights

  const [, wasmBytes, weightsBytes] = await Promise.all([
    addModuleOnce(context, moduleUrl),
    fetchBinaryOnce(`${assetBaseUrl}/${wasmFile}`),
    fetchBinaryOnce(`${assetBaseUrl}/${weightsFile}`),
  ])

  const node = new AudioWorkletNode(context, TRILL_PROCESSOR_NAME, {
    channelCount: 1,
    channelCountMode: 'explicit',
    numberOfInputs: enableAec ? 2 : 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    processorOptions: {
      wasmBytes: cloneToArrayBuffer(wasmBytes),
      weightsBytes: cloneToArrayBuffer(weightsBytes),
      speakerEmbedding: options.speakerEmbedding ? new Float32Array(options.speakerEmbedding) : null,
      enableAec,
      bypassUntilReady,
    },
  })

  let nextSpeakerReqId = 1
  const pendingSpeakerReqs = new Map<
    number,
    { resolve: () => void; reject: (err: Error) => void }
  >()
  const onSpeakerResult = (event: MessageEvent) => {
    const data: unknown = event.data
    if (!data || typeof data !== 'object' || !('type' in data)) return
    if (data.type !== 'speaker-embedding-result') return
    const res = data as { requestId?: number; ok?: boolean; error?: string }
    if (typeof res.requestId !== 'number') return
    const pending = pendingSpeakerReqs.get(res.requestId)
    if (!pending) return
    pendingSpeakerReqs.delete(res.requestId)
    if (res.ok) {
      pending.resolve()
    } else {
      pending.reject(new Error(res.error || 'Speaker embedding update failed'))
    }
  }
  node.port.addEventListener('message', onSpeakerResult)

  const ready = waitForReady(node, readyTimeoutMs)
  let initError: Error | null = null
  ready.catch((err) => {
    initError = err instanceof Error ? err : new Error(String(err))
    for (const [, pending] of pendingSpeakerReqs) {
      pending.reject(initError)
    }
    pendingSpeakerReqs.clear()
  })

  return {
    node,
    ready,
    moduleUrl,
    processorName: TRILL_PROCESSOR_NAME,
    setSpeakerEmbedding(embedding: Float32Array | null): Promise<void> {
      if (initError) {
        return Promise.reject(initError)
      }
      const requestId = nextSpeakerReqId++
      return new Promise<void>((resolve, reject) => {
        pendingSpeakerReqs.set(requestId, { resolve, reject })
        node.port.postMessage({
          type: 'set-speaker-embedding',
          requestId,
          embedding: embedding ? new Float32Array(embedding) : null,
        })
      })
    },
    reset() {
      node.port.postMessage({ type: 'reset' })
    },
    dispose() {
      node.port.removeEventListener('message', onSpeakerResult)
      for (const [, pending] of pendingSpeakerReqs) {
        pending.reject(new Error('Trill worklet disposed before speaker embedding update completed'))
      }
      pendingSpeakerReqs.clear()
      node.port.postMessage({ type: 'dispose' })
      node.disconnect()
    },
  }
}

export async function createSpeakerEnroller(
  options: TrillSpeakerEnrollerOptions = {},
): Promise<TrillSpeakerEnroller> {
  const baseUrl = normalizeBaseUrl(options.baseUrl ?? DEFAULT_BASE_URL)
  const wasmFile = supportsWasmSimd() ? TRILL_ASSET_FILES.simdWasm : TRILL_ASSET_FILES.scalarWasm
  const wasmUrl = options.wasmUrl ?? `${baseUrl}/${wasmFile}`
  const weightsUrl = options.weightsUrl ?? `${baseUrl}/${TRILL_ASSET_FILES.speakerEncoderWeights}`

  const [wasmBytes, weightsBytes] = await Promise.all([
    fetchBinaryOnce(wasmUrl),
    fetchBinaryOnce(weightsUrl),
  ])

  const { instance } = await WebAssembly.instantiate(cloneToArrayBuffer(wasmBytes), {})
  const ex = instance.exports as unknown as {
    memory: WebAssembly.Memory
    alloc(n: number): number
    dealloc(ptr: number, n: number): void
    spk_create(ptr: number, len: number): number
    spk_destroy(handle: number): void
    spk_emb_dim(): number
    spk_enroll_pcm(handle: number, pcmPtr: number, nSamples: number, outPtr: number): number
  }

  const wPtr = ex.alloc(weightsBytes.length)
  if (!wPtr) throw new Error('Failed to allocate WASM speaker encoder weights buffer')
  new Uint8Array(ex.memory.buffer, wPtr, weightsBytes.length).set(weightsBytes)
  const handle = ex.spk_create(wPtr, weightsBytes.length)
  ex.dealloc(wPtr, weightsBytes.length)
  if (!handle) throw new Error('spk_create rejected speaker encoder weights')

  const embeddingDim = ex.spk_emb_dim()
  let disposed = false

  return {
    embeddingDim,
    enroll(pcm48k: Float32Array): Float32Array {
      if (disposed) throw new Error('Speaker enroller has been disposed')
      if (pcm48k.length < 24_000) {
        throw new Error('Enrollment PCM audio must be at least 0.5 seconds (24000 samples at 48 kHz)')
      }
      for (let i = 0; i < pcm48k.length; i += 1) {
        if (!Number.isFinite(pcm48k[i])) {
          throw new Error('Enrollment PCM audio contains non-finite samples')
        }
      }
      const pcmByteLen = pcm48k.length * 4
      const outByteLen = embeddingDim * 4
      const pcmPtr = ex.alloc(pcmByteLen)
      const outPtr = ex.alloc(outByteLen)
      if (!pcmPtr || !outPtr) {
        if (pcmPtr) ex.dealloc(pcmPtr, pcmByteLen)
        if (outPtr) ex.dealloc(outPtr, outByteLen)
        throw new Error('Failed to allocate WASM enrollment buffers')
      }
      try {
        new Float32Array(ex.memory.buffer, pcmPtr, pcm48k.length).set(pcm48k)
        const ok = ex.spk_enroll_pcm(handle, pcmPtr, pcm48k.length, outPtr)
        if (!ok) {
          throw new Error('Speaker enrollment rejected audio (insufficient active speech energy)')
        }
        return new Float32Array(new Float32Array(ex.memory.buffer, outPtr, embeddingDim))
      } finally {
        ex.dealloc(pcmPtr, pcmByteLen)
        ex.dealloc(outPtr, outByteLen)
      }
    },
    dispose() {
      if (disposed) return
      disposed = true
      ex.spk_destroy(handle)
    },
  }
}

export async function trill(
  stream: MediaStream,
  options: TrillStreamOptions = {},
): Promise<TrillStreamHandle> {
  const ownsContext = !options.context
  const context = options.context ?? new AudioContext({ sampleRate: 48000 })
  const farEndStream = options.farEndStream ?? null
  const workletOpts: TrillWorkletOptions = farEndStream
    ? { ...options, enableAec: true }
    : options
  let worklet: TrillWorkletHandle | undefined
  let source: MediaStreamAudioSourceNode | undefined
  let farSource: MediaStreamAudioSourceNode | undefined
  let destination: MediaStreamAudioDestinationNode | undefined
  try {
    worklet = await createTrillWorklet(context, workletOpts)
    source = context.createMediaStreamSource(stream)
    destination = context.createMediaStreamDestination()
    if (farEndStream) {
      source.connect(worklet.node, 0, 0)
      farSource = context.createMediaStreamSource(farEndStream)
      farSource.connect(worklet.node, 0, 1)
    } else {
      source.connect(worklet.node)
    }
    worklet.node.connect(destination)
    await worklet.ready

    let disposed = false
    return {
      stream: destination.stream,
      worklet,
      context,
      dispose() {
        if (disposed) return
        disposed = true
        source?.disconnect()
        farSource?.disconnect()
        worklet?.dispose()
        destination?.disconnect()
        if (ownsContext) {
          void context.close()
        }
      },
    }
  } catch (err) {
    source?.disconnect()
    farSource?.disconnect()
    worklet?.dispose()
    destination?.disconnect()
    if (ownsContext) {
      void context.close()
    }
    throw err
  }
}
