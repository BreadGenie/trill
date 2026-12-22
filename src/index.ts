export const TRILL_PROCESSOR_NAME = 'trill-noise-suppression'

export const TRILL_ASSET_FILES = {
  worklet: 'trill-worklet-processor.js',
  simdWasm: 'trill_simd.wasm',
  scalarWasm: 'trill_scalar.wasm',
  weights: 'trill_v5.sflt',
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
  bypassUntilReady?: boolean
  readyTimeoutMs?: number
}

export interface TrillModelDetails {
  frameSize: number
  sampleRate: number
  weightsBytes: number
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
  reset(): void
  dispose(): void
}

export interface TrillStreamOptions extends TrillWorkletOptions {
  context?: AudioContext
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

  const [, wasmBytes, weightsBytes] = await Promise.all([
    addModuleOnce(context, moduleUrl),
    fetchBinaryOnce(`${assetBaseUrl}/${wasmFile}`),
    fetchBinaryOnce(`${assetBaseUrl}/${TRILL_ASSET_FILES.weights}`),
  ])

  const node = new AudioWorkletNode(context, TRILL_PROCESSOR_NAME, {
    channelCount: 1,
    channelCountMode: 'explicit',
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    processorOptions: {
      wasmBytes: cloneToArrayBuffer(wasmBytes),
      weightsBytes: cloneToArrayBuffer(weightsBytes),
      bypassUntilReady,
    },
  })

  return {
    node,
    ready: waitForReady(node, readyTimeoutMs),
    moduleUrl,
    processorName: TRILL_PROCESSOR_NAME,
    reset() {
      node.port.postMessage({ type: 'reset' })
    },
    dispose() {
      node.port.postMessage({ type: 'dispose' })
      node.disconnect()
    },
  }
}

export async function trill(
  stream: MediaStream,
  options: TrillStreamOptions = {},
): Promise<TrillStreamHandle> {
  const ownsContext = !options.context
  const context = options.context ?? new AudioContext({ sampleRate: 48000 })
  let worklet: TrillWorkletHandle | undefined
  try {
    worklet = await createTrillWorklet(context, options)
    const source = context.createMediaStreamSource(stream)
    const destination = context.createMediaStreamDestination()
    source.connect(worklet.node)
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
        source.disconnect()
        worklet?.dispose()
        destination.disconnect()
        if (ownsContext) {
          void context.close()
        }
      },
    }
  } catch (err) {
    worklet?.dispose()
    if (ownsContext) {
      void context.close()
    }
    throw err
  }
}
