import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'

const HERE = dirname(fileURLToPath(import.meta.url))
const ASSETS_DIR = resolve(HERE, '../assets')
const RELEASE_WASM = join(
  HERE,
  'target',
  'wasm32-unknown-unknown',
  'release',
  'trill_wasm.wasm',
)

function buildVariant(name, rustflags, outName) {
  const env = { ...process.env }
  if (rustflags) {
    env.RUSTFLAGS = rustflags
  } else {
    delete env.RUSTFLAGS
  }
  execFileSync('cargo', ['build', '--release', '--target', 'wasm32-unknown-unknown'], {
    cwd: HERE,
    env,
    stdio: 'inherit',
  })
  mkdirSync(ASSETS_DIR, { recursive: true })
  const outPath = join(ASSETS_DIR, outName)
  copyFileSync(RELEASE_WASM, outPath)
  const raw = readFileSync(outPath)
  const gz = gzipSync(raw, { level: 9 })
  const rawBytes = statSync(outPath).size
  console.log(
    `${name}: ${outName} raw=${(rawBytes / 1024).toFixed(2)} KB (${rawBytes} B), gzip=${(gz.length / 1024).toFixed(2)} KB (${gz.length} B)`,
  )
}

buildVariant('SIMD', '-C target-feature=+simd128', 'trill_simd.wasm')
buildVariant('Scalar', '', 'trill_scalar.wasm')
