import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';

const html = await readFile('index.html', 'utf8');
const css = await readFile('style.css', 'utf8');
const template = html.replace('<link rel="stylesheet" href="./style.css">', `<style>${css}</style>`);
assert(template !== html);
const bundle = await build({
  entryPoints: ['main.ts', 'worker-jspi.ts', 'worker-webgpu.ts', 'worker-wasm.ts'],
  outdir: 'dist',
  format: 'esm',
  bundle: true,
  minify: true,
  write: false,
});

// Uncompressed ONNX Runtime Wasm binaries exceed Cloudflare's 25 MiB limit.
async function gzipRuntime(specifier) {
  return gzipSync(await readFile(new URL(import.meta.resolve(specifier))));
}
const files = new Map([
  ['index.html', Buffer.from(template)],
  ['runtime-jspi.gz', await gzipRuntime('onnxruntime-web/ort-wasm-simd-threaded.jspi.wasm')],
  ['runtime-asyncify.gz', await gzipRuntime('onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm')],
  ['runtime-wasm.gz', await gzipRuntime('onnxruntime-web/ort-wasm-simd-threaded.wasm')],
  ['seed.bin', await readFile('../datasets/web/seed.bin')],
  ['step.onnx', await readFile('../datasets/web/step.onnx')],
  ['decoder.onnx', await readFile('../datasets/web/decoder.onnx')],
  ['step-fp16.onnx', await readFile('../datasets/web/step-fp16.onnx')],
  ['decoder-fp16.onnx', await readFile('../datasets/web/decoder-fp16.onnx')],
]);
for (const file of bundle.outputFiles) files.set(basename(file.path), file.contents);

const version = createHash('sha256');
for (const [name, data] of files) version.update(name).update(data);
const sw = await readFile('sw.js', 'utf8');
files.set('sw.js', Buffer.from(sw.replace('BUILD_ID', version.update(sw).digest('hex'))));

await mkdir('dist', { recursive: true });
const existing = await readdir('dist');
assert(existing.every(name => files.has(name)), 'Unexpected file in dist; refusing to publish');
for (const [name, data] of files) {
  assert(data.byteLength > 0 && data.byteLength <= 25 * 1024 ** 2, `Invalid asset size: ${name}`);
  await writeFile(`dist/${name}`, data);
  console.log(name, data.byteLength);
}
