import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import * as ort from 'onnxruntime-web/jspi';

assert.deepEqual((await readdir('dist')).sort(), [
  'decoder-fp16.onnx', 'decoder.onnx', 'index.html', 'main.js',
  'runtime-asyncify.gz', 'runtime-jspi.gz', 'runtime-wasm.gz',
  'seed.bin', 'step-fp16.onnx', 'step.onnx', 'sw.js',
  'worker-jspi.js', 'worker-wasm.js', 'worker-webgpu.js',
]);
const floats = async path => new Float32Array(Uint8Array.from(await readFile(path)).buffer);
const history = await floats('dist/seed.bin');
const noise = await floats('../datasets/web-test/noise.bin');
const reference = await floats('../datasets/web-test/latent.bin');
const pixels = await floats('../datasets/web-test/rgb.bin');
assert.equal(history.length, 3 * 4096);

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = gunzipSync(await readFile('dist/runtime-jspi.gz'));
const backend = 'gpu' in navigator ? 'webgpu' : 'wasm';
const options = { executionProviders: [backend] };
const step = await ort.InferenceSession.create(await readFile('dist/step.onnx'), options);
const decoder = await ort.InferenceSession.create(await readFile('dist/decoder.onnx'), options);

function compare(name, actual, expected) {
  assert.equal(actual.length, expected.length);
  const max = actual.reduce((error, value, i) => Math.max(error, Math.abs(value - expected[i])), 0);
  console.log(`${backend} ${name}: max error ${max}`);
  assert(max < 1e-3);
}

for (const index of [0, 1, 2, 3, 4]) {
  const start = performance.now();
  const action = new Float32Array(5);
  action[index] = 1;
  const { latent } = await step.run({
    history: new ort.Tensor('float32', history, [1, 12, 32, 32]),
    noise: new ort.Tensor('float32', noise, [1, 4, 32, 32]),
    action: new ort.Tensor('float32', action, [1, 5]),
  });
  const { rgb } = await decoder.run({ latent });
  assert.deepEqual(rgb.dims, [1, 3, 256, 256]);
  assert(latent.data.every(Number.isFinite) && rgb.data.every(value => value >= 0 && value <= 1));
  if (index === 0) {
    compare('latent', latent.data, reference);
    compare('rgb', rgb.data, pixels);
  }
  history.copyWithin(0, 4096);
  history.set(latent.data, 8192);
  console.log(`${backend} action ${index}: ${(performance.now() - start).toFixed(1)} ms`);
}
await step.release();
await decoder.release();
