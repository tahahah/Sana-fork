// Node preload for the built worker. Measures Metal via Dawn, not browser presentation.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);
navigator.gpu = create(['backend=metal']);
const adapter = await navigator.gpu.requestAdapter();
assert(adapter, 'Metal adapter not available');
// Dawn's Node bindings omit this browser Set method.
Object.getPrototypeOf(adapter.features).forEach ??= function (callback) {
  new Set(this).forEach(callback);
};
globalThis.self = globalThis;
const dist = dirname(process.argv[1]);
globalThis.fetch = async name => new Response(await readFile(join(dist, name)));

const actions = ['LEFT', 'RIGHT', 'UP', 'DOWN', 'NO_ACTION'];
const warmup = 20;
const frames = 100;
let random = 42;
Math.random = () => {
  random = (Math.imul(1664525, random) + 1013904223) >>> 0;
  return random / 2 ** 32;
};

let pending = Promise.withResolvers();
function send(data) {
  pending = Promise.withResolvers();
  self.onmessage({ data });
  return pending.promise;
}

setTimeout(() => { throw new Error('Benchmark timed out'); }, 60_000);
globalThis.postMessage = reply => {
  if (reply.type === 'status') return console.log(reply.message);
  if (reply.type === 'error') return pending.reject(new Error(reply.message));
  pending.resolve(reply);
};

async function measure() {
  const ready = await pending.promise;
  assert.equal(ready.backend, 'webgpu');
  const seed = await send({ type: 'reset' });
  const times = [];
  for (let i = 0; i < warmup + frames; i++) {
    const start = performance.now();
    const reply = await send({ type: 'step', action: actions[i % actions.length] });
    const elapsed = performance.now() - start;
    assert.equal(reply.frame, i + 1);
    assert.equal(reply.pixels.length, 256 * 256 * 4);
    if (i >= warmup) times.push(elapsed);
    if (reply.frame % 20 === 0) {
      assert.notDeepEqual(reply.pixels, seed.pixels);
      console.log(`Frame ${reply.frame}: ${elapsed.toFixed(1)} ms`);
    }
  }
  assert.deepEqual((await send({ type: 'reset' })).pixels, seed.pixels);
  times.sort((a, b) => a - b);
  const fps = frames * 1000 / times.reduce((a, b) => a + b);
  const median = times[frames / 2 - 1];
  const p95 = times[Math.ceil(frames * 0.95) - 1];
  console.log(`${fps.toFixed(2)} FPS, median ${median.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms`);
  process.exit(0);
}

// The worker entrypoint loads after this preload finishes.
void measure();
