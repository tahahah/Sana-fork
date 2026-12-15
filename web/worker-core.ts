import type * as Ort from 'onnxruntime-web';
import { actions, type Backend, type Reply, type Request } from './protocol.js';

/*! ONNX Runtime Web — MIT License
Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE. */

type OrtModule = typeof Ort;
type Precision = 'fp16' | 'fp32';
type Mode = 'capture' | 'webgpu' | 'wasm';

interface Pipeline {
  reset(): Promise<Uint8ClampedArray<ArrayBuffer>>;
  step(index: number): Promise<Uint8ClampedArray<ArrayBuffer>>;
  release(): Promise<void>;
}

const latentSize = 4 * 32 * 32;
const pixelCount = 256 * 256;
const shape = [1, 4, 32, 32];
const historyShape = [1, 12, 32, 32];
const rgbShape = [1, 3, 256, 256];
const frameBytes = latentSize * Float32Array.BYTES_PER_ELEMENT;
const rgbaBytes = pixelCount * 4;
const oneHot = actions.map((_, index) => {
  const values = new Float32Array(actions.length);
  values[index] = 1;
  return values;
});

const packRgbaShader = `
@group(0) @binding(0) var<storage, read> rgb: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let r = u32(clamp(rgb[i] * 255.0 + 0.5, 0.0, 255.0));
  let g = u32(clamp(rgb[i + 65536u] * 255.0 + 0.5, 0.0, 255.0));
  let b = u32(clamp(rgb[i + 131072u] * 255.0 + 0.5, 0.0, 255.0));
  out[i] = r | (g << 8u) | (b << 16u) | 0xff000000u;
}`;

function send(reply: Reply) {
  self.postMessage(reply, { transfer: reply.type === 'frame' ? [reply.pixels.buffer] : [] });
}

function fail(error: unknown) {
  send({ type: 'error', message: error instanceof Error ? error.message : String(error) });
}

async function download(path: string): Promise<ArrayBuffer> {
  const response = await fetch(path);
  if (!response.ok || !response.body) throw new Error(`${path}: HTTP ${response.status}`);
  if (path.endsWith('.gz')) {
    return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  return response.arrayBuffer();
}

function noise() {
  const data = new Float32Array(latentSize);
  for (let i = 0; i < latentSize; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - Math.random()));
    const angle = 2 * Math.PI * Math.random();
    data[i] = radius * Math.cos(angle);
    data[i + 1] = radius * Math.sin(angle);
  }
  return data;
}

function rgba(rgb: Ort.Tensor): Uint8ClampedArray<ArrayBuffer> {
  const data = rgb.data;
  if (!(data instanceof Float32Array) || data.length !== 3 * pixelCount) {
    throw new Error('Invalid decoder output');
  }
  const pixels = new Uint8ClampedArray(new ArrayBuffer(rgbaBytes));
  for (let i = 0; i < pixelCount; i++) {
    pixels[4 * i] = data[i] * 255;
    pixels[4 * i + 1] = data[i + pixelCount] * 255;
    pixels[4 * i + 2] = data[i + 2 * pixelCount] * 255;
    pixels[4 * i + 3] = 255;
  }
  return pixels;
}

function hasValidPixels(pixels: Uint8ClampedArray) {
  let hasDark = false;
  let hasBright = false;
  for (let i = 0; i < pixels.length; i += 4) {
    const v = pixels[i] + pixels[i + 1] + pixels[i + 2];
    if (v > 30) hasBright = true;
    if (v < 735) hasDark = true;
    if (hasDark && hasBright) return true;
  }
  return false;
}

function hostPipeline(
  ort: OrtModule,
  step: Ort.InferenceSession,
  decoder: Ort.InferenceSession,
  seed: Float32Array<ArrayBuffer>,
): Pipeline {
  const history = seed.slice();
  const historyTensor = new ort.Tensor('float32', history, historyShape);
  const actionTensors = oneHot.map(values => new ort.Tensor('float32', values, [1, 5]));

  async function decode(latent: Ort.Tensor) {
    const { rgb } = await decoder.run({ latent });
    try {
      return rgba(rgb);
    } finally {
      rgb.dispose();
    }
  }

  return {
    async reset() {
      history.set(seed);
      const latent = new ort.Tensor('float32', history.subarray(2 * latentSize), shape);
      return decode(latent);
    },
    async step(index: number) {
      const z = new ort.Tensor('float32', noise(), shape);
      const { latent } = await step.run({ history: historyTensor, action: actionTensors[index], noise: z });
      try {
        if (!(latent.data instanceof Float32Array) || !latent.data.every(Number.isFinite)) {
          throw new Error('Invalid prediction');
        }
        history.copyWithin(0, latentSize);
        history.set(latent.data, 2 * latentSize);
        return await decode(latent);
      } finally {
        latent.dispose();
      }
    },
    async release() {
      await step.release();
      await decoder.release();
    },
  };
}

async function capturedPipeline(
  ort: OrtModule,
  step: Ort.InferenceSession,
  decoder: Ort.InferenceSession,
  seed: Float32Array<ArrayBuffer>,
): Promise<{ pipeline: Pipeline; device: GPUDevice }> {
  const device = await ort.env.webgpu.device;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const buffers: GPUBuffer[] = [];
  function tensor(dims: number[]) {
    const floats = dims.reduce((a, b) => a * b);
    const buffer = device.createBuffer({ size: Math.ceil(floats / 4) * 16, usage });
    buffers.push(buffer);
    return ort.Tensor.fromGpuBuffer(buffer, { dataType: 'float32', dims });
  }

  // Captured commands bind these addresses once; only their contents change.
  const inputs = { history: tensor(historyShape), action: tensor([1, 5]), noise: tensor(shape) };
  const latent = tensor(shape);
  const rgb = tensor(rgbShape);
  const history = inputs.history.gpuBuffer;
  const scratch = device.createBuffer({ size: 2 * frameBytes, usage });
  const rgbaBuf = device.createBuffer({ size: rgbaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const staging = device.createBuffer({ size: rgbaBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  buffers.push(scratch, rgbaBuf, staging);

  const packPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: packRgbaShader }), entryPoint: 'main' },
  });
  const packBindGroup = device.createBindGroup({
    layout: packPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rgb.gpuBuffer } },
      { binding: 1, resource: { buffer: rgbaBuf } },
    ],
  });

  async function readPixels(shiftHistory: boolean): Promise<Uint8ClampedArray<ArrayBuffer>> {
    const commands = device.createCommandEncoder();
    if (shiftHistory) {
      // WebGPU forbids copying within the same buffer.
      commands.copyBufferToBuffer(history, frameBytes, scratch, 0, 2 * frameBytes);
      commands.copyBufferToBuffer(scratch, 0, history, 0, 2 * frameBytes);
      commands.copyBufferToBuffer(latent.gpuBuffer, 0, history, 2 * frameBytes, frameBytes);
    }
    const pass = commands.beginComputePass();
    pass.setPipeline(packPipeline);
    pass.setBindGroup(0, packBindGroup);
    pass.dispatchWorkgroups(pixelCount / 256);
    pass.end();
    commands.copyBufferToBuffer(rgbaBuf, 0, staging, 0, rgbaBytes);
    device.queue.submit([commands.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    try {
      return new Uint8ClampedArray(staging.getMappedRange().slice(0));
    } finally {
      staging.unmap();
    }
  }

  device.queue.writeBuffer(history, 0, seed);

  return {
    device,
    pipeline: {
      async reset() {
        device.queue.writeBuffer(history, 0, seed);
        device.queue.writeBuffer(latent.gpuBuffer, 0, seed.subarray(2 * latentSize));
        await decoder.run({ latent }, { rgb });
        return readPixels(false);
      },
      async step(index: number) {
        device.queue.writeBuffer(inputs.action.gpuBuffer, 0, oneHot[index]);
        device.queue.writeBuffer(inputs.noise.gpuBuffer, 0, noise());
        await step.run(inputs, { latent });
        await decoder.run({ latent }, { rgb });
        return readPixels(true);
      },
      async release() {
        await step.release();
        await decoder.release();
        for (const buffer of buffers) buffer.destroy();
      },
    },
  };
}

// Keep the steady-state message handler outside startWorker so startup ArrayBuffers can be GC'd.
function attachHandler(pipeline: Pipeline) {
  let frame = 0;
  self.onmessage = ({ data: request }: MessageEvent<Request>) => {
    const start = performance.now();
    let run: Promise<Uint8ClampedArray<ArrayBuffer>>;
    switch (request.type) {
      case 'reset':
        frame = 0;
        run = pipeline.reset();
        break;
      case 'step':
        frame++;
        run = pipeline.step(actions.indexOf(request.action));
        break;
      default: {
        const unknown: never = request;
        return fail(new Error(`Unknown request: ${JSON.stringify(unknown)}`));
      }
    }
    run.then(
      pixels => send({
        type: 'frame',
        pixels,
        frame,
        action: request.type === 'step' ? request.action : 'NO_ACTION',
        latency: Math.round(performance.now() - start),
      }),
      fail,
    );
  };
}

async function prepare(
  ort: OrtModule,
  mode: Mode,
  stepModel: ArrayBuffer,
  decoderModel: ArrayBuffer,
  seed: Float32Array<ArrayBuffer>,
): Promise<{ pipeline: Pipeline; backend: Backend; device?: GPUDevice }> {
  const backend: Backend = mode === 'wasm' ? 'wasm' : 'webgpu';
  send({ type: 'status', message: `Preparing ${backend === 'webgpu' ? 'WebGPU' : 'WebAssembly'}…` });
  const options: Ort.InferenceSession.SessionOptions = {
    executionProviders: backend === 'webgpu'
      ? [{ name: 'webgpu', preferredLayout: 'NHWC', storageBufferCacheMode: 'simple' }]
      : ['wasm'],
  };

  let step: Ort.InferenceSession | undefined;
  let decoder: Ort.InferenceSession | undefined;
  let built: Pipeline | undefined;
  try {
    step = await ort.InferenceSession.create(
      stepModel,
      mode === 'capture' ? { ...options, enableGraphCapture: true } : options,
    );
    decoder = await ort.InferenceSession.create(decoderModel, options);
    let device: GPUDevice | undefined;
    if (mode === 'capture') {
      const cap = await capturedPipeline(ort, step, decoder, seed);
      built = cap.pipeline;
      device = cap.device;
    } else {
      built = hostPipeline(ort, step, decoder, seed);
    }
    // Capture step before decoder runs on the shared latent buffer, then verify reset + replay.
    await built.step(actions.indexOf('NO_ACTION'));
    await built.reset();
    const warmup = await built.step(actions.indexOf('NO_ACTION'));
    if (!hasValidPixels(warmup)) throw new Error('Warmup output invalid');
    return { pipeline: built, backend, device };
  } catch (error) {
    if (built) await built.release().catch(() => undefined);
    else {
      if (decoder) await decoder.release().catch(() => undefined);
      if (step) await step.release().catch(() => undefined);
    }
    throw error;
  }
}

export function startWorker(ort: OrtModule, runtimeFile: string, allowWebGpu: boolean) {
  (async () => {
    send({ type: 'status', message: 'Loading model and runtime…' });

    let hasWebGpu = false;
    let hasFp16 = false;
    if (allowWebGpu && 'gpu' in navigator) {
      const adapter = await navigator.gpu.requestAdapter().catch(() => null);
      if (adapter) {
        hasWebGpu = true;
        hasFp16 = adapter.features.has('shader-f16');
      }
    }

    const initialPrecision: Precision = hasWebGpu && hasFp16 ? 'fp16' : 'fp32';
    const [seedFile, wasm, initialStep, initialDecoder] = await Promise.all([
      download('seed.bin'),
      download(runtimeFile),
      download(initialPrecision === 'fp16' ? 'step-fp16.onnx' : 'step.onnx'),
      download(initialPrecision === 'fp16' ? 'decoder-fp16.onnx' : 'decoder.onnx'),
    ]);
    const seed = new Float32Array(seedFile);
    if (seed.length !== 3 * latentSize) throw new Error('Invalid seed dimensions');

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmBinary = wasm;

    const models = new Map<Precision, { step: ArrayBuffer; decoder: ArrayBuffer }>([
      [initialPrecision, { step: initialStep, decoder: initialDecoder }],
    ]);
    async function loadModels(precision: Precision) {
      const cached = models.get(precision);
      if (cached) return cached;
      send({ type: 'status', message: 'Loading fallback model…' });
      const [step, decoder] = await Promise.all([
        download(precision === 'fp16' ? 'step-fp16.onnx' : 'step.onnx'),
        download(precision === 'fp16' ? 'decoder-fp16.onnx' : 'decoder.onnx'),
      ]);
      const pair = { step, decoder };
      models.set(precision, pair);
      return pair;
    }

    const attempts: Array<{ mode: Mode; precision: Precision }> = [];
    if (hasWebGpu) {
      if (hasFp16) {
        attempts.push({ mode: 'capture', precision: 'fp16' }, { mode: 'webgpu', precision: 'fp16' });
      }
      attempts.push({ mode: 'capture', precision: 'fp32' }, { mode: 'webgpu', precision: 'fp32' });
    }
    attempts.push({ mode: 'wasm', precision: 'fp32' });

    for (const { mode, precision } of attempts) {
      try {
        const pair = await loadModels(precision);
        const result = await prepare(ort, mode, pair.step, pair.decoder, seed);
        // Release startup copies so iOS Safari does not retain ~30 MB of dead ArrayBuffers.
        models.clear();
        ort.env.wasm.wasmBinary = undefined;
        if (result.device) {
          void result.device.lost.then(info => fail(`WebGPU device lost (${info.reason}). Reload to continue.`));
        }
        attachHandler(result.pipeline);
        send({ type: 'ready', backend: result.backend });
        return;
      } catch (error) {
        console.warn(`${mode} (${precision}) unavailable`, error);
        if (mode === 'wasm') throw error;
      }
    }
  })().catch(fail);
}
