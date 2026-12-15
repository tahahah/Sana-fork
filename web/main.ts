import { bindControls } from './controls.js';
import type { Action, Reply, Request } from './protocol.js';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const context = canvas.getContext('2d')!;
const message = document.getElementById('message')!;
const detail = document.getElementById('detail')!;
const backend = document.getElementById('backend')!;
const retry = document.getElementById('retry')!;
const help = document.querySelector<HTMLDialogElement>('#help')!;
const pause = document.querySelector<HTMLButtonElement>('#pause-btn')!;
const restart = document.querySelector<HTMLButtonElement>('#reset-btn')!;
const cap = document.querySelector<HTMLInputElement>('#fps-cap')!;
const fps = document.querySelector<HTMLElement>('#stat-fps')!;
const times: number[] = [];

let state: 'loading' | 'idle' | 'busy' | 'failed' = 'loading';
let resetPending = true;
let nextAction: Action | undefined;
let timer: number | undefined;
let lastStart = 0;

function show(mode: 'running' | 'paused' | 'failed') {
  document.body.dataset.state = mode;
  document.querySelector<HTMLElement>('.pad')!.inert = mode !== 'running';
  pause.disabled = restart.disabled = mode === 'failed';
}

function fail(reason: string) {
  state = 'failed';
  clearTimeout(timer);
  show('failed');
  backend.textContent = 'Error';
  message.textContent = 'Model unavailable';
  detail.textContent = reason;
  retry.hidden = false;
}

function canSend() {
  return state === 'idle' && !document.hidden && !help.open &&
    (resetPending || document.body.dataset.state === 'running');
}

function send() {
  if (!canSend()) return;
  const request: Request = resetPending
    ? { type: 'reset' }
    : { type: 'step', action: nextAction ?? heldAction() ?? 'NO_ACTION' };
  nextAction = undefined;
  resetPending = false;
  state = 'busy';
  lastStart = performance.now();
  worker.postMessage(request);
}

function schedule() {
  clearTimeout(timer);
  if (!canSend()) return;
  const delay = lastStart + 1000 / cap.valueAsNumber - performance.now();
  if (resetPending || delay <= 0) return send();
  timer = window.setTimeout(send, Math.ceil(delay));
}

function reset() {
  resetPending = true;
  nextAction = undefined;
  schedule();
}

function togglePause() {
  const paused = document.body.dataset.state === 'running';
  show(paused ? 'paused' : 'running');
  pause.querySelector('span')!.textContent = paused ? 'Resume' : 'Pause';
  message.textContent = paused ? 'Paused' : '';
  detail.textContent = paused ? 'Tap to resume or press P' : '';
  fps.textContent = '—';
  nextAction = undefined;
  times.length = 0;
  schedule();
}

function receive(reply: Reply) {
  if (state === 'failed') return;
  switch (reply.type) {
    case 'status':
      message.textContent = reply.message;
      return;
    case 'error':
      return fail(reply.message);
    case 'ready':
      backend.textContent = reply.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      if ('serviceWorker' in navigator) {
        navigator.serviceWorker.register('./sw.js').catch(error => console.warn('Offline cache unavailable', error));
      }
      break;
    case 'frame': {
      context.putImageData(new ImageData(reply.pixels, canvas.width, canvas.height), 0, 0);
      if (document.body.dataset.state === 'loading') show('running');
      const seed = reply.frame === 0;
      document.getElementById('stat-frame')!.textContent = String(reply.frame);
      document.getElementById('stat-latency')!.textContent = seed ? '—' : String(reply.latency);
      if (seed) times.length = 0;
      const now = performance.now();
      times.push(now);
      if (times.length > 31) times.shift();
      fps.textContent = times.length > 1 ? (1000 * (times.length - 1) / (now - times[0])).toFixed(1) : '—';
      break;
    }
    default: {
      const unknown: never = reply;
      return fail(`Unknown worker reply: ${JSON.stringify(unknown)}`);
    }
  }
  state = 'idle';
  schedule();
}

const heldAction = bindControls({
  move: action => { nextAction = action; },
  pause: togglePause,
  reset,
});
restart.onclick = reset;
pause.onclick = togglePause;
retry.onclick = () => location.reload();
document.getElementById('overlay')!.onclick = () => {
  if (document.body.dataset.state === 'paused') togglePause();
};
document.getElementById('help-btn')!.onclick = () => {
  help.showModal();
  nextAction = undefined;
  schedule();
};
help.onclose = () => {
  times.length = 0;
  schedule();
};
cap.oninput = () => {
  document.getElementById('fps-cap-val')!.textContent = `${cap.value} FPS`;
  cap.setAttribute('aria-valuetext', `${cap.value} frames per second`);
  schedule();
};
document.addEventListener('visibilitychange', () => {
  nextAction = undefined;
  times.length = 0;
  schedule();
});

function selectWorker() {
  if (!('gpu' in navigator)) return './worker-wasm.js';
  if ('Suspending' in WebAssembly && 'promising' in WebAssembly) return './worker-jspi.js';
  const ios = /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  // Avoid WebKit's Asyncify Wasm compiler memory spike on iOS without JSPI.
  return ios ? './worker-wasm.js' : './worker-webgpu.js';
}

let worker: Worker;
try {
  const workerUrl = selectWorker();
  worker = new Worker(workerUrl, { type: 'module' });
  worker.onmessage = (event: MessageEvent<Reply>) => receive(event.data);
  worker.onerror = event => fail(event.message || `Could not load ${workerUrl}. Check the build and reload.`);
  worker.onmessageerror = () => fail('Could not decode the inference worker response.');
} catch (error) {
  fail(`Could not start the inference worker: ${error}`);
}
