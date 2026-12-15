# Browser inference

The static build uses `web/index.html` and inlines `style.css`. Inference runs inside a module
worker. It tries WebGPU graph capture with reusable GPU buffers, then ordinary
WebGPU, then single-threaded WASM. No Python
process or WebSocket is needed after export. Reset restores the same three
starting observations.

Swipe on the canvas for a single input, or hold the direction pad, arrow keys
or WASD for repeated inputs. P toggles pause and R restarts. Opening the help
dialog or switching tabs suspends new predictions.

## Build and check

From the repo root, use the realtime Python environment with `onnx` and
`onnxruntime` installed. The exporter expects these local, untracked inputs:

- `datasets/realtime/diffusion/epoch_11_step_277500.pth`
- `datasets/realtime/vae/taesd_finetuned.pth`
- `datasets/pacman_seed.pt` (episode 0 latents from the stock TAESD encoder)
- `madebyollin/taesd` in the local Hugging Face cache

```sh
HF_HUB_OFFLINE=1 PYTHON_DOTENV_DISABLED=1 DPM_TQDM=True .venv/bin/python -m scripts.export_web
cd web
npm ci
npm run build
npm test
python3 -m http.server 8787 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8787/ in a WebGPU-capable browser. The status shows the
selected backend. `npm test` compares the first prediction and decoded pixels
against PyTorch, then checks the remaining actions on a short rollout. The
reference tensors in `datasets/web-test/` are not part of the site.

The exporter specializes the two fixed timesteps and precomputes each block's
action bias. This is equivalent to cross-attention **only** because the UI
repeats one action in all three slots. A sequence of different actions would
require restoring the full attention calculation. The export writes both FP16
(for WebGPU devices supporting `shader-f16`) and FP32 models with both
classifier-free guidance branches.

## Benchmark on Apple Silicon

From `web/` with Node 22+ and a built bundle:

```sh
npm install --no-save --package-lock=false webgpu@0.6.2
node --import ./benchmark.mjs dist/worker-jspi.js
```

This runs the bundled worker through Dawn/Metal, checks reset, and measures
100 frames after 20 warmups with fixed noise and inputs. Timing includes RGB
readback and RGBA conversion, but not browser messaging or canvas presentation.

## Hosting

Serve only `web/dist` on a dedicated HTTPS origin. The model weights and seed
latents are downloadable by every visitor. The service worker caches these
assets locally. Never copy the training checkpoint or `.env` into `dist`.

`wrangler.jsonc` disables public preview URLs. Validate the build from `web/`
with `npx wrangler@4.173.1 deploy --dry-run --domain pacman.example.com`.
Before publishing, verify the real zone, hostname and Worker name are available.
