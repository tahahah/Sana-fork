import * as ort from 'onnxruntime-web/wasm';
import { startWorker } from './worker-core.js';

startWorker(ort, 'runtime-wasm.gz', false);
