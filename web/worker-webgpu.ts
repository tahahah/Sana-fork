import * as ort from 'onnxruntime-web/webgpu';
import { startWorker } from './worker-core.js';

startWorker(ort, 'runtime-asyncify.gz', true);
