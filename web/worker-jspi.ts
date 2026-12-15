import * as ort from 'onnxruntime-web/jspi';
import { startWorker } from './worker-core.js';

startWorker(ort, 'runtime-jspi.gz', true);
