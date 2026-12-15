export const actions = ['LEFT', 'RIGHT', 'UP', 'DOWN', 'NO_ACTION'] as const;
export type Action = typeof actions[number];
export type Backend = 'webgpu' | 'wasm';
export type Request = { type: 'reset' } | { type: 'step'; action: Action };
export type Reply =
  | { type: 'status'; message: string }
  | { type: 'error'; message: string }
  | { type: 'ready'; backend: Backend }
  | { type: 'frame'; pixels: Uint8ClampedArray<ArrayBuffer>; frame: number; action: Action; latency: number };
