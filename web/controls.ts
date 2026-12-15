import { actions, type Action } from './protocol.js';

const keys = new Map<string, Action>([
  ['arrowleft', 'LEFT'], ['a', 'LEFT'],
  ['arrowright', 'RIGHT'], ['d', 'RIGHT'],
  ['arrowup', 'UP'], ['w', 'UP'],
  ['arrowdown', 'DOWN'], ['s', 'DOWN'],
  [' ', 'NO_ACTION'],
]);

export function bindControls(controls: {
  move: (action: Action) => void;
  pause: () => void;
  reset: () => void;
}): () => Action | undefined {
  const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
  const help = document.querySelector<HTMLDialogElement>('#help')!;
  const buttons = actions.map(action => ({
    action,
    button: document.querySelector<HTMLButtonElement>(`button[data-action="${action}"]`)!,
  }));
  const running = () => document.body.dataset.state === 'running' && !help.open && !document.hidden;
  const held = new Map<string | number, Action>();
  let current: Action | undefined;
  let swipe: PointerEvent | undefined;

  function refresh() {
    const active = [...held.values()];
    current = active.at(-1);
    for (const { action, button } of buttons) {
      button.classList.toggle('pressed', active.includes(action));
    }
  }

  function hold(id: string | number, action: Action) {
    held.set(id, action);
    refresh();
    controls.move(action);
  }

  function clear() {
    swipe = undefined;
    held.clear();
    refresh();
  }

  for (const { action, button } of buttons) {
    button.addEventListener('pointerdown', event => {
      if (event.button !== 0 || !running()) return;
      button.setPointerCapture(event.pointerId);
      hold(event.pointerId, action);
    });
    button.addEventListener('click', event => {
      // Pointer presses already queued their action on pointerdown.
      if (event.detail === 0 && running()) controls.move(action);
    });
  }

  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || swipe || !running()) return;
    canvas.setPointerCapture(event.pointerId);
    swipe = event;
  });
  function detectSwipe(event: PointerEvent) {
    if (swipe?.pointerId !== event.pointerId || !running()) return;
    const dx = event.clientX - swipe.clientX;
    const dy = event.clientY - swipe.clientY;
    if (Math.hypot(dx, dy) < 18) return;
    swipe = undefined;
    if (Math.abs(dx) > Math.abs(dy)) controls.move(dx < 0 ? 'LEFT' : 'RIGHT');
    else controls.move(dy < 0 ? 'UP' : 'DOWN');
  }
  canvas.addEventListener('pointermove', detectSwipe);
  canvas.addEventListener('pointerup', detectSwipe);
  function release(event: PointerEvent) {
    if (swipe?.pointerId === event.pointerId) swipe = undefined;
    if (held.delete(event.pointerId)) refresh();
  }
  document.addEventListener('pointerup', release);
  document.addEventListener('pointercancel', release);
  document.addEventListener('lostpointercapture', release);

  document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey) return;
    if (help.open || document.hidden) return;
    const key = event.key.toLowerCase();
    if (key === 'p' || key === 'r') {
      if (event.repeat || (!running() && document.body.dataset.state !== 'paused')) return;
      clear();
      if (key === 'p') controls.pause();
      else controls.reset();
      return;
    }
    const action = keys.get(key);
    if (!action || !running()) return;
    if (key === ' ' && event.target instanceof HTMLButtonElement) return;
    if (key.startsWith('arrow') && event.target === document.getElementById('fps-cap')) return;
    event.preventDefault();
    if (!event.repeat) hold(key, action);
  });
  document.addEventListener('keyup', event => {
    if (held.delete(event.key.toLowerCase())) refresh();
  });

  window.addEventListener('blur', clear);
  document.addEventListener('visibilitychange', clear);
  document.addEventListener('click', event => {
    if (event.target instanceof Element && event.target.closest('#pause-btn, #reset-btn, #help-btn')) clear();
  }, true);
  const observer = new MutationObserver(() => {
    if (!running()) clear();
  });
  observer.observe(document.body, { attributeFilter: ['data-state'] });
  observer.observe(help, { attributeFilter: ['open'] });

  return () => current;
}
