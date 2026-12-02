/** Shared DOM helpers for safe escaping, dirty-checked updates, drag-aware ranges, and file export. */

export function escHtml(value: unknown): string {
  return String(value).replace(
    /[&<>"']/g,
    (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]!),
  );
}

export function fmtSigned(n: number, digits = 1): string {
  const clean = Math.abs(n) < 0.5 * Math.pow(10, -digits) ? 0 : n;
  const s = clean.toFixed(digits);
  return clean >= 0 ? `+${s}` : s;
}

const TEXT_INPUT_TYPES = new Set([
  '', 'text', 'number', 'search', 'password', 'email', 'url', 'tel',
]);

/** True ONLY for text/select entry elements (allows range sliders & checkboxes without trapping WASD/shortcuts). */
export function isTextEntryElement(target: EventTarget | null): boolean {
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) {
    return true;
  }
  if (target instanceof HTMLInputElement) {
    return TEXT_INPUT_TYPES.has((target.type || '').toLowerCase());
  }
  if (target instanceof HTMLElement && target.isContentEditable) {
    return true;
  }
  return false;
}

/** Write textContent only when changed (prevents unnecessary DOM mutation/invalidation at 40-50 Hz). */
export function setText(el: Element | null | undefined, next: string): void {
  if (el && el.textContent !== next) {
    el.textContent = next;
  }
}

/** Write className only when changed. */
export function setClass(el: Element | null | undefined, next: string): void {
  if (el && el.className !== next) {
    el.className = next;
  }
}

const draggingRanges = new WeakSet<HTMLInputElement>();
const rangeCooldownUntil = new WeakMap<HTMLInputElement, number>();
const lastRangePct = new WeakMap<HTMLInputElement, string>();

const RTT_COOLDOWN_MS = 220;

/** Update CSS progress fill variable (--range-pct) for tactile fader styling. */
export function updateRangeFill(el: HTMLInputElement): void {
  const min = Number(el.min === '' ? 0 : el.min);
  const max = Number(el.max === '' ? 100 : el.max);
  const val = Number(el.value);
  const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
  const pctStr = `${pct.toFixed(1)}%`;
  if (lastRangePct.get(el) !== pctStr) {
    lastRangePct.set(el, pctStr);
    el.style.setProperty('--range-pct', pctStr);
  }
}

/**
 * Track pointer drag & keyboard scrubbing on a range slider so authoritative server updates
 * never fight user input or bounce back during WebSocket round-trip latency.
 * Also maintains the visual fill track (--range-pct) and supports double-click reset to default.
 */
export function markDragAwareRange(el: HTMLInputElement): void {
  updateRangeFill(el);

  const setCooldown = () => {
    rangeCooldownUntil.set(el, performance.now() + RTT_COOLDOWN_MS);
  };

  const end = () => {
    const wasDragging = draggingRanges.has(el);
    draggingRanges.delete(el);
    setCooldown();
    window.removeEventListener('pointerup', end);
    window.removeEventListener('pointercancel', end);
    // Release pointer focus so arrow keys / WASD / shortcuts are not hijacked after dragging a slider
    if (wasDragging && typeof el.blur === 'function') {
      el.blur();
    }
  };

  el.addEventListener('pointerdown', () => {
    draggingRanges.add(el);
    window.addEventListener('pointerup', end, { once: true });
    window.addEventListener('pointercancel', end, { once: true });
  });
  el.addEventListener('keydown', (e) => {
    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'ArrowUp' ||
      e.key === 'ArrowDown' ||
      e.key === 'Home' ||
      e.key === 'End' ||
      e.key === 'PageUp' ||
      e.key === 'PageDown'
    ) {
      setCooldown();
    }
  });
  el.addEventListener('input', () => {
    updateRangeFill(el);
    setCooldown();
  });
  el.addEventListener('change', () => {
    updateRangeFill(el);
    end();
  });
  el.addEventListener('blur', end);

  // Double-click any parameter fader to snap cleanly back to its nominal default value
  // (skip timeline scrubbers or inputs explicitly opting out via data-no-dbl-reset)
  el.addEventListener('dblclick', () => {
    if (el.disabled || el.dataset.noDblReset === 'true') return;
    const def = el.dataset.default ?? el.defaultValue;
    if (def === undefined || def === '') return;
    el.value = def;
    updateRangeFill(el);
    setCooldown();
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

export function isRangeDragging(el: HTMLInputElement): boolean {
  if (draggingRanges.has(el)) return true;
  const until = rangeCooldownUntil.get(el);
  return until !== undefined && performance.now() < until;
}

export function syncRangeValue(el: HTMLInputElement, val: number): void {
  if (isRangeDragging(el)) return;
  const step = Number(el.step);
  const tol = Number.isFinite(step) && step > 0 ? step * 0.501 : 1e-4;
  const cur = Number(el.value);
  if (!Number.isFinite(cur) || Math.abs(cur - val) > tol) {
    el.value = String(val);
    updateRangeFill(el);
  }
}

export function downloadBlob(filename: string, content: string, mime: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
