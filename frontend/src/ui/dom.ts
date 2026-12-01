/** Shared DOM helpers for safe escaping, drag-aware range syncing, progress fill, and file export. */

export function escHtml(value: unknown): string {
  return String(value).replace(
    /[&<>"']/g,
    (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]!),
  );
}

export function fmtSigned(n: number, digits = 1): string {
  const s = n.toFixed(digits);
  return n >= 0 ? `+${s}` : s;
}

const draggingRanges = new WeakSet<HTMLInputElement>();

/** Update CSS progress fill variable (--range-pct) for tactile fader styling. */
export function updateRangeFill(el: HTMLInputElement): void {
  const min = Number(el.min === '' ? 0 : el.min);
  const max = Number(el.max === '' ? 100 : el.max);
  const val = Number(el.value);
  const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
  el.style.setProperty('--range-pct', `${pct.toFixed(2)}%`);
}

/**
 * Track pointer drag on a range slider so authoritative server updates never fight user input.
 * Also maintains the visual fill track (--range-pct) and supports double-click reset to default.
 */
export function markDragAwareRange(el: HTMLInputElement): void {
  updateRangeFill(el);

  const end = () => {
    draggingRanges.delete(el);
    window.removeEventListener('pointerup', end);
    window.removeEventListener('pointercancel', end);
  };

  el.addEventListener('pointerdown', () => {
    draggingRanges.add(el);
    window.addEventListener('pointerup', end, { once: true });
    window.addEventListener('pointercancel', end, { once: true });
  });
  el.addEventListener('input', () => updateRangeFill(el));
  el.addEventListener('change', () => {
    updateRangeFill(el);
    end();
  });
  el.addEventListener('blur', end);

  // Double-click any fader to snap cleanly back to its nominal default value
  el.addEventListener('dblclick', () => {
    if (el.disabled) return;
    const def = el.dataset.default ?? el.defaultValue;
    if (def === undefined || def === '') return;
    el.value = def;
    updateRangeFill(el);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

export function isRangeDragging(el: HTMLInputElement): boolean {
  return draggingRanges.has(el);
}

export function syncRangeValue(el: HTMLInputElement, val: number): void {
  if (draggingRanges.has(el)) return;
  const next = String(val);
  if (el.value !== next) {
    el.value = next;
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
