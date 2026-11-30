/** Shared DOM helpers for safe escaping, drag-aware range syncing, and file export. */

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

/** Track pointer drag on a range slider so authoritative server updates never fight user input. */
export function markDragAwareRange(el: HTMLInputElement): void {
  const start = () => draggingRanges.add(el);
  const end = () => draggingRanges.delete(el);
  el.addEventListener('pointerdown', start);
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
  el.addEventListener('blur', end);
}

export function isRangeDragging(el: HTMLInputElement): boolean {
  return draggingRanges.has(el);
}

export function syncRangeValue(el: HTMLInputElement, val: number): void {
  if (draggingRanges.has(el)) return;
  const next = String(val);
  if (el.value !== next) el.value = next;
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
