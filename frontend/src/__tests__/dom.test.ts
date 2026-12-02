import { describe, it, expect, vi } from 'vitest';
import { escHtml, fmtSigned, isTextEntryElement, markDragAwareRange, syncRangeValue } from '../ui/dom';

describe('dom helpers', () => {
  it('escapes HTML meta characters safely', () => {
    expect(escHtml(`<img src="x" onerror='alert(1)'> &`)).toBe(
      '&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&#39;&gt; &amp;',
    );
  });

  it('formats signed numbers without negative-zero artifacts', () => {
    expect(fmtSigned(-0.001, 1)).toBe('+0.0');
    expect(fmtSigned(-0.049, 1)).toBe('+0.0');
    expect(fmtSigned(-0.06, 1)).toBe('-0.1');
    expect(fmtSigned(0, 2)).toBe('+0.00');
    expect(fmtSigned(1.25, 2)).toBe('+1.25');
  });

  it('syncRangeValue respects input step quantization tolerance with ZERO redundant DOM writes', () => {
    // T-C07 FIX: Spy directly on HTMLInputElement value setter so removing tolerance check MUST fail this test!
    const el = document.createElement('input');
    el.type = 'range';
    el.min = '0';
    el.max = '10';
    el.step = '0.5';
    el.value = '2.5';
    markDragAwareRange(el);

    const desc = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!;
    const setSpy = vi.fn((v: string) => desc.set!.call(el, v));
    Object.defineProperty(el, 'value', {
      configurable: true,
      get: () => desc.get!.call(el),
      set: setSpy,
    });

    // Within half-step quantization (|2.7 - 2.5| = 0.2 <= 0.5 * 0.501) -> ZERO setter writes!
    syncRangeValue(el, 2.7);
    expect(setSpy).toHaveBeenCalledTimes(0);
    expect(el.value).toBe('2.5');

    // Beyond half-step -> writes cleanly once
    syncRangeValue(el, 3.5);
    expect(setSpy).toHaveBeenCalledTimes(1);
    expect(el.value).toBe('3.5');
  });

  it('isTextEntryElement guards text/number/select inputs while allowing range sliders & checkboxes', () => {
    const textIn = document.createElement('input');
    textIn.type = 'text';
    const numIn = document.createElement('input');
    numIn.type = 'number';
    const rangeIn = document.createElement('input');
    rangeIn.type = 'range';
    const chkIn = document.createElement('input');
    chkIn.type = 'checkbox';
    const sel = document.createElement('select');
    const ta = document.createElement('textarea');

    expect(isTextEntryElement(textIn)).toBe(true);
    expect(isTextEntryElement(numIn)).toBe(true);
    expect(isTextEntryElement(sel)).toBe(true);
    expect(isTextEntryElement(ta)).toBe(true);
    expect(isTextEntryElement(rangeIn)).toBe(false);
    expect(isTextEntryElement(chkIn)).toBe(false);
    expect(isTextEntryElement(null)).toBe(false);
  });

  it('respects data-no-dbl-reset opt-out on timeline scrubbers', () => {
    const el = document.createElement('input');
    el.type = 'range';
    el.min = '0';
    el.max = '100';
    el.defaultValue = '0';
    el.value = '42';
    el.dataset.noDblReset = 'true';
    markDragAwareRange(el);

    el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect(el.value).toBe('42');

    // Without opt-out, double click resets cleanly to default
    const fader = document.createElement('input');
    fader.type = 'range';
    fader.min = '0';
    fader.max = '100';
    fader.dataset.default = '50';
    fader.value = '80';
    markDragAwareRange(fader);

    fader.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect(fader.value).toBe('50');
  });
});
