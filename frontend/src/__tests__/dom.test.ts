import { describe, it, expect } from 'vitest';
import { escHtml, fmtSigned, markDragAwareRange, syncRangeValue } from '../ui/dom';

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

  it('syncRangeValue respects input step quantization tolerance', () => {
    const el = document.createElement('input');
    el.type = 'range';
    el.min = '0';
    el.max = '10';
    el.step = '0.5';
    el.value = '2.5';
    markDragAwareRange(el);

    // Within half-step quantization (0.25) -> should not churn DOM value
    syncRangeValue(el, 2.7);
    expect(el.value).toBe('2.5');

    // Beyond half-step -> updates cleanly
    syncRangeValue(el, 3.5);
    expect(el.value).toBe('3.5');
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
