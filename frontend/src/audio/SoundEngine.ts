/** WebAudio Bionic Wingbeat + Industrial Switch + Avionics Alert Synthesizer. */
export class SoundEngine {
  public enabled = false; // Muted by default until user enables SFX
  private ctx: AudioContext | null = null;
  private wingOsc: OscillatorNode | null = null;
  private wingLfo: OscillatorNode | null = null;
  private wingGain: GainNode | null = null;
  private lastAlertTime = 0;

  constructor() {
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', () => {
        if (document.hidden && this.wingGain && this.ctx) {
          this.wingGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.03);
        }
      });
    }
  }

  private ensureContext(): AudioContext | null {
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public setEnabled(on: boolean) {
    this.enabled = on;
    if (on) {
      this.ensureContext();
      this.startWingHum();
      this.click(true);
    } else if (this.wingGain && this.ctx) {
      this.wingGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.03);
    }
  }

  private startWingHum() {
    const ctx = this.ensureContext();
    if (!ctx || this.wingOsc) return;
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.value = 55;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 180;

    // Modulate an intermediate gain stage so master.gain mutes cleanly to 0.0 without LFO bleed
    const modGain = ctx.createGain();
    modGain.gain.value = 0.72;

    const lfo = ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = 12;

    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 0.28;

    const master = ctx.createGain();
    master.gain.value = 0.0;

    lfo.connect(lfoGain);
    lfoGain.connect(modGain.gain);
    osc.connect(filter);
    filter.connect(modGain);
    modGain.connect(master);
    master.connect(ctx.destination);

    osc.start();
    lfo.start();
    this.wingOsc = osc;
    this.wingLfo = lfo;
    this.wingGain = master;
  }

  public updateWingbeat(freqHz: number, running: boolean) {
    if (!this.enabled || !this.ctx || !this.wingOsc || !this.wingLfo || !this.wingGain) return;
    const now = this.ctx.currentTime;
    if (!running || freqHz < 0.4) {
      this.wingGain.gain.setTargetAtTime(0.0, now, 0.05);
      return;
    }
    const clampedF = Math.max(2, Math.min(18, freqHz));
    this.wingLfo.frequency.setTargetAtTime(clampedF, now, 0.05);
    this.wingOsc.frequency.setTargetAtTime(38 + clampedF * 3.8, now, 0.05);
    const amp = 0.024 + (clampedF / 16.5) * 0.036;
    this.wingGain.gain.setTargetAtTime(amp, now, 0.05);
  }

  public click(heavy = false) {
    if (!this.enabled) return;
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const len = Math.floor(ctx.sampleRate * (heavy ? 0.024 : 0.014));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < len; i++) ch[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.22));
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const flt = ctx.createBiquadFilter();
    flt.type = 'bandpass';
    flt.frequency.setValueAtTime(heavy ? 1280 : 2150, now);
    flt.Q.setValueAtTime(2.5, now);
    const gn = ctx.createGain();
    gn.gain.setValueAtTime(heavy ? 0.16 : 0.09, now);
    gn.gain.exponentialRampToValueAtTime(0.001, now + (heavy ? 0.026 : 0.016));
    src.connect(flt);
    flt.connect(gn);
    gn.connect(ctx.destination);
    src.start(now);
  }

  public alertBeep(urgent = false) {
    if (!this.enabled) return;
    const nowMs = performance.now();
    if (nowMs - this.lastAlertTime < (urgent ? 650 : 1200)) return;
    this.lastAlertTime = nowMs;
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'square';
    osc.frequency.setValueAtTime(urgent ? 940 : 660, now);
    const gn = ctx.createGain();
    gn.gain.setValueAtTime(0.04, now);
    gn.gain.exponentialRampToValueAtTime(0.0005, now + 0.09);
    osc.connect(gn);
    gn.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.095);
  }
}
