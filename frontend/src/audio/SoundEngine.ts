/** WebAudio Bionic Wingbeat + Industrial Switch + Avionics Alert Synthesizer. */
export class SoundEngine {
  public enabled = false; // Muted by default until user enables SFX
  private ctx: AudioContext | null = null;
  private wingOsc: OscillatorNode | null = null;
  private wingLfo: OscillatorNode | null = null;
  private wingGain: GainNode | null = null;
  private clickLightBuf: AudioBuffer | null = null;
  private clickHeavyBuf: AudioBuffer | null = null;
  private suspendTimer: number | null = null;
  private lastAlertTime = 0;
  private lastWingFreq = -1;
  private lastWingActive = false;

  private readonly onVisibilityChange = () => {
    if (!this.ctx) return;
    if (document.hidden) {
      this.silence();
      if (this.suspendTimer !== null) {
        window.clearTimeout(this.suspendTimer);
        this.suspendTimer = null;
      }
      const ctxRef = this.ctx;
      this.suspendTimer = window.setTimeout(() => {
        this.suspendTimer = null;
        if (document.hidden && ctxRef.state === 'running') {
          ctxRef.suspend().catch(() => {});
        }
      }, 90);
    } else if (this.enabled && this.ctx.state === 'suspended') {
      if (this.suspendTimer !== null) {
        window.clearTimeout(this.suspendTimer);
        this.suspendTimer = null;
      }
      this.ctx.resume().catch(() => {});
    }
  };

  constructor() {
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.onVisibilityChange);
    }
  }

  private ensureContext(allowResume = false): AudioContext | null {
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && allowResume && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private ensureClickBuffers(ctx: AudioContext): void {
    if (this.clickLightBuf && this.clickHeavyBuf) return;
    const makeBuf = (durS: number) => {
      const len = Math.max(1, Math.floor(ctx.sampleRate * durS));
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < len; i++) {
        ch[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.22));
      }
      return buf;
    };
    this.clickLightBuf = makeBuf(0.016);
    this.clickHeavyBuf = makeBuf(0.026);
  }

  /** Immediately silence continuous wingbeat hum (used on WS disconnect / stale telemetry / tab hide). */
  public silence(): void {
    if (this.ctx && this.wingGain) {
      this.wingGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.025);
    }
    this.lastWingActive = false;
    this.lastWingFreq = 0;
  }

  public setEnabled(on: boolean): void {
    this.enabled = on;
    if (this.suspendTimer !== null) {
      window.clearTimeout(this.suspendTimer);
      this.suspendTimer = null;
    }
    if (on) {
      const ctx = this.ensureContext(false);
      if (ctx) {
        const activate = () => {
          if (!this.enabled) return;
          this.startWingHum();
          this.lastWingFreq = -1;
          this.lastWingActive = false;
          this.click(true);
        };
        if (ctx.state === 'suspended') {
          ctx.resume().then(activate).catch(() => {});
        } else {
          activate();
        }
      }
    } else if (this.ctx) {
      this.silence();
      const ctxRef = this.ctx;
      this.suspendTimer = window.setTimeout(() => {
        this.suspendTimer = null;
        if (!this.enabled && ctxRef.state === 'running') {
          ctxRef.suspend().catch(() => {});
        }
      }, 90);
    }
  }

  private startWingHum(): void {
    const ctx = this.ctx;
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

  public updateWingbeat(freqHz: number, running: boolean): void {
    if (!this.enabled || !this.ctx || !this.wingOsc || !this.wingLfo || !this.wingGain) return;
    if (this.ctx.state !== 'running') return;
    const hidden = typeof document !== 'undefined' && document.hidden;
    const active = running && !hidden && freqHz >= 0.4;

    if (!active) {
      if (this.lastWingActive) {
        this.wingGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.045);
        this.lastWingActive = false;
        this.lastWingFreq = 0;
      }
      return;
    }

    if (this.lastWingActive && Math.abs(freqHz - this.lastWingFreq) < 0.08) return;
    this.lastWingActive = true;
    this.lastWingFreq = freqHz;

    const now = this.ctx.currentTime;
    const clampedF = Math.max(0.4, Math.min(18, freqHz));
    const fadeIn = Math.min(1, (clampedF - 0.4) / 2.2);
    this.wingLfo.frequency.setTargetAtTime(Math.max(2, clampedF), now, 0.05);
    this.wingOsc.frequency.setTargetAtTime(38 + clampedF * 3.8, now, 0.05);
    const amp = (0.022 + (clampedF / 16.5) * 0.036) * fadeIn;
    this.wingGain.gain.setTargetAtTime(amp, now, 0.05);
  }

  public click(heavy = false): void {
    if (!this.enabled) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    const ctx = this.ensureContext(true);
    if (!ctx || ctx.state !== 'running') return;
    this.ensureClickBuffers(ctx);
    const buf = heavy ? this.clickHeavyBuf : this.clickLightBuf;
    if (!buf) return;

    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const flt = ctx.createBiquadFilter();
    flt.type = 'bandpass';
    flt.frequency.setValueAtTime(heavy ? 1280 : 2150, now);
    flt.Q.setValueAtTime(2.5, now);
    const gn = ctx.createGain();
    gn.gain.setValueAtTime(heavy ? 0.14 : 0.08, now);
    gn.gain.exponentialRampToValueAtTime(0.001, now + (heavy ? 0.025 : 0.015));
    src.connect(flt);
    flt.connect(gn);
    gn.connect(ctx.destination);
    src.onended = () => {
      src.disconnect();
      flt.disconnect();
      gn.disconnect();
    };
    src.start(now);
  }

  public alertBeep(urgent = false): void {
    if (!this.enabled) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    // Never schedule oscillators on a suspended context (avoids queued burst on later user gesture)
    if (!this.ctx || this.ctx.state !== 'running') return;
    const nowMs = performance.now();
    if (nowMs - this.lastAlertTime < (urgent ? 750 : 1400)) return;
    this.lastAlertTime = nowMs;

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(urgent ? 880 : 620, now);
    const gn = ctx.createGain();
    gn.gain.setValueAtTime(0.0001, now);
    gn.gain.linearRampToValueAtTime(urgent ? 0.055 : 0.038, now + 0.006);
    gn.gain.exponentialRampToValueAtTime(0.0005, now + 0.095);
    osc.connect(gn);
    gn.connect(ctx.destination);
    osc.onended = () => {
      osc.disconnect();
      gn.disconnect();
    };
    osc.start(now);
    osc.stop(now + 0.105);
  }

  public dispose(): void {
    this.enabled = false;
    if (this.suspendTimer !== null) {
      window.clearTimeout(this.suspendTimer);
      this.suspendTimer = null;
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.onVisibilityChange);
    }
    const ctxRef = this.ctx;
    const oscRef = this.wingOsc;
    const lfoRef = this.wingLfo;
    const gainRef = this.wingGain;
    this.wingOsc = null;
    this.wingLfo = null;
    this.wingGain = null;
    this.ctx = null;

    if (!ctxRef) return;
    try {
      const now = ctxRef.currentTime;
      const fadeS = 0.025;
      if (gainRef && ctxRef.state === 'running') {
        const curVal = Number.isFinite(gainRef.gain.value) ? gainRef.gain.value : 0;
        gainRef.gain.cancelScheduledValues(now);
        gainRef.gain.setValueAtTime(curVal, now);
        gainRef.gain.linearRampToValueAtTime(0.0, now + fadeS);
        oscRef?.stop(now + fadeS + 0.005);
        lfoRef?.stop(now + fadeS + 0.005);
        window.setTimeout(() => {
          void ctxRef.close().catch(() => {});
        }, 40);
      } else {
        oscRef?.stop();
        lfoRef?.stop();
        void ctxRef.close().catch(() => {});
      }
    } catch {
      // Ignore already closed context
    }
  }
}
