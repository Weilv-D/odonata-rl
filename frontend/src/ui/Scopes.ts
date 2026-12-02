import type { SimFrame, UVLMSweepPoint } from '../types';

export interface ScopeVisibility {
  force: boolean;
  residual: boolean;
  rc: boolean;
  uvlm: boolean;
}

const RES_LABELS = ['Δf', 'ΔΦ', 'θFL', 'θFR', 'θHL', 'θHR', 'AbP', 'AbY'] as const;
const RC_NAMES = ['CH1 ROL', 'CH2 PIT', 'CH3 THR', 'CH4 YAW', 'CH5 MOD', 'CH6 αRL', 'CH7 ΔΦ ', 'CH8 ARM'] as const;
const DEFAULT_RC_PWM = [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1500];

/** Precision flat-surface telemetry oscilloscopes with ring buffers, visibility gating & cached contexts. */
export class ScopesRenderer {
  private readonly forceCanvas: HTMLCanvasElement;
  private readonly resCanvas: HTMLCanvasElement;
  private readonly rcCanvas: HTMLCanvasElement;
  private readonly uvlmCanvas: HTMLCanvasElement;
  private readonly forceCtx: CanvasRenderingContext2D | null;
  private readonly resCtx: CanvasRenderingContext2D | null;
  private readonly rcCtx: CanvasRenderingContext2D | null;
  private readonly uvlmCtx: CanvasRenderingContext2D | null;

  private readonly maxLen = 280;
  private readonly histTotal: Float32Array;
  private readonly histFore: Float32Array;
  private readonly histHind: Float32Array;
  private readonly histRecoil: Float32Array;
  private ringHead = 0;
  private ringCount = 0;

  // Scratch replay buffers (zero per-frame allocations)
  private readonly repTotal: Float32Array;
  private readonly repFore: Float32Array;
  private readonly repHind: Float32Array;
  private readonly repRecoil: Float32Array;

  // Cached canvas DPR, offscreen static backdrops & UVLM bounds
  private dpr = 1;
  private forceBgCv: HTMLCanvasElement | null = null;
  private forceBgKey = '';
  private resBgCv: HTMLCanvasElement | null = null;
  private resBgKey = '';
  private rcBgCv: HTMLCanvasElement | null = null;
  private rcBgKey = '';
  private cachedUvlmRef: UVLMSweepPoint[] | null = null;
  private uvlmLMin = 0;
  private uvlmLMax = 3;
  private uvlmRMax = 1;
  private lastUvlmDPhi = -999;

  private lastFrame: SimFrame | null = null;
  private lastPushedSimT = Number.NaN;
  private pendingDraw = false;
  private lastAuxSig = '';
  private lastUvlm: UVLMSweepPoint[] | null = null;
  private lastReplaySlice: SimFrame[] | null = null;
  private lastVis: ScopeVisibility = { force: true, residual: false, rc: false, uvlm: false };
  private resizeObserver: ResizeObserver | null = null;
  private dprMediaQuery: MediaQueryList | null = null;
  private disposed = false;
  private readonly onDprChange = () => {
    this.rebindDprWatcher();
    if (this.resize() && this.lastFrame) {
      this.lastUvlmDPhi = -999;
      this.redrawCurrent(this.lastFrame, this.lastUvlm, this.lastReplaySlice, this.lastVis);
    }
  };

  constructor(
    forceCanvas: HTMLCanvasElement,
    resCanvas: HTMLCanvasElement,
    rcCanvas: HTMLCanvasElement,
    uvlmCanvas: HTMLCanvasElement,
  ) {
    this.forceCanvas = forceCanvas;
    this.resCanvas = resCanvas;
    this.rcCanvas = rcCanvas;
    this.uvlmCanvas = uvlmCanvas;
    this.forceCtx = forceCanvas.getContext('2d');
    this.resCtx = resCanvas.getContext('2d');
    this.rcCtx = rcCanvas.getContext('2d');
    this.uvlmCtx = uvlmCanvas.getContext('2d');

    this.histTotal = new Float32Array(this.maxLen);
    this.histFore = new Float32Array(this.maxLen);
    this.histHind = new Float32Array(this.maxLen);
    this.histRecoil = new Float32Array(this.maxLen);
    this.repTotal = new Float32Array(this.maxLen);
    this.repFore = new Float32Array(this.maxLen);
    this.repHind = new Float32Array(this.maxLen);
    this.repRecoil = new Float32Array(this.maxLen);

    this.resize();
    this.rebindDprWatcher();

    // Invalidate cached offscreen backdrops once WebFonts finish loading
    if (typeof document !== 'undefined' && document.fonts?.ready) {
      void document.fonts.ready.then(() => {
        if (this.disposed) return;
        this.forceBgKey = '';
        this.resBgKey = '';
        this.rcBgKey = '';
        this.lastUvlmDPhi = -999;
        if (this.lastFrame) {
          this.redrawCurrent(this.lastFrame, this.lastUvlm, this.lastReplaySlice, this.lastVis);
        }
      });
    }

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (this.resize() && this.lastFrame) {
          this.lastUvlmDPhi = -999;
          this.redrawCurrent(this.lastFrame, this.lastUvlm, this.lastReplaySlice, this.lastVis);
        }
      });
      for (const cv of [this.forceCanvas, this.resCanvas, this.rcCanvas, this.uvlmCanvas]) {
        if (cv.parentElement) this.resizeObserver.observe(cv.parentElement);
      }
    }
  }

  private rebindDprWatcher(): void {
    if (this.dprMediaQuery) {
      this.dprMediaQuery.removeEventListener('change', this.onDprChange);
      this.dprMediaQuery = null;
    }
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      const dpr = window.devicePixelRatio || 1;
      const mq = window.matchMedia(`(resolution: ${dpr}dppx)`);
      mq.addEventListener('change', this.onDprChange);
      this.dprMediaQuery = mq;
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    if (this.dprMediaQuery) {
      this.dprMediaQuery.removeEventListener('change', this.onDprChange);
      this.dprMediaQuery = null;
    }
    this.forceBgCv = null;
    this.resBgCv = null;
    this.rcBgCv = null;
  }

  /** Batched DOM read-then-write resize (zero interleaved layout reflows). Returns true if any backing store changed. */
  public resize(): boolean {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const canvases = [this.forceCanvas, this.resCanvas, this.rcCanvas, this.uvlmCanvas];
    const rects = canvases.map((cv) => cv.getBoundingClientRect());
    let changed = dpr !== this.dpr;
    this.dpr = dpr;
    for (let i = 0; i < canvases.length; i++) {
      const r = rects[i];
      if (r.width > 0 && r.height > 0) {
        const nw = Math.round(r.width * dpr);
        const nh = Math.round(r.height * dpr);
        if (canvases[i].width !== nw || canvases[i].height !== nh) {
          canvases[i].width = nw;
          canvases[i].height = nh;
          changed = true;
        }
      }
    }
    if (changed) {
      this.forceBgKey = '';
      this.resBgKey = '';
      this.rcBgKey = '';
    }
    return changed;
  }

  /** Push live force telemetry into the ring buffer without redrawing (keeps 100% waveform fidelity at 30 Hz draw rate). */
  public pushSampleOnly(frame: SimFrame): boolean {
    const simAdvanced = frame.t !== this.lastPushedSimT;
    if (simAdvanced || this.ringCount === 0) {
      this.lastPushedSimT = frame.t;
      this.histTotal[this.ringHead] = frame.telemetry.lift_total_N;
      this.histFore[this.ringHead] = frame.telemetry.lift_fore_N;
      this.histHind[this.ringHead] = frame.telemetry.lift_hind_N;
      this.histRecoil[this.ringHead] = frame.physics?.recoil_y_N ?? 0;
      this.ringHead = (this.ringHead + 1) % this.maxLen;
      if (this.ringCount < this.maxLen) this.ringCount += 1;
      this.pendingDraw = true;
      return true;
    }
    return false;
  }

  private ensureForceBackdrop(w: number, h: number, dpr: number): HTMLCanvasElement | null {
    const key = `${w}x${h}@${dpr}`;
    if (this.forceBgCv && this.forceBgKey === key) return this.forceBgCv;
    if (typeof document === 'undefined') return null;
    const bg = this.forceBgCv ?? document.createElement('canvas');
    bg.width = w;
    bg.height = h;
    const ctx = bg.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);

    const padL = 32 * dpr;
    const padR = 10 * dpr;
    const padT = 10 * dpr;
    const padB = 22 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = -1.2;
    const yMax = 5.0;
    const invSpan = 1 / (yMax - yMin);
    const mapY = (v: number) => padT + ph * (1 - Math.max(0, Math.min(1, (v - yMin) * invSpan)));

    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.lineWidth = 1 * dpr;
    ctx.font = `500 ${9.5 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#9aa8ba';
    ctx.textAlign = 'right';
    for (const v of [0, 2, 4]) {
      const yy = mapY(v);
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(w - padR, yy);
      ctx.stroke();
      ctx.fillText(`${v}N`, padL - 5 * dpr, yy + 3.2 * dpr);
    }

    ctx.font = `600 ${9.2 * dpr}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'left';
    ctx.fillStyle = '#f5a623'; ctx.fillText('●总升力', padL + pw * 0.00, h - 6 * dpr);
    ctx.fillStyle = '#38bdf8'; ctx.fillText('●前翼', padL + pw * 0.30, h - 6 * dpr);
    ctx.fillStyle = '#34d399'; ctx.fillText('●后翼', padL + pw * 0.54, h - 6 * dpr);
    ctx.fillStyle = '#a78bfa'; ctx.fillText('●反冲', padL + pw * 0.77, h - 6 * dpr);

    this.forceBgCv = bg;
    this.forceBgKey = key;
    return bg;
  }

  private ensureResBackdrop(w: number, h: number, dpr: number): HTMLCanvasElement | null {
    const key = `${w}x${h}@${dpr}`;
    if (this.resBgCv && this.resBgKey === key) return this.resBgCv;
    if (typeof document === 'undefined') return null;
    const bg = this.resBgCv ?? document.createElement('canvas');
    bg.width = w;
    bg.height = h;
    const ctx = bg.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);

    const padL = 8 * dpr;
    const padR = 8 * dpr;
    const padT = 12 * dpr;
    const padB = 20 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const midY = padT + ph * 0.5;

    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(padL, midY);
    ctx.lineTo(w - padR, midY);
    ctx.stroke();

    const step = pw / 8;
    ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.fillStyle = '#9aa8ba';
    for (let i = 0; i < 8; i++) {
      const cx = padL + i * step + step * 0.5;
      ctx.fillText(RES_LABELS[i], cx, h - 5 * dpr);
    }

    this.resBgCv = bg;
    this.resBgKey = key;
    return bg;
  }

  private ensureRcBackdrop(w: number, h: number, dpr: number): HTMLCanvasElement | null {
    const key = `${w}x${h}@${dpr}`;
    if (this.rcBgCv && this.rcBgKey === key) return this.rcBgCv;
    if (typeof document === 'undefined') return null;
    const bg = this.rcBgCv ?? document.createElement('canvas');
    bg.width = w;
    bg.height = h;
    const ctx = bg.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);

    const padL = 56 * dpr;
    const padR = 42 * dpr;
    const padT = 5 * dpr;
    const padB = 5 * dpr;
    const rowH = (h - padT - padB) / 8;
    const barW = Math.max(10 * dpr, w - padL - padR);
    const barH = Math.max(2 * dpr, rowH - 7 * dpr);
    const barPadY = Math.max(1 * dpr, (rowH - barH) * 0.5);

    for (let i = 0; i < 8; i++) {
      const y = padT + i * rowH;
      ctx.fillStyle = 'rgba(255,255,255,0.07)';
      ctx.fillRect(padL, y + barPadY, barW, barH);
      ctx.fillStyle = 'rgba(255,255,255,0.24)';
      ctx.fillRect(padL + barW * 0.5, y + 2 * dpr, 1 * dpr, Math.max(2 * dpr, rowH - 4 * dpr));
    }

    this.rcBgCv = bg;
    this.rcBgKey = key;
    return bg;
  }

  public clearHistory(): void {
    this.ringHead = 0;
    this.ringCount = 0;
    this.lastPushedSimT = Number.NaN;
    this.pendingDraw = true;
    this.lastAuxSig = '';
    this.lastUvlmDPhi = -999;
  }

  private computeAuxSig(frame: SimFrame, uvlmCruise: UVLMSweepPoint[] | null): string {
    const pwm = frame.rc?.pwm ?? DEFAULT_RC_PWM;
    const res = frame.res_action;
    const dphiR = Math.round(frame.dphi_actual_deg * 2);
    return `${frame.alpha_rl.toFixed(2)}|${frame.rc?.failsafe ? 1 : 0}|${pwm[0]},${pwm[1]},${pwm[2]},${pwm[3]},${pwm[4]},${pwm[5]},${pwm[6]},${pwm[7]}|${res[0]?.toFixed(2)},${res[1]?.toFixed(2)},${res[2]?.toFixed(2)},${res[6]?.toFixed(2)}|${dphiR}|${uvlmCruise?.length ?? 0}`;
  }

  public pushAndDraw(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null = null,
    vis: ScopeVisibility = this.lastVis,
  ): void {
    const prevFrame = this.lastFrame;
    const visChanged =
      vis.force !== this.lastVis.force
      || vis.residual !== this.lastVis.residual
      || vis.rc !== this.lastVis.rc
      || vis.uvlm !== this.lastVis.uvlm;
    this.lastFrame = frame;
    this.lastUvlm = uvlmCruise;
    this.lastReplaySlice = replaySlice;
    this.lastVis = vis;

    // Push live force sample ONLY when simulation time actually advances (never wash out waveform while paused!)
    const simAdvanced = replaySlice === null ? this.pushSampleOnly(frame) : true;
    const auxSig = this.computeAuxSig(frame, uvlmCruise);
    const auxChanged = auxSig !== this.lastAuxSig;

    // F-P1-01: Flush any pending undrawn sample (from staggered 30 Hz pushSampleOnly) AND paused parameter/RC edits!
    if (
      !simAdvanced
      && !this.pendingDraw
      && !visChanged
      && !auxChanged
      && replaySlice === null
      && prevFrame !== null
      && !frame.running
    ) {
      return;
    }

    if (
      (vis.force && this.forceCanvas.width === 0)
      || (vis.residual && this.resCanvas.width === 0)
      || (vis.rc && this.rcCanvas.width === 0)
      || (vis.uvlm && this.uvlmCanvas.width === 0)
    ) {
      if (this.resize()) {
        // F-P2-02: Reset UVLM cache whenever zero-size resize restores backing store
        this.lastUvlmDPhi = -999;
      }
    }

    this.lastAuxSig = auxSig;
    this.drawVisible(frame, uvlmCruise, replaySlice, vis);
  }

  public redrawCurrent(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null = null,
    vis: ScopeVisibility = this.lastVis,
  ): void {
    this.lastFrame = frame;
    this.lastUvlm = uvlmCruise;
    this.lastReplaySlice = replaySlice;
    this.lastVis = vis;
    this.lastAuxSig = this.computeAuxSig(frame, uvlmCruise);
    this.lastUvlmDPhi = -999;
    this.drawVisible(frame, uvlmCruise, replaySlice, vis);
  }

  private drawVisible(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null,
    vis: ScopeVisibility,
  ): void {
    this.pendingDraw = false;
    if (vis.force) {
      if (replaySlice !== null) {
        const n = Math.min(this.maxLen, replaySlice.length);
        const start = replaySlice.length - n;
        for (let i = 0; i < n; i++) {
          const s = replaySlice[start + i];
          this.repTotal[i] = s.telemetry.lift_total_N;
          this.repFore[i] = s.telemetry.lift_fore_N;
          this.repHind[i] = s.telemetry.lift_hind_N;
          this.repRecoil[i] = s.physics?.recoil_y_N ?? 0;
        }
        this.drawForceScope(frame.telemetry.weight_N, this.repTotal, this.repFore, this.repHind, this.repRecoil, n, 0);
      } else {
        const start = this.ringCount < this.maxLen ? 0 : this.ringHead;
        this.drawForceScope(
          frame.telemetry.weight_N,
          this.histTotal,
          this.histFore,
          this.histHind,
          this.histRecoil,
          this.ringCount,
          start,
        );
      }
    }
    if (vis.residual) {
      this.drawResidualScope(frame.res_action, frame.alpha_rl);
    }
    if (vis.rc) {
      this.drawRCScope(frame.rc?.pwm ?? DEFAULT_RC_PWM, frame.rc?.failsafe ?? false);
    }
    if (vis.uvlm) {
      const dphiRounded = Math.round(frame.dphi_actual_deg * 2) * 0.5;
      if (uvlmCruise !== this.cachedUvlmRef || dphiRounded !== this.lastUvlmDPhi) {
        this.lastUvlmDPhi = dphiRounded;
        this.drawUVLMScope(uvlmCruise, frame.dphi_actual_deg);
      }
    }
  }

  private drawForceScope(
    weightN: number,
    sTotal: Float32Array,
    sFore: Float32Array,
    sHind: Float32Array,
    sRecoil: Float32Array,
    count: number,
    startIdx: number,
  ): void {
    const ctx = this.forceCtx;
    if (!ctx) return;
    const w = this.forceCanvas.width;
    const h = this.forceCanvas.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    ctx.clearRect(0, 0, w, h);

    const padL = 32 * dpr;
    const padR = 10 * dpr;
    const padT = 10 * dpr;
    const padB = 22 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = -1.2;
    const yMax = 5.0;
    const invSpan = 1 / (yMax - yMin);
    const mapY = (v: number) => padT + ph * (1 - Math.max(0, Math.min(1, (v - yMin) * invSpan)));

    // Blit cached static gridlines, axis ticks & legend in 1 drawImage call
    const bg = this.ensureForceBackdrop(w, h, dpr);
    if (bg) {
      ctx.drawImage(bg, 0, 0);
    }

    // Weight reference line (1.96 N)
    const wy = mapY(weightN);
    ctx.save();
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    ctx.strokeStyle = 'rgba(245, 166, 35, 0.58)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(padL, wy);
    ctx.lineTo(w - padR, wy);
    ctx.stroke();
    ctx.restore();

    const denom = this.maxLen - 1;
    const drawSeries = (arr: Float32Array, color: string, lw: number) => {
      if (count < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw * dpr;
      ctx.beginPath();
      for (let i = 0; i < count; i++) {
        const idx = (startIdx + i) % this.maxLen;
        const x = padL + (i / denom) * pw;
        const y = mapY(arr[idx]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawSeries(sRecoil, 'rgba(167, 139, 250, 0.78)', 1.15);
    drawSeries(sFore, 'rgba(56, 189, 248, 0.88)', 1.35);
    drawSeries(sHind, 'rgba(52, 211, 153, 0.88)', 1.35);
    drawSeries(sTotal, '#f5a623', 2.1);
  }

  private drawResidualScope(resAction: number[], alphaRl: number): void {
    const ctx = this.resCtx;
    if (!ctx) return;
    const w = this.resCanvas.width;
    const h = this.resCanvas.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    ctx.clearRect(0, 0, w, h);

    const padL = 8 * dpr;
    const padR = 8 * dpr;
    const padT = 12 * dpr;
    const padB = 20 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const midY = padT + ph * 0.5;

    const bg = this.ensureResBackdrop(w, h, dpr);
    if (bg) {
      ctx.drawImage(bg, 0, 0);
    }

    const step = pw / 8;
    const barW = Math.max(8 * dpr, step * 0.54);
    for (let i = 0; i < 8; i++) {
      const val = (resAction[i] ?? 0) * alphaRl;
      const cx = padL + i * step + step * 0.5;
      const bh = Math.max(-1, Math.min(1, val)) * (ph * 0.44);
      ctx.fillStyle = val >= 0 ? '#34d399' : '#f5a623';
      ctx.fillRect(cx - barW * 0.5, bh >= 0 ? midY - bh : midY, barW, Math.max(1.2 * dpr, Math.abs(bh)));
    }

    if (alphaRl <= 0.01) {
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
      ctx.font = `500 ${9.5 * dpr}px "Inter", "Noto Sans SC", sans-serif`;
      ctx.fillText('经典底座模式（Δu_RL = 0）', w * 0.5, padT + ph * 0.25);
    }
  }

  private drawRCScope(pwms: number[], failsafe: boolean): void {
    const ctx = this.rcCtx;
    if (!ctx) return;
    const w = this.rcCanvas.width;
    const h = this.rcCanvas.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    ctx.clearRect(0, 0, w, h);

    const bg = this.ensureRcBackdrop(w, h, dpr);
    if (bg) {
      ctx.drawImage(bg, 0, 0);
    }

    const padL = 56 * dpr;
    const padR = 42 * dpr;
    const padT = 5 * dpr;
    const padB = 5 * dpr;
    const rowH = (h - padT - padB) / 8;
    const barW = Math.max(10 * dpr, w - padL - padR);
    const barH = Math.max(2 * dpr, rowH - 7 * dpr);
    const barPadY = Math.max(1 * dpr, (rowH - barH) * 0.5);

    ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
    for (let i = 0; i < 8; i++) {
      const val = pwms[i] ?? 1500;
      const norm = Math.max(0, Math.min(1, (val - 1000) / 1000));
      const y = padT + i * rowH;

      ctx.fillStyle = failsafe ? '#f87171' : '#9aa8ba';
      ctx.textAlign = 'left';
      ctx.fillText(RC_NAMES[i], 4 * dpr, y + rowH * 0.72);

      ctx.fillStyle = failsafe ? '#ef4444' : (i < 4 ? '#38bdf8' : '#34d399');
      ctx.fillRect(padL, y + barPadY, barW * norm, barH);

      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = 'right';
      ctx.fillText(`${val}`, w - 4 * dpr, y + rowH * 0.72);
    }
  }

  private drawUVLMScope(cruise: UVLMSweepPoint[] | null, currentDPhi: number): void {
    const ctx = this.uvlmCtx;
    if (!ctx) return;
    const w = this.uvlmCanvas.width;
    const h = this.uvlmCanvas.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    ctx.clearRect(0, 0, w, h);

    const padL = 30 * dpr;
    const padR = 10 * dpr;
    const padT = 10 * dpr;
    const padB = 22 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    if (!cruise || cruise.length === 0) {
      ctx.fillStyle = '#9aa8ba';
      ctx.font = `500 ${10 * dpr}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.fillText('等待 UVLM 标定曲线...', w * 0.5, h * 0.5);
      return;
    }

    if (cruise !== this.cachedUvlmRef) {
      this.cachedUvlmRef = cruise;
      let lMin = Infinity;
      let lMax = -Infinity;
      let rMax = 1.0;
      for (let i = 0; i < cruise.length; i++) {
        const pt = cruise[i];
        if (pt.mean_lift_total < lMin) lMin = pt.mean_lift_total;
        if (pt.mean_lift_total > lMax) lMax = pt.mean_lift_total;
        if (pt.lift_ripple_rms > rMax) rMax = pt.lift_ripple_rms;
      }
      this.uvlmLMin = lMin - 0.15;
      this.uvlmLMax = lMax + 0.15;
      this.uvlmRMax = rMax;
    }

    const mapX = (deg: number) => padL + (deg / 180) * pw;
    const lSpan = Math.max(0.2, this.uvlmLMax - this.uvlmLMin);

    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1 * dpr;
    ctx.font = `500 ${8.4 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#8d9cb0';
    for (const deg of [0, 90, 180]) {
      const xx = mapX(deg);
      ctx.beginPath();
      ctx.moveTo(xx, padT);
      ctx.lineTo(xx, h - padB);
      ctx.stroke();
      ctx.textAlign = deg === 0 ? 'left' : (deg === 180 ? 'right' : 'center');
      ctx.fillText(`${deg}°`, xx, padT + 8 * dpr);
    }

    // Y-axis lift scale ticks (N)
    ctx.font = `500 ${8.8 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#8d9cb0';
    ctx.textAlign = 'right';
    ctx.fillText(`${this.uvlmLMax.toFixed(1)}N`, padL - 3 * dpr, padT + 7 * dpr);
    ctx.fillText(`${this.uvlmLMin.toFixed(1)}N`, padL - 3 * dpr, h - padB);

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.82)';
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    for (let i = 0; i < cruise.length; i++) {
      const p = cruise[i];
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - p.lift_ripple_rms / (this.uvlmRMax * 1.1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.1 * dpr;
    ctx.beginPath();
    for (let i = 0; i < cruise.length; i++) {
      const p = cruise[i];
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - (p.mean_lift_total - this.uvlmLMin) / lSpan);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const curX = mapX(Math.max(0, Math.min(180, currentDPhi)));
    ctx.strokeStyle = '#f5a623';
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, h - padB);
    ctx.stroke();

    ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#34d399'; ctx.textAlign = 'left'; ctx.fillText('升力 L', padL + 2 * dpr, h - 6 * dpr);
    ctx.fillStyle = '#38bdf8'; ctx.fillText('脉动', padL + pw * 0.36, h - 6 * dpr);
    ctx.fillStyle = '#f5a623'; ctx.textAlign = 'right'; ctx.fillText(`ΔΦ ${Math.round(currentDPhi)}°`, w - padR, h - 6 * dpr);
  }
}
