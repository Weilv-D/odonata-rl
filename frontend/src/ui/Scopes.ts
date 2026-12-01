import type { SimFrame, UVLMSweepPoint } from '../types';

/** Precision flat-surface telemetry oscilloscopes with ResizeObserver & crisp readable typography. */
export class ScopesRenderer {
  private forceCanvas: HTMLCanvasElement;
  private resCanvas: HTMLCanvasElement;
  private rcCanvas: HTMLCanvasElement;
  private uvlmCanvas: HTMLCanvasElement;

  private histTotal: number[] = [];
  private histFore: number[] = [];
  private histHind: number[] = [];
  private histRecoil: number[] = [];
  private readonly maxLen = 140;

  private lastFrame: SimFrame | null = null;
  private lastUvlm: UVLMSweepPoint[] | null = null;
  private lastReplaySlice: SimFrame[] | null = null;
  private resizeObserver: ResizeObserver | null = null;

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
    this.resize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        this.resize();
        if (this.lastFrame) {
          this.redrawCurrent(this.lastFrame, this.lastUvlm, this.lastReplaySlice);
        }
      });
      for (const cv of [this.forceCanvas, this.resCanvas, this.rcCanvas, this.uvlmCanvas]) {
        if (cv.parentElement) this.resizeObserver.observe(cv.parentElement);
      }
    }
  }

  public dispose(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
  }

  public resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const cv of [this.forceCanvas, this.resCanvas, this.rcCanvas, this.uvlmCanvas]) {
      const r = cv.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        const nw = Math.round(r.width * dpr);
        const nh = Math.round(r.height * dpr);
        if (cv.width !== nw || cv.height !== nh) {
          cv.width = nw;
          cv.height = nh;
        }
      }
    }
  }

  public clearHistory(): void {
    this.histTotal = [];
    this.histFore = [];
    this.histHind = [];
    this.histRecoil = [];
  }

  public pushAndDraw(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null = null,
  ): void {
    this.lastFrame = frame;
    this.lastUvlm = uvlmCruise;
    this.lastReplaySlice = replaySlice;

    if (replaySlice !== null) {
      const slice = replaySlice.slice(-this.maxLen);
      this.drawForceScope(
        frame.telemetry.weight_N,
        slice.map((s) => s.telemetry.lift_total_N),
        slice.map((s) => s.telemetry.lift_fore_N),
        slice.map((s) => s.telemetry.lift_hind_N),
        slice.map((s) => s.physics?.recoil_y_N ?? 0),
      );
    } else {
      this.histTotal.push(frame.telemetry.lift_total_N);
      this.histFore.push(frame.telemetry.lift_fore_N);
      this.histHind.push(frame.telemetry.lift_hind_N);
      this.histRecoil.push(frame.physics?.recoil_y_N ?? 0);
      if (this.histTotal.length > this.maxLen) {
        this.histTotal.shift();
        this.histFore.shift();
        this.histHind.shift();
        this.histRecoil.shift();
      }
      this.drawForceScope(frame.telemetry.weight_N, this.histTotal, this.histFore, this.histHind, this.histRecoil);
    }
    this.drawResidualScope(frame.res_action, frame.alpha_rl);
    this.drawRCScope(frame.rc?.pwm ?? [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1500], frame.rc?.failsafe ?? false);
    this.drawUVLMScope(uvlmCruise, frame.dphi_actual_deg);
  }

  public redrawCurrent(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null = null,
  ): void {
    this.lastFrame = frame;
    this.lastUvlm = uvlmCruise;
    this.lastReplaySlice = replaySlice;
    if (replaySlice !== null) {
      this.pushAndDraw(frame, uvlmCruise, replaySlice);
      return;
    }
    this.drawForceScope(frame.telemetry.weight_N, this.histTotal, this.histFore, this.histHind, this.histRecoil);
    this.drawResidualScope(frame.res_action, frame.alpha_rl);
    this.drawRCScope(frame.rc?.pwm ?? [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1500], frame.rc?.failsafe ?? false);
    this.drawUVLMScope(uvlmCruise, frame.dphi_actual_deg);
  }

  private drawForceScope(
    weightN: number,
    sTotal: number[],
    sFore: number[],
    sHind: number[],
    sRecoil: number[],
  ): void {
    const ctx = this.forceCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.forceCanvas.width;
    const h = this.forceCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const padL = 32 * dpr;
    const padR = 10 * dpr;
    const padT = 10 * dpr;
    const padB = 22 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = -1.2;
    const yMax = 5.0;
    const mapY = (v: number) => padT + ph * (1 - Math.max(0, Math.min(1, (v - yMin) / (yMax - yMin))));

    // Horizontal reference gridlines
    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.lineWidth = 1 * dpr;
    ctx.font = `500 ${9.5 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#8b99ab';
    ctx.textAlign = 'right';
    for (const v of [0, 2, 4]) {
      const yy = mapY(v);
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(w - padR, yy);
      ctx.stroke();
      ctx.fillText(`${v}N`, padL - 5 * dpr, yy + 3.2 * dpr);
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

    const drawSeries = (arr: number[], color: string, lw: number) => {
      if (arr.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw * dpr;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = padL + (i / (this.maxLen - 1)) * pw;
        const y = mapY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawSeries(sRecoil, 'rgba(167, 139, 250, 0.78)', 1.15);
    drawSeries(sFore, 'rgba(56, 189, 248, 0.88)', 1.35);
    drawSeries(sHind, 'rgba(52, 211, 153, 0.88)', 1.35);
    drawSeries(sTotal, '#f5a623', 2.1);

    ctx.font = `600 ${9.2 * dpr}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'left';
    ctx.fillStyle = '#f5a623'; ctx.fillText('●总升力', padL + pw * 0.00, h - 6 * dpr);
    ctx.fillStyle = '#38bdf8'; ctx.fillText('●前翼', padL + pw * 0.30, h - 6 * dpr);
    ctx.fillStyle = '#34d399'; ctx.fillText('●后翼', padL + pw * 0.54, h - 6 * dpr);
    ctx.fillStyle = '#a78bfa'; ctx.fillText('●反冲', padL + pw * 0.77, h - 6 * dpr);
  }

  private drawResidualScope(resAction: number[], alphaRl: number): void {
    const ctx = this.resCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.resCanvas.width;
    const h = this.resCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const labels = ['Δf', 'ΔΦ', 'θFL', 'θFR', 'θHL', 'θHR', 'AbP', 'AbY'];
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
    const barW = Math.max(8 * dpr, step * 0.54);
    for (let i = 0; i < 8; i++) {
      const val = (resAction[i] ?? 0) * alphaRl;
      const cx = padL + i * step + step * 0.5;
      const bh = Math.max(-1, Math.min(1, val)) * (ph * 0.44);
      ctx.fillStyle = val >= 0 ? '#34d399' : '#f5a623';
      ctx.fillRect(cx - barW * 0.5, bh >= 0 ? midY - bh : midY, barW, Math.max(1.2 * dpr, Math.abs(bh)));

      ctx.fillStyle = '#9aa8ba';
      ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.fillText(labels[i], cx, h - 5 * dpr);
    }

    if (alphaRl <= 0.01) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
      ctx.font = `500 ${9.5 * dpr}px "Inter", "Noto Sans SC", sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillText('经典底座模式（Δu_RL = 0）', w * 0.5, padT + ph * 0.25);
    }
  }

  private drawRCScope(pwms: number[], failsafe: boolean): void {
    const ctx = this.rcCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.rcCanvas.width;
    const h = this.rcCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const names = ['CH1 ROL', 'CH2 PIT', 'CH3 THR', 'CH4 YAW', 'CH5 MOD', 'CH6 αRL', 'CH7 ΔΦ ', 'CH8 ARM'];
    const padL = 56 * dpr;
    const padR = 42 * dpr;
    const padT = 5 * dpr;
    const padB = 5 * dpr;
    const rowH = (h - padT - padB) / 8;
    const barW = w - padL - padR;

    for (let i = 0; i < 8; i++) {
      const val = pwms[i] ?? 1500;
      const norm = Math.max(0, Math.min(1, (val - 1000) / 1000));
      const y = padT + i * rowH;

      ctx.fillStyle = failsafe ? '#f87171' : '#9aa8ba';
      ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'left';
      ctx.fillText(names[i], 4 * dpr, y + rowH * 0.72);

      ctx.fillStyle = 'rgba(255,255,255,0.07)';
      ctx.fillRect(padL, y + 3.5 * dpr, barW, rowH - 7 * dpr);

      ctx.fillStyle = 'rgba(255,255,255,0.24)';
      ctx.fillRect(padL + barW * 0.5, y + 2 * dpr, 1 * dpr, rowH - 4 * dpr);

      ctx.fillStyle = failsafe ? '#ef4444' : (i < 4 ? '#38bdf8' : '#34d399');
      ctx.fillRect(padL, y + 3.5 * dpr, barW * norm, rowH - 7 * dpr);

      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = 'right';
      ctx.fillText(`${val}`, w - 4 * dpr, y + rowH * 0.72);
    }
  }

  private drawUVLMScope(cruise: UVLMSweepPoint[] | null, currentDPhi: number): void {
    const ctx = this.uvlmCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.uvlmCanvas.width;
    const h = this.uvlmCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const padL = 24 * dpr;
    const padR = 10 * dpr;
    const padT = 10 * dpr;
    const padB = 22 * dpr;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    if (!cruise || cruise.length === 0) {
      ctx.fillStyle = '#8b99ab';
      ctx.font = `500 ${10 * dpr}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.fillText('等待 UVLM 标定曲线...', w * 0.5, h * 0.5);
      return;
    }

    const mapX = (deg: number) => padL + (deg / 180) * pw;
    const lVals = cruise.map((c) => c.mean_lift_total);
    const rVals = cruise.map((c) => c.lift_ripple_rms);
    const lMin = Math.min(...lVals) - 0.15;
    const lMax = Math.max(...lVals) + 0.15;
    const rMax = Math.max(...rVals, 1.0);

    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1 * dpr;
    for (const deg of [0, 90, 180]) {
      const xx = mapX(deg);
      ctx.beginPath();
      ctx.moveTo(xx, padT);
      ctx.lineTo(xx, h - padB);
      ctx.stroke();
    }

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.82)';
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    cruise.forEach((p, i) => {
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - p.lift_ripple_rms / (rMax * 1.1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.1 * dpr;
    ctx.beginPath();
    cruise.forEach((p, i) => {
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - (p.mean_lift_total - lMin) / Math.max(0.2, lMax - lMin));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const curX = mapX(Math.max(0, Math.min(180, currentDPhi)));
    ctx.strokeStyle = '#f5a623';
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, h - padB);
    ctx.stroke();

    ctx.font = `600 ${9.0 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#34d399'; ctx.textAlign = 'left'; ctx.fillText('升力 L(ΔΦ)', padL + 2 * dpr, h - 6 * dpr);
    ctx.fillStyle = '#38bdf8'; ctx.fillText('脉动 RMS', padL + 78 * dpr, h - 6 * dpr);
    ctx.fillStyle = '#f5a623'; ctx.textAlign = 'right'; ctx.fillText(`当前 ${Math.round(currentDPhi)}°`, w - padR, h - 6 * dpr);
  }
}
