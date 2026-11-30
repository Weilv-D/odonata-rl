import type { SimFrame, UVLMSweepPoint } from '../types';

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
  }

  public resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const cv of [this.forceCanvas, this.resCanvas, this.rcCanvas, this.uvlmCanvas]) {
      const r = cv.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        cv.width = Math.round(r.width * dpr);
        cv.height = Math.round(r.height * dpr);
      }
    }
  }

  public clearHistory() {
    this.histTotal = [];
    this.histFore = [];
    this.histHind = [];
    this.histRecoil = [];
  }

  public pushAndDraw(
    frame: SimFrame,
    uvlmCruise: UVLMSweepPoint[] | null,
    replaySlice: SimFrame[] | null = null,
  ) {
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
  ) {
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
  ) {
    const ctx = this.forceCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.forceCanvas.width, h = this.forceCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const padL = 28 * dpr, padR = 8 * dpr, padT = 8 * dpr, padB = 16 * dpr;
    const pw = w - padL - padR, ph = h - padT - padB;
    const yMin = -1.5, yMax = 5.2;
    const mapY = (v: number) => padT + ph * (1 - Math.max(0, Math.min(1, (v - yMin) / (yMax - yMin))));

    ctx.strokeStyle = 'rgba(47,230,139,0.14)';
    ctx.lineWidth = 1;
    for (const v of [0, 1, 2, 3, 4]) {
      const yy = mapY(v);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillStyle = 'rgba(47,230,139,0.55)';
      ctx.font = `${8 * dpr}px "JetBrains Mono"`;
      ctx.textAlign = 'right';
      ctx.fillText(`${v}N`, padL - 3 * dpr, yy + 3 * dpr);
    }

    // Weight reference line
    const wy = mapY(weightN);
    ctx.save();
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    ctx.strokeStyle = 'rgba(255,157,28,0.8)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath(); ctx.moveTo(padL, wy); ctx.lineTo(w - padR, wy); ctx.stroke();
    ctx.restore();

    const drawSeries = (arr: number[], color: string, lw: number) => {
      if (arr.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw * dpr;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = padL + (i / (this.maxLen - 1)) * pw;
        const y = mapY(arr[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawSeries(sRecoil, 'rgba(192,132,252,0.8)', 1.1);
    drawSeries(sFore, '#38c9e8', 1.3);
    drawSeries(sHind, '#2fe68b', 1.3);
    drawSeries(sTotal, '#ff9d1c', 2.0);

    ctx.font = `${7.8 * dpr}px "JetBrains Mono"`;
    ctx.textAlign = 'left';
    ctx.fillStyle = '#ff9d1c'; ctx.fillText('TOT', padL + 2 * dpr, h - 4 * dpr);
    ctx.fillStyle = '#38c9e8'; ctx.fillText('FORE', padL + 32 * dpr, h - 4 * dpr);
    ctx.fillStyle = '#2fe68b'; ctx.fillText('HIND', padL + 68 * dpr, h - 4 * dpr);
    ctx.fillStyle = '#c084fc'; ctx.fillText('RECOIL', padL + 104 * dpr, h - 4 * dpr);
  }

  private drawResidualScope(resAction: number[], alphaRl: number) {
    const ctx = this.resCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.resCanvas.width, h = this.resCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const labels = ['Δf', 'ΔΦ', 'θFL', 'θFR', 'θHL', 'θHR', 'AbP', 'AbY'];
    const padL = 8 * dpr, padR = 8 * dpr, padT = 8 * dpr, padB = 18 * dpr;
    const pw = w - padL - padR, ph = h - padT - padB;
    const midY = padT + ph * 0.5;

    ctx.strokeStyle = 'rgba(56,201,232,0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(w - padR, midY); ctx.stroke();

    const step = pw / 8;
    const barW = step * 0.56;
    for (let i = 0; i < 8; i++) {
      const val = (resAction[i] ?? 0) * alphaRl;
      const cx = padL + i * step + step * 0.5;
      const bh = Math.max(-1, Math.min(1, val)) * (ph * 0.44);
      ctx.fillStyle = val >= 0 ? '#2fe68b' : '#ff9d1c';
      ctx.fillRect(cx - barW * 0.5, bh >= 0 ? midY - bh : midY, barW, Math.abs(bh));

      ctx.fillStyle = '#9aa6b4';
      ctx.font = `${7.8 * dpr}px "JetBrains Mono"`;
      ctx.textAlign = 'center';
      ctx.fillText(labels[i], cx, h - 4 * dpr);
    }
  }

  private drawRCScope(pwms: number[], failsafe: boolean) {
    const ctx = this.rcCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.rcCanvas.width, h = this.rcCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const names = ['1:ROL', '2:PIT', '3:THR', '4:YAW', '5:MOD', '6:αRL', '7:ΔΦ ', '8:ARM'];
    const padL = 38 * dpr, padR = 34 * dpr, padT = 4 * dpr, padB = 4 * dpr;
    const rowH = (h - padT - padB) / 8;
    const barW = w - padL - padR;

    for (let i = 0; i < 8; i++) {
      const val = pwms[i] ?? 1500;
      const norm = Math.max(0, Math.min(1, (val - 1000) / 1000));
      const y = padT + i * rowH;

      ctx.fillStyle = failsafe ? '#ff5c52' : '#9aa6b4';
      ctx.font = `${7.5 * dpr}px "JetBrains Mono"`;
      ctx.textAlign = 'left';
      ctx.fillText(names[i], 3 * dpr, y + rowH * 0.72);

      // Bar background
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      ctx.fillRect(padL, y + 2 * dpr, barW, rowH - 4 * dpr);

      // Center tick
      ctx.fillStyle = 'rgba(255,255,255,0.22)';
      ctx.fillRect(padL + barW * 0.5, y + 1 * dpr, 1, rowH - 2 * dpr);

      // Value fill
      ctx.fillStyle = failsafe ? '#ff3b30' : (i < 4 ? '#38c9e8' : '#2fe68b');
      ctx.fillRect(padL, y + 2 * dpr, barW * norm, rowH - 4 * dpr);

      ctx.fillStyle = '#dce3ec';
      ctx.textAlign = 'right';
      ctx.fillText(`${val}`, w - 3 * dpr, y + rowH * 0.72);
    }
  }

  private drawUVLMScope(cruise: UVLMSweepPoint[] | null, currentDPhi: number) {
    const ctx = this.uvlmCanvas.getContext('2d');
    if (!ctx) return;
    const w = this.uvlmCanvas.width, h = this.uvlmCanvas.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.clearRect(0, 0, w, h);

    const padL = 28 * dpr, padR = 10 * dpr, padT = 8 * dpr, padB = 18 * dpr;
    const pw = w - padL - padR, ph = h - padT - padB;

    if (!cruise || cruise.length === 0) {
      ctx.fillStyle = 'rgba(47,230,139,0.5)';
      ctx.font = `${9 * dpr}px "JetBrains Mono"`;
      ctx.fillText('LOADING UVLM CURVE...', padL, h * 0.5);
      return;
    }
    const mapX = (deg: number) => padL + (deg / 180) * pw;
    const lVals = cruise.map((c) => c.mean_lift_total);
    const rVals = cruise.map((c) => c.lift_ripple_rms);
    const lMin = Math.min(...lVals) - 0.15, lMax = Math.max(...lVals) + 0.15;
    const rMax = Math.max(...rVals, 1.0);

    ctx.strokeStyle = '#38c9e8';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    cruise.forEach((p, i) => {
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - p.lift_ripple_rms / (rMax * 1.1));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.strokeStyle = '#2fe68b';
    ctx.lineWidth = 2.0 * dpr;
    ctx.beginPath();
    cruise.forEach((p, i) => {
      const x = mapX(p.dphi_deg);
      const y = padT + ph * (1 - (p.mean_lift_total - lMin) / Math.max(0.2, lMax - lMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const curX = mapX(Math.max(0, Math.min(180, currentDPhi)));
    ctx.strokeStyle = '#ff9d1c';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, h - padB); ctx.stroke();

    ctx.font = `${7.8 * dpr}px "JetBrains Mono"`;
    ctx.fillStyle = '#2fe68b'; ctx.textAlign = 'left'; ctx.fillText('LIFT(ΔΦ)', padL + 2 * dpr, h - 4 * dpr);
    ctx.fillStyle = '#38c9e8'; ctx.fillText('RIPPLE', padL + 60 * dpr, h - 4 * dpr);
    ctx.fillStyle = '#ff9d1c'; ctx.textAlign = 'right'; ctx.fillText(`NOW:${Math.round(currentDPhi)}°`, w - padR, h - 4 * dpr);
  }
}
