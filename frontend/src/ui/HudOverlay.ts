import type { SimFrame } from '../types';
import type { TrailFlatView } from '../scene/DragonflyScene';

const RADAR_RANGES_M = [8, 12, 18] as const;

/**
 * High-contrast Aviation Primary Flight Display (Artificial Horizon) +
 * Interactive Tactical Top-Down Minimap Radar with cached contexts/gradients,
 * rAF-throttled hover crosshair, wheel/button range zoom, and leak-free dispose.
 */
export class HudOverlay {
  private readonly horizonCv: HTMLCanvasElement;
  private readonly radarCv: HTMLCanvasElement;
  private readonly horizonCtx: CanvasRenderingContext2D | null;
  private readonly radarCtx: CanvasRenderingContext2D | null;
  private dpr = 1;

  // Cached gradients, monospace glyph widths & offscreen static backdrops rebuilt only on resize/range/font/DPR change
  private skyGrad: CanvasGradient | null = null;
  private gndGrad: CanvasGradient | null = null;
  private horizonBezelCv: HTMLCanvasElement | null = null;
  private horizonBezelKey = '';
  private radarBgCv: HTMLCanvasElement | null = null;
  private radarBgKey = '';
  private lastHorizonRad = 0;
  private monoCharKey = '';
  private monoCharW = 6;
  private footerCharKey = '';
  private footerCharW = 5.5;
  private dprMediaQuery: MediaQueryList | null = null;
  private disposed = false;

  private refPath: [number, number, number][] = [];
  private ghostPts: [number, number, number][] = [];
  private livePts: [number, number, number][] = [];
  private liveTrailFlat: TrailFlatView | null = null;
  private radarRangeIdx = 1; // 12m default
  private lastFrame: SimFrame | null = null;
  private resizeObserver: ResizeObserver | null = null;

  // Interactive hover & click ping feedback on radar (rAF-throttled)
  private hoverWorld: [number, number] | null = null;
  private clickPing: { wx: number; wz: number; startedAt: number } | null = null;
  private hoverRafId: number | null = null;
  private pingRafId: number | null = null;
  private pendingMoveClient: { x: number; y: number } | null = null;

  public allowRadarClick = true;
  public requireShiftForRadarClick = false;
  public waypointBounds: { xz: [number, number]; y: [number, number] } = { xz: [-20, 20], y: [0.5, 9.0] };
  public getWaypointAltM: () => number = () => 2.2;
  public onRadarWaypointClick?: (pos: [number, number, number], append: boolean) => void;
  public onRadarRangeChange?: (rangeM: number) => void;

  // Bound DOM listeners for leak-free dispose()
  private readonly handlePointerMove: (ev: PointerEvent) => void;
  private readonly handlePointerLeave: () => void;
  private readonly handleWheel: (ev: WheelEvent) => void;
  private readonly handleClick: (ev: MouseEvent) => void;
  private readonly handleDprChange = () => {
    this.rebindDprWatcher();
    if (this.resize() && this.lastFrame) {
      this.draw(this.lastFrame, this.liveTrailFlat ?? this.livePts);
    }
  };

  constructor(horizonCv: HTMLCanvasElement, radarCv: HTMLCanvasElement) {
    this.horizonCv = horizonCv;
    this.radarCv = radarCv;
    this.horizonCtx = horizonCv.getContext('2d');
    this.radarCtx = radarCv.getContext('2d');
    this.resize();
    this.rebindDprWatcher();

    // Invalidate cached offscreen backdrops & monospace width metrics once WebFonts finish loading
    if (typeof document !== 'undefined' && document.fonts?.ready) {
      void document.fonts.ready.then(() => {
        if (this.disposed) return;
        this.horizonBezelKey = '';
        this.radarBgKey = '';
        this.monoCharKey = '';
        this.footerCharKey = '';
        if (this.lastFrame) {
          this.draw(this.lastFrame, this.liveTrailFlat ?? this.livePts);
        }
      });
    }

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (this.resize() && this.lastFrame) {
          this.draw(this.lastFrame, this.liveTrailFlat ?? this.livePts);
        }
      });
      if (this.horizonCv.parentElement) this.resizeObserver.observe(this.horizonCv.parentElement);
      if (this.radarCv.parentElement) this.resizeObserver.observe(this.radarCv.parentElement);
    }

    this.handlePointerMove = (ev: PointerEvent) => {
      this.pendingMoveClient = { x: ev.clientX, y: ev.clientY };
      if (this.hoverRafId !== null) return;
      this.hoverRafId = requestAnimationFrame(() => {
        this.hoverRafId = null;
        if (!this.pendingMoveClient) return;
        this.hoverWorld = this.clientToWorld(this.pendingMoveClient.x, this.pendingMoveClient.y);
        this.pendingMoveClient = null;
        if (this.lastFrame) this.drawRadar(this.lastFrame);
      });
    };

    this.handlePointerLeave = () => {
      this.pendingMoveClient = null;
      if (this.hoverWorld) {
        this.hoverWorld = null;
        if (this.lastFrame) this.drawRadar(this.lastFrame);
      }
    };

    this.handleWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      const dir = ev.deltaY > 0 ? 1 : -1;
      const nextIdx = Math.max(0, Math.min(RADAR_RANGES_M.length - 1, this.radarRangeIdx + dir));
      if (nextIdx !== this.radarRangeIdx) {
        this.radarRangeIdx = nextIdx;
        this.onRadarRangeChange?.(this.radarRangeM);
        if (this.lastFrame) this.drawRadar(this.lastFrame);
      }
    };

    this.handleClick = (ev: MouseEvent) => {
      if (!this.allowRadarClick || !this.onRadarWaypointClick) return;
      // F-P2-04: In autonomous modes require Shift+Click (matching 3D ground click & help modal)
      if (this.requireShiftForRadarClick && !ev.shiftKey) return;
      const world = this.clientToWorld(ev.clientX, ev.clientY);
      if (!world) return;
      const [xzLo, xzHi] = this.waypointBounds.xz;
      const [yLo, yHi] = this.waypointBounds.y;
      const wx = Math.max(xzLo, Math.min(xzHi, Math.round(world[0] * 10) / 10));
      const wz = Math.max(xzLo, Math.min(xzHi, Math.round(world[1] * 10) / 10));
      const wy = Math.max(yLo, Math.min(yHi, Math.round(this.getWaypointAltM() * 10) / 10));
      this.clickPing = { wx, wz, startedAt: performance.now() };
      const forceAppend = !this.requireShiftForRadarClick && ev.shiftKey;
      this.onRadarWaypointClick([wx, wy, wz], forceAppend);
      this.pumpClickPing();
    };

    this.radarCv.addEventListener('pointermove', this.handlePointerMove);
    this.radarCv.addEventListener('pointerleave', this.handlePointerLeave);
    this.radarCv.addEventListener('wheel', this.handleWheel, { passive: false });
    this.radarCv.addEventListener('click', this.handleClick);
  }

  public cancelAnimations(): void {
    if (this.hoverRafId !== null) {
      cancelAnimationFrame(this.hoverRafId);
      this.hoverRafId = null;
    }
    if (this.pingRafId !== null) {
      cancelAnimationFrame(this.pingRafId);
      this.pingRafId = null;
    }
    this.clickPing = null;
  }

  private pumpClickPing(): void {
    // When live telemetry is running, draw() already refreshes at 60Hz; only pump standalone rAF when paused!
    if (this.lastFrame?.running || this.pingRafId !== null) return;
    const step = () => {
      this.pingRafId = null;
      if (!this.clickPing || !this.lastFrame || this.lastFrame.running) return;
      this.drawRadar(this.lastFrame);
      if (this.clickPing) {
        this.pingRafId = requestAnimationFrame(step);
      }
    };
    this.pingRafId = requestAnimationFrame(step);
  }

  public get radarRangeM(): number {
    return RADAR_RANGES_M[this.radarRangeIdx];
  }

  public cycleRadarRange(): number {
    this.radarRangeIdx = (this.radarRangeIdx + 1) % RADAR_RANGES_M.length;
    const rng = this.radarRangeM;
    this.onRadarRangeChange?.(rng);
    if (this.lastFrame) this.drawRadar(this.lastFrame);
    return rng;
  }

  private clientToWorld(clientX: number, clientY: number): [number, number] | null {
    const r = this.radarCv.getBoundingClientRect();
    const pxScale = (Math.min(r.width, r.height) * 0.41) / this.radarRangeM;
    if (pxScale <= 1e-4) return null;
    const worldX = -(clientX - r.left - r.width * 0.5) / pxScale;
    const worldZ = -(clientY - r.top - r.height * 0.52) / pxScale;
    return [worldX, worldZ];
  }

  private rebindDprWatcher(): void {
    if (this.dprMediaQuery) {
      this.dprMediaQuery.removeEventListener('change', this.handleDprChange);
      this.dprMediaQuery = null;
    }
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      const dpr = window.devicePixelRatio || 1;
      const mq = window.matchMedia(`(resolution: ${dpr}dppx)`);
      mq.addEventListener('change', this.handleDprChange);
      this.dprMediaQuery = mq;
    }
  }

  public dispose(): void {
    this.disposed = true;
    if (this.hoverRafId !== null) cancelAnimationFrame(this.hoverRafId);
    if (this.pingRafId !== null) cancelAnimationFrame(this.pingRafId);
    this.hoverRafId = null;
    this.pingRafId = null;
    this.radarCv.removeEventListener('pointermove', this.handlePointerMove);
    this.radarCv.removeEventListener('pointerleave', this.handlePointerLeave);
    this.radarCv.removeEventListener('wheel', this.handleWheel);
    this.radarCv.removeEventListener('click', this.handleClick);
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    if (this.dprMediaQuery) {
      this.dprMediaQuery.removeEventListener('change', this.handleDprChange);
      this.dprMediaQuery = null;
    }
    this.horizonBezelCv = null;
    this.radarBgCv = null;
    this.skyGrad = null;
    this.gndGrad = null;
  }

  /** Batched read-then-write resize. Returns true if dimensions or DPR changed. */
  public resize(): boolean {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r1 = this.horizonCv.getBoundingClientRect();
    const r2 = this.radarCv.getBoundingClientRect();
    let changed = dpr !== this.dpr;
    this.dpr = dpr;

    for (const [cv, r] of [[this.horizonCv, r1], [this.radarCv, r2]] as const) {
      if (r.width > 0 && r.height > 0) {
        const nw = Math.round(r.width * dpr);
        const nh = Math.round(r.height * dpr);
        if (cv.width !== nw || cv.height !== nh) {
          cv.width = nw;
          cv.height = nh;
          changed = true;
        }
      }
    }
    if (changed) {
      this.lastHorizonRad = 0;
      this.horizonBezelKey = '';
      this.radarBgKey = '';
      this.monoCharKey = '';
      this.footerCharKey = '';
    }
    return changed;
  }

  public setReferencePath(pts: [number, number, number][]): void {
    this.refPath = pts;
  }

  public setGhostPoints(pts: [number, number, number][] | null): void {
    this.ghostPts = pts ?? [];
  }

  public draw(frame: SimFrame, liveTrail?: TrailFlatView | [number, number, number][]): void {
    this.lastFrame = frame;
    if (liveTrail !== undefined) {
      if (Array.isArray(liveTrail)) {
        this.livePts = liveTrail;
        this.liveTrailFlat = null;
      } else {
        this.liveTrailFlat = liveTrail;
      }
    }
    this.drawHorizon(frame);
    this.drawRadar(frame);
  }

  private ensureHorizonBezel(w: number, h: number, dpr: number, rad: number): HTMLCanvasElement | null {
    const key = `${w}x${h}@${dpr}`;
    if (this.horizonBezelCv && this.horizonBezelKey === key) return this.horizonBezelCv;
    if (typeof document === 'undefined') return null;
    const cv = this.horizonBezelCv ?? document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.5;
    const arcR = rad - 2 * dpr;

    // Bank angle arc & static ticks (-60..+60 deg)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.36)';
    ctx.lineWidth = 1.1 * dpr;
    ctx.beginPath();
    ctx.arc(0, 0, arcR, -Math.PI * 0.5 - Math.PI / 3, -Math.PI * 0.5 + Math.PI / 3);
    ctx.stroke();

    for (const bDeg of [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]) {
      const a = -Math.PI * 0.5 + (bDeg * Math.PI) / 180;
      const len = (bDeg === 0 || Math.abs(bDeg) === 30 || Math.abs(bDeg) === 60) ? 6.5 * dpr : 4 * dpr;
      ctx.strokeStyle = bDeg === 0 ? '#f5a623' : 'rgba(226, 232, 240, 0.58)';
      ctx.lineWidth = (bDeg === 0 ? 1.8 : 1.1) * dpr;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * arcR, Math.sin(a) * arcR);
      ctx.lineTo(Math.cos(a) * (arcR - len), Math.sin(a) * (arcR - len));
      ctx.stroke();
    }
    ctx.restore();

    // Outer Machined Bezel Ring
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.stroke();

    // Fixed Aircraft Reticle (Center Wings + Bore Sight)
    ctx.save();
    ctx.strokeStyle = '#f5a623';
    ctx.lineWidth = 2.4 * dpr;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx - 22 * dpr, cy);
    ctx.lineTo(cx - 7 * dpr, cy);
    ctx.lineTo(cx - 7 * dpr, cy + 5 * dpr);
    ctx.moveTo(cx + 22 * dpr, cy);
    ctx.lineTo(cx + 7 * dpr, cy);
    ctx.lineTo(cx + 7 * dpr, cy + 5 * dpr);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = '#f5a623';
    ctx.beginPath();
    ctx.arc(cx, cy, 2.2 * dpr, 0, Math.PI * 2);
    ctx.fill();

    this.horizonBezelCv = cv;
    this.horizonBezelKey = key;
    return cv;
  }

  private ensureRadarBackdrop(w: number, h: number, dpr: number, rangeM: number, fs: number): HTMLCanvasElement | null {
    const key = `${w}x${h}@${dpr}:${rangeM}`;
    if (this.radarBgCv && this.radarBgKey === key) return this.radarBgCv;
    if (typeof document === 'undefined') return null;
    const cv = this.radarBgCv ?? document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext('2d');
    if (!ctx) return null;

    const minDim = Math.min(w, h);
    const cx = w * 0.5;
    const cy = h * 0.52;
    const scale = (minDim * 0.41) / rangeM;

    ctx.clearRect(0, 0, w, h);
    const bg = ctx.createRadialGradient(cx, cy, 4 * dpr, cx, cy, minDim * 0.48);
    bg.addColorStop(0, 'rgba(14, 34, 48, 0.48)');
    bg.addColorStop(1, 'rgba(6, 10, 15, 0.92)');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Concentric range rings with legible distance labels
    const ringSteps = rangeM === 8 ? [2, 4, 6, 8] : (rangeM === 12 ? [4, 8, 12] : [6, 12, 18]);
    ctx.font = `500 ${fs * 0.82}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'left';
    for (const r of ringSteps) {
      ctx.strokeStyle = r === rangeM ? 'rgba(56, 189, 248, 0.26)' : 'rgba(255, 255, 255, 0.09)';
      ctx.lineWidth = (r === rangeM ? 1.2 : 1.0) * dpr;
      ctx.beginPath();
      ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = 'rgba(176, 194, 214, 0.78)';
      ctx.fillText(`${r}m`, cx + 3 * dpr, cy - r * scale + 9 * dpr);
    }

    // Cardinal crosshairs (N +Z and +X labels are drawn AFTER trails in drawRadar so tracks never cover them)
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(cx, 18 * dpr);
    ctx.lineTo(cx, h - 18 * dpr);
    ctx.moveTo(10 * dpr, cy);
    ctx.lineTo(w - 10 * dpr, cy);
    ctx.stroke();

    this.radarBgCv = cv;
    this.radarBgKey = key;
    return cv;
  }

  private drawPill(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number,
    fill: string,
    stroke?: string,
  ): void {
    ctx.beginPath();
    if (typeof ctx.roundRect === 'function') {
      ctx.roundRect(x, y, w, h, r);
    } else {
      ctx.rect(x, y, w, h);
    }
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }

  private drawHorizon(f: SimFrame): void {
    const ctx = this.horizonCtx;
    if (!ctx) return;
    const w = this.horizonCv.width;
    const h = this.horizonCv.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    const minDim = Math.min(w, h);
    const cx = w * 0.5;
    const cy = h * 0.5;
    const rad = minDim * 0.405;
    const fs = Math.max(9.2, Math.min(11.5, (minDim / dpr) * 0.056)) * dpr;

    if (rad !== this.lastHorizonRad || !this.skyGrad || !this.gndGrad) {
      this.lastHorizonRad = rad;
      const sg = ctx.createLinearGradient(0, -rad * 2.2, 0, 0);
      sg.addColorStop(0, '#0c2336');
      sg.addColorStop(0.65, '#133a54');
      sg.addColorStop(1, '#1b506e');
      this.skyGrad = sg;

      const gg = ctx.createLinearGradient(0, 0, 0, rad * 2.2);
      gg.addColorStop(0, '#46311e');
      gg.addColorStop(0.55, '#2b1e13');
      gg.addColorStop(1, '#19110a');
      this.gndGrad = gg;
    }

    ctx.clearRect(0, 0, w, h);

    const [pitchDeg, rollDeg, yawDeg] = f.euler_deg;
    const rollRad = (rollDeg * Math.PI) / 180;
    const pitchClamped = Math.max(-55, Math.min(55, pitchDeg));
    const pitchPx = (pitchClamped / 42) * rad * 0.88;

    // 1) Clipped Artificial Horizon Sphere
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.clip();

    ctx.translate(cx, cy);
    ctx.rotate(-rollRad);
    ctx.translate(0, pitchPx);

    ctx.fillStyle = this.skyGrad;
    ctx.fillRect(-rad * 2.4, -rad * 2.8, rad * 4.8, rad * 2.8);

    ctx.fillStyle = this.gndGrad;
    ctx.fillRect(-rad * 2.4, 0, rad * 4.8, rad * 2.8);

    // Horizon line
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath();
    ctx.moveTo(-rad * 1.4, 0);
    ctx.lineTo(rad * 1.4, 0);
    ctx.stroke();

    // Pitch ladder ticks (-30..+40 every 10 deg)
    ctx.font = `600 ${fs * 0.82}px "JetBrains Mono", monospace`;
    ctx.fillStyle = 'rgba(237, 242, 247, 0.88)';
    for (const deg of [-30, -20, -10, 10, 20, 30, 40]) {
      const yy = -(deg / 42) * rad * 0.88;
      const major = deg % 20 === 0;
      const bw = major ? rad * 0.34 : rad * 0.18;
      ctx.strokeStyle = deg < 0 ? 'rgba(245, 166, 35, 0.72)' : 'rgba(226, 232, 240, 0.72)';
      ctx.lineWidth = (major ? 1.4 : 1.0) * dpr;
      ctx.beginPath();
      ctx.moveTo(-bw, yy);
      ctx.lineTo(bw, yy);
      if (major) {
        const tickDir = deg > 0 ? 4 * dpr : -4 * dpr;
        ctx.moveTo(-bw, yy);
        ctx.lineTo(-bw, yy + tickDir);
        ctx.moveTo(bw, yy);
        ctx.lineTo(bw, yy + tickDir);
      }
      ctx.stroke();
      if (major) {
        ctx.textAlign = 'left';
        ctx.fillText(`${Math.abs(deg)}`, bw + 3.5 * dpr, yy + 3 * dpr);
        ctx.textAlign = 'right';
        ctx.fillText(`${Math.abs(deg)}`, -bw - 3.5 * dpr, yy + 3 * dpr);
      }
    }
    ctx.restore();

    // 2) Blit cached static bank arc, bezel ring & fixed aircraft reticle in 1 drawImage call
    const bezel = this.ensureHorizonBezel(w, h, dpr, rad);
    if (bezel) {
      ctx.drawImage(bezel, 0, 0);
    }

    // Live roll pointer triangle
    const arcR = rad - 2 * dpr;
    const ptrAngle = -Math.PI * 0.5 - Math.max(-65, Math.min(65, rollDeg)) * (Math.PI / 180);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(ptrAngle + Math.PI * 0.5);
    ctx.fillStyle = Math.abs(rollDeg) > 38 ? '#ef4444' : '#38bdf8';
    ctx.beginPath();
    ctx.moveTo(0, -(arcR - 2 * dpr));
    ctx.lineTo(-4.2 * dpr, -(arcR - 9 * dpr));
    ctx.lineTo(4.2 * dpr, -(arcR - 9 * dpr));
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // 5) Crisp Digital Telemetry Corner Boxes (cached monospace glyph width — zero per-frame measureText!)
    const pad = 5 * dpr;
    const pillH = fs * 1.55;
    const pillFont = `600 ${fs * 0.88}px "JetBrains Mono", monospace`;
    ctx.font = pillFont;
    if (this.monoCharKey !== pillFont) {
      this.monoCharKey = pillFont;
      const m = ctx.measureText('0000000000').width;
      this.monoCharW = (Number.isFinite(m) && m > 0) ? m * 0.1 : fs * 0.54;
    }
    const cw = this.monoCharW;

    // Top-left: Airspeed (IAS with m/s unit)
    const iasTxt = `IAS ${f.telemetry.airspeed_mps.toFixed(1)}m/s`;
    const iasW = iasTxt.length * cw + 9 * dpr;
    ctx.lineWidth = 1 * dpr;
    this.drawPill(ctx, pad, pad, iasW, pillH, 4 * dpr, 'rgba(7, 11, 17, 0.86)', 'rgba(56, 189, 248, 0.34)');
    ctx.fillStyle = '#e2edf7';
    ctx.textAlign = 'left';
    ctx.fillText(iasTxt, pad + 4.5 * dpr, pad + pillH * 0.72);

    // Top-right: Altitude (ALT) + vertical velocity sign
    const vy = f.vel[1] ?? 0;
    const vyArrow = vy > 0.15 ? '↑' : (vy < -0.15 ? '↓' : '');
    const altTxt = `ALT ${f.pos[1].toFixed(2)}m${vyArrow}`;
    const altW = altTxt.length * cw + 9 * dpr;
    this.drawPill(ctx, w - pad - altW, pad, altW, pillH, 4 * dpr, 'rgba(7, 11, 17, 0.86)', 'rgba(52, 211, 153, 0.34)');
    ctx.fillStyle = '#d1fae5';
    ctx.textAlign = 'right';
    ctx.fillText(altTxt, w - pad - 4.5 * dpr, pad + pillH * 0.72);

    // Bottom-left: Pitch numeric
    const pTxt = `P ${pitchDeg >= 0 ? '+' : ''}${pitchDeg.toFixed(0)}°`;
    const pW = pTxt.length * cw + 8 * dpr;
    this.drawPill(ctx, pad, h - pad - pillH, pW, pillH, 4 * dpr, 'rgba(7, 11, 17, 0.84)', 'rgba(255,255,255,0.14)');
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'left';
    ctx.fillText(pTxt, pad + 4 * dpr, h - pad - pillH * 0.28);

    // Bottom-right: Roll numeric
    const rTxt = `R ${rollDeg >= 0 ? '+' : ''}${rollDeg.toFixed(0)}°`;
    const rW = rTxt.length * cw + 8 * dpr;
    this.drawPill(ctx, w - pad - rW, h - pad - pillH, rW, pillH, 4 * dpr, 'rgba(7, 11, 17, 0.84)', 'rgba(255,255,255,0.14)');
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'right';
    ctx.fillText(rTxt, w - pad - 4 * dpr, h - pad - pillH * 0.28);

    // Bottom-center: Heading pill
    const hdg = ((Math.round(-yawDeg) % 360) + 360) % 360;
    const hdgTxt = `HDG ${String(hdg).padStart(3, '0')}°`;
    const hdgW = hdgTxt.length * cw + 10 * dpr;
    this.drawPill(ctx, cx - hdgW * 0.5, h - pad - pillH, hdgW, pillH, 4 * dpr, 'rgba(11, 26, 40, 0.90)', 'rgba(56, 189, 248, 0.48)');
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'center';
    ctx.fillText(hdgTxt, cx, h - pad - pillH * 0.28);

    // Inline Stall / Glide badge near top of sphere
    const isKill = f.control_mode === 'rc' && f.rc.arm_state === 'kill';
    if (f.telemetry.stall_ratio > 0.22 || (f.glide_flag && !isKill && f.flight_phase === 'FLYING')) {
      const isStall = f.telemetry.stall_ratio > 0.22;
      const bTxt = isStall ? 'STALL' : 'GLIDE';
      const bW = bTxt.length * cw + 12 * dpr;
      this.drawPill(
        ctx,
        cx - bW * 0.5,
        cy - rad * 0.58,
        bW,
        pillH * 0.92,
        3 * dpr,
        isStall ? 'rgba(153, 27, 27, 0.92)' : 'rgba(12, 74, 110, 0.90)',
        isStall ? '#ef4444' : '#38bdf8',
      );
      ctx.fillStyle = isStall ? '#fecaca' : '#bae6fd';
      ctx.textAlign = 'center';
      ctx.fillText(bTxt, cx, cy - rad * 0.58 + pillH * 0.68);
    }
  }

  private drawRadar(f: SimFrame): void {
    const ctx = this.radarCtx;
    if (!ctx) return;
    const w = this.radarCv.width;
    const h = this.radarCv.height;
    if (!w || !h) return;
    const dpr = this.dpr;
    const minDim = Math.min(w, h);
    const cx = w * 0.5;
    const cy = h * 0.52;
    const rangeM = this.radarRangeM;
    const scale = (minDim * 0.41) / rangeM;
    const fs = Math.max(9.0, Math.min(11.0, (minDim / dpr) * 0.052)) * dpr;

    const mx = (wx: number) => cx - wx * scale;
    const my = (wz: number) => cy - wz * scale;

    ctx.clearRect(0, 0, w, h);

    // Blit cached radial gradient, range rings, crosshairs & cardinal labels in 1 drawImage call
    const bg = this.ensureRadarBackdrop(w, h, dpr, rangeM, fs);
    if (bg) {
      ctx.drawImage(bg, 0, 0);
    }

    // Thermal updraft zone
    if (f.physics?.thermal_on) {
      const [tx, tz] = f.physics.thermal_center;
      ctx.fillStyle = 'rgba(245, 166, 35, 0.16)';
      ctx.strokeStyle = 'rgba(245, 166, 35, 0.62)';
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.arc(mx(tx), my(tz), f.physics.thermal_radius * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Reference path
    if (this.refPath.length >= 2) {
      ctx.save();
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.52)';
      ctx.lineWidth = 1.3 * dpr;
      ctx.beginPath();
      for (let i = 0; i < this.refPath.length; i++) {
        const p = this.refPath[i];
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      }
      ctx.stroke();
      ctx.restore();
    }

    // Ghost trail
    if (this.ghostPts.length >= 2) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.75)';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      for (let i = 0; i < this.ghostPts.length; i++) {
        const p = this.ghostPts[i];
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      }
      ctx.stroke();
    }

    // Live flight trail (zero-GC Float32Array fast path; never fall back to stale livePts when liveTrailFlat is active)
    if (this.liveTrailFlat !== null) {
      if (this.liveTrailFlat.count >= 2) {
        const data = this.liveTrailFlat.data;
        const n = this.liveTrailFlat.count;
        ctx.strokeStyle = 'rgba(245, 166, 35, 0.88)';
        ctx.lineWidth = 1.8 * dpr;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const o = i * 3;
          const x = mx(data[o]);
          const y = my(data[o + 2]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    } else if (this.livePts.length >= 2) {
      ctx.strokeStyle = 'rgba(245, 166, 35, 0.88)';
      ctx.lineWidth = 1.8 * dpr;
      ctx.beginPath();
      for (let i = 0; i < this.livePts.length; i++) {
        const p = this.livePts[i];
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      }
      ctx.stroke();
    }

    // Full Waypoint Queue (path + numbered markers) when in Waypoint mode
    const wps = f.session?.waypoints ?? [];
    if (f.control_mode === 'waypoint' && wps.length > 0) {
      if (wps.length >= 2) {
        ctx.save();
        ctx.setLineDash([3 * dpr, 3 * dpr]);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath();
        for (let i = 0; i < wps.length; i++) {
          const p = wps[i];
          if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
          else ctx.lineTo(mx(p[0]), my(p[2]));
        }
        if (f.session.waypoint_patrol) {
          ctx.lineTo(mx(wps[0][0]), my(wps[0][2]));
        }
        ctx.stroke();
        ctx.restore();
      }
      const curIdx = f.session.waypoint_patrol ? (f.session.waypoint_idx % wps.length) : -1;
      ctx.font = `700 ${fs * 0.78}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      for (let idx = 0; idx < wps.length; idx++) {
        const wp = wps[idx];
        const px = mx(wp[0]);
        const py = my(wp[2]);
        const isCur = idx === curIdx;
        ctx.fillStyle = isCur ? '#34d399' : 'rgba(15, 23, 34, 0.92)';
        ctx.strokeStyle = isCur ? '#a7f3d0' : '#38bdf8';
        ctx.lineWidth = 1.4 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, (isCur ? 7.5 : 6.2) * dpr, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = isCur ? '#051510' : '#bae6fd';
        ctx.fillText(`${idx + 1}`, px, py + 2.8 * dpr);
      }
    }

    // Active target waypoint reticle
    if (f.control_mode !== 'manual') {
      const tx = mx(f.target_pos[0]);
      const ty = my(f.target_pos[2]);
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.arc(tx, ty, 6 * dpr, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tx - 9 * dpr, ty);
      ctx.lineTo(tx - 4 * dpr, ty);
      ctx.moveTo(tx + 4 * dpr, ty);
      ctx.lineTo(tx + 9 * dpr, ty);
      ctx.moveTo(tx, ty - 9 * dpr);
      ctx.lineTo(tx, ty - 4 * dpr);
      ctx.moveTo(tx, ty + 4 * dpr);
      ctx.lineTo(tx, ty + 9 * dpr);
      ctx.stroke();
    }

    // Click sonar ping feedback
    if (this.clickPing) {
      const age = (performance.now() - this.clickPing.startedAt) / 700;
      if (age >= 1) {
        this.clickPing = null;
      } else {
        const px = mx(this.clickPing.wx);
        const py = my(this.clickPing.wz);
        ctx.strokeStyle = `rgba(56, 189, 248, ${(1 - age) * 0.9})`;
        ctx.lineWidth = 1.8 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, (4 + age * 20) * dpr, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Velocity vector line from craft
    const dx = mx(f.pos[0]);
    const dy = my(f.pos[2]);
    const vx = f.vel[0] ?? 0;
    const vz = f.vel[2] ?? 0;
    const vHoriz = Math.hypot(vx, vz);
    if (vHoriz > 0.25) {
      const vecLen = Math.min(28 * dpr, vHoriz * scale * 0.85);
      const ux = -vx / vHoriz;
      const uz = -vz / vHoriz;
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.85)';
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.moveTo(dx, dy);
      ctx.lineTo(dx + ux * vecLen, dy + uz * vecLen);
      ctx.stroke();
    }

    // Craft heading triangle icon (larger & crisp)
    const yawRad = (f.euler_deg[2] * Math.PI) / 180;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-yawRad);
    ctx.fillStyle = '#38bdf8';
    ctx.strokeStyle = '#081018';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, -8.5 * dpr);
    ctx.lineTo(5.6 * dpr, 6.2 * dpr);
    ctx.lineTo(0, 3.4 * dpr);
    ctx.lineTo(-5.6 * dpr, 6.2 * dpr);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // Hover cursor crosshair + live world coordinate preview
    if (this.hoverWorld) {
      const hx = mx(this.hoverWorld[0]);
      const hy = my(this.hoverWorld[1]);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.lineWidth = 1 * dpr;
      ctx.setLineDash([2 * dpr, 2 * dpr]);
      ctx.beginPath();
      ctx.moveTo(hx, 0); ctx.lineTo(hx, h);
      ctx.moveTo(0, hy); ctx.lineTo(w, hy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Cardinal labels drawn ON TOP of trails/waypoints so tracks never obscure N +Z / +X (F-P2-05)
    ctx.font = `600 ${fs * 0.86}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    ctx.fillText('N +Z', cx, 13 * dpr);
    ctx.font = `500 ${fs * 0.74}px "JetBrains Mono", monospace`;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.82)';
    ctx.textAlign = 'left';
    ctx.fillText('+X', 4 * dpr, cy - 4 * dpr);

    // Bottom status / hover coordinate bar (cached glyph width — zero per-frame measureText!)
    const pad = 5 * dpr;
    const footerFont = `500 ${fs * 0.74}px "JetBrains Mono", monospace`;
    ctx.font = footerFont;
    if (this.footerCharKey !== footerFont) {
      this.footerCharKey = footerFont;
      const fm = ctx.measureText('0000000000').width;
      this.footerCharW = (Number.isFinite(fm) && fm > 0) ? fm * 0.1 : fs * 0.48;
    }
    const pillH = fs * 1.48;
    const clickHint = this.allowRadarClick
      ? (this.requireShiftForRadarClick ? 'Shift+点击设点' : '点击设点')
      : '监控视图';
    const footerTxt = this.hoverWorld
      ? `(${this.hoverWorld[0].toFixed(1)}, ${this.hoverWorld[1].toFixed(1)}) m · ${clickHint}`
      : `±${rangeM}m · 滚轮缩放 · ${clickHint}`;
    // CJK characters are ~1.7x ASCII monospace width
    let estUnits = 0;
    for (let i = 0; i < footerTxt.length; i++) {
      estUnits += footerTxt.charCodeAt(i) > 255 ? 1.72 : 1.0;
    }
    const fw = Math.min(w - pad * 2, estUnits * this.footerCharW + 12 * dpr);
    this.drawPill(ctx, cx - fw * 0.5, h - pad - pillH, fw, pillH, 4 * dpr, 'rgba(7, 11, 17, 0.88)', 'rgba(255, 255, 255, 0.14)');
    ctx.fillStyle = this.hoverWorld ? '#38bdf8' : '#b2c2d4';
    ctx.textAlign = 'center';
    ctx.fillText(footerTxt, cx, h - pad - pillH * 0.28);
  }
}
