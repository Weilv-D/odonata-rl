import type { SimFrame } from '../types';

/** Aviation Artificial Horizon (Attitude Indicator) + Interactive Top-Down Minimap Radar. */
export class HudOverlay {
  private horizonCv: HTMLCanvasElement;
  private radarCv: HTMLCanvasElement;
  private refPath: [number, number, number][] = [];
  private ghostPts: [number, number, number][] = [];
  private livePts: [number, number, number][] = [];
  private radarRangeM = 12.0;

  public getWaypointAltM: () => number = () => 2.2;
  public onRadarWaypointClick?: (pos: [number, number, number], append: boolean) => void;

  constructor(horizonCv: HTMLCanvasElement, radarCv: HTMLCanvasElement) {
    this.horizonCv = horizonCv;
    this.radarCv = radarCv;
    this.resize();

    this.radarCv.addEventListener('click', (ev) => {
      if (!this.onRadarWaypointClick) return;
      const r = this.radarCv.getBoundingClientRect();
      const pxScale = (Math.min(r.width, r.height) * 0.44) / this.radarRangeM;
      if (pxScale <= 1e-4) return;
      const worldX = -(ev.clientX - r.left - r.width * 0.5) / pxScale;
      const worldZ = -(ev.clientY - r.top - r.height * 0.5) / pxScale;
      this.onRadarWaypointClick(
        [
          Math.max(-18, Math.min(18, Math.round(worldX * 10) / 10)),
          Math.max(0.6, Math.min(8.5, Math.round(this.getWaypointAltM() * 10) / 10)),
          Math.max(-18, Math.min(18, Math.round(worldZ * 10) / 10)),
        ],
        ev.shiftKey,
      );
    });
  }

  public resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const cv of [this.horizonCv, this.radarCv]) {
      const r = cv.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        cv.width = Math.round(r.width * dpr);
        cv.height = Math.round(r.height * dpr);
      }
    }
  }

  public setReferencePath(pts: [number, number, number][]): void {
    this.refPath = pts;
  }

  public setGhostPoints(pts: [number, number, number][] | null): void {
    this.ghostPts = pts ?? [];
  }

  public draw(frame: SimFrame, liveTrail: [number, number, number][]): void {
    this.livePts = liveTrail;
    this.drawHorizon(frame);
    this.drawRadar(frame);
  }

  private drawHorizon(f: SimFrame): void {
    const ctx = this.horizonCv.getContext('2d');
    if (!ctx) return;
    const w = this.horizonCv.width;
    const h = this.horizonCv.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cx = w * 0.5;
    const cy = h * 0.5;
    const rad = Math.min(w, h) * 0.41;
    ctx.clearRect(0, 0, w, h);

    const [pitchDeg, rollDeg, yawDeg] = f.euler_deg;
    const rollRad = (rollDeg * Math.PI) / 180;
    const pitchPx = (pitchDeg / 45) * rad * 0.85;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.clip();

    ctx.translate(cx, cy);
    ctx.rotate(-rollRad);
    ctx.translate(0, pitchPx);

    ctx.fillStyle = '#153447';
    ctx.fillRect(-rad * 2, -rad * 2.5, rad * 4, rad * 2.5);
    ctx.fillStyle = '#36271a';
    ctx.fillRect(-rad * 2, 0, rad * 4, rad * 2.5);

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath();
    ctx.moveTo(-rad, 0);
    ctx.lineTo(rad, 0);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(226, 232, 240, 0.58)';
    ctx.lineWidth = 1.0 * dpr;
    ctx.font = `500 ${7.2 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = 'rgba(226, 232, 240, 0.72)';
    for (const deg of [-30, -15, 15, 30, 45]) {
      const yy = -(deg / 45) * rad * 0.85;
      const bw = deg % 30 === 0 ? rad * 0.34 : rad * 0.18;
      ctx.beginPath();
      ctx.moveTo(-bw, yy);
      ctx.lineTo(bw, yy);
      ctx.stroke();
      ctx.textAlign = 'left';
      ctx.fillText(`${deg}`, bw + 3 * dpr, yy + 2.5 * dpr);
    }
    ctx.restore();

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = '#f5a623';
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath();
    ctx.moveTo(cx - 14 * dpr, cy);
    ctx.lineTo(cx - 4 * dpr, cy);
    ctx.lineTo(cx, cy + 3.5 * dpr);
    ctx.lineTo(cx + 4 * dpr, cy);
    ctx.lineTo(cx + 14 * dpr, cy);
    ctx.stroke();

    ctx.font = `600 ${8 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'left';
    ctx.fillText(`${f.telemetry.airspeed_mps.toFixed(1)}m/s`, 5 * dpr, 11 * dpr);
    ctx.textAlign = 'right';
    ctx.fillText(`${f.pos[1].toFixed(2)}m`, w - 5 * dpr, 11 * dpr);
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'center';
    const hdg = ((Math.round(-yawDeg) % 360) + 360) % 360;
    ctx.fillText(`HDG ${String(hdg).padStart(3, '0')}°`, cx, h - 4 * dpr);
  }

  private drawRadar(f: SimFrame): void {
    const ctx = this.radarCv.getContext('2d');
    if (!ctx) return;
    const w = this.radarCv.width;
    const h = this.radarCv.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cx = w * 0.5;
    const cy = h * 0.5;
    const scale = (Math.min(w, h) * 0.44) / this.radarRangeM;
    const mx = (wx: number) => cx - wx * scale;
    const my = (wz: number) => cy - wz * scale;

    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    for (const r of [4, 8, 12]) {
      ctx.beginPath();
      ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(cx, 6 * dpr);
    ctx.lineTo(cx, h - 6 * dpr);
    ctx.moveTo(6 * dpr, cy);
    ctx.lineTo(w - 6 * dpr, cy);
    ctx.stroke();

    if (f.physics?.thermal_on) {
      const [tx, tz] = f.physics.thermal_center;
      ctx.fillStyle = 'rgba(245, 166, 35, 0.14)';
      ctx.strokeStyle = 'rgba(245, 166, 35, 0.52)';
      ctx.beginPath();
      ctx.arc(mx(tx), my(tz), f.physics.thermal_radius * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    if (this.refPath.length >= 2) {
      ctx.save();
      ctx.setLineDash([3 * dpr, 2 * dpr]);
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.45)';
      ctx.lineWidth = 1.1 * dpr;
      ctx.beginPath();
      this.refPath.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
      ctx.restore();
    }

    if (this.ghostPts.length >= 2) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.72)';
      ctx.lineWidth = 1.3 * dpr;
      ctx.beginPath();
      this.ghostPts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
    }

    if (this.livePts.length >= 2) {
      ctx.strokeStyle = 'rgba(245, 166, 35, 0.85)';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      this.livePts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
    }

    // Active target waypoint marker
    if (f.control_mode !== 'manual') {
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 1.4 * dpr;
      ctx.beginPath();
      ctx.arc(mx(f.target_pos[0]), my(f.target_pos[2]), 4 * dpr, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Craft heading icon
    const dx = mx(f.pos[0]);
    const dy = my(f.pos[2]);
    const yawRad = (f.euler_deg[2] * Math.PI) / 180;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-yawRad);
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.moveTo(0, -6 * dpr);
    ctx.lineTo(3.8 * dpr, 4.5 * dpr);
    ctx.lineTo(-3.8 * dpr, 4.5 * dpr);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    ctx.font = `600 ${7.2 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#6c7788';
    ctx.textAlign = 'center';
    ctx.fillText('N +Z', cx, 10 * dpr);
    ctx.fillText('点击设航点', cx, h - 4 * dpr);
  }
}
