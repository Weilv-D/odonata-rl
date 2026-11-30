import type { SimFrame } from '../types';

/** Aviation Artificial Horizon (Attitude Indicator) + Interactive Top-Down Minimap Radar. */
export class HudOverlay {
  private horizonCv: HTMLCanvasElement;
  private radarCv: HTMLCanvasElement;
  private refPath: [number, number, number][] = [];
  private ghostPts: [number, number, number][] = [];
  private livePts: [number, number, number][] = [];
  private radarRangeM = 12.0;

  public onRadarWaypointClick?: (pos: [number, number, number]) => void;

  constructor(horizonCv: HTMLCanvasElement, radarCv: HTMLCanvasElement) {
    this.horizonCv = horizonCv;
    this.radarCv = radarCv;
    this.resize();

    // Click anywhere on top-down radar to set a Click-to-Fly 3D waypoint!
    this.radarCv.addEventListener('click', (ev) => {
      if (!this.onRadarWaypointClick) return;
      const r = this.radarCv.getBoundingClientRect();
      const pxScale = (Math.min(r.width, r.height) * 0.45) / this.radarRangeM;
      if (pxScale <= 1e-4) return;
      // Match drawRadar(): +Z is Up (-dy), +X (Left) is Left (-dx)
      const worldX = -(ev.clientX - r.left - r.width * 0.5) / pxScale;
      const worldZ = -(ev.clientY - r.top - r.height * 0.5) / pxScale;
      this.onRadarWaypointClick([
        Math.max(-18, Math.min(18, Math.round(worldX * 10) / 10)),
        2.2,
        Math.max(-18, Math.min(18, Math.round(worldZ * 10) / 10)),
      ]);
    });
  }

  public resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const cv of [this.horizonCv, this.radarCv]) {
      const r = cv.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        cv.width = Math.round(r.width * dpr);
        cv.height = Math.round(r.height * dpr);
      }
    }
  }

  public setReferencePath(pts: [number, number, number][]) {
    this.refPath = pts;
  }

  public setGhostPoints(pts: [number, number, number][] | null) {
    this.ghostPts = pts ?? [];
  }

  public draw(frame: SimFrame, liveTrail: [number, number, number][]) {
    this.livePts = liveTrail;
    this.drawHorizon(frame);
    this.drawRadar(frame);
  }

  private drawHorizon(f: SimFrame) {
    const ctx = this.horizonCv.getContext('2d');
    if (!ctx) return;
    const w = this.horizonCv.width, h = this.horizonCv.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cx = w * 0.5, cy = h * 0.5, rad = Math.min(w, h) * 0.44;
    ctx.clearRect(0, 0, w, h);

    const [pitchDeg, rollDeg, yawDeg] = f.euler_deg;
    const rollRad = (rollDeg * Math.PI) / 180;
    const pitchPx = (pitchDeg / 45) * rad * 0.85;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.clip();

    // Rotate sky/ground horizon by roll
    ctx.translate(cx, cy);
    ctx.rotate(-rollRad);
    ctx.translate(0, pitchPx);

    ctx.fillStyle = 'rgba(20, 74, 98, 0.65)';
    ctx.fillRect(-rad * 2, -rad * 2.5, rad * 4, rad * 2.5);
    ctx.fillStyle = 'rgba(72, 46, 22, 0.68)';
    ctx.fillRect(-rad * 2, 0, rad * 4, rad * 2.5);

    // Horizon & Pitch Ladder
    ctx.strokeStyle = '#2fe68b';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath(); ctx.moveTo(-rad, 0); ctx.lineTo(rad, 0); ctx.stroke();

    ctx.strokeStyle = 'rgba(215, 240, 230, 0.72)';
    ctx.lineWidth = 1.0 * dpr;
    ctx.font = `${7.5 * dpr}px "JetBrains Mono"`;
    ctx.fillStyle = 'rgba(215, 240, 230, 0.82)';
    for (const deg of [-30, -15, 15, 30, 45]) {
      const yy = -(deg / 45) * rad * 0.85;
      const bw = deg % 30 === 0 ? rad * 0.36 : rad * 0.2;
      ctx.beginPath(); ctx.moveTo(-bw, yy); ctx.lineTo(bw, yy); ctx.stroke();
      ctx.textAlign = 'left';
      ctx.fillText(`${deg}`, bw + 3 * dpr, yy + 2.5 * dpr);
    }
    ctx.restore();

    // Outer Ring & Fixed Aircraft Bore Reticle
    ctx.strokeStyle = 'rgba(47, 230, 139, 0.55)';
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke();

    ctx.strokeStyle = '#ff9d1c';
    ctx.lineWidth = 2.0 * dpr;
    ctx.beginPath();
    ctx.moveTo(cx - 16 * dpr, cy); ctx.lineTo(cx - 5 * dpr, cy);
    ctx.lineTo(cx, cy + 4 * dpr); ctx.lineTo(cx + 5 * dpr, cy);
    ctx.lineTo(cx + 16 * dpr, cy);
    ctx.stroke();

    // Readouts around ring
    ctx.font = `700 ${8.5 * dpr}px "JetBrains Mono"`;
    ctx.fillStyle = '#2fe68b';
    ctx.textAlign = 'left';
    ctx.fillText(`SPD ${f.telemetry.airspeed_mps.toFixed(1)}`, 4 * dpr, 11 * dpr);
    ctx.textAlign = 'right';
    ctx.fillText(`ALT ${f.pos[1].toFixed(2)}m`, w - 4 * dpr, 11 * dpr);
    ctx.fillStyle = '#38c9e8';
    ctx.textAlign = 'center';
    const hdg = ((Math.round(-yawDeg) % 360) + 360) % 360;
    ctx.fillText(`HDG ${String(hdg).padStart(3, '0')}°`, cx, h - 4 * dpr);
  }

  private drawRadar(f: SimFrame) {
    const ctx = this.radarCv.getContext('2d');
    if (!ctx) return;
    const w = this.radarCv.width, h = this.radarCv.height;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cx = w * 0.5, cy = h * 0.5;
    const scale = (Math.min(w, h) * 0.45) / this.radarRangeM;
    // Map world (x, z) -> canvas: +Z is Up (-y), +X (Left) is Left (-x)
    const mx = (wx: number) => cx - wx * scale;
    const my = (wz: number) => cy - wz * scale;

    ctx.clearRect(0, 0, w, h);

    // Range rings (4m, 8m, 12m) & crosshairs
    ctx.strokeStyle = 'rgba(47, 230, 139, 0.16)';
    ctx.lineWidth = 1;
    for (const r of [4, 8, 12]) {
      ctx.beginPath(); ctx.arc(cx, cy, r * scale, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(cx, 6 * dpr); ctx.lineTo(cx, h - 6 * dpr);
    ctx.moveTo(6 * dpr, cy); ctx.lineTo(w - 6 * dpr, cy);
    ctx.stroke();

    // Thermal updraft zone on radar
    if (f.physics?.thermal_on) {
      const [tx, tz] = f.physics.thermal_center;
      ctx.fillStyle = 'rgba(255, 157, 28, 0.18)';
      ctx.strokeStyle = 'rgba(255, 157, 28, 0.65)';
      ctx.beginPath(); ctx.arc(mx(tx), my(tz), f.physics.thermal_radius * scale, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    }

    // Reference Path (dashed green)
    if (this.refPath.length >= 2) {
      ctx.save();
      ctx.setLineDash([3 * dpr, 2 * dpr]);
      ctx.strokeStyle = 'rgba(47, 230, 139, 0.48)';
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      this.refPath.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
      ctx.restore();
    }

    // Ghost Trail (violet)
    if (this.ghostPts.length >= 2) {
      ctx.strokeStyle = 'rgba(192, 132, 252, 0.72)';
      ctx.lineWidth = 1.4 * dpr;
      ctx.beginPath();
      this.ghostPts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
    }

    // Live Trail (amber)
    if (this.livePts.length >= 2) {
      ctx.strokeStyle = 'rgba(255, 157, 28, 0.88)';
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      this.livePts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mx(p[0]), my(p[2]));
        else ctx.lineTo(mx(p[0]), my(p[2]));
      });
      ctx.stroke();
    }

    // Target Waypoint
    ctx.strokeStyle = '#2fe68b';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath(); ctx.arc(mx(f.target_pos[0]), my(f.target_pos[2]), 4.5 * dpr, 0, Math.PI * 2); ctx.stroke();

    // Dragonfly Heading Triangle
    const dx = mx(f.pos[0]), dy = my(f.pos[2]);
    const yawRad = (f.euler_deg[2] * Math.PI) / 180;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-yawRad);
    ctx.fillStyle = '#38c9e8';
    ctx.beginPath();
    ctx.moveTo(0, -6.5 * dpr);
    ctx.lineTo(4.2 * dpr, 5 * dpr);
    ctx.lineTo(-4.2 * dpr, 5 * dpr);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Labels
    ctx.font = `700 ${7.5 * dpr}px "JetBrains Mono"`;
    ctx.fillStyle = 'rgba(47, 230, 139, 0.75)';
    ctx.textAlign = 'center';
    ctx.fillText('N (+Z)', cx, 10 * dpr);
    ctx.fillStyle = 'rgba(215, 221, 228, 0.65)';
    ctx.fillText('CLICK TO FLY', cx, h - 4 * dpr);
  }
}
