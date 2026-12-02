import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { CameraPreset, SimFrame, TrailColorMode } from '../types';
import { AirflowVisuals } from './AirflowVisuals';

/* ============================================================================
 * 1. Physical Constants, Geometry Math & Zero-GC Color Utilities
 * ========================================================================== */

const DEG2RAD = Math.PI / 180;
const VIS_SCALE = 1.85;
const ROOT_X = 0.025;
const FORE_SPAN = 0.305;
const HIND_SPAN = 0.285;
const FORE_Z = 0.062;
const HIND_Z = -0.052;
const FORE_Y = 0.018;
const HIND_Y = 0.014;
const CANT_RAD = 32.0 * DEG2RAD;
const COS_CANT = Math.cos(CANT_RAD);
const SIN_CANT = Math.sin(CANT_RAD);
const AMP_NOM = 38.0 * DEG2RAD;
const FEATH_NOM = 28.0 * DEG2RAD;
const MAX_TRAIL = 360;

const WING_NS = 20;
const WING_NC = 6;
const MID_SPAR_STEPS = 15; // 0..0.70 span

const HORIZON_HEX = 0x0e141c;

type RGBTuple = [number, number, number];

interface WingConfig {
  wIdx: number;
  isHind: boolean;
  side: 1 | -1;
}

export interface TrailFlatView {
  readonly data: Float32Array;
  count: number;
}

export interface WingKinematicsInput {
  t: number;
  psiF: number;
  psiH: number;
  fActHz: number;
  airspeedMps: number;
  thetaActDeg: readonly number[];
  abdActDeg: readonly number[];
  servoHealth: readonly number[];
  wingBendDeg?: readonly number[];
  liftForeN?: number;
  liftHindN?: number;
  strips: SimFrame['strips'];
  showCpMap: boolean;
}

/** Shortest signed angular delta in [-pi, pi] for continuous 2*pi angle unwrapping. */
export function unwrapAngleNear(prev: number, rawNext: number): number {
  const twoPi = Math.PI * 2;
  let d = (rawNext - prev) % twoPi;
  if (d > Math.PI) d -= twoPi;
  else if (d < -Math.PI) d += twoPi;
  return prev + d;
}

/**
 * Forward-aware wing stroke-phase unwrapper: prevents visual backward crank/wing reversal
 * when time_scale=2.0 or 60 Hz frame coalescing yields true phase advance > pi rad.
 */
export function unwrapWingPhase(
  prev: number,
  rawNext: number,
  fActHz: number,
  simDt: number,
): number {
  if (fActHz <= 0.1 || simDt <= 0) {
    return unwrapAngleNear(prev, rawNext);
  }
  const twoPi = Math.PI * 2;
  const expectedDelta = twoPi * fActHz * simDt;
  // Normalize wrapped forward remainder into [0, 2*pi)
  let rem = (rawNext - prev) % twoPi;
  if (rem < 0) rem += twoPi;
  const cycles = Math.max(0, Math.round((expectedDelta - rem) / twoPi));
  return prev + rem + cycles * twoPi;
}

/** Merge static sibling meshes sharing the exact same Material & castShadow flag to slash Draw Calls with zero visual loss. */
function batchStaticMeshes(
  container: THREE.Object3D,
  dynamicObjects: ReadonlySet<THREE.Object3D>,
): void {
  container.updateMatrixWorld(true);
  const invContainer = container.matrixWorld.clone().invert();
  const buckets = new Map<string, { mat: THREE.Material; castShadow: boolean; geos: THREE.BufferGeometry[] }>();
  const toRemove: THREE.Mesh[] = [];
  const matIds = new Map<THREE.Material, number>();
  let nextMatId = 1;

  const walk = (node: THREE.Object3D) => {
    for (const child of [...node.children]) {
      if (dynamicObjects.has(child)) continue;
      if (child instanceof THREE.Mesh && !Array.isArray(child.material)) {
        const mat = child.material;
        let mid = matIds.get(mat);
        if (mid === undefined) {
          mid = nextMatId++;
          matIds.set(mat, mid);
        }
        const key = `${mid}:${child.castShadow ? 1 : 0}`;
        let bucket = buckets.get(key);
        if (!bucket) {
          bucket = { mat, castShadow: child.castShadow, geos: [] };
          buckets.set(key, bucket);
        }
        const src = child.geometry;
        const g = src.index ? src.toNonIndexed() : src.clone();
        const relMat = invContainer.clone().multiply(child.matrixWorld);
        g.applyMatrix4(relMat);
        if (!g.attributes.normal) g.computeVertexNormals();
        // Strip mismatched optional attributes so mergeGeometries always succeeds cleanly
        for (const attrName of Object.keys(g.attributes)) {
          if (attrName !== 'position' && attrName !== 'normal' && attrName !== 'uv') {
            g.deleteAttribute(attrName);
          }
        }
        bucket.geos.push(g);
        toRemove.push(child);
      } else if (child instanceof THREE.Group) {
        walk(child);
      }
    }
  };
  walk(container);

  const removedGeos = new Set<THREE.BufferGeometry>();
  for (const [, bucket] of buckets) {
    if (bucket.geos.length < 2) {
      for (const g of bucket.geos) g.dispose();
      continue;
    }
    const merged = mergeGeometries(bucket.geos, false);
    for (const g of bucket.geos) g.dispose();
    if (!merged) continue;
    const mesh = new THREE.Mesh(merged, bucket.mat);
    mesh.castShadow = bucket.castShadow;
    container.add(mesh);
    // Remove only meshes belonging to buckets that were actually merged
    for (const m of toRemove) {
      if (m.material === bucket.mat && m.castShadow === bucket.castShadow) {
        m.parent?.remove(m);
        removedGeos.add(m.geometry);
      }
    }
  }
  // Dispose source geometries that are no longer referenced anywhere in container
  if (removedGeos.size > 0) {
    const stillUsed = new Set<THREE.BufferGeometry>();
    container.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.geometry) {
        stillUsed.add(obj.geometry);
      }
    });
    removedGeos.forEach((g) => {
      if (!stillUsed.has(g)) g.dispose();
    });
  }
}

const WING_CONFIGS: readonly WingConfig[] = [
  { wIdx: 0, isHind: false, side: 1 },
  { wIdx: 1, isHind: false, side: -1 },
  { wIdx: 2, isHind: true, side: 1 },
  { wIdx: 3, isHind: true, side: -1 },
];

const CAMERA_PRESET_OFFSETS: Partial<Record<CameraPreset, readonly [number, number, number]>> = {
  iso: [1.85, 0.92, 1.85],
  front: [0.0, 0.28, 2.35],
  side: [2.42, 0.26, 0.0],
  top: [0.0, 4.25, 0.02],
  wake: [-1.05, 0.66, -2.42],
};

function chordAt(s: number, isHind: boolean): number {
  const tipTaper = Math.pow(Math.max(0.002, 1 - Math.pow(s, 3.6)), 0.44);
  if (!isHind) {
    return Math.max(0.020, (0.060 + 0.028 * Math.sin(Math.PI * Math.pow(s, 0.78))) * tipTaper);
  }
  const analLobe = 0.032 * Math.exp(-Math.pow((s - 0.16) / 0.28, 2));
  return Math.max(0.022, (0.062 + 0.021 * Math.sin(Math.PI * Math.pow(s, 0.85)) + analLobe) * tipTaper);
}

function leOffsetAt(s: number, isHind: boolean): number {
  const nodus = s > 0.52 ? -0.014 * (s - 0.52) : 0.006 * Math.sin(Math.PI * (s / 0.52));
  const sweep = isHind ? -0.024 * Math.pow(s, 1.8) : -0.011 * Math.pow(s, 2.0);
  return 0.020 + nodus + sweep;
}

// Precomputed static wing geometry LUTs (eliminates ~500 Math.pow/sin calls per frame)
interface WingSpanLUT {
  s: Float32Array;
  s2: Float32Array;
  r: Float32Array;
  chord: Float32Array;
  zQC: Float32Array;
  corrDecay: Float32Array;
  jStrip: Uint8Array;
  twBase: Float32Array;
  twScale: Float32Array;
  basal: Float32Array;
}

function buildWingSpanLUT(isHind: boolean): WingSpanLUT {
  const n = WING_NS + 1;
  const span = isHind ? HIND_SPAN : FORE_SPAN;
  const lut: WingSpanLUT = {
    s: new Float32Array(n),
    s2: new Float32Array(n),
    r: new Float32Array(n),
    chord: new Float32Array(n),
    zQC: new Float32Array(n),
    corrDecay: new Float32Array(n),
    jStrip: new Uint8Array(n),
    twBase: new Float32Array(n),
    twScale: new Float32Array(n),
    basal: new Float32Array(n),
  };
  for (let i = 0; i < n; i++) {
    const s = i / WING_NS;
    const ch = chordAt(s, isHind);
    const zLE = leOffsetAt(s, isHind);
    lut.s[i] = s;
    lut.s2[i] = s * s;
    lut.r[i] = s * span;
    lut.chord[i] = ch;
    lut.zQC[i] = zLE - 0.25 * ch;
    lut.corrDecay[i] = (1 - s * 0.65) * 0.0075 * ch;
    lut.jStrip[i] = Math.min(7, Math.floor(s * 8));
    lut.twBase[i] = (2.0 * DEG2RAD) * (1 - 0.5 * s);
    lut.twScale[i] = 0.88 + 0.12 * s;
    lut.basal[i] = Math.max(0, 1 - s * 3.4);
  }
  return lut;
}

const WING_LUT_FORE = buildWingSpanLUT(false);
const WING_LUT_HIND = buildWingSpanLUT(true);
const WING_DZ_FAC = Float32Array.from({ length: WING_NC + 1 }, (_, j) => 0.25 - j / WING_NC);
const WING_CAMBER_FAC = Float32Array.from({ length: WING_NC + 1 }, (_, j) => {
  const u = j / WING_NC;
  return 0.045 * 4 * u * (1 - u);
});
const WING_U2 = Float32Array.from({ length: WING_NC + 1 }, (_, j) => {
  const u = j / WING_NC;
  return u * u;
});
const WING_CORR_FAC = Float32Array.from({ length: WING_NC + 1 }, (_, j) => {
  const u = j / WING_NC;
  return Math.sin(u * Math.PI * 5.0) * Math.sin(u * Math.PI);
});

function createSeededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Perceptually balanced aerospace telemetry ramp (ice-cyan -> emerald -> amber -> coral). */
function writeScalarColor(norm: number, out: RGBTuple): void {
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.35) {
    const u = t / 0.35;
    out[0] = 0.14 + 0.04 * u;
    out[1] = 0.72 + 0.16 * u;
    out[2] = 0.96 - 0.24 * u;
  } else if (t < 0.70) {
    const u = (t - 0.35) / 0.35;
    out[0] = 0.18 + 0.78 * u;
    out[1] = 0.88 - 0.14 * u;
    out[2] = 0.72 - 0.54 * u;
  } else {
    const u = (t - 0.70) / 0.30;
    out[0] = 0.96 + 0.02 * u;
    out[1] = 0.74 - 0.48 * u;
    out[2] = 0.18 + 0.04 * u;
  }
}

/** Scientific AoA / Stall / Fault pressure tint (writes into out tuple). */
function writeCpColor(aoaDeg: number, stalled: boolean, degraded: boolean, out: RGBTuple): void {
  if (degraded) {
    out[0] = 0.98; out[1] = 0.24; out[2] = 0.62;
    return;
  }
  if (stalled) {
    out[0] = 0.98; out[1] = 0.22; out[2] = 0.18;
    return;
  }
  const n = THREE.MathUtils.clamp((aoaDeg + 8) / 26, 0, 1);
  if (n < 0.55) {
    const t = n / 0.55;
    out[0] = 0.15 + 0.08 * t;
    out[1] = 0.54 + 0.38 * t;
    out[2] = 0.95 - 0.33 * t;
  } else {
    const t = (n - 0.55) / 0.45;
    out[0] = 0.23 + 0.75 * t;
    out[1] = 0.92 - 0.34 * t;
    out[2] = 0.62 - 0.48 * t;
  }
}

/* ============================================================================
 * 2. Procedural PBR Textures & Studio Lighting Environment
 * ========================================================================== */

interface TextureBundle {
  carbonMap: THREE.CanvasTexture;
  carbonBump: THREE.CanvasTexture;
  carbonRough: THREE.CanvasTexture;
  brushedMetal: THREE.CanvasTexture;
  eyeMap: THREE.CanvasTexture;
  eyeBump: THREE.CanvasTexture;
  wingBeautyMap: THREE.CanvasTexture;
  wingCpMap: THREE.CanvasTexture;
  wingRoughMap: THREE.CanvasTexture;
  wingBumpMap: THREE.CanvasTexture;
  all: THREE.Texture[];
}

function createCarbonWeaveTextures(): {
  map: THREE.CanvasTexture;
  bump: THREE.CanvasTexture;
  rough: THREE.CanvasTexture;
} {
  const size = 128;
  const cell = 8;

  const cMap = document.createElement('canvas'); cMap.width = cMap.height = size;
  const ctx = cMap.getContext('2d')!;
  const cBump = document.createElement('canvas'); cBump.width = cBump.height = size;
  const bctx = cBump.getContext('2d')!;
  const cRough = document.createElement('canvas'); cRough.width = cRough.height = size;
  const rctx = cRough.getContext('2d')!;

  ctx.fillStyle = '#111419'; ctx.fillRect(0, 0, size, size);
  bctx.fillStyle = '#383838'; bctx.fillRect(0, 0, size, size);
  rctx.fillStyle = '#707070'; rctx.fillRect(0, 0, size, size);

  // Authentic 2x2 diagonal twill weave
  for (let gy = 0; gy < size / cell; gy++) {
    for (let gx = 0; gx < size / cell; gx++) {
      const x = gx * cell;
      const y = gy * cell;
      const phase = (gx + gy) & 3;
      const horiz = phase < 2;

      const grad = horiz
        ? ctx.createLinearGradient(x, y, x + cell, y)
        : ctx.createLinearGradient(x, y, x, y + cell);
      grad.addColorStop(0.0, '#0d1015');
      grad.addColorStop(0.28, horiz ? '#262c36' : '#1e242d');
      grad.addColorStop(0.55, horiz ? '#313946' : '#242b35');
      grad.addColorStop(1.0, '#0c0f14');
      ctx.fillStyle = grad;
      ctx.fillRect(x, y, cell, cell);

      // Subtle micro-filament sheen lines
      ctx.fillStyle = 'rgba(255,255,255,0.035)';
      if (horiz) {
        ctx.fillRect(x + 1, y + 2, cell - 2, 1);
        ctx.fillRect(x + 1, y + 5, cell - 2, 1);
      } else {
        ctx.fillRect(x + 2, y + 1, 1, cell - 2);
        ctx.fillRect(x + 5, y + 1, 1, cell - 2);
      }

      const bGrad = horiz
        ? bctx.createLinearGradient(x, y, x + cell, y)
        : bctx.createLinearGradient(x, y, x, y + cell);
      bGrad.addColorStop(0.0, '#222222');
      bGrad.addColorStop(0.5, '#dcdcdc');
      bGrad.addColorStop(1.0, '#222222');
      bctx.fillStyle = bGrad;
      bctx.fillRect(x, y, cell, cell);

      rctx.fillStyle = horiz ? '#5a5a5a' : '#7a7a7a';
      rctx.fillRect(x, y, cell, cell);
    }
  }

  const configure = (canvas: HTMLCanvasElement, isColor: boolean) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(5, 5);
    tex.anisotropy = 4;
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };

  return {
    map: configure(cMap, true),
    bump: configure(cBump, false),
    rough: configure(cRough, false),
  };
}

function createBrushedMetalTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  const rand = createSeededRandom(42071);

  ctx.fillStyle = '#787878';
  ctx.fillRect(0, 0, w, h);
  for (let y = 0; y < h; y++) {
    const base = 104 + Math.floor(rand() * 44);
    ctx.fillStyle = `rgb(${base},${base},${base})`;
    ctx.fillRect(0, y, w, 1);
    for (let s = 0; s < 3; s++) {
      const sx = Math.floor(rand() * w);
      const sw = 24 + Math.floor(rand() * 96);
      const v = Math.min(220, base + 20 + Math.floor(rand() * 28));
      ctx.fillStyle = `rgba(${v},${v},${v},0.42)`;
      ctx.fillRect(sx, y, sw, 1);
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.anisotropy = 4;
  return tex;
}

function createCompoundEyeTextures(): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const size = 256;
  const cMap = document.createElement('canvas'); cMap.width = cMap.height = size;
  const ctx = cMap.getContext('2d')!;
  const cBump = document.createElement('canvas'); cBump.width = cBump.height = size;
  const bctx = cBump.getContext('2d')!;

  const bg = ctx.createLinearGradient(0, 0, 0, size);
  bg.addColorStop(0.0, '#093842');
  bg.addColorStop(0.5, '#072730');
  bg.addColorStop(1.0, '#041820');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, size, size);

  bctx.fillStyle = '#303030';
  bctx.fillRect(0, 0, size, size);

  const r = 6.5;
  const dx = r * 1.5;
  const dy = r * Math.sqrt(3);
  const cols = Math.ceil(size / dx) + 2;
  const rows = Math.ceil(size / dy) + 2;

  for (let row = -1; row < rows; row++) {
    for (let col = -1; col < cols; col++) {
      const cx = col * dx;
      const cy = row * dy + ((col & 1) ? dy * 0.5 : 0);

      // Ommatidium iridescent micro-lens fill
      const radGrad = ctx.createRadialGradient(cx - r * 0.2, cy - r * 0.22, 0.5, cx, cy, r * 0.95);
      radGrad.addColorStop(0.0, 'rgba(84, 240, 224, 0.58)');
      radGrad.addColorStop(0.45, 'rgba(18, 128, 136, 0.52)');
      radGrad.addColorStop(1.0, 'rgba(5, 28, 36, 0.92)');

      ctx.beginPath();
      bctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        const px = cx + r * 0.90 * Math.cos(a);
        const py = cy + r * 0.90 * Math.sin(a);
        if (k === 0) {
          ctx.moveTo(px, py);
          bctx.moveTo(px, py);
        } else {
          ctx.lineTo(px, py);
          bctx.lineTo(px, py);
        }
      }
      ctx.closePath();
      ctx.fillStyle = radGrad;
      ctx.fill();
      ctx.strokeStyle = 'rgba(4, 18, 24, 0.85)';
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Convex micro-lens bump dome
      const bGrad = bctx.createRadialGradient(cx, cy, 0.4, cx, cy, r * 0.92);
      bGrad.addColorStop(0.0, '#f2f2f2');
      bGrad.addColorStop(0.75, '#929292');
      bGrad.addColorStop(1.0, '#1e1e1e');
      bctx.closePath();
      bctx.fillStyle = bGrad;
      bctx.fill();
    }
  }

  const map = new THREE.CanvasTexture(cMap);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(3, 3);
  map.anisotropy = 4;
  map.colorSpace = THREE.SRGBColorSpace;

  const bump = new THREE.CanvasTexture(cBump);
  bump.wrapS = bump.wrapT = THREE.RepeatWrapping;
  bump.repeat.set(3, 3);
  bump.anisotropy = 4;

  return { map, bump };
}

/**
 * Generates biological Odonata wing venation (1024x512, flipY = false so y=0 maps strictly
 * to UV v=0 leading edge, placing Costa, Nodus, and Pterostigma accurately on the leading edge!).
 */
function createWingVenationTextures(): {
  beautyMap: THREE.CanvasTexture;
  cpMap: THREE.CanvasTexture;
  roughMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
} {
  const w = 1024;
  const h = 512;
  const rand = createSeededRandom(90817);

  const makeCanvas = () => {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  };

  const cBeauty = makeCanvas();
  const cCp = makeCanvas();
  const cRough = makeCanvas();
  const cBump = makeCanvas();

  const bCtx = cBeauty.getContext('2d')!;
  const cpCtx = cCp.getContext('2d')!;
  const rCtx = cRough.getContext('2d')!;
  const uCtx = cBump.getContext('2d')!;

  // 1) Base translucent gossamer membrane (Beauty) & high-clarity heatmap base (Cp)
  const memGrad = bCtx.createLinearGradient(0, 0, w, h * 0.85);
  memGrad.addColorStop(0.0, 'rgba(232, 245, 250, 0.34)');
  memGrad.addColorStop(0.45, 'rgba(216, 240, 248, 0.24)');
  memGrad.addColorStop(1.0, 'rgba(202, 232, 246, 0.30)');
  bCtx.fillStyle = memGrad;
  bCtx.fillRect(0, 0, w, h);

  // Delicate biological warm-amber basal tint near wing root
  const basalGrad = bCtx.createRadialGradient(w * 0.04, h * 0.28, 12, w * 0.08, h * 0.35, w * 0.26);
  basalGrad.addColorStop(0.0, 'rgba(222, 162, 72, 0.36)');
  basalGrad.addColorStop(0.55, 'rgba(208, 158, 86, 0.14)');
  basalGrad.addColorStop(1.0, 'rgba(208, 158, 86, 0.0)');
  bCtx.fillStyle = basalGrad;
  bCtx.fillRect(0, 0, w, h);

  // Cp heatmap membrane base (neutral bright white so vertexColors read vividly)
  cpCtx.fillStyle = 'rgba(246, 250, 255, 0.72)';
  cpCtx.fillRect(0, 0, w, h);

  // Roughness: glossy gossamer membrane (dark = low roughness ~0.12), matte veins (bright ~0.72)
  rCtx.fillStyle = '#202020';
  rCtx.fillRect(0, 0, w, h);

  // Bump: flat membrane = mid-dark, raised structural veins = bright
  uCtx.fillStyle = '#505050';
  uCtx.fillRect(0, 0, w, h);

  // Helper to stroke simultaneously across beauty, cp, roughness, and bump canvases
  const strokeAll = (
    drawPath: (c: CanvasRenderingContext2D) => void,
    lineWidth: number,
    colorBeauty: string,
    colorCp: string,
    roughVal: string,
    bumpVal: string,
  ) => {
    const apply = (c: CanvasRenderingContext2D, col: string, lw: number) => {
      c.save();
      c.beginPath();
      drawPath(c);
      c.strokeStyle = col;
      c.lineWidth = lw;
      c.lineCap = 'round';
      c.lineJoin = 'round';
      c.stroke();
      c.restore();
    };
    apply(bCtx, colorBeauty, lineWidth);
    apply(cpCtx, colorCp, lineWidth);
    apply(rCtx, roughVal, lineWidth + 0.8);
    apply(uCtx, bumpVal, lineWidth + 0.6);
  };

  // 2) Biological polygonal / irregular-hexagonal cell reticulation (watertight Y-junction mesh)
  const rows = 15;
  const cols = 38;
  const gridX: number[][] = [];
  const gridY: number[][] = [];

  for (let r = 0; r <= rows; r++) {
    const rx: number[] = [];
    const ry: number[] = [];
    // Non-linear vertical compression toward leading & trailing edges
    const vNorm = r / rows;
    const yBase = 48 + Math.pow(vNorm, 0.94) * (h - 56);
    for (let c = 0; c <= cols; c++) {
      const uNorm = c / cols;
      const stagger = (r & 1) ? 0.5 / cols : 0;
      const jitterScale = (0.35 + 0.55 * vNorm) * (1 - 0.3 * Math.abs(uNorm - 0.5));
      const jx = (rand() - 0.5) * (w / cols) * 0.58 * jitterScale;
      const jy = (rand() - 0.5) * ((h - 56) / rows) * 0.52 * jitterScale;
      rx.push(THREE.MathUtils.clamp((uNorm + stagger) * w + jx, 0, w));
      ry.push(THREE.MathUtils.clamp(yBase + jy, 44, h - 4));
    }
    gridX.push(rx);
    gridY.push(ry);
  }

  // Draw fine polygonal cell web (organic 120-deg Y-junctions)
  const drawWeb = (c: CanvasRenderingContext2D) => {
    for (let r = 0; r < rows; r++) {
      for (let col = 0; col < cols; col++) {
        const x0 = gridX[r][col];
        const y0 = gridY[r][col];
        // Horizontal-ish chord rib
        c.moveTo(x0, y0);
        c.lineTo(gridX[r][col + 1], gridY[r][col + 1]);
        // Alternating diagonal cell wall creating true hexagonal/pentagonal facets
        if (((r + col) & 1) === 0) {
          c.moveTo(x0, y0);
          c.lineTo(gridX[r + 1][col], gridY[r + 1][col]);
        } else {
          c.moveTo(gridX[r][col + 1], gridY[r][col + 1]);
          c.lineTo(gridX[r + 1][col], gridY[r + 1][col]);
        }
      }
    }
  };
  strokeAll(
    drawWeb,
    1.15,
    'rgba(18, 28, 36, 0.52)',
    'rgba(14, 22, 30, 0.42)',
    'rgba(165, 165, 165, 0.55)',
    'rgba(155, 155, 155, 0.55)',
  );

  // 3) Antenodal & postnodal costal ladder cross-veins along leading edge (v = 0.02..0.14)
  const drawCostalLadder = (c: CanvasRenderingContext2D) => {
    for (let i = 1; i < 34; i++) {
      const u = i / 34;
      if (u > 0.75 && u < 0.89) continue; // skip inside pterostigma
      const xTop = u * w;
      const slant = u < 0.52 ? -6 : -10;
      const yMid = 34 + 14 * Math.sin(u * Math.PI * 0.75);
      c.moveTo(xTop, 7);
      c.lineTo(xTop + slant, yMid);
      if (i % 2 === 0 && u < 0.88) {
        c.moveTo(xTop + slant, yMid);
        c.lineTo(xTop + slant * 1.4, yMid + 26 + 18 * u);
      }
    }
  };
  strokeAll(
    drawCostalLadder,
    1.55,
    'rgba(16, 24, 30, 0.76)',
    'rgba(12, 18, 24, 0.68)',
    'rgba(185, 185, 185, 0.75)',
    'rgba(185, 185, 185, 0.78)',
  );

  // 4) Primary longitudinal structural veins (Costa, Subcosta, Radius, Media, Cubitus, Anal)
  const primaryVeins: { lw: number; pts: [number, number, number, number, number, number] }[] = [
    // Costa (leading edge carbon spar edge)
    { lw: 9.0, pts: [0, 5, w * 0.52, 6, w, 12] },
    // Subcosta (terminates cleanly into Nodus at u=0.52)
    { lw: 4.0, pts: [0, 32, w * 0.28, 30, w * 0.52, 11] },
    // Radius R1 (passes beneath Nodus straight through Pterostigma to tip)
    { lw: 4.8, pts: [0, 56, w * 0.52, 34, w, 46] },
    // Radial sector (IR2 / R3 branching toward wingtip)
    { lw: 3.4, pts: [w * 0.14, 72, w * 0.56, 84, w * 0.98, 128] },
    { lw: 2.8, pts: [w * 0.26, 98, w * 0.62, 142, w * 0.96, 224] },
    // Media (M4 sweeping toward posterior margin)
    { lw: 3.1, pts: [0, 126, w * 0.44, 178, w * 0.88, 322] },
    // Cubitus (CuP arching into mid-trailing edge)
    { lw: 2.7, pts: [0, 188, w * 0.34, 266, w * 0.70, 442] },
    // Anal loop veins (structuring the hindwing anal lobe)
    { lw: 2.4, pts: [0, 268, w * 0.22, 355, w * 0.48, 496] },
    { lw: 2.0, pts: [0, 358, w * 0.14, 432, w * 0.28, 504] },
    // Trailing edge marginal border vein
    { lw: 2.6, pts: [0, h - 5, w * 0.52, h - 6, w, h - 10] },
  ];

  for (const vein of primaryVeins) {
    const [x0, y0, cx, cy, x1, y1] = vein.pts;
    strokeAll(
      (c) => { c.moveTo(x0, y0); c.quadraticCurveTo(cx, cy, x1, y1); },
      vein.lw,
      'rgba(16, 22, 28, 0.92)',
      'rgba(10, 14, 20, 0.88)',
      '#b8b8b8',
      '#e4e4e4',
    );
  }

  // 5) Nodus mechanical hinge reinforcement (at u = 0.52, leading edge)
  const nodX = w * 0.52;
  const drawNodus = (c: CanvasRenderingContext2D, fill: string, stroke: string) => {
    c.save();
    c.beginPath();
    c.moveTo(nodX - 10, 2);
    c.lineTo(nodX + 12, 2);
    c.lineTo(nodX + 6, 30);
    c.lineTo(nodX - 14, 26);
    c.closePath();
    c.fillStyle = fill;
    c.fill();
    c.strokeStyle = stroke;
    c.lineWidth = 2.0;
    c.stroke();
    c.restore();
  };
  drawNodus(bCtx, 'rgba(205, 118, 42, 0.90)', 'rgba(24, 30, 36, 0.95)');
  drawNodus(cpCtx, 'rgba(180, 108, 42, 0.85)', 'rgba(18, 22, 28, 0.92)');
  drawNodus(rCtx, '#a0a0a0', '#c8c8c8');
  drawNodus(uCtx, '#f0f0f0', '#ffffff');

  // 6) Pterostigma aerodynamic mass-balance patch (u = 0.76..0.88, leading edge)
  const ptX = w * 0.76;
  const ptW = w * 0.125;
  const drawPterostigma = (c: CanvasRenderingContext2D, fill: string, accent: string) => {
    c.save();
    c.beginPath();
    c.moveTo(ptX + 4, 5);
    c.lineTo(ptX + ptW, 7);
    c.lineTo(ptX + ptW - 8, 40);
    c.lineTo(ptX - 4, 38);
    c.closePath();
    c.fillStyle = fill;
    c.fill();
    c.strokeStyle = accent;
    c.lineWidth = 2.8;
    c.stroke();
    c.restore();
  };
  drawPterostigma(bCtx, 'rgba(20, 25, 32, 0.94)', '#e09338');
  drawPterostigma(cpCtx, 'rgba(24, 30, 38, 0.90)', '#d98a30');
  drawPterostigma(rCtx, '#8c8c8c', '#b8b8b8');
  drawPterostigma(uCtx, '#dedede', '#ffffff');

  const finalize = (canvas: HTMLCanvasElement, isColor: boolean) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.flipY = false; // Critical: UV v=0 is Leading Edge (y=0 on canvas)
    tex.anisotropy = 8;
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };

  return {
    beautyMap: finalize(cBeauty, true),
    cpMap: finalize(cCp, true),
    roughMap: finalize(cRough, false),
    bumpMap: finalize(cBump, false),
  };
}

function createTextureBundle(): TextureBundle {
  const carbon = createCarbonWeaveTextures();
  const brushedMetal = createBrushedMetalTexture();
  const eye = createCompoundEyeTextures();
  const wing = createWingVenationTextures();

  return {
    carbonMap: carbon.map,
    carbonBump: carbon.bump,
    carbonRough: carbon.rough,
    brushedMetal,
    eyeMap: eye.map,
    eyeBump: eye.bump,
    wingBeautyMap: wing.beautyMap,
    wingCpMap: wing.cpMap,
    wingRoughMap: wing.roughMap,
    wingBumpMap: wing.bumpMap,
    all: [
      carbon.map,
      carbon.bump,
      carbon.rough,
      brushedMetal,
      eye.map,
      eye.bump,
      wing.beautyMap,
      wing.cpMap,
      wing.roughMap,
      wing.bumpMap,
    ],
  };
}

/** Rich multi-panel aerospace wind-tunnel studio PMREM environment for crisp metallic reflections. */
function createStudioEnvMap(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0d141d);

  const tmpGeos: THREE.BufferGeometry[] = [];
  const tmpMats: THREE.Material[] = [];

  // Soft architectural zenith-to-floor ambient shell so chrome & titanium never reflect dead black
  const shellGeo = new THREE.SphereGeometry(24, 24, 16);
  const shellMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `
      varying vec3 vP;
      void main() {
        float y = vP.y;
        vec3 floorCol = vec3(0.06, 0.08, 0.11);
        vec3 horizCol = vec3(0.14, 0.21, 0.28);
        vec3 zenCol   = vec3(0.18, 0.24, 0.32);
        vec3 col = y < 0.0 ? mix(horizCol, floorCol, smoothstep(0.0, -0.7, y))
                           : mix(horizCol, zenCol, smoothstep(0.0, 0.85, y));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  tmpGeos.push(shellGeo);
  tmpMats.push(shellMat);
  envScene.add(new THREE.Mesh(shellGeo, shellMat));

  const addLightPanel = (
    w: number,
    h: number,
    col: number,
    pos: [number, number, number],
    rot: [number, number, number],
  ) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide });
    tmpGeos.push(geo);
    tmpMats.push(mat);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    m.rotation.set(...rot);
    envScene.add(m);
  };

  // Overhead precision bay light strips
  addLightPanel(20, 4.2, 0xf8fbff, [0, 12, 2.5], [Math.PI / 2, 0, 0]);
  addLightPanel(16, 2.4, 0xdbeafe, [0, 10.5, -7.5], [Math.PI / 2.35, 0, 0]);
  addLightPanel(14, 1.8, 0xfef3c7, [0, 9.5, 9.5], [Math.PI / 1.7, 0, 0]);
  // Grazing cyan-teal starboard & warm copper-tungsten port rim strips
  addLightPanel(15, 3.6, 0x72e6ee, [13, 4.2, 1.0], [0, -Math.PI / 2, 0]);
  addLightPanel(15, 3.0, 0xf0aa62, [-13, 3.8, -1.5], [0, Math.PI / 2, 0]);
  addLightPanel(13, 2.4, 0x7aa2c8, [0, 3.0, 14], [0, Math.PI, 0]);
  // Soft cool bounce card underneath
  addLightPanel(24, 24, 0x16212e, [0, -7, 0], [-Math.PI / 2, 0, 0]);

  const rt = pmrem.fromScene(envScene, 0.032);
  tmpGeos.forEach((g) => g.dispose());
  tmpMats.forEach((m) => m.dispose());
  pmrem.dispose();
  return rt;
}

/* ============================================================================
 * 3. Dynamic Tapered Curved Carbon Wing Spar (Zero-Gap Membrane Lock)
 * ========================================================================== */

const SPAR_SIDES = 6;
const SPAR_COS = Array.from({ length: SPAR_SIDES }, (_, k) => Math.cos((k / SPAR_SIDES) * Math.PI * 2));
const SPAR_SIN = Array.from({ length: SPAR_SIDES }, (_, k) => Math.sin((k / SPAR_SIDES) * Math.PI * 2));

class CurvedSparMesh {
  public readonly mesh: THREE.Mesh;
  private readonly stations: number;
  private readonly posAttr: THREE.BufferAttribute;
  private readonly normAttr: THREE.BufferAttribute;
  private readonly radii: Float32Array;

  constructor(stations: number, baseRadius: number, tipRadius: number, material: THREE.Material) {
    this.stations = stations;
    this.radii = new Float32Array(stations);
    const invN = 1 / Math.max(1, stations - 1);
    for (let i = 0; i < stations; i++) {
      const t = i * invN;
      this.radii[i] = baseRadius + (tipRadius - baseRadius) * Math.pow(t, 0.82);
    }

    const vertCount = stations * SPAR_SIDES;
    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const indices: number[] = [];

    for (let i = 0; i < stations - 1; i++) {
      const r0 = i * SPAR_SIDES;
      const r1 = (i + 1) * SPAR_SIDES;
      for (let k = 0; k < SPAR_SIDES; k++) {
        const kn = (k + 1) % SPAR_SIDES;
        const a = r0 + k;
        const b = r1 + k;
        const c = r1 + kn;
        const d = r0 + kn;
        // Outward winding verified for right-handed (U, V, T) frame
        indices.push(a, d, b, d, c, b);
      }
    }

    const geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(positions, 3);
    this.normAttr = new THREE.BufferAttribute(normals, 3);
    geo.setAttribute('position', this.posAttr);
    geo.setAttribute('normal', this.normAttr);
    geo.setIndex(indices);

    this.mesh = new THREE.Mesh(geo, material);
    this.mesh.castShadow = true;
    this.mesh.frustumCulled = false;
  }

  /** Sweeps the tapered circular profile directly along a flat XYZ spine array (zero allocations). */
  public updateFromSpine(spine: Float32Array): void {
    const pos = this.posAttr.array as Float32Array;
    const norm = this.normAttr.array as Float32Array;
    const n = this.stations;

    for (let i = 0; i < n; i++) {
      const iPrev = Math.max(0, i - 1) * 3;
      const iNext = Math.min(n - 1, i + 1) * 3;
      const iCurr = i * 3;

      let tx = spine[iNext] - spine[iPrev];
      let ty = spine[iNext + 1] - spine[iPrev + 1];
      let tz = spine[iNext + 2] - spine[iPrev + 2];
      const tLen = Math.hypot(tx, ty, tz);
      if (tLen > 1e-6) {
        tx /= tLen; ty /= tLen; tz /= tLen;
      } else {
        tx = 1; ty = 0; tz = 0;
      }

      // Reference vector perpendicular to spanwise tangent
      const refX = 0;
      const refY = Math.abs(tz) > 0.9 ? 1 : 0;
      const refZ = Math.abs(tz) > 0.9 ? 0 : 1;

      // U = normalize(T x ref)
      let ux = ty * refZ - tz * refY;
      let uy = tz * refX - tx * refZ;
      let uz = tx * refY - ty * refX;
      const uLen = Math.hypot(ux, uy, uz) || 1;
      ux /= uLen; uy /= uLen; uz /= uLen;

      // V = T x U (completes right-handed orthonormal frame U, V, T)
      const vx = ty * uz - tz * uy;
      const vy = tz * ux - tx * uz;
      const vz = tx * uy - ty * ux;

      const radius = this.radii[i];
      const px = spine[iCurr];
      const py = spine[iCurr + 1];
      const pz = spine[iCurr + 2];

      const baseVert = i * SPAR_SIDES;
      for (let k = 0; k < SPAR_SIDES; k++) {
        const c = SPAR_COS[k];
        const s = SPAR_SIN[k];
        const nx = ux * c + vx * s;
        const ny = uy * c + vy * s;
        const nz = uz * c + vz * s;
        const o = (baseVert + k) * 3;
        norm[o] = nx;
        norm[o + 1] = ny;
        norm[o + 2] = nz;
        pos[o] = px + nx * radius;
        pos[o + 1] = py + ny * radius;
        pos[o + 2] = pz + nz * radius;
      }
    }

    this.posAttr.needsUpdate = true;
    this.normAttr.needsUpdate = true;
  }
}

/* ============================================================================
 * 4. Sculpted Biomimetic Dragonfly 3D Rig
 * ========================================================================== */

interface WingAssembly {
  wIdx: number;
  isHind: boolean;
  side: 1 | -1;
  mesh: THREE.Mesh;
  geo: THREE.BufferGeometry;
  leadSpar: CurvedSparMesh;
  midSpar: CurvedSparMesh;
  rootGimbal: THREE.Group;
  pitchRotor: THREE.Group;
  faultHalo: THREE.Mesh;
  pushrod: THREE.Mesh;
  hornClevis: THREE.Mesh;
  tipWorld: THREE.Vector3;
  vectorOriginWorld: THREE.Vector3;
  leadSpine: Float32Array;
  midSpine: Float32Array;
  colorNeedsBeautyInit: boolean;
}

class DragonflyRig {
  public readonly craftRoot = new THREE.Group();
  public readonly modelGroup = new THREE.Group();
  public readonly wingTipWorlds: THREE.Vector3[] = [];
  public readonly wingVectorOrigins: THREE.Vector3[] = [];

  private readonly crankFore: THREE.Group;
  private readonly crankHind: THREE.Group;
  private readonly legGroups: THREE.Group[] = [];
  private readonly legBasePitch: number[] = [];
  private readonly abdSegments: THREE.Group[] = [];
  private readonly abdWeights: number[] = [];
  private readonly wings: WingAssembly[] = [];
  private readonly tailLedMat: THREE.MeshStandardMaterial;
  private readonly wingBeautyMat: THREE.MeshPhysicalMaterial;
  private readonly wingCpMat: THREE.MeshPhysicalMaterial;

  // Scratch vectors (zero per-frame allocations)
  private readonly _upY = new THREE.Vector3(0, 1, 0);
  private readonly _dir = new THREE.Vector3();
  private readonly _pinF = new THREE.Vector3();
  private readonly _pinH = new THREE.Vector3();
  private readonly _pHorn = new THREE.Vector3();
  private readonly _pTip = new THREE.Vector3();
  private readonly _pMidOrigin = new THREE.Vector3();
  private readonly _rgb: RGBTuple = [1, 1, 1];

  constructor(textures: TextureBundle) {
    this.modelGroup.scale.setScalar(VIS_SCALE);
    this.craftRoot.add(this.modelGroup);

    const mat = {
      titanium: new THREE.MeshStandardMaterial({
        color: 0x485463,
        metalness: 0.88,
        roughness: 0.30,
        roughnessMap: textures.brushedMetal,
        bumpMap: textures.brushedMetal,
        bumpScale: 0.0014,
      }),
      darkTitanium: new THREE.MeshStandardMaterial({
        color: 0x262e38,
        metalness: 0.82,
        roughness: 0.36,
        roughnessMap: textures.brushedMetal,
      }),
      carbon: new THREE.MeshPhysicalMaterial({
        color: 0x2a303a,
        map: textures.carbonMap,
        bumpMap: textures.carbonBump,
        bumpScale: 0.0020,
        roughnessMap: textures.carbonRough,
        metalness: 0.18,
        roughness: 0.42,
        clearcoat: 0.55,
        clearcoatRoughness: 0.22,
      }),
      alloy: new THREE.MeshStandardMaterial({
        color: 0xb6c2d0,
        metalness: 0.94,
        roughness: 0.20,
        roughnessMap: textures.brushedMetal,
      }),
      chrome: new THREE.MeshStandardMaterial({
        color: 0xedf3fa,
        metalness: 0.98,
        roughness: 0.08,
      }),
      copper: new THREE.MeshStandardMaterial({
        color: 0xc9823c,
        metalness: 0.84,
        roughness: 0.26,
        roughnessMap: textures.brushedMetal,
      }),
      eye: new THREE.MeshPhysicalMaterial({
        color: 0x104c56,
        map: textures.eyeMap,
        bumpMap: textures.eyeBump,
        bumpScale: 0.0028,
        metalness: 0.48,
        roughness: 0.09,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
        iridescence: 0.92,
        iridescenceIOR: 1.44,
        iridescenceThicknessRange: [220, 520],
        emissive: 0x052830,
        emissiveIntensity: 0.48,
      }),
      visor: new THREE.MeshPhysicalMaterial({
        color: 0x0a1018,
        metalness: 0.35,
        roughness: 0.08,
        clearcoat: 1.0,
        clearcoatRoughness: 0.05,
      }),
      ledCyan: new THREE.MeshStandardMaterial({
        color: 0x4ae0f0,
        emissive: 0x38d0e4,
        emissiveIntensity: 2.1,
        roughness: 0.2,
      }),
      ledAmber: new THREE.MeshStandardMaterial({
        color: 0xf5a63c,
        emissive: 0xee962c,
        emissiveIntensity: 2.0,
        roughness: 0.2,
      }),
      ledRed: new THREE.MeshStandardMaterial({
        color: 0xf04850,
        emissive: 0xf0444c,
        emissiveIntensity: 2.2,
        roughness: 0.2,
      }),
      faultMat: new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        transparent: true,
        opacity: 0.82,
        depthWrite: false,
      }),
    };
    this.tailLedMat = mat.ledRed;

    // Dual wing materials: crystal iridescent gossamer vs scientific high-readability Cp heatmap
    this.wingBeautyMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      map: textures.wingBeautyMap,
      roughnessMap: textures.wingRoughMap,
      bumpMap: textures.wingBumpMap,
      bumpScale: 0.0014,
      vertexColors: true,
      roughness: 0.85, // multiplied by wingRoughMap (0.12 on glass cells, 0.72 on carbon veins)
      metalness: 0.06,
      clearcoat: 0.90,
      clearcoatRoughness: 0.10,
      iridescence: 0.96,
      iridescenceIOR: 1.38,
      iridescenceThicknessRange: [190, 480],
      sheen: 0.35,
      sheenColor: new THREE.Color(0x7be8f6),
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
    });

    this.wingCpMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      map: textures.wingCpMap,
      roughnessMap: textures.wingRoughMap,
      bumpMap: textures.wingBumpMap,
      bumpScale: 0.0012,
      vertexColors: true,
      roughness: 0.72,
      metalness: 0.04,
      clearcoat: 0.45,
      clearcoatRoughness: 0.20,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
    });

    const mk = (
      parent: THREE.Object3D,
      geo: THREE.BufferGeometry,
      material: THREE.Material,
      pos: [number, number, number] = [0, 0, 0],
      rot?: [number, number, number],
      scale?: [number, number, number],
      castShadow = true,
    ) => {
      const mesh = new THREE.Mesh(geo, material);
      mesh.position.set(...pos);
      if (rot) mesh.rotation.set(...rot);
      if (scale) mesh.scale.set(...scale);
      mesh.castShadow = castShadow;
      parent.add(mesh);
      return mesh;
    };

    // --- A. Sculpted Monocoque Synthorax (strictly ascending y for outward LatheGeometry normals) ---
    const thoraxProfile = [
      new THREE.Vector2(0.013, -0.114),
      new THREE.Vector2(0.019, -0.098),
      new THREE.Vector2(0.026, -0.064),
      new THREE.Vector2(0.031, -0.018),
      new THREE.Vector2(0.033, 0.030),
      new THREE.Vector2(0.031, 0.072),
      new THREE.Vector2(0.023, 0.108),
      new THREE.Vector2(0.013, 0.128),
      new THREE.Vector2(0.004, 0.138),
    ];
    const thoraxGeo = new THREE.LatheGeometry(thoraxProfile, 28);
    thoraxGeo.rotateX(Math.PI / 2);
    mk(this.modelGroup, thoraxGeo, mat.titanium, [0, 0, 0], undefined, [0.92, 1.05, 1.0]);

    // Sleek contoured lateral aerospace fairing panels (replaces boxy side slabs)
    const sidePodGeo = new THREE.CapsuleGeometry(0.0075, 0.095, 8, 14);
    sidePodGeo.rotateX(Math.PI / 2);
    const sideAccentGeo = new THREE.CapsuleGeometry(0.0032, 0.076, 6, 10);
    sideAccentGeo.rotateX(Math.PI / 2);
    for (const sx of [-1, 1] as const) {
      mk(this.modelGroup, sidePodGeo, mat.darkTitanium, [sx * 0.026, -0.003, 0.010], [0.06, sx * -0.04, 0], [0.55, 1.05, 1.0], false);
      mk(this.modelGroup, sideAccentGeo, mat.copper, [sx * 0.029, 0.006, 0.016], [0.05, sx * -0.04, 0], [0.65, 0.85, 1.0], false);
    }

    // Streamlined Ventral Carbon Avionics & LiPo Pod (replaces sharp ventral box)
    const bellyGeo = new THREE.CapsuleGeometry(0.0145, 0.105, 10, 18);
    bellyGeo.rotateX(Math.PI / 2);
    mk(this.modelGroup, bellyGeo, mat.carbon, [0, -0.026, 0.008], [0.04, 0, 0], [0.95, 0.70, 1.0]);
    const strapGeo = new THREE.TorusGeometry(0.0138, 0.0014, 8, 20);
    mk(this.modelGroup, strapGeo, mat.alloy, [0, -0.026, 0.042], [0, 0, 0], [0.98, 0.72, 1.0], false);
    mk(this.modelGroup, strapGeo, mat.alloy, [0, -0.026, -0.026], [0, 0, 0], [0.98, 0.72, 1.0], false);

    // Beveled Dorsal Carbon Drive Cowl (replaces sharp rectangular plate)
    const cowlShape = new THREE.Shape();
    const cw = 0.019;
    const cl = 0.078;
    const cr = 0.008;
    cowlShape.moveTo(-cw + cr, -cl);
    cowlShape.lineTo(cw - cr, -cl);
    cowlShape.quadraticCurveTo(cw, -cl, cw, -cl + cr);
    cowlShape.lineTo(cw, cl - cr);
    cowlShape.quadraticCurveTo(cw, cl, cw - cr, cl);
    cowlShape.lineTo(-cw + cr, cl);
    cowlShape.quadraticCurveTo(-cw, cl, -cw, cl - cr);
    cowlShape.lineTo(-cw, -cl + cr);
    cowlShape.quadraticCurveTo(-cw, -cl, -cw + cr, -cl);

    const cowlGeo = new THREE.ExtrudeGeometry(cowlShape, {
      depth: 0.006,
      bevelEnabled: true,
      bevelThickness: 0.0025,
      bevelSize: 0.0025,
      bevelSegments: 2,
    });
    cowlGeo.rotateX(Math.PI / 2);
    mk(this.modelGroup, cowlGeo, mat.carbon, [0, 0.032, 0.008]);

    // --- B. Panoramic Biomimetic Compound-Eye Head (+Z = 0.148) ---
    const neckGeo = new THREE.CylinderGeometry(0.011, 0.013, 0.022, 14);
    neckGeo.rotateX(Math.PI / 2);
    mk(this.modelGroup, neckGeo, mat.darkTitanium, [0, 0.007, 0.132], undefined, undefined, false);
    mk(this.modelGroup, new THREE.TorusGeometry(0.0115, 0.0016, 8, 18), mat.copper, [0, 0.007, 0.136], undefined, undefined, false);

    const head = new THREE.Group();
    head.position.set(0, 0.009, 0.148);
    this.modelGroup.add(head);

    // Sculpted carbon cranium core (no rectangular box)
    mk(head, new THREE.SphereGeometry(0.021, 20, 16), mat.darkTitanium, [0, 0.001, -0.001], undefined, [0.90, 0.80, 0.96]);
    // Glossy optical-flow front visor & dorsal anodized crest
    mk(head, new THREE.SphereGeometry(0.017, 16, 12), mat.visor, [0, -0.003, 0.010], undefined, [0.85, 0.62, 0.72], false);
    const crestGeo = new THREE.CapsuleGeometry(0.0042, 0.020, 6, 12);
    crestGeo.rotateX(Math.PI / 2);
    mk(head, crestGeo, mat.copper, [0, 0.018, 0.001], [-0.14, 0, 0], [1.1, 0.72, 1.0], false);

    // Twin massive holoptic compound eyes wrapping seamlessly around the brow
    const eyeGeo = new THREE.SphereGeometry(0.0225, 24, 18);
    const sensorRimGeo = new THREE.TorusGeometry(0.0052, 0.0011, 8, 16);
    for (const sx of [-1, 1] as const) {
      mk(head, eyeGeo, mat.eye, [sx * 0.0148, 0.003, 0.006], [0.06, sx * 0.24, sx * -0.10], [0.84, 1.06, 0.95]);
      // Subtle flush lower optical-flow sensor ring
      mk(head, sensorRimGeo, mat.alloy, [sx * 0.0095, -0.007, 0.020], [0.15, sx * 0.32, 0], undefined, false);
    }
    // Understated micro brow status light pipe
    const browBar = new THREE.CapsuleGeometry(0.0012, 0.012, 4, 8);
    browBar.rotateZ(Math.PI / 2);
    mk(head, browBar, mat.ledCyan, [0, -0.002, 0.0225], undefined, undefined, false);

    // Precision pitot-static airspeed probe with copper mounting ferrule
    const ferruleGeo = new THREE.CylinderGeometry(0.0028, 0.0034, 0.008, 10);
    ferruleGeo.rotateX(Math.PI / 2);
    mk(head, ferruleGeo, mat.copper, [0, -0.008, 0.024], undefined, undefined, false);
    const pitotGeo = new THREE.CylinderGeometry(0.0011, 0.0017, 0.042, 8);
    pitotGeo.rotateX(Math.PI / 2);
    mk(head, pitotGeo, mat.chrome, [0, -0.008, 0.046], undefined, undefined, false);

    // --- C. Dual CNC Crank-Rocker Drive Towers ---
    const buildDriveTower = (zPos: number, ledMat: THREE.Material): THREE.Group => {
      // Machined flanged bearing boss on dorsal spine
      const bossGeo = new THREE.CylinderGeometry(0.0145, 0.0165, 0.011, 20);
      bossGeo.rotateX(Math.PI / 2);
      mk(this.modelGroup, bossGeo, mat.darkTitanium, [0, 0.033, zPos], undefined, undefined, false);
      mk(this.modelGroup, new THREE.TorusGeometry(0.0132, 0.0015, 8, 22), mat.alloy, [0, 0.033, zPos + 0.0045], undefined, undefined, false);

      const crank = new THREE.Group();
      crank.position.set(0, 0.033, zPos);
      this.modelGroup.add(crank);

      // Rotating CNC counterweighted flywheel hub
      const hubGeo = new THREE.CylinderGeometry(0.0112, 0.0112, 0.0055, 18);
      hubGeo.rotateX(Math.PI / 2);
      mk(crank, hubGeo, mat.alloy, [0, 0, 0], undefined, undefined, false);

      // Sculpted eccentric crank arm linking hub to crank pin
      const armGeo = new THREE.CapsuleGeometry(0.0028, 0.009, 6, 10);
      mk(crank, armGeo, mat.titanium, [0, 0.0045, 0.0025], undefined, [1.0, 1.0, 0.55], false);

      // Offset crank pin (spanned by left & right pushrods at z +/- 0.0022)
      const pinGeo = new THREE.CylinderGeometry(0.0024, 0.0024, 0.011, 10);
      pinGeo.rotateX(Math.PI / 2);
      mk(crank, pinGeo, mat.chrome, [0, 0.009, 0], undefined, undefined, false);
      mk(crank, new THREE.TorusGeometry(0.0032, 0.0009, 6, 14), ledMat, [0, 0.009, 0.0055], undefined, undefined, false);

      return crank;
    };

    this.crankFore = buildDriveTower(FORE_Z, mat.ledCyan);
    this.crankHind = buildDriveTower(HIND_Z, mat.ledAmber);

    // --- D. 6 Articulated Connected Biomimetic Landing Legs ---
    const jointGeo = new THREE.SphereGeometry(0.0024, 8, 8);
    const buildSegment = (
      parent: THREE.Object3D,
      p0: THREE.Vector3,
      p1: THREE.Vector3,
      r0: number,
      r1: number,
      segMat: THREE.Material,
    ) => {
      const segLen = p0.distanceTo(p1);
      const geo = new THREE.CylinderGeometry(r1, r0, segLen, 7);
      const mesh = new THREE.Mesh(geo, segMat);
      mesh.castShadow = false; // Sub-2mm micro leg tubes don't need shadow-map draw calls
      this.alignSegment(mesh, p0, p1, segLen);
      parent.add(mesh);
    };

    const legBlueprints: {
      mountZ: number;
      basePitch: number;
      pts: [number, number, number][];
    }[] = [
      // Fore pair: tucked forward beneath the head in natural Odonata flight posture
      {
        mountZ: 0.072,
        basePitch: 0.0,
        pts: [
          [0.015, -0.022, 0.0],
          [0.028, -0.044, 0.016],
          [0.022, -0.058, 0.044],
          [0.014, -0.054, 0.062],
        ],
      },
      // Mid pair: swept cleanly down and slightly aft
      {
        mountZ: 0.026,
        basePitch: 0.0,
        pts: [
          [0.017, -0.024, 0.0],
          [0.032, -0.048, -0.008],
          [0.025, -0.066, 0.018],
          [0.018, -0.067, 0.038],
        ],
      },
      // Hind pair: longest raptorial legs gracefully swept backward
      {
        mountZ: -0.022,
        basePitch: 0.0,
        pts: [
          [0.015, -0.022, 0.0],
          [0.030, -0.046, -0.028],
          [0.024, -0.068, -0.056],
          [0.016, -0.072, -0.080],
        ],
      },
    ];

    for (const bp of legBlueprints) {
      for (const sx of [-1, 1] as const) {
        const legPivot = new THREE.Group();
        legPivot.position.set(0, 0, bp.mountZ);
        this.modelGroup.add(legPivot);

        const vPts = bp.pts.map(([x, y, z]) => new THREE.Vector3(sx * x, y, z));
        buildSegment(legPivot, vPts[0], vPts[1], 0.0022, 0.0017, mat.carbon);
        buildSegment(legPivot, vPts[1], vPts[2], 0.0017, 0.0013, mat.alloy);
        buildSegment(legPivot, vPts[2], vPts[3], 0.0012, 0.0008, mat.darkTitanium);

        // Articulated spherical knuckles at every leg bend
        mk(legPivot, jointGeo, mat.copper, [vPts[1].x, vPts[1].y, vPts[1].z], undefined, undefined, false);
        mk(legPivot, jointGeo, mat.alloy, [vPts[2].x, vPts[2].y, vPts[2].z], undefined, [0.82, 0.82, 0.82], false);

        this.legGroups.push(legPivot);
        this.legBasePitch.push(bp.basePitch);
      }
    }

    // --- E. 7-Segment Articulated Exoskeleton Abdomen + Airfoil Cerci ---
    const segCount = 7;
    const rawWeights = Array.from({ length: segCount }, (_, i) => 0.58 + 0.84 * (i / (segCount - 1)));
    const weightSum = rawWeights.reduce((acc, v) => acc + v, 0);
    for (let i = 0; i < segCount; i++) {
      this.abdWeights.push((rawWeights[i] / weightSum) * segCount);
    }

    // Sculpted airfoil blade shape for twin tail cerci
    const cercusShape = new THREE.Shape();
    cercusShape.moveTo(0, 0);
    cercusShape.quadraticCurveTo(0.0042, -0.012, 0.0028, -0.036);
    cercusShape.quadraticCurveTo(0.0012, -0.048, 0.0, -0.052);
    cercusShape.quadraticCurveTo(-0.0022, -0.032, -0.0020, -0.010);
    cercusShape.closePath();
    const cercusGeo = new THREE.ExtrudeGeometry(cercusShape, {
      depth: 0.0014,
      bevelEnabled: true,
      bevelThickness: 0.0006,
      bevelSize: 0.0006,
      bevelSegments: 2,
    });
    cercusGeo.rotateX(Math.PI / 2);

    let parentNode: THREE.Object3D = this.modelGroup;
    for (let i = 0; i < segCount; i++) {
      const segLen = 0.043;
      const r0 = 0.0128 * Math.pow(0.885, i);
      const r1 = 0.0128 * Math.pow(0.885, i + 1);
      const rMid = (r0 + r1) * 0.525;

      const piv = new THREE.Group();
      piv.rotation.order = 'YXZ';
      piv.position.set(0, i === 0 ? 0.001 : 0, i === 0 ? -0.109 : -segLen);
      parentNode.add(piv);

      // Barrel-contoured exoskeleton armor segment (strictly ascending y for outward LatheGeometry normals)
      const segPts = [
        new THREE.Vector2(r1 * 0.84, -segLen),
        new THREE.Vector2(r1 * 1.03, -segLen * 0.90),
        new THREE.Vector2(rMid, -segLen * 0.52),
        new THREE.Vector2(r0 * 1.02, -segLen * 0.12),
        new THREE.Vector2(r0 * 0.86, 0.0),
      ];
      const segGeo = new THREE.LatheGeometry(segPts, 16);
      segGeo.rotateX(Math.PI / 2);
      mk(piv, segGeo, i % 2 === 0 ? mat.titanium : mat.carbon, [0, 0, 0], undefined, [0.94, 1.04, 1.0]);

      // Fine dorsal ridge spine along top of each segment
      const ridgeGeo = new THREE.CapsuleGeometry(0.0013, segLen * 0.72, 4, 6);
      ridgeGeo.rotateX(Math.PI / 2);
      mk(piv, ridgeGeo, mat.darkTitanium, [0, rMid * 0.94, -segLen * 0.50], undefined, undefined, false);

      // Articulation collar ring
      mk(
        piv,
        new THREE.TorusGeometry(r0 * 0.98, 0.0013, 8, 16),
        i === 1 || i === 4 || i === 6 ? mat.copper : mat.alloy,
        [0, 0, -0.002],
        undefined,
        [0.95, 1.04, 1.0],
        false,
      );

      if (i === segCount - 1) {
        // Sculpted twin aerodynamic cerci blades + dorsal epiproct + flush ruby strobe
        for (const sx of [-1, 1] as const) {
          mk(
            piv,
            cercusGeo,
            mat.copper,
            [sx * 0.0045, 0.0012, -segLen + 0.002],
            [0.06, sx * -0.24, sx * 0.16],
            undefined,
            false,
          );
        }
        mk(piv, new THREE.ConeGeometry(0.0034, 0.016, 8), mat.darkTitanium, [0, 0.001, -segLen - 0.006], [-Math.PI / 2, 0, 0], undefined, false);
        mk(piv, new THREE.SphereGeometry(0.0036, 12, 10), mat.ledRed, [0, 0.0035, -segLen - 0.002], undefined, undefined, false);
      }

      this.abdSegments.push(piv);
      parentNode = piv;
    }

    // --- F. 4 High-Res Venated Aeroelastic Wings + Curved Spars + Spanwise Root Gimbals ---
    const rodGeo = new THREE.CylinderGeometry(0.0015, 0.0015, 1.0, 8);
    const hornGeo = new THREE.SphereGeometry(0.0028, 10, 8);
    const housingGeo = new THREE.CylinderGeometry(0.0068, 0.0074, 0.016, 14);
    housingGeo.rotateZ(Math.PI / 2); // Properly aligned along spanwise X axis!
    const collarGeo = new THREE.TorusGeometry(0.0066, 0.0014, 8, 16);
    collarGeo.rotateY(Math.PI / 2);
    const shaftGeo = new THREE.CylinderGeometry(0.0036, 0.0032, 0.016, 10);
    shaftGeo.rotateZ(Math.PI / 2);
    const haloGeo = new THREE.TorusGeometry(0.018, 0.0022, 8, 24);
    haloGeo.rotateY(Math.PI / 2);

    for (const cfg of WING_CONFIGS) {
      const vCnt = (WING_NS + 1) * (WING_NC + 1);
      const pos = new Float32Array(vCnt * 3);
      const col = new Float32Array(vCnt * 3);
      const uvs = new Float32Array(vCnt * 2);
      const idx: number[] = [];

      for (let i = 0; i <= WING_NS; i++) {
        for (let j = 0; j <= WING_NC; j++) {
          const k = i * (WING_NC + 1) + j;
          uvs[k * 2] = i / WING_NS;
          uvs[k * 2 + 1] = j / WING_NC; // v=0 Leading Edge, v=1 Trailing Edge
          col[k * 3] = 0.94;
          col[k * 3 + 1] = 0.97;
          col[k * 3 + 2] = 1.0;
        }
      }

      for (let i = 0; i < WING_NS; i++) {
        for (let j = 0; j < WING_NC; j++) {
          const a = i * (WING_NC + 1) + j;
          const b = (i + 1) * (WING_NC + 1) + j;
          const c = (i + 1) * (WING_NC + 1) + j + 1;
          const d = i * (WING_NC + 1) + j + 1;
          // Consistent +Y outward upper normals on BOTH left and right wings
          if (cfg.side > 0) {
            idx.push(a, b, d, b, c, d);
          } else {
            idx.push(a, d, b, b, d, c);
          }
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(vCnt * 3), 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      geo.setIndex(idx);

      const mesh = new THREE.Mesh(geo, this.wingBeautyMat);
      mesh.castShadow = false; // Spars cast crisp realistic shadows; avoids solid opaque translucent shadow
      mesh.frustumCulled = false;
      this.modelGroup.add(mesh);

      // Dynamically curved carbon spars locked directly to the deforming wing mesh
      const leadSpar = new CurvedSparMesh(WING_NS + 1, 0.0029, 0.0010, mat.carbon);
      const midSpar = new CurvedSparMesh(MID_SPAR_STEPS, 0.0016, 0.0007, mat.darkTitanium);
      this.modelGroup.add(leadSpar.mesh, midSpar.mesh);

      const pushrod = mk(this.modelGroup, rodGeo, mat.chrome, [0, 0, 0], undefined, undefined, false);
      pushrod.frustumCulled = false;
      const hornClevis = mk(this.modelGroup, hornGeo, mat.alloy, [0, 0, 0], undefined, undefined, false);

      // Spanwise CNC Pitch-Servo Gimbal Assembly
      const zm = cfg.isHind ? HIND_Z : FORE_Z;
      const ym = cfg.isHind ? HIND_Y : FORE_Y;
      const rootGimbal = new THREE.Group();
      rootGimbal.position.set(cfg.side * ROOT_X, ym, zm);
      this.modelGroup.add(rootGimbal);

      mk(rootGimbal, housingGeo, cfg.isHind ? mat.copper : mat.alloy, [0, 0, 0], undefined, undefined, false);
      mk(rootGimbal, collarGeo, mat.darkTitanium, [cfg.side * 0.006, 0, 0], undefined, undefined, false);

      const pitchRotor = new THREE.Group();
      rootGimbal.add(pitchRotor);
      mk(pitchRotor, shaftGeo, mat.titanium, [cfg.side * 0.007, 0, 0], undefined, undefined, false);

      const faultHalo = mk(rootGimbal, haloGeo, mat.faultMat, [cfg.side * 0.005, 0, 0], undefined, undefined, false);
      faultHalo.visible = false;

      const tipWorld = new THREE.Vector3();
      const vectorOriginWorld = new THREE.Vector3();
      this.wingTipWorlds.push(tipWorld);
      this.wingVectorOrigins.push(vectorOriginWorld);

      this.wings.push({
        ...cfg,
        mesh,
        geo,
        leadSpar,
        midSpar,
        rootGimbal,
        pitchRotor,
        faultHalo,
        pushrod,
        hornClevis,
        tipWorld,
        vectorOriginWorld,
        leadSpine: new Float32Array((WING_NS + 1) * 3),
        midSpine: new Float32Array(MID_SPAR_STEPS * 3),
        colorNeedsBeautyInit: true,
      });
    }

    // Batch static sub-meshes on modelGroup (including rigid head), legs, cranks & abdomen segments
    // to slash Draw Calls by ~60% across both main and shadow passes with 100% identical appearance.
    const dynamicNodes = new Set<THREE.Object3D>([
      this.crankFore,
      this.crankHind,
      ...this.legGroups,
      ...this.abdSegments,
    ]);
    for (const w of this.wings) {
      dynamicNodes.add(w.mesh);
      dynamicNodes.add(w.leadSpar.mesh);
      dynamicNodes.add(w.midSpar.mesh);
      dynamicNodes.add(w.pushrod);
      dynamicNodes.add(w.hornClevis);
      dynamicNodes.add(w.rootGimbal);
    }
    batchStaticMeshes(this.modelGroup, dynamicNodes);
    const emptyDyn = new Set<THREE.Object3D>();
    for (const leg of this.legGroups) batchStaticMeshes(leg, emptyDyn);
    // Only batch the last abdomen segment (tail + twin cerci + stinger share materials);
    // intermediate segments have 1 mesh per material so skipping avoids wasted matrix clones.
    if (this.abdSegments.length > 0) {
      const lastSeg = this.abdSegments[this.abdSegments.length - 1];
      batchStaticMeshes(lastSeg, emptyDyn);
    }

    // Initialize clean neutral geometry so frame 0 renders flawlessly before first telemetry packet
    this.setNeutralPose();
  }

  private alignSegment(mesh: THREE.Mesh, p1: THREE.Vector3, p2: THREE.Vector3, knownLen?: number): void {
    this._dir.subVectors(p2, p1);
    const len = knownLen ?? this._dir.length();
    if (!Number.isFinite(len) || len < 1e-5) return;
    mesh.position.addVectors(p1, p2).multiplyScalar(0.5);
    if (knownLen === undefined) mesh.scale.set(1, len, 1);
    mesh.quaternion.setFromUnitVectors(this._upY, this._dir.divideScalar(len));
  }

  public setNeutralPose(): void {
    this.craftRoot.position.set(0, 2.0, 0);
    this.craftRoot.quaternion.identity();
    this.craftRoot.updateMatrixWorld(true);
    this.updateKinematics({
      t: 0,
      psiF: 0,
      psiH: Math.PI * 0.5,
      fActHz: 0,
      airspeedMps: 0,
      thetaActDeg: [0, 0, 0, 0],
      abdActDeg: [0, 0],
      servoHealth: [1, 1, 1, 1],
      wingBendDeg: [0, 0, 0, 0],
      strips: [],
      showCpMap: false,
    });
  }

  public updateFromFrame(frame: SimFrame, showCpMap: boolean): void {
    const [px, py, pz] = frame.pos;
    const [qw, qx, qy, qz] = frame.quat;
    this.craftRoot.position.set(px, py, pz);
    this.craftRoot.quaternion.set(qx, qy, qz, qw).normalize();
    this.craftRoot.updateMatrixWorld(true);

    this.updateKinematics({
      t: frame.t,
      psiF: frame.psi_f,
      psiH: frame.psi_h,
      fActHz: frame.f_act_hz,
      airspeedMps: frame.telemetry.airspeed_mps,
      thetaActDeg: frame.theta_act_deg,
      abdActDeg: frame.abd_act_deg,
      servoHealth: frame.servo_health,
      wingBendDeg: frame.structural?.wing_bend_deg,
      liftForeN: frame.telemetry.lift_fore_N,
      liftHindN: frame.telemetry.lift_hind_N,
      strips: frame.strips,
      showCpMap,
    });
  }

  public updateKinematics(params: WingKinematicsInput): void {
    const {
      t, psiF, psiH, fActHz, airspeedMps,
      thetaActDeg, abdActDeg, servoHealth, wingBendDeg, liftForeN, liftHindN, strips, showCpMap,
    } = params;

    // 1) Tail navigation strobe pulse (clean aviation double-flash)
    const strobePhase = (t * 2.1) % 1.0;
    const flash = (strobePhase < 0.08 || (strobePhase > 0.16 && strobePhase < 0.24)) ? 3.8 : 0.45;
    this.tailLedMat.emissiveIntensity = flash;

    // 2) Dual Crank Drives
    this.crankFore.rotation.z = psiF;
    this.crankHind.rotation.z = psiH;
    const pinFX = -Math.sin(psiF) * 0.009;
    const pinFY = 0.033 + Math.cos(psiF) * 0.009;
    const pinHX = -Math.sin(psiH) * 0.009;
    const pinHY = 0.033 + Math.cos(psiH) * 0.009;

    // 3) Subtle airspeed-reactive leg streamlining (+X rotation sweeps ventral legs aft toward -Z)
    const legTuck = THREE.MathUtils.clamp(airspeedMps / 7.0, 0, 1) * 0.16;
    for (let i = 0; i < this.legGroups.length; i++) {
      this.legGroups[i].rotation.x = this.legBasePitch[i] + legTuck;
    }

    // 4) 7-Segment Articulated Abdomen (exact normalized deflection; -abdY swings tail to +X matching ubet_sim.py)
    const nAbd = this.abdSegments.length;
    const abdP = (abdActDeg[0] * DEG2RAD) / nAbd;
    const abdY = (abdActDeg[1] * DEG2RAD) / nAbd;
    for (let i = 0; i < nAbd; i++) {
      const w = this.abdWeights[i];
      const naturalArch = -0.014 * (1 - i / nAbd);
      this.abdSegments[i].rotation.set(abdP * w + naturalArch, -abdY * w, 0);
    }

    // 5) Shared Aero Wing Envelope (synced 1:1 with ubet_sim.py Gaussian cruiseW & Berman-Wang tanh feathering)
    const ampScale = THREE.MathUtils.clamp(fActHz / 2.2, 0, 1);
    const uRatio = airspeedMps / 2.2;
    const cruiseW = 1.0 - Math.exp(-(uRatio * uRatio));
    const ampGain = 1.10 - 0.45 * cruiseW;
    const pitchTrimGain = 0.22 + 0.78 * cruiseW;
    const freqRatio = THREE.MathUtils.clamp(fActHz / 12.0, 0, 1.15);
    const pronAmp = FEATH_NOM * freqRatio * cruiseW;
    const supAmp =
      FEATH_NOM * freqRatio +
      86 * DEG2RAD * (1 - cruiseW) * THREE.MathUtils.clamp(fActHz / 8.0, 0, 1);
    const invTanhBw = 1.0 / Math.tanh(1.8);

    // 6) Update all 4 Wings, Curved Spars, Pushrods, Root Gimbals & Vector Anchor Points in ONE pass
    for (const wing of this.wings) {
      const psi = wing.isHind ? psiH : psiF;
      const baseDih = (wing.isHind ? 2.0 : 4.0) * DEG2RAD;
      const thetaBias = (thetaActDeg[wing.wIdx] ?? 0) * DEG2RAD;
      const ampMod = THREE.MathUtils.clamp(1.0 + ampGain * thetaBias, 0.48, 1.55);
      const thetaPitchEff = thetaBias * pitchTrimGain;
      const beta = baseDih + AMP_NOM * ampScale * ampMod * Math.cos(psi);
      const cosB = Math.cos(beta);
      const sinB = Math.sin(beta);

      // Exact orthonormal 32 deg canted stroke-plane basis (e_s span, e_n stroke-normal, e_c chord)
      const eNx = -wing.side * sinB;
      const eNy = cosB * COS_CANT;
      const eNz = -cosB * SIN_CANT;

      const span = wing.isHind ? HIND_SPAN : FORE_SPAN;
      const zm = wing.isHind ? HIND_Z : FORE_Z;
      const ym = wing.isHind ? HIND_Y : FORE_Y;
      const degraded = (servoHealth[wing.wIdx] ?? 1) < 0.85;
      const bendTipRad = (wingBendDeg?.[wing.wIdx] ?? 0) * DEG2RAD;
      const tipBendN = Math.sin(bendTipRad) * span * 0.35;

      // Switch between crystal gossamer beauty material and scientific Cp heatmap material
      const useCp = showCpMap || degraded;
      wing.mesh.material = useCp ? this.wingCpMat : this.wingBeautyMat;

      // Fault warning halo
      wing.faultHalo.visible = degraded;
      if (degraded) {
        const pulse = 1.0 + 0.22 * Math.sin(t * 18);
        wing.faultHalo.scale.setScalar(pulse);
      }

      // Spanwise root pitch gimbal follows flap dihedral & feather twist cleanly
      wing.rootGimbal.rotation.z = wing.side * beta * 0.85;
      wing.pitchRotor.rotation.x = -thetaBias;

      // Offset left/right pushrods by +/-2.2mm on the crank pin so they never clip!
      const pinZ = zm + wing.side * 0.0022;
      if (wing.isHind) {
        this._pinH.set(pinHX, pinHY, pinZ);
      } else {
        this._pinF.set(pinFX, pinFY, pinZ);
      }

      // Compute 56% span force-vector anchor directly here (zero duplicate kinematics pass!)
      const sVec = 0.56;
      const rVec = sVec * span;
      const bendVec = tipBendN * (sVec * sVec);
      this._pMidOrigin.set(
        wing.side * (ROOT_X + rVec * cosB) + eNx * bendVec,
        ym + rVec * sinB * COS_CANT + eNy * bendVec,
        zm - rVec * sinB * SIN_CANT + eNz * bendVec,
      );
      wing.vectorOriginWorld.copy(this._pMidOrigin).applyMatrix4(this.modelGroup.matrixWorld);

      // Deform wing surface vertices & simultaneously harvest curved spar spines
      const posArr = wing.geo.attributes.position.array as Float32Array;
      const colArr = wing.geo.attributes.color.array as Float32Array;
      const writeColors = useCp || wing.colorNeedsBeautyInit;
      const sinPsi = Math.sin(psi);
      const sBw = Math.tanh(1.8 * sinPsi) * invTanhBw;
      const downMask = Math.max(0, sBw);
      const upMask = Math.max(0, -sBw);

      const lut = wing.isHind ? WING_LUT_HIND : WING_LUT_FORE;
      const twistDyn = -pronAmp * downMask + supAmp * upMask;
      // Fallback per-wing aeroelastic billow load when strip telemetry is omitted (include_strips=false)
      const pairLiftN = wing.isHind ? (liftHindN ?? 0) : (liftForeN ?? 0);
      const fallbackLoadBase = (pairLiftN / 16.0) * (0.45 + 0.55 * Math.abs(sinPsi));

      for (let i = 0; i <= WING_NS; i++) {
        const r = lut.r[i];
        const chord = lut.chord[i];
        const zQC = lut.zQC[i];
        const bendOff = tipBendN * lut.s2[i];

        const sx = wing.side * (ROOT_X + r * cosB);
        const sy = ym + r * sinB * COS_CANT;
        const sz = zm - r * sinB * SIN_CANT;

        const tw = thetaPitchEff + lut.twBase[i] + twistDyn * lut.twScale[i];
        const ct = Math.cos(tw);
        const st = Math.sin(tw);

        const sd = strips.length === 32 ? strips[wing.wIdx * 8 + lut.jStrip[i]] : undefined;

        if (writeColors) {
          if (useCp) {
            writeCpColor(sd ? sd.aoa : 6, sd ? sd.st : false, degraded, this._rgb);
          } else {
            // Natural biomimetic tint: warm basal amber glow -> crisp iridescent silver-cyan tip
            const basal = lut.basal[i];
            if (wing.isHind) {
              this._rgb[0] = 0.90 + 0.08 * basal;
              this._rgb[1] = 0.96 - 0.04 * basal;
              this._rgb[2] = 0.94 - 0.14 * basal;
            } else {
              this._rgb[0] = 0.90 + 0.05 * basal;
              this._rgb[1] = 0.95 - 0.02 * basal;
              this._rgb[2] = 0.99 - 0.10 * basal;
            }
          }
        }

        const fyVal = sd ? sd.fy : fallbackLoadBase * Math.sin(Math.PI * lut.s[i]);
        const billowScale = 0.022 * chord * Math.tanh(fyVal * 6.0);
        const corrDecay = lut.corrDecay[i];

        for (let j = 0; j <= WING_NC; j++) {
          const dz0 = WING_DZ_FAC[j] * chord;
          const camber = WING_CAMBER_FAC[j] * chord;
          const billow = billowScale * WING_U2[j];
          // Subtle biological wing pleating/corrugation that catches grazing rim lights
          const corrugation = corrDecay * WING_CORR_FAC[j];
          const hS = camber + billow + corrugation;

          // Project chord along canted stroke-plane chord axis e_c = (0, SIN_CANT, COS_CANT)
          // and thickness + elastic bending along orthogonal stroke-normal e_n
          const locC = zQC + dz0 * ct - hS * st;
          const locN = dz0 * st + hS * ct + bendOff;
          const vx = sx + eNx * locN;
          const vy = sy + SIN_CANT * locC + eNy * locN;
          const vz = sz + COS_CANT * locC + eNz * locN;

          const vIdx = i * (WING_NC + 1) + j;
          const o3 = vIdx * 3;
          posArr[o3] = vx;
          posArr[o3 + 1] = vy;
          posArr[o3 + 2] = vz;
          if (writeColors) {
            colArr[o3] = this._rgb[0];
            colArr[o3 + 1] = this._rgb[1];
            colArr[o3 + 2] = this._rgb[2];
          }

          // Capture exact Leading-Edge spine (j = 0) & Secondary Radial spine (j = 2)
          if (j === 0) {
            const s3 = i * 3;
            wing.leadSpine[s3] = vx;
            wing.leadSpine[s3 + 1] = vy;
            wing.leadSpine[s3 + 2] = vz;
          } else if (j === 2 && i < MID_SPAR_STEPS) {
            const s3 = i * 3;
            wing.midSpine[s3] = vx;
            wing.midSpine[s3 + 1] = vy;
            wing.midSpine[s3 + 2] = vz;
          }
        }
      }

      wing.geo.attributes.position.needsUpdate = true;
      if (writeColors) {
        wing.geo.attributes.color.needsUpdate = true;
        wing.colorNeedsBeautyInit = useCp;
      }

      // Exact analytic surface normals via span x chord tangents (eliminates 4x computeVertexNormals() scans/frame)
      const normArr = wing.geo.attributes.normal.array as Float32Array;
      const stride = WING_NC + 1;
      const nSign = wing.side;
      for (let i = 0; i <= WING_NS; i++) {
        const im = i > 0 ? i - 1 : 0;
        const ip = i < WING_NS ? i + 1 : WING_NS;
        for (let j = 0; j <= WING_NC; j++) {
          const jm = j > 0 ? j - 1 : 0;
          const jp = j < WING_NC ? j + 1 : WING_NC;
          const oIm = (im * stride + j) * 3;
          const oIp = (ip * stride + j) * 3;
          const oJm = (i * stride + jm) * 3;
          const oJp = (i * stride + jp) * 3;
          const tsx = posArr[oIp] - posArr[oIm];
          const tsy = posArr[oIp + 1] - posArr[oIm + 1];
          const tsz = posArr[oIp + 2] - posArr[oIm + 2];
          const tcx = posArr[oJp] - posArr[oJm];
          const tcy = posArr[oJp + 1] - posArr[oJm + 1];
          const tcz = posArr[oJp + 2] - posArr[oJm + 2];
          let nx = nSign * (tsy * tcz - tsz * tcy);
          let ny = nSign * (tsz * tcx - tsx * tcz);
          let nz = nSign * (tsx * tcy - tsy * tcx);
          const nLen = Math.hypot(nx, ny, nz);
          if (nLen > 1e-8) {
            const inv = 1 / nLen;
            nx *= inv; ny *= inv; nz *= inv;
          } else {
            nx = 0; ny = 1; nz = 0;
          }
          const o = (i * stride + j) * 3;
          normArr[o] = nx;
          normArr[o + 1] = ny;
          normArr[o + 2] = nz;
        }
      }
      wing.geo.attributes.normal.needsUpdate = true;

      // Lock dynamic curved spars directly onto the freshly computed membrane spines
      wing.leadSpar.updateFromSpine(wing.leadSpine);
      wing.midSpar.updateFromSpine(wing.midSpine);

      // Lock pushrod horn clevis directly onto 15% span station of the deformed leading-edge spar
      const hornIdx = Math.round(0.15 * WING_NS) * 3;
      this._pHorn.set(
        wing.leadSpine[hornIdx],
        wing.leadSpine[hornIdx + 1],
        wing.leadSpine[hornIdx + 2],
      );
      wing.hornClevis.position.copy(this._pHorn);
      this.alignSegment(wing.pushrod, wing.isHind ? this._pinH : this._pinF, this._pHorn);

      // World wingtip position directly from leading-edge tip vertex
      const tipIdx = WING_NS * 3;
      this._pTip.set(wing.leadSpine[tipIdx], wing.leadSpine[tipIdx + 1], wing.leadSpine[tipIdx + 2]);
      wing.tipWorld.copy(this._pTip).applyMatrix4(this.modelGroup.matrixWorld);
    }
  }

  public disposeExtraMaterials(): void {
    this.wingBeautyMat.dispose();
    this.wingCpMat.dispose();
  }
}

/* ============================================================================
 * 5. Atmospheric Test-Bay Arena & Precision Spatial Guides
 * ========================================================================== */

interface ArenaSystem {
  skyDome: THREE.Mesh;
  floorMesh: THREE.Mesh;
  floorUniforms: {
    uOrigin: { value: THREE.Vector2 };
    uCamPos: { value: THREE.Vector2 };
    uPingPos: { value: THREE.Vector2 };
    uPingAge: { value: number };
  };
  keyLight: THREE.DirectionalLight;
  targetMarker: THREE.Group;
  targetOuterRing: THREE.Mesh;
  targetInnerRing: THREE.Mesh;
  targetCore: THREE.Mesh;
  targetRingMat: THREE.MeshBasicMaterial;
  targetCoreMat: THREE.MeshBasicMaterial;
  targetFloorRing: THREE.Mesh;
  targetStem: THREE.Line;
  targetStemGeo: THREE.BufferGeometry;
  targetStemMat: THREE.LineBasicMaterial;
  plumbLine: THREE.Line;
  plumbGeo: THREE.BufferGeometry;
  plumbUniforms: { uOpacity: { value: number } };
  floorFootprint: THREE.Group;
  geDisk: THREE.Mesh;
  geUniforms: { uIntensity: { value: number }; uTime: { value: number } };
  refPathLine: THREE.Line;
  ghostLine: THREE.Line;
}

function createArenaSystem(scene: THREE.Scene): ArenaSystem {
  // 1) Atmospheric Gradient Sky Dome (seamless horizon blend)
  const skyDome = new THREE.Mesh(
    new THREE.SphereGeometry(115, 32, 20),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vDir;
        void main() {
          float h = clamp(vDir.y, -0.3, 1.0);
          vec3 below   = vec3(0.036, 0.048, 0.066);
          vec3 horizon = vec3(0.055, 0.078, 0.110);
          vec3 midSky  = vec3(0.034, 0.054, 0.084);
          vec3 zenith  = vec3(0.018, 0.028, 0.045);
          vec3 col = mix(horizon, midSky, smoothstep(0.0, 0.28, max(0.0, h)));
          col = mix(col, zenith, smoothstep(0.24, 0.85, max(0.0, h)));
          col = mix(below, col, smoothstep(-0.08, 0.02, h));
          // Subtle cool atmospheric horizon band
          float band = exp(-abs(h - 0.035) * 15.0) * 0.028;
          col += vec3(0.14, 0.38, 0.48) * band;
          gl_FragColor = vec4(pow(max(col, vec3(0.0)), vec3(2.2)), 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    }),
  );
  skyDome.renderOrder = -10;
  scene.add(skyDome);

  // 2) Balanced 4-Point Aerospace Studio Lighting + Following Shadow Frustum
  scene.add(new THREE.HemisphereLight(0xd4e8fa, 0x16202c, 0.92));

  const keyLight = new THREE.DirectionalLight(0xfff7ed, 2.45);
  keyLight.position.set(5.5, 11.0, 6.0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.bias = -0.00035;
  keyLight.shadow.normalBias = 0.012;
  keyLight.shadow.camera.near = 1.0;
  keyLight.shadow.camera.far = 48.0;
  // Tighter +/-5.5m frustum delivers ~2.7x higher shadow texel density around the dragonfly
  Object.assign(keyLight.shadow.camera, { left: -5.5, right: 5.5, top: 5.5, bottom: -5.5 });
  scene.add(keyLight);
  scene.add(keyLight.target);

  const rimCyan = new THREE.DirectionalLight(0x38e8d4, 1.25);
  rimCyan.position.set(-6.0, 4.0, -5.5);
  scene.add(rimCyan);

  const rimWarm = new THREE.DirectionalLight(0xff9b4a, 0.78);
  rimWarm.position.set(-4.5, 2.8, 5.0);
  scene.add(rimWarm);

  // 3) Unified Anti-Aliased Test-Bay Floor Shader (Grid + 2m/5m/10m Range Rings + Click Ping)
  const floorUniforms = {
    uOrigin: { value: new THREE.Vector2(0, 0) },
    uCamPos: { value: new THREE.Vector2(0, 0) },
    uPingPos: { value: new THREE.Vector2(0, 0) },
    uPingAge: { value: 9.0 },
  };
  const floorMat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      floorUniforms,
    ]),
    fog: true,
    vertexShader: `
      varying vec3 vW;
      #include <fog_pars_vertex>
      void main() {
        vec4 w = modelMatrix * vec4(position, 1.0);
        vW = w.xyz;
        vec4 mvPosition = viewMatrix * w;
        gl_Position = projectionMatrix * mvPosition;
        #include <fog_vertex>
      }
    `,
    fragmentShader: `
      uniform vec2 uOrigin;
      uniform vec2 uCamPos;
      uniform vec2 uPingPos;
      uniform float uPingAge;
      varying vec3 vW;
      #include <fog_pars_fragment>

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      // Smooth bilinear value noise (eliminates blocky pixel grain when zoomed in)
      float vnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
      }

      float gridAA(vec2 p, float stepSize, float lineWidth) {
        vec2 q = p / stepSize;
        vec2 deriv = max(fwidth(q), vec2(1e-4));
        vec2 g = abs(fract(q - 0.5) - 0.5) / deriv;
        float line = 1.0 - min(min(g.x, g.y) / lineWidth, 1.0);
        // Suppress moire when cell size approaches sub-pixel scale
        float aaFade = 1.0 - smoothstep(0.18, 0.55, max(deriv.x, deriv.y));
        return line * aaFade;
      }

      float ringAA(float dist, float radius, float widthPx) {
        float d = abs(dist - radius);
        float fw = max(fwidth(dist), 0.002);
        return 1.0 - smoothstep(0.0, fw * widthPx + 0.012, d);
      }

      void main() {
        vec2 wz = vW.xz;
        float distCraft = length(wz - uOrigin);
        float distHome = length(wz);

        // Subtle matte epoxy aerospace bay floor surface texture
        float micro = (vnoise(wz * 1.4) * 0.65 + vnoise(wz * 5.2) * 0.35 - 0.5) * 0.011;
        float spot = exp(-distCraft * distCraft / 42.0) * 0.026;

        // Multi-scale anti-aliased metric laser grid
        float gMajor = gridAA(wz, 1.0, 1.05);
        float gMinor = gridAA(wz, 0.25, 0.72) * smoothstep(8.5, 1.2, distCraft);

        // Built-in anti-aliased range rings (2m home emerald, 5m & 10m telemetry cyan)
        float r2  = ringAA(distHome, 2.0, 1.5);
        float r5  = ringAA(distHome, 5.0, 1.25);
        float r10 = ringAA(distHome, 10.0, 1.2);

        // Subtle world origin reference axes (fading softly beyond 14m)
        float axisFade = smoothstep(18.0, 3.0, distHome);
        float axisZ = smoothstep(0.016, 0.0, abs(wz.x)) * 0.26 * axisFade;
        float axisX = smoothstep(0.016, 0.0, abs(wz.y)) * 0.18 * axisFade;

        vec3 col = vec3(0.048, 0.058, 0.072) + micro + spot;
        col = mix(col, vec3(0.088, 0.125, 0.158), gMinor * 0.34);
        col = mix(col, vec3(0.135, 0.245, 0.295), gMajor * 0.46);
        col = mix(col, vec3(0.20, 0.68, 0.54), r2 * 0.44);
        col = mix(col, vec3(0.22, 0.58, 0.72), (r5 * 0.28 + r10 * 0.20));
        col = mix(col, vec3(0.76, 0.50, 0.22), axisZ);
        col = mix(col, vec3(0.22, 0.56, 0.68), axisX);

        // Shift+Click waypoint placement sonar ping ripple
        if (uPingAge < 0.72) {
          float pProg = uPingAge / 0.72;
          float pRad = 0.08 + pProg * 1.15;
          float pRing = ringAA(length(wz - uPingPos), pRad, 2.2) * (1.0 - pProg);
          col += vec3(0.22, 0.88, 0.68) * pRing * 0.72;
        }

        // Seamless distance blend into exact skyDome horizon color (camera-referenced so zoom-out stays crisp)
        vec3 horizon = vec3(0.055, 0.078, 0.110);
        float distFade = min(distCraft, length(wz - uCamPos));
        col = mix(col, horizon, smoothstep(16.0, 54.0, distFade));
        gl_FragColor = vec4(pow(max(col, vec3(0.0)), vec3(2.2)), 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        #include <fog_fragment>
      }
    `,
  });
  const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(260, 260), floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  scene.add(floorMesh);

  // Soft shadow receiver directly above floor shader (polygonOffset prevents grazing Z-fighting)
  const shadowFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(100, 100),
    new THREE.ShadowMaterial({
      opacity: 0.40,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }),
  );
  shadowFloor.rotation.x = -Math.PI / 2;
  shadowFloor.position.y = 0.003;
  shadowFloor.receiveShadow = true;
  scene.add(shadowFloor);

  // 4) Precision Holographic Waypoint Beacon (smoothly fades near craft to prevent clipping)
  const targetMarker = new THREE.Group();
  const targetRingMat = new THREE.MeshBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
  });
  const targetOuterRing = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.006, 8, 36), targetRingMat);
  targetOuterRing.rotation.x = Math.PI / 2;

  const targetInnerRing = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.004, 8, 28), targetRingMat);
  targetInnerRing.rotation.x = Math.PI / 2;

  const targetCoreMat = new THREE.MeshBasicMaterial({
    color: 0xf5a623,
    transparent: true,
    opacity: 0.72,
    wireframe: true,
    depthWrite: false,
  });
  const targetCore = new THREE.Mesh(new THREE.OctahedronGeometry(0.042), targetCoreMat);
  targetMarker.add(targetOuterRing, targetInnerRing, targetCore);
  scene.add(targetMarker);

  const targetFloorRing = new THREE.Mesh(
    new THREE.RingGeometry(0.17, 0.20, 36),
    new THREE.MeshBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  targetFloorRing.rotation.x = -Math.PI / 2;
  targetFloorRing.position.y = 0.014;
  scene.add(targetFloorRing);

  const targetStemGeo = new THREE.BufferGeometry();
  targetStemGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const targetStemMat = new THREE.LineBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.18,
    depthWrite: false,
  });
  const targetStem = new THREE.Line(targetStemGeo, targetStemMat);
  targetStem.frustumCulled = false;
  scene.add(targetStem);

  // 5) Smooth Vertex-Alpha Altitude Drop-Line (zero dashed-line flicker)
  const plumbGeo = new THREE.BufferGeometry();
  plumbGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  plumbGeo.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array([0.0, 1.0]), 1));
  const plumbUniforms = { uOpacity: { value: 0.36 } };
  const plumbLine = new THREE.Line(
    plumbGeo,
    new THREE.ShaderMaterial({
      uniforms: plumbUniforms,
      transparent: true,
      depthWrite: false,
      vertexShader: `
        attribute float aAlpha;
        varying float vA;
        void main() {
          vA = aAlpha;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform float uOpacity;
        varying float vA;
        void main() {
          float fade = smoothstep(0.0, 0.75, vA) * uOpacity;
          vec3 col = pow(vec3(0.96, 0.68, 0.22), vec3(2.2));
          gl_FragColor = vec4(col, fade);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    }),
  );
  plumbLine.frustumCulled = false;
  scene.add(plumbLine);

  // Subtle floor projection crosshair reticle
  const floorFootprint = new THREE.Group();
  floorFootprint.position.y = 0.015;
  const fpMat = new THREE.MeshBasicMaterial({
    color: 0xf5a623,
    transparent: true,
    opacity: 0.38,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const fpRing = new THREE.Mesh(new THREE.RingGeometry(0.068, 0.088, 28), fpMat);
  fpRing.rotation.x = -Math.PI / 2;
  const fpDot = new THREE.Mesh(new THREE.CircleGeometry(0.016, 16), fpMat);
  fpDot.rotation.x = -Math.PI / 2;
  floorFootprint.add(fpRing, fpDot);
  scene.add(floorFootprint);

  // 6) Soft Volumetric Ground-Effect Downwash Cushion Shader Disk
  const geUniforms = {
    uIntensity: { value: 0.0 },
    uTime: { value: 0.0 },
  };
  const geDisk = new THREE.Mesh(
    new THREE.PlaneGeometry(1.5, 1.5),
    new THREE.ShaderMaterial({
      uniforms: geUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv * 2.0 - 1.0;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform float uIntensity;
        uniform float uTime;
        varying vec2 vUv;
        void main() {
          float r = length(vUv);
          if (r > 1.0 || uIntensity < 0.005) discard;
          float envelope = (1.0 - smoothstep(0.18, 1.0, r)) * smoothstep(0.0, 0.22, r);
          float ripple = 0.55 + 0.45 * sin(r * 16.0 - uTime * 5.2);
          float core = exp(-r * r * 5.5) * 0.42;
          float alpha = (envelope * ripple * 0.65 + core) * uIntensity * 0.58;
          vec3 col = mix(vec3(0.16, 0.85, 0.68), vec3(0.32, 0.92, 0.96), r);
          gl_FragColor = vec4(pow(col, vec3(2.2)), alpha);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    }),
  );
  geDisk.rotation.x = -Math.PI / 2;
  geDisk.position.y = 0.012;
  geDisk.visible = false;
  scene.add(geDisk);

  // 7) Reference Path & A/B Ghost Comparison Trail
  const refPathLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineDashedMaterial({
      color: 0x34d399,
      dashSize: 0.22,
      gapSize: 0.16,
      transparent: true,
      opacity: 0.46,
      depthWrite: false,
    }),
  );
  scene.add(refPathLine);

  const ghostLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({
      color: 0xa78bfa,
      transparent: true,
      opacity: 0.68,
      depthWrite: false,
    }),
  );
  scene.add(ghostLine);

  return {
    skyDome,
    floorMesh,
    floorUniforms: floorMat.uniforms as typeof floorUniforms,
    keyLight,
    targetMarker,
    targetOuterRing,
    targetInnerRing,
    targetCore,
    targetRingMat,
    targetCoreMat,
    targetFloorRing,
    targetStem,
    targetStemGeo,
    targetStemMat,
    plumbLine,
    plumbGeo,
    plumbUniforms,
    floorFootprint,
    geDisk,
    geUniforms,
    refPathLine,
    ghostLine,
  };
}

/* ============================================================================
 * 6. Main DragonflyScene Controller (100% API-Compatible)
 * ========================================================================== */

interface TrailSample {
  x: number;
  y: number;
  z: number;
  speed: number;
  power: number;
  stall: number;
}

interface RibbonSample {
  x: number;
  y: number;
  z: number;
  color: RGBTuple;
}

interface KinematicBufferSlot {
  wallMs: number;
  t: number;
  pos: THREE.Vector3;
  quat: THREE.Quaternion;
  psiF: number;
  psiH: number;
  fActHz: number;
  airspeedMps: number;
  liftForeN: number;
  liftHindN: number;
  geNorm: number;
  theta: [number, number, number, number];
  abd: [number, number];
  bend: [number, number, number, number];
}

const KIN_BUF_CAP = 16;
const RENDER_DELAY_MS = 18;
const MAX_ADAPTIVE_DELAY_MS = 85;

/** Compute adaptive jitter-buffer delay from observed stepped arrival interval (18 ms @ 100 Hz, widens for 50 Hz / slow-mo). */
export function computeAdaptiveJitterDelayMs(emaStepWallMs: number): number {
  return THREE.MathUtils.clamp(emaStepWallMs * 1.55, RENDER_DELAY_MS, MAX_ADAPTIVE_DELAY_MS);
}

/** Compact non-pose visual signature used to wake paused 3D rendering on thermal/waypoint/fault/vector/Cp/wind edits. */
export function computeNonPoseVisualSig(
  frame: SimFrame,
  showVectors: boolean,
  hasVectorData: boolean,
  showCpMap: boolean,
  showWind: boolean,
): string {
  const ph = frame.physics;
  const thOn = ph?.thermal_on ? 1 : 0;
  const thC = ph?.thermal_center;
  const thSig = thOn ? `${thC?.[0] ?? 0},${thC?.[1] ?? 0},${ph?.thermal_radius ?? 2.2}` : '0';
  const tp = frame.target_pos;
  const sh = frame.servo_health;
  const wps = frame.session?.waypoints;
  const wpN = wps?.length ?? 0;
  let wpHash = 0;
  if (wps && wpN > 0) {
    for (let i = 0; i < wpN; i++) {
      const w = wps[i];
      wpHash += (i + 1) * (w[0] * 1.13 + w[1] * 2.71 + w[2] * 3.17);
    }
  }
  let stripSig = `${frame.strips.length}`;
  if ((showVectors || showCpMap) && frame.strips.length === 32) {
    let fySum = 0;
    let aoaSum = 0;
    let stCnt = 0;
    for (let i = 0; i < 32; i++) {
      const sd = frame.strips[i];
      fySum += sd.fy;
      aoaSum += sd.aoa;
      if (sd.st) stCnt += 1;
    }
    stripSig = `32:${fySum.toFixed(2)}:${aoaSum.toFixed(1)}:${stCnt}`;
  }
  const windSig = showWind
    ? `${frame.wind_world[0].toFixed(2)},${frame.wind_world[1].toFixed(2)},${frame.wind_world[2].toFixed(2)}`
    : '';
  const gePct = ph?.ground_effect_pct ?? 0;
  return `${frame.control_mode}|${frame.flight_phase}|${tp[0].toFixed(3)},${tp[1].toFixed(3)},${tp[2].toFixed(3)}|${thSig}|${wpN}:${frame.session?.waypoint_idx ?? 0}:${frame.session?.waypoint_patrol ? 1 : 0}:${wpHash.toFixed(2)}|${(sh[0] ?? 1).toFixed(2)},${(sh[1] ?? 1).toFixed(2)},${(sh[2] ?? 1).toFixed(2)},${(sh[3] ?? 1).toFixed(2)}|${hasVectorData ? 1 : 0}:${showCpMap ? 1 : 0}:${stripSig}|${windSig}|${gePct.toFixed(1)}`;
}

/** Zero-GC 16-slot adaptive timestamp jitter buffer for smooth 60/120/144 Hz resampling across 50/100 Hz & slow-mo. */
export class KinematicJitterBuffer {
  private readonly ring: KinematicBufferSlot[] = Array.from({ length: KIN_BUF_CAP }, () => ({
    wallMs: 0,
    t: 0,
    pos: new THREE.Vector3(0, 2.0, 0),
    quat: new THREE.Quaternion(),
    psiF: 0,
    psiH: Math.PI * 0.5,
    fActHz: 0,
    airspeedMps: 0,
    liftForeN: 0,
    liftHindN: 0,
    geNorm: 0,
    theta: [0, 0, 0, 0],
    abd: [0, 0],
    bend: [0, 0, 0, 0],
  }));
  private head = 0;
  private count = 0;
  private _lastPushT = -1;
  private emaStepWallMs = 10.0;

  public get length(): number {
    return this.count;
  }

  public get lastPushT(): number {
    return this._lastPushT;
  }

  public get effectiveDelayMs(): number {
    return computeAdaptiveJitterDelayMs(this.emaStepWallMs);
  }

  public clear(): void {
    this.head = 0;
    this.count = 0;
    this._lastPushT = -1;
    this.emaStepWallMs = 10.0;
  }

  public push(frame: SimFrame, wallMs = performance.now()): void {
    if (!frame.running || frame.flight_phase === 'CRASHED') return;
    if (this.count > 0) {
      const prevSlot = this.ring[(this.head - 1 + KIN_BUF_CAP) % KIN_BUF_CAP];
      if (frame.t === prevSlot.t) return;
      const dist = Math.hypot(
        frame.pos[0] - prevSlot.pos.x,
        frame.pos[1] - prevSlot.pos.y,
        frame.pos[2] - prevSlot.pos.z,
      );
      if (frame.t < prevSlot.t - 0.05 || dist > 1.25) {
        this.clear();
      }
    }

    const slot = this.ring[this.head];
    const prevSlot = this.count > 0 ? this.ring[(this.head - 1 + KIN_BUF_CAP) % KIN_BUF_CAP] : null;
    const dtSim = prevSlot ? THREE.MathUtils.clamp(frame.t - prevSlot.t, 0.001, 0.12) : 0.01;

    if (prevSlot) {
      const rawWallDt = wallMs - prevSlot.wallMs;
      if (rawWallDt >= 4.0 && rawWallDt <= 120.0) {
        this.emaStepWallMs = this.emaStepWallMs * 0.78 + rawWallDt * 0.22;
      }
      slot.wallMs = Math.max(wallMs, prevSlot.wallMs + 0.5);
    } else {
      slot.wallMs = wallMs;
    }
    slot.t = frame.t;
    slot.pos.set(frame.pos[0], frame.pos[1], frame.pos[2]);
    const [qw, qx, qy, qz] = frame.quat;
    slot.quat.set(qx, qy, qz, qw).normalize();
    if (prevSlot) {
      slot.psiF = unwrapWingPhase(prevSlot.psiF, frame.psi_f, frame.f_act_hz, dtSim);
      slot.psiH = unwrapWingPhase(prevSlot.psiH, frame.psi_h, frame.f_act_hz, dtSim);
    } else {
      slot.psiF = frame.psi_f;
      slot.psiH = frame.psi_h;
    }
    slot.fActHz = frame.f_act_hz;
    slot.airspeedMps = frame.telemetry.airspeed_mps;
    slot.liftForeN = frame.telemetry.lift_fore_N;
    slot.liftHindN = frame.telemetry.lift_hind_N;
    const gePct = frame.physics?.ground_effect_pct ?? 0;
    slot.geNorm = THREE.MathUtils.clamp((gePct - 1.2) / 22.0, 0, 1);
    const wb = frame.structural?.wing_bend_deg;
    for (let i = 0; i < 4; i++) {
      slot.theta[i] = frame.theta_act_deg[i] ?? 0;
      slot.bend[i] = wb?.[i] ?? 0;
    }
    slot.abd[0] = frame.abd_act_deg[0] ?? 0;
    slot.abd[1] = frame.abd_act_deg[1] ?? 0;

    this.head = (this.head + 1) % KIN_BUF_CAP;
    if (this.count < KIN_BUF_CAP) this.count += 1;
    this._lastPushT = frame.t;
  }

  public sample(
    nowMs: number,
    outPos: THREE.Vector3,
    outQuat: THREE.Quaternion,
    outKin: {
      t: number;
      psiF: number;
      psiH: number;
      fActHz: number;
      airspeedMps: number;
      liftForeN?: number;
      liftHindN?: number;
    },
    outTheta: number[],
    outAbd: number[],
    outBend: number[],
  ): { sampled: boolean; geNorm: number; underrun: boolean } {
    if (this.count < 2) return { sampled: false, geNorm: 0, underrun: false };
    const renderT = nowMs - this.effectiveDelayMs;
    const oldestIdx = (this.head - this.count + KIN_BUF_CAP) % KIN_BUF_CAP;
    const newestIdx = (this.head - 1 + KIN_BUF_CAP) % KIN_BUF_CAP;
    const oldest = this.ring[oldestIdx];
    const newest = this.ring[newestIdx];

    let slotA = oldest;
    let slotB = newest;
    let alpha = 1.0;
    let underrun = false;

    if (renderT <= oldest.wallMs) {
      slotA = oldest;
      slotB = oldest;
      alpha = 0.0;
    } else if (renderT >= newest.wallMs) {
      slotA = newest;
      slotB = newest;
      alpha = 1.0;
      underrun = true;
    } else {
      for (let k = 0; k < this.count - 1; k++) {
        const a = this.ring[(oldestIdx + k) % KIN_BUF_CAP];
        const b = this.ring[(oldestIdx + k + 1) % KIN_BUF_CAP];
        if (renderT >= a.wallMs && renderT <= b.wallMs) {
          slotA = a;
          slotB = b;
          const span = Math.max(0.1, b.wallMs - a.wallMs);
          alpha = THREE.MathUtils.clamp((renderT - a.wallMs) / span, 0, 1);
          break;
        }
      }
    }

    outPos.lerpVectors(slotA.pos, slotB.pos, alpha);
    outQuat.slerpQuaternions(slotA.quat, slotB.quat, alpha);
    outKin.t = slotA.t + (slotB.t - slotA.t) * alpha;
    outKin.psiF = slotA.psiF + (slotB.psiF - slotA.psiF) * alpha;
    outKin.psiH = slotA.psiH + (slotB.psiH - slotA.psiH) * alpha;
    outKin.fActHz = slotA.fActHz + (slotB.fActHz - slotA.fActHz) * alpha;
    outKin.airspeedMps = slotA.airspeedMps + (slotB.airspeedMps - slotA.airspeedMps) * alpha;
    outKin.liftForeN = slotA.liftForeN + (slotB.liftForeN - slotA.liftForeN) * alpha;
    outKin.liftHindN = slotA.liftHindN + (slotB.liftHindN - slotA.liftHindN) * alpha;
    const geNorm = slotA.geNorm + (slotB.geNorm - slotA.geNorm) * alpha;
    for (let i = 0; i < 4; i++) {
      outTheta[i] = slotA.theta[i] + (slotB.theta[i] - slotA.theta[i]) * alpha;
      outBend[i] = slotA.bend[i] + (slotB.bend[i] - slotA.bend[i]) * alpha;
    }
    outAbd[0] = slotA.abd[0] + (slotB.abd[0] - slotA.abd[0]) * alpha;
    outAbd[1] = slotA.abd[1] + (slotB.abd[1] - slotA.abd[1]) * alpha;
    return { sampled: true, geNorm, underrun };
  }
}

export class DragonflyScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;

  private readonly textures: TextureBundle;
  private readonly rig: DragonflyRig;
  private readonly arena: ArenaSystem;
  private readonly flow: AirflowVisuals;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;

  // Trail history ring buffer & zero-GC reusable ribbon pool
  private readonly trailRing: TrailSample[];
  private trailHead = 0;
  private trailCount = 0;
  private readonly flatTrailBuf = new Float32Array(MAX_TRAIL * 3);
  private readonly flatTrailView: TrailFlatView = { data: this.flatTrailBuf, count: 0 };
  private trailDirty = true;
  private lastTrailColorMode: TrailColorMode = 'speed';
  private lastShowTrails = true;
  private readonly ribbonPool: RibbonSample[];
  private readonly ribbonActive: RibbonSample[] = [];
  private readonly wingLifts = [0, 0, 0, 0];
  private readonly wingThrusts = [0, 0, 0, 0];
  private readonly wingStalled = [false, false, false, false];
  private hasVectorData = false;
  private readonly zero4 = [0, 0, 0, 0];
  private readonly false4 = [false, false, false, false];
  private lastRefPathSig = '';
  private billboardsFreshThisFrame = false;
  private chaseDist = 2.38;
  private smoothChaseDist = 2.38;
  private smoothChaseYaw = 0;
  private chaseYawInit = false;
  private shadowNeedsUpdate = true;
  private shadowForceImmediate = true;
  private lastShadowUpdateMs = 0;
  private sceneDirty = true;
  private isSimRunning = true;
  private lastOverlaySig = '';
  private lastVisualSig = '';
  private pendingVortexStep: {
    windWorld: [number, number, number];
    flapHz: number;
    isStall: boolean;
    advance: boolean;
    simDt: number;
  } | null = null;
  private nonVortexBillboardsFresh = false;
  private readonly lastCamPos = new THREE.Vector3(999, 999, 999);
  private readonly lastCamQuat = new THREE.Quaternion();
  private readonly lastShadowSnap = new Float64Array(15);
  private hasShadowSnap = false;

  // Public Toggles & Callbacks
  public showVectors = false;
  public showWind = true;
  public showVortex = true;
  public showCpMap = false;
  public showTrails = true;
  public showRefPath = true;
  public trailColorMode: TrailColorMode = 'speed';
  public cameraMode: CameraPreset = 'chase';
  public directWaypointClick = false;
  public blockGroundClick = false;
  public waypointBounds: { xz: [number, number]; y: [number, number] } = { xz: [-20, 20], y: [0.5, 9.0] };
  public getWaypointAltM: () => number = () => 2.2;
  public onGroundWaypointClick?: (pos: [number, number, number]) => void;
  public onOrbitStateChange?: (userOrbiting: boolean) => void;

  // Input & Lifecycle
  private resizeObserver: ResizeObserver | null = null;
  private lastViewportW = 0;
  private lastViewportH = 0;
  private lastDpr = 0;
  private contextLost = false;
  private lastRenderMs = performance.now();
  private ambientTime = 0;
  private shiftDownPos: { x: number; y: number } | null = null;
  private orbitDragStart: { x: number; y: number } | null = null;
  private readonly raycaster = new THREE.Raycaster();
  private readonly mouseNdc = new THREE.Vector2();

  // Smooth Camera & Adaptive Timestamp-Buffered Kinematic Interpolation (zero 3:2 60/100 Hz or slow-mo stutter)
  private userOrbiting = false;
  private hasInitialFrame = false;
  private lastSimT = -1;
  private lastFrameWallMs = performance.now();
  private frameIntervalS = 0.010;
  private poseElapsedS = 0;
  private poseInterpActive = false;
  private readonly kinBuf = new KinematicJitterBuffer();
  private curGeNorm = 0;
  private readonly prevPosePos = new THREE.Vector3(0, 2.0, 0);
  private readonly targetPosePos = new THREE.Vector3(0, 2.0, 0);
  private readonly prevPoseQuat = new THREE.Quaternion();
  private readonly targetPoseQuat = new THREE.Quaternion();

  // Pre-allocated zero-GC kinematic snapshots for full sub-frame wing/abdomen interpolation
  private readonly prevKin = {
    t: 0, psiF: 0, psiH: Math.PI * 0.5, fActHz: 0, airspeedMps: 0, liftForeN: 0, liftHindN: 0,
    theta: [0, 0, 0, 0], abd: [0, 0], bend: [0, 0, 0, 0],
  };
  private readonly targetKin = {
    t: 0, psiF: 0, psiH: Math.PI * 0.5, fActHz: 0, airspeedMps: 0, liftForeN: 0, liftHindN: 0,
    theta: [0, 0, 0, 0], abd: [0, 0], bend: [0, 0, 0, 0],
  };
  private readonly curTheta = [0, 0, 0, 0];
  private readonly curAbd = [0, 0];
  private readonly curBend = [0, 0, 0, 0];
  private readonly curServoHealth = [1, 1, 1, 1];
  private readonly curKin: WingKinematicsInput = {
    t: 0, psiF: 0, psiH: Math.PI * 0.5, fActHz: 0, airspeedMps: 0, liftForeN: 0, liftHindN: 0,
    thetaActDeg: this.curTheta,
    abdActDeg: this.curAbd,
    servoHealth: this.curServoHealth,
    wingBendDeg: this.curBend,
    strips: [],
    showCpMap: false,
  };
  private readonly lastBillboardCamPos = new THREE.Vector3(999, 999, 999);
  private readonly lastCraftPos = new THREE.Vector3();
  private hasLastCraftPos = false;
  private lastYawRad = 0;
  private readonly smoothTarget = new THREE.Vector3(0, 2.0, 0);
  private readonly craftForward = new THREE.Vector3(0, 0, 1);
  private readonly fpvForward = new THREE.Vector3(0, 0, 1);
  private readonly fpvBodyUp = new THREE.Vector3(0, 1, 0);
  private readonly fpvUp = new THREE.Vector3(0, 1, 0);
  private readonly headWorld = new THREE.Vector3();
  private readonly lookWorld = new THREE.Vector3();
  private readonly desPos = new THREE.Vector3();
  private readonly camDelta = new THREE.Vector3();
  private readonly lightRight = new THREE.Vector3();
  private readonly lightUp = new THREE.Vector3();
  private readonly lightDir = new THREE.Vector3(5.5, 11.0, 6.0).normalize();
  private readonly worldUp = new THREE.Vector3(0, 1, 0);

  // Spherical Eased Preset Transition State (orbits cleanly around craft without clipping)
  private transitionActive = false;
  private transitionElapsed = 0;
  private readonly transitionDuration = 0.38;
  private readonly transStartSph = new THREE.Spherical();
  private readonly transEndSph = new THREE.Spherical();
  private readonly transCurSph = new THREE.Spherical();
  private readonly transTmpVec = new THREE.Vector3();

  // Bound event listeners for leak-free cleanup in dispose()
  private readonly handlePointerDown: (ev: PointerEvent) => void;
  private readonly handlePointerMove: (ev: PointerEvent) => void;
  private readonly handlePointerUp: (ev: PointerEvent) => void;
  private readonly handleWindowPointerUp: () => void;
  private readonly handlePointerCancel: () => void;
  private readonly handleWheel: (ev: WheelEvent) => void;
  private readonly handleDblClick: () => void;
  private readonly handleContextLost: (ev: Event) => void;
  private readonly handleContextRestored: () => void;

  constructor(canvas: HTMLCanvasElement, container: HTMLElement) {
    this.canvas = canvas;
    this.container = container;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(HORIZON_HEX);
    this.scene.fog = new THREE.FogExp2(HORIZON_HEX, 0.014);
    this.envRenderTarget = createStudioEnvMap(this.renderer);
    this.scene.environment = this.envRenderTarget.texture;

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.04, 180);
    this.camera.position.set(1.65, 2.75, -2.05);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.dampingFactor = 0.075;
    // Allow underside ventral inspection while clamping camera height above floor in render()
    this.controls.maxPolarAngle = Math.PI * 0.62;
    this.controls.minDistance = 0.42;
    this.controls.maxDistance = 26.0;
    this.controls.target.set(0, 2.0, 0);

    // Precompute light-space ortho basis for swim-free shadow texel snapping
    this.lightRight.crossVectors(this.worldUp, this.lightDir).normalize();
    this.lightUp.crossVectors(this.lightDir, this.lightRight).normalize();

    const markUserOrbit = () => {
      if (!this.userOrbiting) {
        this.userOrbiting = true;
        this.onOrbitStateChange?.(true);
      }
      this.transitionActive = false;
      this.sceneDirty = true;
    };

    // Direct click in Waypoint mode OR Shift+Click in Auto mode (never detaches chase follow on stationary click!)
    this.handlePointerDown = (ev: PointerEvent) => {
      this.sceneDirty = true;
      if (ev.button === 0) {
        this.orbitDragStart = { x: ev.clientX, y: ev.clientY };
      } else {
        this.orbitDragStart = null;
      }
      if (ev.button !== 0 || this.blockGroundClick) {
        this.shiftDownPos = null;
        return;
      }
      const armed = this.directWaypointClick || ev.shiftKey;
      this.shiftDownPos = armed ? { x: ev.clientX, y: ev.clientY } : null;
    };
    this.handlePointerMove = (ev: PointerEvent) => {
      if (!this.orbitDragStart || (ev.buttons & 1) === 0) return;
      const dist = Math.hypot(ev.clientX - this.orbitDragStart.x, ev.clientY - this.orbitDragStart.y);
      if (dist > 5) {
        this.orbitDragStart = null;
        markUserOrbit();
      }
    };
    this.handleWheel = (ev: WheelEvent) => {
      this.sceneDirty = true;
      if (this.cameraMode === 'chase' && !this.userOrbiting) {
        // Zoom cleanly in chase mode without detaching auto-follow (OrbitControls.enableZoom is disabled in auto-chase)
        const factor = ev.deltaY > 0 ? 1.08 : 0.925;
        this.chaseDist = THREE.MathUtils.clamp(this.chaseDist * factor, 0.85, 12.0);
        this.transitionActive = false;
      }
    };
    this.handlePointerCancel = () => {
      this.orbitDragStart = null;
      this.shiftDownPos = null;
    };
    this.handleWindowPointerUp = () => {
      this.orbitDragStart = null;
      this.shiftDownPos = null;
    };
    this.handlePointerUp = (ev: PointerEvent) => {
      this.orbitDragStart = null;
      if (ev.button !== 0 || this.blockGroundClick || !this.shiftDownPos || !this.onGroundWaypointClick) {
        this.shiftDownPos = null;
        return;
      }
      if (!this.directWaypointClick && !ev.shiftKey) {
        this.shiftDownPos = null;
        return;
      }
      const distPx = Math.hypot(ev.clientX - this.shiftDownPos.x, ev.clientY - this.shiftDownPos.y);
      this.shiftDownPos = null;
      if (distPx > 5) return;

      const rect = this.canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      this.mouseNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.mouseNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.mouseNdc, this.camera);
      const hits = this.raycaster.intersectObject(this.arena.floorMesh);
      if (hits.length > 0) {
        const pt = hits[0].point;
        const [xzLo, xzHi] = this.waypointBounds.xz;
        const [yLo, yHi] = this.waypointBounds.y;
        const wx = Math.max(xzLo, Math.min(xzHi, Math.round(pt.x * 10) / 10));
        const wz = Math.max(xzLo, Math.min(xzHi, Math.round(pt.z * 10) / 10));
        const alt = Math.max(yLo, Math.min(yHi, Math.round(this.getWaypointAltM() * 10) / 10));

        // Visual sonar ping feedback on floor shader
        this.arena.floorUniforms.uPingPos.value.set(wx, wz);
        this.arena.floorUniforms.uPingAge.value = 0.0;
        this.sceneDirty = true;
        this.onGroundWaypointClick([wx, alt, wz]);
      }
    };
    this.handleDblClick = () => {
      if (!this.directWaypointClick && this.cameraMode !== 'fpv') {
        this.setCameraPreset(this.cameraMode);
      }
    };
    this.handleContextLost = (ev: Event) => {
      ev.preventDefault();
      this.contextLost = true;
    };
    this.handleContextRestored = () => {
      this.contextLost = false;
      if (this.envRenderTarget) {
        this.envRenderTarget.dispose();
        this.envRenderTarget = null;
      }
      this.envRenderTarget = createStudioEnvMap(this.renderer);
      this.scene.environment = this.envRenderTarget.texture;
      for (const tex of this.textures.all) {
        tex.needsUpdate = true;
      }
      this.flow.markTexturesDirty();
      this.shadowNeedsUpdate = true;
      this.shadowForceImmediate = true;
      this.sceneDirty = true;
      this.lastViewportW = 0;
      this.resize();
    };
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('pointermove', this.handlePointerMove);
    canvas.addEventListener('pointerup', this.handlePointerUp);
    canvas.addEventListener('pointercancel', this.handlePointerCancel);
    window.addEventListener('pointerup', this.handleWindowPointerUp);
    window.addEventListener('pointercancel', this.handleWindowPointerUp);
    canvas.addEventListener('wheel', this.handleWheel, { passive: true });
    canvas.addEventListener('dblclick', this.handleDblClick);
    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }

    // Build Assets, Arena, Biomimetic Dragonfly Rig & Optical Airflow
    this.textures = createTextureBundle();
    this.arena = createArenaSystem(this.scene);
    this.rig = new DragonflyRig(this.textures);
    this.scene.add(this.rig.craftRoot);
    this.flow = new AirflowVisuals(this.scene);

    // Pre-allocate zero-GC trail ring buffer & flight ribbon pool
    this.trailRing = Array.from({ length: MAX_TRAIL }, () => ({
      x: 0,
      y: 0,
      z: 0,
      speed: 0,
      power: 0,
      stall: 0,
    }));
    this.ribbonPool = Array.from({ length: MAX_TRAIL }, () => ({
      x: 0,
      y: 0,
      z: 0,
      color: [0, 0, 0] as RGBTuple,
    }));

    this.resize();
  }

  public setReferencePath(points: [number, number, number][]): void {
    const len = points?.length ?? 0;
    let sig = '';
    if (len >= 2) {
      // Sample up to 7 evenly distributed checkpoints so intermediate path edits never collide
      const parts: string[] = [String(len)];
      const nChecks = Math.min(7, len);
      for (let k = 0; k < nChecks; k++) {
        const idx = nChecks === 1 ? 0 : Math.round((k * (len - 1)) / (nChecks - 1));
        const p = points[idx];
        parts.push(`${p[0]},${p[1]},${p[2]}`);
      }
      sig = parts.join('|');
    }
    if (sig === this.lastRefPathSig) {
      this.arena.refPathLine.visible = this.showRefPath && len >= 2;
      return;
    }
    this.lastRefPathSig = sig;
    this.sceneDirty = true;

    this.arena.refPathLine.geometry.dispose();
    if (len < 2) {
      this.arena.refPathLine.geometry = new THREE.BufferGeometry();
      this.arena.refPathLine.visible = false;
      return;
    }

    const arr = new Float32Array(len * 3);
    for (let i = 0; i < len; i++) {
      arr[i * 3] = points[i][0];
      arr[i * 3 + 1] = points[i][1];
      arr[i * 3 + 2] = points[i][2];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    this.arena.refPathLine.geometry = geo;
    this.arena.refPathLine.computeLineDistances();
    this.arena.refPathLine.visible = this.showRefPath;
  }

  public setGhostTrail(points: [number, number, number][] | null): void {
    this.sceneDirty = true;
    this.arena.ghostLine.geometry.dispose();
    if (!points || points.length < 2) {
      this.arena.ghostLine.geometry = new THREE.BufferGeometry();
      this.arena.ghostLine.visible = false;
      return;
    }
    const arr = new Float32Array(points.length * 3);
    for (let i = 0; i < points.length; i++) {
      arr[i * 3] = points[i][0];
      arr[i * 3 + 1] = points[i][1];
      arr[i * 3 + 2] = points[i][2];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    this.arena.ghostLine.geometry = geo;
    this.arena.ghostLine.visible = true;
  }

  public getLiveTrailPoints(): [number, number, number][] {
    const out: [number, number, number][] = new Array(this.trailCount);
    const start = (this.trailHead - this.trailCount + MAX_TRAIL) % MAX_TRAIL;
    for (let i = 0; i < this.trailCount; i++) {
      const s = this.trailRing[(start + i) % MAX_TRAIL];
      out[i] = [s.x, s.y, s.z];
    }
    return out;
  }

  /** Zero-GC flat Float32Array view ([x0,y0,z0,...]) for 30/60 Hz radar rendering. */
  public getLiveTrailFlat(): TrailFlatView {
    const n = this.trailCount;
    const start = (this.trailHead - n + MAX_TRAIL) % MAX_TRAIL;
    const buf = this.flatTrailBuf;
    for (let i = 0; i < n; i++) {
      const s = this.trailRing[(start + i) % MAX_TRAIL];
      const o = i * 3;
      buf[o] = s.x;
      buf[o + 1] = s.y;
      buf[o + 2] = s.z;
    }
    this.flatTrailView.count = n;
    return this.flatTrailView;
  }

  public clearTrails(): void {
    this.trailHead = 0;
    this.trailCount = 0;
    this.flatTrailView.count = 0;
    this.trailDirty = true;
    this.sceneDirty = true;
    this.ribbonActive.length = 0;
    this.flow.clearFlightTrail();
    this.flow.resetVortexTrails();
  }

  private clearKinematicBuffer(): void {
    this.kinBuf.clear();
  }

  /**
   * Ingest every incoming WS frame into a zero-GC 16-slot adaptive timestamp ring buffer
   * so 60/120/144 Hz display renders resample uniformly across 50/100 Hz & slow-mo with ZERO stutter.
   */
  public pushKinematicSample(frame: SimFrame, wallMs = performance.now()): void {
    this.kinBuf.push(frame, wallMs);
  }

  private checkShadowDirtyFromCurrentRig(): boolean {
    const p = this.rig.craftRoot.position;
    const q = this.rig.craftRoot.quaternion;
    const s = this.lastShadowSnap;
    let dirty = !this.hasShadowSnap;
    const eps = 1e-4;
    if (
      dirty ||
      Math.abs(s[0] - p.x) > eps ||
      Math.abs(s[1] - p.y) > eps ||
      Math.abs(s[2] - p.z) > eps ||
      Math.abs(s[3] - q.x) > eps ||
      Math.abs(s[4] - q.y) > eps ||
      Math.abs(s[5] - q.z) > eps ||
      Math.abs(s[6] - q.w) > eps ||
      Math.abs(s[7] - this.curKin.psiF) > 1e-3 ||
      Math.abs(s[8] - this.curKin.psiH) > 1e-3 ||
      Math.abs(s[9] - this.curAbd[0]) > 1e-2 ||
      Math.abs(s[10] - this.curAbd[1]) > 1e-2 ||
      Math.abs(s[11] - this.curTheta[0]) > 1e-2 ||
      Math.abs(s[12] - this.curTheta[1]) > 1e-2 ||
      Math.abs(s[13] - this.curTheta[2]) > 1e-2 ||
      Math.abs(s[14] - this.curTheta[3]) > 1e-2
    ) {
      dirty = true;
      s[0] = p.x; s[1] = p.y; s[2] = p.z;
      s[3] = q.x; s[4] = q.y; s[5] = q.z; s[6] = q.w;
      s[7] = this.curKin.psiF; s[8] = this.curKin.psiH;
      s[9] = this.curAbd[0]; s[10] = this.curAbd[1];
      s[11] = this.curTheta[0]; s[12] = this.curTheta[1];
      s[13] = this.curTheta[2]; s[14] = this.curTheta[3];
      this.hasShadowSnap = true;
    }
    return dirty;
  }

  public updateFromFrame(frame: SimFrame, isReplay = false): void {
    this.isSimRunning = !isReplay && frame.running && frame.flight_phase !== 'CRASHED';
    if (frame.ref_path) {
      this.setReferencePath(frame.ref_path);
    }
    this.arena.refPathLine.visible =
      this.showRefPath && (this.arena.refPathLine.geometry.attributes.position?.count ?? 0) >= 2;

    // 1) Detect Simulation Step & Reset/Teleport
    const [px, py, pz] = frame.pos;
    const simStepped = frame.t !== this.lastSimT;
    const simDt = simStepped && this.lastSimT >= 0 ? THREE.MathUtils.clamp(frame.t - this.lastSimT, 0.004, 0.08) : 0.025;
    const teleported =
      this.hasLastCraftPos &&
      Math.hypot(
        px - this.lastCraftPos.x,
        py - this.lastCraftPos.y,
        pz - this.lastCraftPos.z,
      ) > 1.25;
    const didReset = !isReplay && (frame.t < this.lastSimT - 0.05 || teleported);
    if (didReset) {
      // Clear both flight trail & vortex ribbons so resets never draw a straight streak across the arena
      this.clearTrails();
      this.clearKinematicBuffer();
    }
    this.lastCraftPos.set(px, py, pz);
    this.hasLastCraftPos = true;

    // 2) Full Kinematic Sub-Frame Interpolation (18 ms timestamp-buffered OR fallback pairwise interpolation)
    const nowWall = performance.now();
    const sh = frame.servo_health;
    for (let i = 0; i < 4; i++) this.curServoHealth[i] = sh[i] ?? 1;
    this.curKin.strips = frame.strips;
    this.curKin.showCpMap = this.showCpMap;
    this.curGeNorm = THREE.MathUtils.clamp(((frame.physics?.ground_effect_pct ?? 0) - 1.2) / 22.0, 0, 1);

    const wb = frame.structural?.wing_bend_deg;
    if (!didReset && !isReplay && this.hasInitialFrame && frame.running && simStepped) {
      // Ensure latest frame is present in timestamp jitter ring even if caller didn't invoke pushKinematicSample
      if (frame.t !== this.kinBuf.lastPushT) {
        this.pushKinematicSample(frame, nowWall);
      }
      // Also update fallback endpoints using forward-aware wing phase unwrapping (V-P1-02)
      this.prevPosePos.copy(this.rig.craftRoot.position);
      this.prevPoseQuat.copy(this.rig.craftRoot.quaternion);
      this.prevKin.t = this.curKin.t;
      this.prevKin.psiF = this.curKin.psiF;
      this.prevKin.psiH = this.curKin.psiH;
      this.prevKin.fActHz = this.curKin.fActHz;
      this.prevKin.airspeedMps = this.curKin.airspeedMps;
      this.prevKin.liftForeN = this.curKin.liftForeN ?? 0;
      this.prevKin.liftHindN = this.curKin.liftHindN ?? 0;
      for (let i = 0; i < 4; i++) {
        this.prevKin.theta[i] = this.curTheta[i];
        this.prevKin.bend[i] = this.curBend[i];
      }
      this.prevKin.abd[0] = this.curAbd[0];
      this.prevKin.abd[1] = this.curAbd[1];

      const [qw, qx, qy, qz] = frame.quat;
      this.targetPosePos.set(px, py, pz);
      this.targetPoseQuat.set(qx, qy, qz, qw).normalize();
      this.targetKin.t = frame.t;
      this.targetKin.psiF = unwrapWingPhase(this.prevKin.psiF, frame.psi_f, frame.f_act_hz, simDt);
      this.targetKin.psiH = unwrapWingPhase(this.prevKin.psiH, frame.psi_h, frame.f_act_hz, simDt);
      this.targetKin.fActHz = frame.f_act_hz;
      this.targetKin.airspeedMps = frame.telemetry.airspeed_mps;
      this.targetKin.liftForeN = frame.telemetry.lift_fore_N;
      this.targetKin.liftHindN = frame.telemetry.lift_hind_N;
      for (let i = 0; i < 4; i++) {
        this.targetKin.theta[i] = frame.theta_act_deg[i] ?? 0;
        this.targetKin.bend[i] = wb?.[i] ?? 0;
      }
      this.targetKin.abd[0] = frame.abd_act_deg[0] ?? 0;
      this.targetKin.abd[1] = frame.abd_act_deg[1] ?? 0;

      const wallDt = THREE.MathUtils.clamp((nowWall - this.lastFrameWallMs) * 0.001, 0.006, 0.075);
      this.frameIntervalS = this.frameIntervalS * 0.72 + wallDt * 0.28;
      this.poseElapsedS = 0;
      this.poseInterpActive = true;
      this.shadowNeedsUpdate = true;
      this.sceneDirty = true;
      this.lastFrameWallMs = nowWall;
    } else {
      if (!frame.running || isReplay || didReset) {
        this.clearKinematicBuffer();
      }
      this.rig.updateFromFrame(frame, this.showCpMap);
      this.prevPosePos.copy(this.rig.craftRoot.position);
      this.targetPosePos.copy(this.rig.craftRoot.position);
      this.prevPoseQuat.copy(this.rig.craftRoot.quaternion);
      this.targetPoseQuat.copy(this.rig.craftRoot.quaternion);
      this.prevKin.t = this.targetKin.t = this.curKin.t = frame.t;
      this.prevKin.psiF = this.targetKin.psiF = this.curKin.psiF = frame.psi_f;
      this.prevKin.psiH = this.targetKin.psiH = this.curKin.psiH = frame.psi_h;
      this.prevKin.fActHz = this.targetKin.fActHz = this.curKin.fActHz = frame.f_act_hz;
      this.prevKin.airspeedMps = this.targetKin.airspeedMps = this.curKin.airspeedMps = frame.telemetry.airspeed_mps;
      this.prevKin.liftForeN = this.targetKin.liftForeN = this.curKin.liftForeN = frame.telemetry.lift_fore_N;
      this.prevKin.liftHindN = this.targetKin.liftHindN = this.curKin.liftHindN = frame.telemetry.lift_hind_N;
      for (let i = 0; i < 4; i++) {
        const th = frame.theta_act_deg[i] ?? 0;
        const bn = wb?.[i] ?? 0;
        this.prevKin.theta[i] = this.targetKin.theta[i] = this.curTheta[i] = th;
        this.prevKin.bend[i] = this.targetKin.bend[i] = this.curBend[i] = bn;
      }
      this.prevKin.abd[0] = this.targetKin.abd[0] = this.curAbd[0] = frame.abd_act_deg[0] ?? 0;
      this.prevKin.abd[1] = this.targetKin.abd[1] = this.curAbd[1] = frame.abd_act_deg[1] ?? 0;
      this.poseInterpActive = false;

      // Pose/kinematics dirty check catches paused trigger_stall & paused replay exit cleanly (V-P1-04)
      const rigChanged = this.checkShadowDirtyFromCurrentRig();
      if (rigChanged || simStepped || didReset || isReplay) {
        this.shadowNeedsUpdate = true;
        this.shadowForceImmediate = true;
        this.sceneDirty = true;
      }
      if (simStepped) {
        this.lastFrameWallMs = nowWall;
      }
    }
    this.arena.floorUniforms.uOrigin.value.set(
      this.rig.craftRoot.position.x,
      this.rig.craftRoot.position.z,
    );

    // 3) Extract Heading Cleanly from Craft Target Quaternion (gimbal-safe chase yaw)
    this.craftForward.set(0, 0, 1).applyQuaternion(this.targetPoseQuat);
    const horizLen = Math.hypot(this.craftForward.x, this.craftForward.z);
    if (horizLen > 0.15) {
      this.lastYawRad = Math.atan2(this.craftForward.x, this.craftForward.z);
    } else {
      this.lastYawRad = frame.euler_deg[2] * DEG2RAD;
    }

    // Snap camera cleanly on first frame (including ground-start altitude!) or sim reset/teleport
    if (!this.hasInitialFrame || didReset) {
      this.camDelta.subVectors(this.targetPosePos, this.smoothTarget);
      this.smoothTarget.copy(this.targetPosePos);
      this.controls.target.copy(this.smoothTarget);
      this.camera.position.add(this.camDelta);
      this.camera.position.y = Math.max(0.45, this.camera.position.y);
      this.smoothChaseYaw = this.lastYawRad;
      this.chaseYawInit = true;
      this.hasInitialFrame = true;
      this.sceneDirty = true;
    }

    // 4) Target Waypoint Beacon, Ground Reticle, Drop-Line & Ground Effect Cushion
    this.updateSpatialGuides(
      frame,
      this.rig.craftRoot.position.x,
      this.rig.craftRoot.position.y,
      this.rig.craftRoot.position.z,
    );

    // 5) Multi-Waypoint Markers
    this.flow.updateWaypointMarkers(
      frame.control_mode === 'waypoint',
      frame.session?.waypoints ?? [],
      frame.session?.waypoint_idx ?? 0,
      Boolean(frame.session?.waypoint_patrol),
    );

    // 6) Zero-GC Ring-Buffer Flight Trail Ribbon Update (on-demand rebuild only when trail or view changes)
    let trailMoved = false;
    if (!isReplay && (frame.running || simStepped || this.trailCount === 0)) {
      const last =
        this.trailCount > 0 ? this.trailRing[(this.trailHead - 1 + MAX_TRAIL) % MAX_TRAIL] : null;
      const moved = !last || Math.hypot(px - last.x, py - last.y, pz - last.z) > 0.03;
      if (moved) {
        const dst = this.trailRing[this.trailHead];
        dst.x = px;
        dst.y = py;
        dst.z = pz;
        dst.speed = Math.hypot(frame.vel[0], frame.vel[1], frame.vel[2]);
        dst.power = frame.telemetry.power_W;
        dst.stall = frame.telemetry.stall_ratio;
        this.trailHead = (this.trailHead + 1) % MAX_TRAIL;
        if (this.trailCount < MAX_TRAIL) this.trailCount += 1;
        trailMoved = true;
      }
    }

    const trailOptsChanged =
      this.trailColorMode !== this.lastTrailColorMode || this.showTrails !== this.lastShowTrails;
    const camShiftedForTrail = this.camera.position.distanceToSquared(this.lastBillboardCamPos) > 0.0025;
    let didRebuildTrailBillboard = false;
    if (trailMoved || didReset || trailOptsChanged || this.trailDirty || (this.showTrails && camShiftedForTrail)) {
      this.lastTrailColorMode = this.trailColorMode;
      this.lastShowTrails = this.showTrails;
      this.trailDirty = false;
      this.sceneDirty = true;
      if (this.showTrails) {
        this.ribbonActive.length = 0;
        const sampleCount = this.trailCount;
        const startIdx = (this.trailHead - sampleCount + MAX_TRAIL) % MAX_TRAIL;
        for (let i = 0; i < sampleCount; i++) {
          const s = this.trailRing[(startIdx + i) % MAX_TRAIL];
          let norm = 0.5;
          if (this.trailColorMode === 'speed') norm = s.speed / 7.5;
          else if (this.trailColorMode === 'power') norm = s.power / 24.0;
          else if (this.trailColorMode === 'stall') norm = s.stall / 0.45;
          else norm = s.y / 6.0;

          const slot = this.ribbonPool[i];
          slot.x = s.x;
          slot.y = s.y;
          slot.z = s.z;
          writeScalarColor(norm, slot.color);
          this.ribbonActive.push(slot);
        }
        const needGroundTrack = trailMoved || didReset || trailOptsChanged;
        this.flow.updateFlightTrailRibbon(this.camera, this.ribbonActive, true, needGroundTrack);
        didRebuildTrailBillboard = true;
      } else {
        this.flow.updateFlightTrailRibbon(this.camera, this.ribbonActive, false, false);
      }
    }

    // 7) Thermal Column, Wing Force Vectors (data cached; applied in render() after interpolation!), Vortex & Wind
    const advanceFlow = !isReplay && (frame.running || simStepped);
    this.flow.updateThermal(
      Boolean(frame.physics?.thermal_on),
      frame.physics?.thermal_center ?? [3.5, 4.5],
      frame.t,
      advanceFlow,
      simDt,
      frame.physics?.thermal_radius ?? 2.2,
      frame.physics?.thermal_updraft_mps ?? 0,
    );

    if (this.showVectors && frame.strips.length === 32) {
      for (let w = 0; w < 4; w++) {
        let lift = 0;
        let thrust = 0;
        let stCnt = 0;
        const base = w * 8;
        for (let j = 0; j < 8; j++) {
          const sd = frame.strips[base + j];
          lift += sd.fy;
          thrust += sd.fz;
          if (sd.st) stCnt += 1;
        }
        this.wingLifts[w] = lift;
        this.wingThrusts[w] = thrust;
        this.wingStalled[w] = stCnt >= 3;
      }
      this.hasVectorData = true;
    } else {
      this.hasVectorData = false;
    }
    // Non-interpolated frames update vectors immediately; interpolated frames re-sync in render() after rig update!
    if (!this.poseInterpActive) {
      this.flow.updateWingVectors(
        this.showVectors && this.hasVectorData,
        this.rig.wingVectorOrigins,
        this.hasVectorData ? this.wingLifts : this.zero4,
        this.hasVectorData ? this.wingThrusts : this.zero4,
        this.hasVectorData ? this.wingStalled : this.false4,
        this.rig.craftRoot.quaternion,
      );
    }

    let didRebuildVortexBillboard = false;
    let vortexDeferred = false;
    this.flow.vortexGroup.visible = this.showVortex;
    if (this.showVortex) {
      if (this.poseInterpActive || this.isSimRunning) {
        // V-P2-01: Defer vortex advance into render() post-interpolation & post-camera so tail nodes never lag and upload ONCE
        if (this.pendingVortexStep) {
          this.pendingVortexStep.windWorld = frame.wind_world;
          this.pendingVortexStep.flapHz = frame.f_act_hz;
          this.pendingVortexStep.isStall = frame.telemetry.stall_ratio > 0.22;
          this.pendingVortexStep.advance = this.pendingVortexStep.advance || advanceFlow;
          this.pendingVortexStep.simDt = Math.min(0.1, this.pendingVortexStep.simDt + (advanceFlow ? simDt : 0));
        } else {
          this.pendingVortexStep = {
            windWorld: frame.wind_world,
            flapHz: frame.f_act_hz,
            isStall: frame.telemetry.stall_ratio > 0.22,
            advance: advanceFlow,
            simDt,
          };
        }
        vortexDeferred = true;
      } else {
        this.pendingVortexStep = null;
        this.flow.updateVortexRibbons(
          this.camera,
          this.rig.wingTipWorlds,
          frame.wind_world,
          frame.f_act_hz,
          frame.telemetry.stall_ratio > 0.22,
          advanceFlow,
          simDt,
        );
        didRebuildVortexBillboard = true;
      }
    } else {
      this.pendingVortexStep = null;
    }

    let didRebuildWindBillboard = false;
    this.flow.windGroup.visible = this.showWind;
    if (this.showWind) {
      this.flow.updateWindStreamlines(
        this.camera,
        frame.pos,
        frame.vel,
        frame.wind_world,
        frame.t,
        advanceFlow,
        simDt,
      );
      didRebuildWindBillboard = true;
    }

    // V-P1-01: Catch non-pose visual updates while paused (thermal, waypoints, target_pos, servo fault halos, strips/Cp, wind)
    const visualSig = computeNonPoseVisualSig(frame, this.showVectors, this.hasVectorData, this.showCpMap, this.showWind);
    if (visualSig !== this.lastVisualSig) {
      this.lastVisualSig = visualSig;
      this.sceneDirty = true;
    }

    // V-P1-03: Track billboard freshness across both immediate & deferred-vortex paths to prevent same-frame double GPU uploads
    const anyVisibleBillboard = this.showTrails || this.showVortex || this.showWind;
    const nonVortexFresh =
      (!this.showTrails || didRebuildTrailBillboard) &&
      (!this.showWind || didRebuildWindBillboard);
    this.nonVortexBillboardsFresh = nonVortexFresh;
    if (!vortexDeferred && anyVisibleBillboard && nonVortexFresh && (!this.showVortex || didRebuildVortexBillboard)) {
      this.billboardsFreshThisFrame = true;
      this.lastBillboardCamPos.copy(this.camera.position);
    }
    if (!isReplay) this.lastSimT = frame.t;
  }

  private updateSpatialGuides(frame: SimFrame, px: number, py: number, pz: number): void {
    const a = this.arena;

    // Target beacon with proximity auto-fade (never clips thorax)
    const [tx, ty, tz] = frame.target_pos;
    const distToTarget = Math.hypot(tx - px, ty - py, tz - pz);
    const showTarget = frame.control_mode !== 'manual';
    const proxFade = THREE.MathUtils.smoothstep(distToTarget, 0.22, 0.58);

    a.targetMarker.position.set(tx, ty, tz);
    a.targetMarker.visible = showTarget && proxFade > 0.02;
    a.targetRingMat.opacity = 0.68 * proxFade;
    a.targetCoreMat.opacity = 0.72 * proxFade;

    a.targetFloorRing.visible = showTarget;
    a.targetFloorRing.position.set(tx, 0.014, tz);

    a.targetStem.visible = showTarget && proxFade > 0.02 && ty > 0.22;
    if (a.targetStem.visible) {
      const stemArr = a.targetStemGeo.attributes.position.array as Float32Array;
      stemArr[0] = tx; stemArr[1] = Math.max(0.02, ty - 0.08); stemArr[2] = tz;
      stemArr[3] = tx; stemArr[4] = 0.014; stemArr[5] = tz;
      a.targetStemGeo.attributes.position.needsUpdate = true;
      a.targetStemMat.opacity = 0.16 * proxFade;
    }

    // Smooth vertex-alpha vertical altitude drop-line & ground footprint reticle
    const topY = py - 0.14;
    const showPlumb = topY > 0.08;
    a.plumbLine.visible = showPlumb;
    if (showPlumb) {
      const plumbArr = a.plumbGeo.attributes.position.array as Float32Array;
      plumbArr[0] = px; plumbArr[1] = topY; plumbArr[2] = pz;
      plumbArr[3] = px; plumbArr[4] = 0.015; plumbArr[5] = pz;
      a.plumbGeo.attributes.position.needsUpdate = true;
      a.plumbUniforms.uOpacity.value = 0.36 * THREE.MathUtils.smoothstep(py, 0.16, 0.45);
    }

    a.floorFootprint.position.set(px, 0.015, pz);
    const fpScale = THREE.MathUtils.clamp(0.75 + py * 0.10, 0.75, 1.45);
    a.floorFootprint.scale.setScalar(fpScale);

    // Volumetric Ground-Effect Downwash Cushion
    const gePct = frame.physics?.ground_effect_pct ?? 0;
    const geNorm = THREE.MathUtils.clamp((gePct - 1.2) / 22.0, 0, 1);
    a.geDisk.visible = geNorm > 0.01;
    if (a.geDisk.visible) {
      a.geDisk.position.set(px, 0.012, pz);
      a.geDisk.scale.setScalar(0.78 + geNorm * 0.45);
      a.geUniforms.uIntensity.value = geNorm;
    }
  }

  private updateCameraAndShadow(dt: number): void {
    // 1) Frame-rate-independent target tracking
    const targetLerp = 1 - Math.exp(-10.5 * dt);
    this.smoothTarget.lerp(this.rig.craftRoot.position, targetLerp);

    if (this.cameraMode === 'fpv') {
      // Horizon-stabilized optical-head FPV with gimbal-safe up vector (no 180 deg flip at vertical pitch)
      this.rig.craftRoot.updateMatrixWorld();
      this.headWorld.set(0, 0.052 * VIS_SCALE, 0.215 * VIS_SCALE).applyMatrix4(this.rig.craftRoot.matrixWorld);
      this.lookWorld.set(0, 0.025 * VIS_SCALE, 2.4).applyMatrix4(this.rig.craftRoot.matrixWorld);
      this.fpvForward.set(0, 0, 1).applyQuaternion(this.rig.craftRoot.quaternion).normalize();
      this.fpvBodyUp.set(0, 1, 0).applyQuaternion(this.rig.craftRoot.quaternion).normalize();
      const poleBlend = THREE.MathUtils.smoothstep(Math.abs(this.fpvForward.y), 0.78, 0.96);
      this.fpvUp.copy(this.worldUp).lerp(this.fpvBodyUp, poleBlend);
      // Gram-Schmidt orthogonalize up against gaze direction
      const proj = this.fpvUp.dot(this.fpvForward);
      this.fpvUp.addScaledVector(this.fpvForward, -proj);
      if (this.fpvUp.lengthSq() < 1e-6) this.fpvUp.copy(this.fpvBodyUp);
      else this.fpvUp.normalize();

      this.camera.up.copy(this.fpvUp);
      this.camera.position.copy(this.headWorld);
      this.controls.target.copy(this.lookWorld);
      this.controls.enabled = false;
    } else {
      this.controls.enabled = true;
      // Disable OrbitControls wheel zoom during auto-chase so chaseDist zoom never fights OrbitControls
      this.controls.enableZoom = !(this.cameraMode === 'chase' && !this.userOrbiting);
      this.camera.up.set(0, 1, 0);

      if (this.transitionActive) {
        // Spherical cubic ease-out orbit glide (never clips through thorax on front <-> wake switch)
        this.transitionElapsed += dt;
        const p = Math.min(1, this.transitionElapsed / this.transitionDuration);
        const ease = 1 - Math.pow(1 - p, 3);
        let dTheta = this.transEndSph.theta - this.transStartSph.theta;
        while (dTheta > Math.PI) dTheta -= Math.PI * 2;
        while (dTheta < -Math.PI) dTheta += Math.PI * 2;
        this.transCurSph.set(
          THREE.MathUtils.lerp(this.transStartSph.radius, this.transEndSph.radius, ease),
          THREE.MathUtils.lerp(this.transStartSph.phi, this.transEndSph.phi, ease),
          this.transStartSph.theta + dTheta * ease,
        );
        this.desPos.setFromSpherical(this.transCurSph).add(this.smoothTarget);
        this.camera.position.copy(this.desPos);
        this.controls.target.copy(this.smoothTarget);
        if (p >= 1) this.transitionActive = false;
      } else if (this.cameraMode === 'chase' && !this.userOrbiting) {
        // Spherical yaw + radius interpolation orbits smoothly around the craft (zero 180 deg thorax clipping!)
        const camLerp = 1 - Math.exp(-5.4 * dt);
        if (!this.chaseYawInit) {
          this.smoothChaseYaw = this.lastYawRad;
          this.smoothChaseDist = this.chaseDist;
          this.chaseYawInit = true;
        } else {
          const unwrappedTargetYaw = unwrapAngleNear(this.smoothChaseYaw, this.lastYawRad);
          this.smoothChaseYaw += (unwrappedTargetYaw - this.smoothChaseYaw) * camLerp;
          this.smoothChaseDist += (this.chaseDist - this.smoothChaseDist) * Math.min(1, camLerp * 1.4);
        }
        const distBack = this.smoothChaseDist;
        const heightOff = Math.max(0.42, distBack * 0.35);
        this.desPos.set(
          this.smoothTarget.x - Math.sin(this.smoothChaseYaw) * distBack,
          Math.max(0.55, this.smoothTarget.y + heightOff),
          this.smoothTarget.z - Math.cos(this.smoothChaseYaw) * distBack,
        );
        this.camera.position.copy(this.desPos);
        this.controls.target.copy(this.smoothTarget);
      } else {
        this.camDelta.subVectors(this.smoothTarget, this.controls.target);
        this.controls.target.copy(this.smoothTarget);
        this.camera.position.add(this.camDelta);
      }
    }

    // 2) Keep skyDome & floor horizon centered around camera XZ
    this.arena.skyDome.position.set(this.camera.position.x, 0, this.camera.position.z);
    this.arena.floorUniforms.uCamPos.value.set(this.camera.position.x, this.camera.position.z);

    // 3) Light-space texel-snapped shadow frustum (zero shadow-edge swimming across +/-18m arena)
    const texelWorld = 11.0 / 2048; // +/-5.5m frustum width = 11m / 2048px
    const projR = Math.round(this.smoothTarget.dot(this.lightRight) / texelWorld) * texelWorld;
    const projU = Math.round(this.smoothTarget.dot(this.lightUp) / texelWorld) * texelWorld;
    const projD = this.smoothTarget.dot(this.lightDir);
    const snapX = this.lightRight.x * projR + this.lightUp.x * projU + this.lightDir.x * projD;
    const snapY = this.lightRight.y * projR + this.lightUp.y * projU + this.lightDir.y * projD;
    const snapZ = this.lightRight.z * projR + this.lightUp.z * projU + this.lightDir.z * projD;
    this.arena.keyLight.target.position.set(snapX, snapY, snapZ);
    this.arena.keyLight.position.set(snapX + 5.5, snapY + 11.0, snapZ + 6.0);
  }

  private clearControlsDamping(): void {
    const wasDamp = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.controls.update();
    this.controls.enableDamping = wasDamp;
  }

  public setCameraPreset(preset: CameraPreset): void {
    this.sceneDirty = true;
    const leavingFpv = this.cameraMode === 'fpv' && preset !== 'fpv';
    this.cameraMode = preset;
    if (this.userOrbiting) {
      this.userOrbiting = false;
      this.onOrbitStateChange?.(false);
    }

    if (preset === 'fpv') {
      this.transitionActive = false;
      return;
    }

    if (leavingFpv) {
      this.controls.enabled = true;
      this.camera.up.set(0, 1, 0);
    }

    if (preset === 'chase') {
      this.transitionActive = false;
      this.chaseDist = 2.38;
      this.smoothChaseDist = 2.38;
      this.smoothChaseYaw = this.lastYawRad;
      this.chaseYawInit = true;
      if (leavingFpv) {
        // Jump cleanly behind tail when exiting FPV rather than zooming out from inside the head
        const distBack = this.chaseDist;
        this.camera.position.set(
          this.smoothTarget.x - Math.sin(this.lastYawRad) * distBack,
          Math.max(0.65, this.smoothTarget.y + 0.84),
          this.smoothTarget.z - Math.cos(this.lastYawRad) * distBack,
        );
        this.controls.target.copy(this.smoothTarget);
      }
      this.clearControlsDamping();
      return;
    }

    const off = CAMERA_PRESET_OFFSETS[preset];
    if (!off) return;

    // Rotate front/side/wake presets by current craft yaw so Front always faces the head & Wake sits behind the tail
    let ox = off[0];
    const oy = off[1];
    let oz = off[2];
    if (preset === 'front' || preset === 'side' || preset === 'wake') {
      const cy = Math.cos(this.lastYawRad);
      const sy = Math.sin(this.lastYawRad);
      ox = off[0] * cy + off[2] * sy;
      oz = -off[0] * sy + off[2] * cy;
    }

    if (leavingFpv) {
      this.transitionActive = false;
      this.controls.target.copy(this.smoothTarget);
      this.camera.position.set(
        this.smoothTarget.x + ox,
        this.smoothTarget.y + oy,
        this.smoothTarget.z + oz,
      );
      this.clearControlsDamping();
    } else {
      // Spherical eased orbit glide to selected preset vantage point
      this.transTmpVec.subVectors(this.camera.position, this.smoothTarget);
      this.transStartSph.setFromVector3(this.transTmpVec);
      this.transTmpVec.set(ox, oy, oz);
      this.transEndSph.setFromVector3(this.transTmpVec);
      this.transitionElapsed = 0;
      this.transitionActive = true;
      this.clearControlsDamping();
    }
  }

  public resize(): void {
    const r = this.container.getBoundingClientRect();
    const w = Math.floor(r.width);
    const h = Math.floor(r.height);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (w <= 0 || h <= 0) return;
    if (w === this.lastViewportW && h === this.lastViewportH && dpr === this.lastDpr) return;

    this.lastViewportW = w;
    this.lastViewportH = h;
    this.lastDpr = dpr;
    this.renderer.setPixelRatio(dpr);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.sceneDirty = true;
  }

  /** Sample the adaptive timestamp jitter buffer cleanly (returns true if rig was updated from buffer). */
  private sampleKinematicJitterBuffer(nowMs: number): boolean {
    if (!this.isSimRunning || this.kinBuf.length < 2) return false;
    const res = this.kinBuf.sample(
      nowMs,
      this.rig.craftRoot.position,
      this.rig.craftRoot.quaternion,
      this.curKin,
      this.curTheta,
      this.curAbd,
      this.curBend,
    );
    if (!res.sampled) return false;
    this.curGeNorm = res.geNorm;
    this.rig.craftRoot.updateMatrixWorld(true);
    this.rig.updateKinematics(this.curKin);
    return true;
  }

  public render(): void {
    if (this.contextLost || (typeof document !== 'undefined' && document.hidden)) return;
    const now = performance.now();
    const dt = THREE.MathUtils.clamp((now - this.lastRenderMs) * 0.001, 0.001, 0.05);
    this.lastRenderMs = now;

    // Detect overlay toggle changes immediately even when paused (and repaint Cp wing colors immediately!)
    const overlaySig = `${this.showVectors ? 1 : 0}${this.showWind ? 1 : 0}${this.showVortex ? 1 : 0}${this.showCpMap ? 1 : 0}${this.showTrails ? 1 : 0}${this.showRefPath ? 1 : 0}:${this.trailColorMode}`;
    if (overlaySig !== this.lastOverlaySig) {
      this.lastOverlaySig = overlaySig;
      this.sceneDirty = true;
      if (this.curKin.showCpMap !== this.showCpMap) {
        this.curKin.showCpMap = this.showCpMap;
        this.rig.updateKinematics(this.curKin);
      }
    }

    // 1) Full-kinematic sub-frame interpolation (18 ms timestamp jitter buffer -> uniform 60/120/144 Hz motion)
    let interpolatedThisFrame = false;
    if (this.sampleKinematicJitterBuffer(now)) {
      interpolatedThisFrame = true;
      this.shadowNeedsUpdate = true;
    } else if (this.poseInterpActive) {
      this.poseElapsedS += dt;
      const alpha = Math.min(1, this.poseElapsedS / Math.max(0.008, this.frameIntervalS));
      this.rig.craftRoot.position.lerpVectors(this.prevPosePos, this.targetPosePos, alpha);
      this.rig.craftRoot.quaternion.slerpQuaternions(this.prevPoseQuat, this.targetPoseQuat, alpha);
      this.rig.craftRoot.updateMatrixWorld(true);

      this.curKin.t = this.prevKin.t + (this.targetKin.t - this.prevKin.t) * alpha;
      this.curKin.psiF = this.prevKin.psiF + (this.targetKin.psiF - this.prevKin.psiF) * alpha;
      this.curKin.psiH = this.prevKin.psiH + (this.targetKin.psiH - this.prevKin.psiH) * alpha;
      this.curKin.fActHz = this.prevKin.fActHz + (this.targetKin.fActHz - this.prevKin.fActHz) * alpha;
      this.curKin.airspeedMps = this.prevKin.airspeedMps + (this.targetKin.airspeedMps - this.prevKin.airspeedMps) * alpha;
      this.curKin.liftForeN = this.prevKin.liftForeN + (this.targetKin.liftForeN - this.prevKin.liftForeN) * alpha;
      this.curKin.liftHindN = this.prevKin.liftHindN + (this.targetKin.liftHindN - this.prevKin.liftHindN) * alpha;
      for (let i = 0; i < 4; i++) {
        this.curTheta[i] = this.prevKin.theta[i] + (this.targetKin.theta[i] - this.prevKin.theta[i]) * alpha;
        this.curBend[i] = this.prevKin.bend[i] + (this.targetKin.bend[i] - this.prevKin.bend[i]) * alpha;
      }
      this.curAbd[0] = this.prevKin.abd[0] + (this.targetKin.abd[0] - this.prevKin.abd[0]) * alpha;
      this.curAbd[1] = this.prevKin.abd[1] + (this.targetKin.abd[1] - this.prevKin.abd[1]) * alpha;
      this.rig.updateKinematics(this.curKin);
      interpolatedThisFrame = true;
      this.shadowNeedsUpdate = true;
      if (alpha >= 1) this.poseInterpActive = false;
    }

    if (interpolatedThisFrame) {
      // V-P1-01: Sync force vectors, vortex heads & spatial guides AFTER interpolated rig kinematics (zero 1-frame lag!)
      const cx = this.rig.craftRoot.position.x;
      const cy = this.rig.craftRoot.position.y;
      const cz = this.rig.craftRoot.position.z;
      this.arena.floorUniforms.uOrigin.value.set(cx, cz);
      this.arena.floorFootprint.position.set(cx, 0.015, cz);
      this.arena.floorFootprint.scale.setScalar(THREE.MathUtils.clamp(0.75 + cy * 0.10, 0.75, 1.45));

      const geNorm = this.curGeNorm;
      this.arena.geDisk.visible = geNorm > 0.01;
      if (this.arena.geDisk.visible) {
        this.arena.geDisk.position.set(cx, 0.012, cz);
        this.arena.geDisk.scale.setScalar(0.78 + geNorm * 0.45);
        this.arena.geUniforms.uIntensity.value = geNorm;
      }

      const topY = cy - 0.14;
      const showPlumb = topY > 0.08;
      this.arena.plumbLine.visible = showPlumb;
      if (showPlumb) {
        const plumbArr = this.arena.plumbGeo.attributes.position.array as Float32Array;
        plumbArr[0] = cx; plumbArr[1] = topY; plumbArr[2] = cz;
        plumbArr[3] = cx; plumbArr[4] = 0.015; plumbArr[5] = cz;
        this.arena.plumbGeo.attributes.position.needsUpdate = true;
        this.arena.plumbUniforms.uOpacity.value = 0.36 * THREE.MathUtils.smoothstep(cy, 0.16, 0.45);
      }

      if (this.showVectors) {
        this.flow.updateWingVectors(
          this.hasVectorData,
          this.rig.wingVectorOrigins,
          this.hasVectorData ? this.wingLifts : this.zero4,
          this.hasVectorData ? this.wingThrusts : this.zero4,
          this.hasVectorData ? this.wingStalled : this.false4,
          this.rig.craftRoot.quaternion,
        );
      }
      this.sceneDirty = true;
    } else if (this.showVortex && this.pendingVortexStep) {
      this.sceneDirty = true;
    }

    // Sync overlay visibility immediately even while physics is paused
    this.flow.vortexGroup.visible = this.showVortex;
    this.flow.trailGroup.visible = this.showTrails;
    this.flow.vectorGroup.visible = this.showVectors && this.hasVectorData;
    if (!this.showWind) this.flow.windGroup.visible = false;
    this.arena.refPathLine.visible =
      this.showRefPath && (this.arena.refPathLine.geometry.attributes.position?.count ?? 0) >= 2;

    // Frame-rate-independent subtle ambient animations (pause cleanly when simulation is paused!)
    const pingActive = this.arena.floorUniforms.uPingAge.value < 1.0;
    if (this.isSimRunning || pingActive) {
      this.ambientTime += dt;
      if (this.isSimRunning && this.arena.targetMarker.visible) {
        this.arena.targetOuterRing.rotation.z = this.ambientTime * 0.65;
        this.arena.targetInnerRing.rotation.z = -this.ambientTime * 1.15;
        this.arena.targetCore.rotation.y = this.ambientTime * 1.4;
        this.arena.targetCore.position.y = Math.sin(this.ambientTime * 3.2) * 0.016;
      }
      if (this.isSimRunning && this.arena.geDisk.visible) {
        this.arena.geUniforms.uTime.value = this.ambientTime;
      }
      if (pingActive) {
        this.arena.floorUniforms.uPingAge.value += dt;
        this.sceneDirty = true;
      }
    }

    this.updateCameraAndShadow(dt);

    if (this.cameraMode !== 'fpv') {
      this.controls.update(dt);
      // Keep camera safely above the test-bay floor even when inspecting underside (maxPolarAngle > pi/2)
      if (this.camera.position.y < 0.08) {
        this.camera.position.y = 0.08;
      }
    } else {
      this.camera.lookAt(this.controls.target);
    }

    const camMoved =
      this.camera.position.distanceToSquared(this.lastCamPos) > 1e-8 ||
      Math.abs(this.camera.quaternion.dot(this.lastCamQuat)) < 0.9999999;

    // V-P1-04: Skip WebGL render completely when paused, camera stationary, no transition/ping, and nothing dirty!
    const needRender =
      this.isSimRunning ||
      interpolatedThisFrame ||
      this.transitionActive ||
      pingActive ||
      camMoved ||
      this.sceneDirty ||
      this.shadowNeedsUpdate;

    if (!needRender) {
      this.billboardsFreshThisFrame = false;
      this.nonVortexBillboardsFresh = false;
      return;
    }

    this.lastCamPos.copy(this.camera.position);
    this.lastCamQuat.copy(this.camera.quaternion);
    this.sceneDirty = false;

    // V-P2-01: Execute deferred wingtip vortex step AFTER interpolation AND camera update (zero lag, single GPU upload)
    let didUpdateVortexInRender = false;
    if (this.showVortex) {
      if (this.pendingVortexStep) {
        const vs = this.pendingVortexStep;
        this.pendingVortexStep = null;
        this.flow.updateVortexRibbons(
          this.camera,
          this.rig.wingTipWorlds,
          vs.windWorld,
          vs.flapHz,
          vs.isStall,
          vs.advance,
          vs.simDt,
        );
        didUpdateVortexInRender = true;
      } else if (interpolatedThisFrame) {
        this.flow.syncVortexHeads(this.camera, this.rig.wingTipWorlds);
        didUpdateVortexInRender = true;
      }
    } else {
      this.pendingVortexStep = null;
    }

    if (didUpdateVortexInRender && this.nonVortexBillboardsFresh) {
      this.billboardsFreshThisFrame = true;
      this.lastBillboardCamPos.copy(this.camera.position);
    }

    // Keep camera-facing trail/vortex/wind billboards aligned when orbiting (avoid duplicate same-frame rebuild)
    if (!this.billboardsFreshThisFrame && this.camera.position.distanceToSquared(this.lastBillboardCamPos) > 0.0025) {
      this.flow.refreshBillboards(this.camera);
      this.lastBillboardCamPos.copy(this.camera.position);
    }
    this.billboardsFreshThisFrame = false;
    this.nonVortexBillboardsFresh = false;

    if (this.shadowNeedsUpdate && (this.shadowForceImmediate || now - this.lastShadowUpdateMs >= 33)) {
      this.renderer.shadowMap.needsUpdate = true;
      this.shadowNeedsUpdate = false;
      this.shadowForceImmediate = false;
      this.lastShadowUpdateMs = now;
    }
    this.renderer.render(this.scene, this.camera);
  }

  public dispose(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.canvas.removeEventListener('pointercancel', this.handlePointerCancel);
    window.removeEventListener('pointerup', this.handleWindowPointerUp);
    window.removeEventListener('pointercancel', this.handleWindowPointerUp);
    this.canvas.removeEventListener('wheel', this.handleWheel);
    this.canvas.removeEventListener('dblclick', this.handleDblClick);
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
    this.controls.dispose();

    this.flow.dispose();
    this.rig.disposeExtraMaterials();

    // Deduplicated disposal of all geometries, materials, and GPU textures
    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>();
    const texs = new Set<THREE.Texture>(this.textures.all);

    this.scene.traverse((obj) => {
      const renderable = obj as THREE.Mesh;
      if (renderable.geometry) geos.add(renderable.geometry);
      if (renderable.material) {
        const list = Array.isArray(renderable.material) ? renderable.material : [renderable.material];
        for (const m of list) {
          mats.add(m);
          const anyMat = m as unknown as Record<string, unknown>;
          for (const key of ['map', 'bumpMap', 'roughnessMap', 'normalMap', 'alphaMap', 'emissiveMap']) {
            const t = anyMat[key];
            if (t instanceof THREE.Texture) texs.add(t);
          }
        }
      }
    });

    geos.forEach((g) => g.dispose());
    mats.forEach((m) => m.dispose());
    texs.forEach((t) => t.dispose());

    this.arena.keyLight.shadow.map?.dispose();
    this.scene.environment = null;
    if (this.envRenderTarget) {
      this.envRenderTarget.dispose();
      this.envRenderTarget = null;
    }
    this.renderer.dispose();
  }
}