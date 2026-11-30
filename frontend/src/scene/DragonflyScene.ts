import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { CameraPreset, SimFrame, TrailColorMode } from '../types';
import { AirflowVisuals } from './AirflowVisuals';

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
const AMP_NOM = 38.0 * DEG2RAD;
const FEATH_NOM = 28.0 * DEG2RAD;
const MAX_TRAIL = 560;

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

function createCarbonWeaveTexture(): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const s = 64;
  const c = document.createElement('canvas'); c.width = c.height = s;
  const ctx = c.getContext('2d')!;
  const cb = document.createElement('canvas'); cb.width = cb.height = s;
  const bctx = cb.getContext('2d')!;

  ctx.fillStyle = '#12151a'; ctx.fillRect(0, 0, s, s);
  bctx.fillStyle = '#505050'; bctx.fillRect(0, 0, s, s);

  const cell = 8;
  for (let y = 0; y < s; y += cell) {
    for (let x = 0; x < s; x += cell) {
      const idx = ((x / cell) + (y / cell)) % 4;
      const horiz = idx < 2;
      const g = horiz
        ? ctx.createLinearGradient(x, y, x + cell, y)
        : ctx.createLinearGradient(x, y, x, y + cell);
      g.addColorStop(0.0, '#101318');
      g.addColorStop(0.5, horiz ? '#262b33' : '#1f242c');
      g.addColorStop(1.0, '#0e1116');
      ctx.fillStyle = g;
      ctx.fillRect(x, y, cell, cell);

      const bg = horiz
        ? bctx.createLinearGradient(x, y, x + cell, y)
        : bctx.createLinearGradient(x, y, x, y + cell);
      bg.addColorStop(0.0, '#202020');
      bg.addColorStop(0.5, '#d8d8d8');
      bg.addColorStop(1.0, '#202020');
      bctx.fillStyle = bg;
      bctx.fillRect(x, y, cell, cell);
    }
  }
  const map = new THREE.CanvasTexture(c);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 6);
  map.anisotropy = 4;
  const bump = new THREE.CanvasTexture(cb);
  bump.wrapS = bump.wrapT = THREE.RepeatWrapping;
  bump.repeat.set(6, 6);
  return { map, bump };
}

function createBrushedMetalTexture(): THREE.CanvasTexture {
  const w = 256, h = 256;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#787878'; ctx.fillRect(0, 0, w, h);
  for (let y = 0; y < h; y++) {
    const v = 96 + Math.floor(Math.random() * 68);
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect(0, y, w, 1);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

function createStudioEnvMap(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b1016);
  const tmpGeos: THREE.BufferGeometry[] = [];
  const tmpMats: THREE.Material[] = [];
  const addP = (w: number, h: number, col: number, pos: [number, number, number], rot: [number, number, number]) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide });
    tmpGeos.push(geo);
    tmpMats.push(mat);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    m.rotation.set(...rot);
    envScene.add(m);
  };
  // Precision aerospace softbox strips for crisp anodized reflections
  addP(18, 4.5, 0xf2f7fc, [0, 12, 2], [Math.PI / 2, 0, 0]);
  addP(14, 2.2, 0xdbeafe, [0, 10, -7], [Math.PI / 2.4, 0, 0]);
  addP(14, 3.2, 0x67d8e8, [12, 4.5, 1], [0, -Math.PI / 2, 0]);
  addP(14, 2.8, 0xe8a15a, [-12, 3.5, -2], [0, Math.PI / 2, 0]);
  addP(12, 2.5, 0x526a85, [0, 2.5, 13], [0, Math.PI, 0]);
  addP(24, 24, 0x10151c, [0, -6, 0], [-Math.PI / 2, 0, 0]);
  const rt = pmrem.fromScene(envScene, 0.035);
  tmpGeos.forEach((g) => g.dispose());
  tmpMats.forEach((m) => m.dispose());
  pmrem.dispose();
  return rt.texture;
}

function createVenationTexture(): THREE.CanvasTexture {
  const w = 512, h = 256;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0.0, 'rgba(215, 245, 248, 0.74)');
  bg.addColorStop(0.5, 'rgba(195, 232, 245, 0.56)');
  bg.addColorStop(1.0, 'rgba(175, 218, 242, 0.70)');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(24, 38, 48, 0.36)';
  ctx.lineWidth = 1.0;
  for (let x = 10; x < w; x += 14) {
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.quadraticCurveTo(x - 8, h * 0.5, x - 20, h - 4); ctx.stroke();
  }
  for (let y = 16; y < h; y += 22) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.bezierCurveTo(w * 0.35, y - 6, w * 0.7, y + 8, w, y * 0.85); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(18, 24, 30, 0.88)';
  const drawMain = (lw: number, y0: number, ym: number, y1: number) => {
    ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(0, y0); ctx.quadraticCurveTo(w * 0.52, ym, w, y1); ctx.stroke();
  };
  drawMain(6.5, 4, 4, 8);
  drawMain(3.2, 22, 26, 36);
  drawMain(2.6, 52, 68, 92);
  drawMain(2.2, 95, 130, 175);
  drawMain(1.8, 150, 195, 238);

  // Nodus & Pterostigma
  ctx.fillStyle = 'rgba(225, 110, 28, 0.88)';
  ctx.fillRect(w * 0.50, 0, 12, 18);
  ctx.fillStyle = 'rgba(22, 26, 32, 0.94)';
  ctx.fillRect(w * 0.77, 2, w * 0.125, 26);
  ctx.strokeStyle = '#ff9d1c';
  ctx.lineWidth = 2.5;
  ctx.strokeRect(w * 0.77, 2, w * 0.125, 26);

  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  return tex;
}

function createCompoundEyeTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#092a30';
  ctx.fillRect(0, 0, 128, 128);
  ctx.strokeStyle = 'rgba(56, 235, 210, 0.44)';
  ctx.lineWidth = 1;
  const r = 6, dx = r * 1.5, dy = r * Math.sqrt(3);
  for (let row = -1; row < 16; row++) {
    for (let col = -1; col < 16; col++) {
      const cx = col * dx;
      const cy = row * dy + (col % 2 ? dy * 0.5 : 0);
      ctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        const px = cx + r * 0.9 * Math.cos(a);
        const py = cy + r * 0.9 * Math.sin(a);
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

function colorFromScalar(norm: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.5) {
    const u = t / 0.5;
    return [0.18 + 0.08 * u, 0.80 + 0.12 * u, 0.92 - 0.38 * u]; // cyan -> emerald
  }
  const u = (t - 0.5) / 0.5;
  return [0.26 + 0.74 * u, 0.92 - 0.55 * u, 0.54 - 0.42 * u];   // emerald -> amber/red
}

interface WingObj {
  wIdx: number;
  isHind: boolean;
  side: number;
  geo: THREE.BufferGeometry;
  leadSpar: THREE.Mesh;
  midSpar: THREE.Mesh;
  rootActuator: THREE.Mesh;
  faultHalo: THREE.Mesh;
  pushrod: THREE.Mesh;
  tipWorld: THREE.Vector3;
}

interface TrailSample {
  x: number;
  y: number;
  z: number;
  speed: number;
  power: number;
  stall: number;
}

export class DragonflyScene {
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private container: HTMLElement;

  private craftRoot: THREE.Group;
  private modelGroup: THREE.Group;
  private crankFore: THREE.Group;
  private crankHind: THREE.Group;
  private abdSegments: THREE.Group[] = [];
  private tailLedMat!: THREE.MeshStandardMaterial;
  private wings: WingObj[] = [];
  private NS = 12;
  private NC = 4;

  // Trajectories & Spatial Guides
  private trailSamples: TrailSample[] = [];
  private plumbGeo: THREE.BufferGeometry;
  private plumbLine: THREE.Line;
  private floorFootprint: THREE.Mesh;
  private geRing: THREE.Mesh;
  private refPathLine: THREE.Line;
  private ghostLine: THREE.Line;
  private targetMarker: THREE.Group;
  private targetRingMat!: THREE.MeshBasicMaterial;
  private targetCoreMat!: THREE.MeshBasicMaterial;
  private targetFloorRing!: THREE.Mesh;

  // Optical Flow & Volumetric Arena Visuals
  private flow: AirflowVisuals;
  private floorUniforms: { uOrigin: { value: THREE.Vector2 } };
  private floorMesh: THREE.Mesh;

  // Toggles & Callbacks (clean, unobstructed defaults)
  public showVectors = false;
  public showWind = true;
  public showVortex = true;
  public showCpMap = false;
  public showTrails = true;
  public showRefPath = true;
  public trailColorMode: TrailColorMode = 'speed';
  public cameraMode: CameraPreset = 'chase';
  public getWaypointAltM: () => number = () => 2.2;
  public onGroundWaypointClick?: (pos: [number, number, number]) => void;
  private resizeObserver: ResizeObserver | null = null;

  private _upY = new THREE.Vector3(0, 1, 0);
  private _dir = new THREE.Vector3();
  private _wingOrigins: THREE.Vector3[] = [
    new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(),
  ];
  private _pinF = new THREE.Vector3();
  private _pinH = new THREE.Vector3();
  private _pHorn = new THREE.Vector3();
  private _pRoot = new THREE.Vector3();
  private _pTip = new THREE.Vector3();
  private _pMid = new THREE.Vector3();
  private _pMidRoot = new THREE.Vector3();
  private _headWorld = new THREE.Vector3();
  private _lookWorld = new THREE.Vector3();
  private _desPos = new THREE.Vector3();
  private _camDelta = new THREE.Vector3();
  private _smoothTarget = new THREE.Vector3(0, 2.0, 0);
  private _raycaster = new THREE.Raycaster();
  private _mouseNdc = new THREE.Vector2();
  private _userOrbiting = false;
  private _lastSimT = -1;
  private _lastCraftPos: [number, number, number] | null = null;
  private _shiftDownPos: { x: number; y: number } | null = null;

  constructor(canvas: HTMLCanvasElement, container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.22;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1016);
    this.scene.fog = new THREE.FogExp2(0x0b1016, 0.022);
    this.scene.environment = createStudioEnvMap(this.renderer);

    this.camera = new THREE.PerspectiveCamera(46, 1, 0.04, 150);
    this.camera.position.set(1.6, 2.6, -1.9);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.492;
    this.controls.minDistance = 0.45;
    this.controls.maxDistance = 24.0;
    this.controls.target.set(0, 2.0, 0);
    this.controls.addEventListener('start', () => { this._userOrbiting = true; });

    // Shift+Click on 3D ground to place a Click-to-Fly 3D waypoint (ignore Shift+Drag OrbitControls pan!)
    canvas.addEventListener('pointerdown', (ev) => {
      this._shiftDownPos = ev.shiftKey ? { x: ev.clientX, y: ev.clientY } : null;
    });
    canvas.addEventListener('pointerup', (ev) => {
      if (!ev.shiftKey || !this._shiftDownPos || !this.onGroundWaypointClick) {
        this._shiftDownPos = null;
        return;
      }
      const distPx = Math.hypot(ev.clientX - this._shiftDownPos.x, ev.clientY - this._shiftDownPos.y);
      this._shiftDownPos = null;
      if (distPx > 6) return;
      const rect = canvas.getBoundingClientRect();
      this._mouseNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this._mouseNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this._raycaster.setFromCamera(this._mouseNdc, this.camera);
      const hits = this._raycaster.intersectObject(this.floorMesh);
      if (hits.length > 0) {
        const pt = hits[0].point;
        const alt = Math.max(0.6, Math.min(8.5, Math.round(this.getWaypointAltM() * 10) / 10));
        this.onGroundWaypointClick([
          Math.max(-18, Math.min(18, Math.round(pt.x * 10) / 10)),
          alt,
          Math.max(-18, Math.min(18, Math.round(pt.z * 10) / 10)),
        ]);
      }
    });

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }

    // Lighting
    this.scene.add(new THREE.HemisphereLight(0xcbe2f5, 0x1a222b, 0.94));
    const keyLight = new THREE.DirectionalLight(0xfff6eb, 2.35);
    keyLight.position.set(5.0, 10.0, 5.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 35;
    Object.assign(keyLight.shadow.camera, { left: -10, right: 10, top: 10, bottom: -10 });
    this.scene.add(keyLight);

    const rim = new THREE.DirectionalLight(0x2fe6c8, 1.25);
    rim.position.set(-5, 3.5, -5);
    this.scene.add(rim);
    const warm = new THREE.DirectionalLight(0xff9642, 0.72);
    warm.position.set(-4, 2.5, 4);
    this.scene.add(warm);

    // Matte Aerospace Test-Bay Floor Shader (subtle micro-grain slate + crisp laser grid)
    this.floorUniforms = { uOrigin: { value: new THREE.Vector2(0, 0) } };
    const floorMat = new THREE.ShaderMaterial({
      uniforms: this.floorUniforms,
      vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position,1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `
        uniform vec2 uOrigin; varying vec3 vW;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float gLine(vec2 p, float s, float lw) {
          vec2 q = p / s; vec2 g = abs(fract(q - 0.5) - 0.5) / (fwidth(q) + 1e-5);
          return 1.0 - min(min(g.x, g.y) / lw, 1.0);
        }
        void main() {
          vec2 wz = vW.xz;
          float d = length(vW.xz - uOrigin);
          float grain = (hash(floor(wz * 22.0)) - 0.5) * 0.012 * smoothstep(14.0, 2.0, d);
          float g1 = gLine(wz, 1.0, 1.15);
          float g2 = gLine(wz, 0.25, 0.75) * smoothstep(7.5, 1.2, d);
          float axisZ = smoothstep(0.018, 0.0, abs(vW.x)) * 0.34;
          float axisX = smoothstep(0.018, 0.0, abs(vW.z)) * 0.22;
          float spot = exp(-d * d / 55.0) * 0.022;
          vec3 col = vec3(0.056, 0.065, 0.076) + grain + spot;
          col = mix(col, vec3(0.095, 0.13, 0.155), g2 * 0.36);
          col = mix(col, vec3(0.14, 0.28, 0.32), g1 * 0.52);
          col = mix(col, vec3(0.82, 0.55, 0.20), axisZ);
          col = mix(col, vec3(0.22, 0.68, 0.78), axisX);
          col = mix(col, vec3(0.043, 0.052, 0.066), smoothstep(11.0, 38.0, d));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    this.floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), floorMat);
    this.floorMesh.rotation.x = -Math.PI / 2;
    this.scene.add(this.floorMesh);

    const shadowFloor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.ShadowMaterial({ opacity: 0.42 }));
    shadowFloor.rotation.x = -Math.PI / 2;
    shadowFloor.position.y = 0.002;
    shadowFloor.receiveShadow = true;
    this.scene.add(shadowFloor);

    // Arena Distance Scale Rings (2m, 5m, 10m) around origin home
    for (const rad of [2.0, 5.0, 10.0]) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(rad - 0.025, rad + 0.025, 72),
        new THREE.MeshBasicMaterial({ color: rad === 2.0 ? 0x2fe68b : 0x38c9e8, transparent: true, opacity: rad === 2.0 ? 0.28 : 0.15, side: THREE.DoubleSide }),
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.006;
      this.scene.add(ring);
    }

    // Build Complete 3D Dragonfly Model (with 4 crank pushrods & 6 landing legs)
    this.craftRoot = new THREE.Group();
    this.scene.add(this.craftRoot);
    this.modelGroup = new THREE.Group();
    this.modelGroup.scale.setScalar(VIS_SCALE);
    this.craftRoot.add(this.modelGroup);
    const { crankFore, crankHind } = this.buildDragonflyModel();
    this.crankFore = crankFore;
    this.crankHind = crankHind;

    // Target Waypoint Beacon (auto-fades near craft so it never clips through the thorax)
    this.targetMarker = new THREE.Group();
    this.targetRingMat = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.65, depthWrite: false });
    const tRing = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.008, 8, 32), this.targetRingMat);
    tRing.rotation.x = Math.PI / 2;
    this.targetCoreMat = new THREE.MeshBasicMaterial({ color: 0xf5a623, transparent: true, opacity: 0.72, wireframe: true });
    const tCore = new THREE.Mesh(new THREE.OctahedronGeometry(0.052), this.targetCoreMat);
    this.targetMarker.add(tRing, tCore);
    this.scene.add(this.targetMarker);

    this.targetFloorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.18, 0.21, 32),
      new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.26, side: THREE.DoubleSide, depthWrite: false }),
    );
    this.targetFloorRing.rotation.x = -Math.PI / 2;
    this.targetFloorRing.position.y = 0.014;
    this.scene.add(this.targetFloorRing);

    // Subtle Vertical Altitude Drop-Line + Floor Footprint + Ground-Effect Cushion Ring
    this.plumbGeo = new THREE.BufferGeometry();
    this.plumbGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    this.plumbLine = new THREE.Line(
      this.plumbGeo,
      new THREE.LineDashedMaterial({ color: 0xf5a623, dashSize: 0.14, gapSize: 0.12, transparent: true, opacity: 0.24 }),
    );
    this.scene.add(this.plumbLine);

    this.floorFootprint = new THREE.Mesh(
      new THREE.RingGeometry(0.06, 0.095, 24),
      new THREE.MeshBasicMaterial({ color: 0xf5a623, transparent: true, opacity: 0.36, side: THREE.DoubleSide, depthWrite: false }),
    );
    this.floorFootprint.rotation.x = -Math.PI / 2;
    this.floorFootprint.position.y = 0.015;
    this.scene.add(this.floorFootprint);

    this.geRing = new THREE.Mesh(
      new THREE.RingGeometry(0.32, 0.54, 36),
      new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false }),
    );
    this.geRing.rotation.x = -Math.PI / 2;
    this.geRing.position.y = 0.012;
    this.scene.add(this.geRing);

    // 3D Reference Path (dashed) & A/B Ghost Comparison Trail
    this.refPathLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineDashedMaterial({ color: 0x34d399, dashSize: 0.22, gapSize: 0.16, transparent: true, opacity: 0.42 }),
    );
    this.scene.add(this.refPathLine);

    this.ghostLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.65 }),
    );
    this.scene.add(this.ghostLine);

    // Precision Optical Airflow, Ribbons, Volumetric Thermal & 4-Wing Aggregate Vectors
    this.flow = new AirflowVisuals(this.scene);

    this.resize();
  }

  private buildDragonflyModel() {
    const mk = (p: THREE.Object3D, geo: THREE.BufferGeometry, m: THREE.Material, pos: [number, number, number] = [0, 0, 0], rot?: [number, number, number]) => {
      const mesh = new THREE.Mesh(geo, m);
      mesh.position.set(...pos);
      if (rot) mesh.rotation.set(...rot);
      mesh.castShadow = true;
      p.add(mesh);
      return mesh;
    };

    const carbonTex = createCarbonWeaveTexture();
    const brushedTex = createBrushedMetalTexture();

    const mat = {
      titanium: new THREE.MeshStandardMaterial({
        color: 0x3b444f, metalness: 0.86, roughness: 0.34,
        roughnessMap: brushedTex, bumpMap: brushedTex, bumpScale: 0.0015,
      }),
      carbon: new THREE.MeshPhysicalMaterial({
        color: 0x242932, map: carbonTex.map, bumpMap: carbonTex.bump, bumpScale: 0.0022,
        metalness: 0.22, roughness: 0.38, clearcoat: 0.42, clearcoatRoughness: 0.26,
      }),
      alloy: new THREE.MeshStandardMaterial({
        color: 0xa4b0be, metalness: 0.92, roughness: 0.24, roughnessMap: brushedTex,
      }),
      chrome: new THREE.MeshStandardMaterial({ color: 0xe6edf4, metalness: 0.98, roughness: 0.09 }),
      amber: new THREE.MeshStandardMaterial({
        color: 0xb87333, metalness: 0.78, roughness: 0.30, roughnessMap: brushedTex,
      }),
      eye: new THREE.MeshPhysicalMaterial({
        color: 0x0a3d46, map: createCompoundEyeTexture(), metalness: 0.58, roughness: 0.10,
        clearcoat: 1.0, clearcoatRoughness: 0.05, iridescence: 0.75, iridescenceIOR: 1.45,
        emissive: 0x05242a, emissiveIntensity: 0.55,
      }),
      ledCyan: new THREE.MeshStandardMaterial({ color: 0x38b8c8, emissive: 0x38b8c8, emissiveIntensity: 1.9 }),
      ledAmber: new THREE.MeshStandardMaterial({ color: 0xe59a3c, emissive: 0xe59a3c, emissiveIntensity: 1.8 }),
      ledRed: new THREE.MeshStandardMaterial({ color: 0xe5484d, emissive: 0xe5484d, emissiveIntensity: 2.0 }),
      faultMat: new THREE.MeshBasicMaterial({ color: 0xe5484d, transparent: true, opacity: 0.85 }),
    };
    this.tailLedMat = mat.ledRed;

    // Physical thin-film iridescent dragonfly wing membrane
    const wingMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff, map: createVenationTexture(), vertexColors: true,
      roughness: 0.16, metalness: 0.06, clearcoat: 0.82, clearcoatRoughness: 0.12,
      iridescence: 0.92, iridescenceIOR: 1.38, iridescenceThicknessRange: [180, 460],
      sheen: 0.35, sheenColor: new THREE.Color(0x66d9e8),
      side: THREE.DoubleSide, transparent: true, opacity: 0.80, depthWrite: false,
    });

    // Thorax
    const thoraxPts = [
      new THREE.Vector2(0.008, 0.135),
      new THREE.Vector2(0.025, 0.105),
      new THREE.Vector2(0.032, 0.052),
      new THREE.Vector2(0.030, -0.015),
      new THREE.Vector2(0.024, -0.075),
      new THREE.Vector2(0.015, -0.115),
    ];
    const thoraxGeo = new THREE.LatheGeometry(thoraxPts, 16);
    thoraxGeo.rotateX(Math.PI / 2);
    mk(this.modelGroup, thoraxGeo, mat.titanium);
    for (const sx of [-1, 1]) {
      mk(this.modelGroup, new THREE.BoxGeometry(0.008, 0.018, 0.13), mat.amber, [sx * 0.026, -0.004, 0.012]);
      mk(this.modelGroup, new THREE.BoxGeometry(0.006, 0.008, 0.10), mat.alloy, [sx * 0.029, 0.012, 0.010]);
    }
    mk(this.modelGroup, new THREE.BoxGeometry(0.026, 0.020, 0.15), mat.carbon, [0, -0.026, 0.01]);

    // 6 Folded Bionic Landing Legs (matching real dragonfly silhouette + landing gear!)
    const legGeoA = new THREE.CylinderGeometry(0.0018, 0.0015, 0.044, 6);
    const legGeoB = new THREE.CylinderGeometry(0.0015, 0.0011, 0.052, 6);
    for (const sx of [-1, 1]) {
      for (let li = 0; li < 3; li++) {
        const zOff = 0.072 - li * 0.038;
        mk(this.modelGroup, legGeoA, mat.carbon, [sx * 0.020, -0.040, zOff], [0.42, 0, sx * -0.42]);
        mk(this.modelGroup, legGeoB, mat.alloy, [sx * 0.027, -0.054, zOff + 0.020], [-1.05, 0, sx * -0.14]);
      }
    }

    // Compound-Eye Optical Head (+Z = 0.15)
    const head = new THREE.Group();
    head.position.set(0, 0.008, 0.15);
    this.modelGroup.add(head);
    mk(head, new THREE.BoxGeometry(0.036, 0.030, 0.040), mat.titanium);
    mk(head, new THREE.BoxGeometry(0.022, 0.008, 0.044), mat.amber, [0, 0.017, -0.002]);
    for (const sx of [-1, 1]) {
      mk(head, new THREE.SphereGeometry(0.021, 16, 12), mat.eye, [sx * 0.018, 0.002, 0.006]);
      mk(head, new THREE.TorusGeometry(0.011, 0.0018, 8, 16), mat.ledCyan, [sx * 0.021, 0.002, 0.022], [0, sx * 0.4, 0]);
    }
    mk(head, new THREE.CylinderGeometry(0.0015, 0.002, 0.045, 6), mat.chrome, [0, -0.008, 0.04], [Math.PI / 2, 0, 0]);

    // Dual Independent Brushless Crank Drives
    mk(this.modelGroup, new THREE.BoxGeometry(0.046, 0.012, 0.155), mat.carbon, [0, 0.030, 0.008]);
    const crankFore = new THREE.Group();
    crankFore.position.set(0, 0.033, FORE_Z);
    this.modelGroup.add(crankFore);
    mk(crankFore, new THREE.CylinderGeometry(0.012, 0.012, 0.007, 14), mat.alloy, [0, 0, 0], [Math.PI / 2, 0, 0]);
    mk(crankFore, new THREE.CylinderGeometry(0.003, 0.003, 0.012, 8), mat.ledCyan, [0, 0.009, 0], [Math.PI / 2, 0, 0]);

    const crankHind = new THREE.Group();
    crankHind.position.set(0, 0.033, HIND_Z);
    this.modelGroup.add(crankHind);
    mk(crankHind, new THREE.CylinderGeometry(0.012, 0.012, 0.007, 14), mat.alloy, [0, 0, 0], [Math.PI / 2, 0, 0]);
    mk(crankHind, new THREE.CylinderGeometry(0.003, 0.003, 0.012, 8), mat.ledAmber, [0, 0.009, 0], [Math.PI / 2, 0, 0]);

    // 7-Segment Articulated Carbon Abdomen
    let parentNode: THREE.Object3D = this.modelGroup;
    for (let i = 0; i < 7; i++) {
      const segLen = 0.042;
      const r0 = 0.0125 * Math.pow(0.88, i);
      const r1 = 0.0125 * Math.pow(0.88, i + 1);
      const piv = new THREE.Group();
      piv.position.set(0, i === 0 ? 0.002 : 0, i === 0 ? -0.11 : -segLen);
      parentNode.add(piv);

      const cyl = new THREE.CylinderGeometry(r1, r0, segLen, 10);
      cyl.rotateX(Math.PI / 2);
      cyl.translate(0, 0, -segLen * 0.5);
      mk(piv, cyl, i % 2 === 0 ? mat.titanium : mat.carbon);
      mk(piv, new THREE.TorusGeometry(r0 * 1.04, 0.0016, 6, 12), i === 2 || i === 5 ? mat.amber : mat.alloy, [0, 0, -0.002]);
      if (i === 6) {
        for (const sx of [-1, 1]) {
          mk(piv, new THREE.BoxGeometry(0.006, 0.0018, 0.045), mat.amber, [sx * 0.009, 0.001, -segLen - 0.018], [0, sx * -0.22, sx * 0.15]);
        }
        mk(piv, new THREE.SphereGeometry(0.0045, 8, 8), mat.ledRed, [0, 0.003, -segLen - 0.004]);
      }
      this.abdSegments.push(piv);
      parentNode = piv;
    }

    // 4 Flexible Venated Wings + 4 Chrome Pushrods + Fault Warning Halos
    const sparGeo = new THREE.CylinderGeometry(0.0032, 0.0014, 1.0, 8);
    const subSparGeo = new THREE.CylinderGeometry(0.0018, 0.0010, 1.0, 6);
    const rodGeo = new THREE.CylinderGeometry(0.0016, 0.0016, 1.0, 6);
    const configs = [
      { wIdx: 0, isHind: false, side: +1 },
      { wIdx: 1, isHind: false, side: -1 },
      { wIdx: 2, isHind: true, side: +1 },
      { wIdx: 3, isHind: true, side: -1 },
    ];
    for (const cfg of configs) {
      const vCnt = (this.NS + 1) * (this.NC + 1);
      const pos = new Float32Array(vCnt * 3);
      const col = new Float32Array(vCnt * 3);
      const uvs = new Float32Array(vCnt * 2);
      const idx: number[] = [];
      for (let i = 0; i <= this.NS; i++) {
        for (let j = 0; j <= this.NC; j++) {
          const k = i * (this.NC + 1) + j;
          uvs[k * 2] = i / this.NS;
          uvs[k * 2 + 1] = j / this.NC;
          col[k * 3] = 0.88; col[k * 3 + 1] = 0.96; col[k * 3 + 2] = 1.0;
        }
      }
      for (let i = 0; i < this.NS; i++) {
        for (let j = 0; j < this.NC; j++) {
          const a = i * (this.NC + 1) + j;
          const b = (i + 1) * (this.NC + 1) + j;
          const c = (i + 1) * (this.NC + 1) + j + 1;
          const d = i * (this.NC + 1) + j + 1;
          idx.push(a, b, d, b, c, d);
        }
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      geo.setIndex(idx);
      const mesh = new THREE.Mesh(geo, wingMat);
      mesh.castShadow = true;
      this.modelGroup.add(mesh);

      const leadSpar = mk(this.modelGroup, sparGeo, mat.carbon);
      const midSpar = mk(this.modelGroup, subSparGeo, mat.titanium);
      const pushrod = mk(this.modelGroup, rodGeo, mat.chrome);
      const zm = cfg.isHind ? HIND_Z : FORE_Z;
      const ym = cfg.isHind ? HIND_Y : FORE_Y;
      const rootActuator = mk(
        this.modelGroup,
        new THREE.CylinderGeometry(0.007, 0.007, 0.018, 10),
        cfg.isHind ? mat.amber : mat.alloy,
        [cfg.side * ROOT_X, ym, zm],
        [Math.PI / 2, 0, 0],
      );
      const faultHalo = mk(
        this.modelGroup,
        new THREE.TorusGeometry(0.016, 0.0025, 8, 18),
        mat.faultMat,
        [cfg.side * ROOT_X, ym, zm],
      );
      faultHalo.visible = false;
      this.wings.push({ ...cfg, geo, leadSpar, midSpar, rootActuator, faultHalo, pushrod, tipWorld: new THREE.Vector3() });
    }
    return { crankFore, crankHind };
  }

  private alignRod(mesh: THREE.Mesh, p1: THREE.Vector3, p2: THREE.Vector3) {
    this._dir.subVectors(p2, p1);
    const len = this._dir.length();
    if (!Number.isFinite(len) || len < 1e-5) return;
    mesh.position.addVectors(p1, p2).multiplyScalar(0.5);
    mesh.scale.set(1, len, 1);
    mesh.quaternion.setFromUnitVectors(this._upY, this._dir.divideScalar(len));
  }

  private cpColor(aoaDeg: number, stalled: boolean, degraded: boolean): [number, number, number] {
    if (degraded) return [1.0, 0.25, 0.72];
    if (stalled) return [1.0, 0.22, 0.16];
    const n = THREE.MathUtils.clamp((aoaDeg + 8) / 26, 0, 1);
    if (n < 0.55) {
      const t = n / 0.55;
      return [0.16 + 0.10 * t, 0.55 + 0.40 * t, 0.96 - 0.34 * t];
    }
    const t = (n - 0.55) / 0.45;
    return [0.26 + 0.74 * t, 0.95 - 0.30 * t, 0.62 - 0.52 * t];
  }

  public setReferencePath(points: [number, number, number][]) {
    this.refPathLine.geometry.dispose();
    if (!points || points.length < 2) {
      this.refPathLine.geometry = new THREE.BufferGeometry();
      this.refPathLine.visible = false;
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
    this.refPathLine.geometry = geo;
    this.refPathLine.computeLineDistances();
    this.refPathLine.visible = this.showRefPath;
  }

  public setGhostTrail(points: [number, number, number][] | null) {
    this.ghostLine.geometry.dispose();
    if (!points || points.length < 2) {
      this.ghostLine.geometry = new THREE.BufferGeometry();
      this.ghostLine.visible = false;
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
    this.ghostLine.geometry = geo;
    this.ghostLine.visible = true;
  }

  public getLiveTrailPoints(): [number, number, number][] {
    return this.trailSamples.map((p) => [p.x, p.y, p.z]);
  }

  public clearTrails() {
    this.trailSamples = [];
    this.flow.clearFlightTrail();
    this.flow.resetVortexTrails();
  }

  private resetVortexTrails() {
    this.flow.resetVortexTrails();
  }

  public updateFromFrame(frame: SimFrame, isReplay = false) {
    if (frame.ref_path) {
      this.setReferencePath(frame.ref_path);
    }
    this.refPathLine.visible = this.showRefPath && (this.refPathLine.geometry.attributes.position?.count ?? 0) >= 2;

    // 1) Body 6-DoF Pose
    const [px, py, pz] = frame.pos;
    const simStepped = frame.t !== this._lastSimT;
    const teleported = this._lastCraftPos !== null && Math.hypot(
      px - this._lastCraftPos[0],
      py - this._lastCraftPos[1],
      pz - this._lastCraftPos[2],
    ) > 1.25;
    if (!isReplay && (frame.t < this._lastSimT - 0.05 || teleported)) {
      this.resetVortexTrails();
    }
    this._lastCraftPos = [px, py, pz];

    this.craftRoot.position.set(px, py, pz);
    const [qw, qx, qy, qz] = frame.quat;
    this.craftRoot.quaternion.set(qx, qy, qz, qw);
    this.craftRoot.updateMatrixWorld(true);
    this.floorUniforms.uOrigin.value.set(px, pz);

    // Tail strobe LED pulse
    this.tailLedMat.emissiveIntensity = (Math.sin(frame.t * 14) > 0.3 ? 3.2 : 0.6);

    // 2) Target Beacon (auto-fades within 0.45 m of craft so thorax is never clipped!) & Floor Reticle
    const [tx, ty, tz] = frame.target_pos;
    const distToTarget = Math.hypot(tx - px, ty - py, tz - pz);
    const showTarget = frame.control_mode !== 'manual';
    const proxFade = THREE.MathUtils.smoothstep(distToTarget, 0.20, 0.55);
    this.targetMarker.position.set(tx, ty, tz);
    this.targetMarker.visible = showTarget && proxFade > 0.02;
    this.targetRingMat.opacity = 0.65 * proxFade;
    this.targetCoreMat.opacity = 0.72 * proxFade;
    this.targetMarker.rotation.y += 0.035;

    this.targetFloorRing.visible = showTarget;
    this.targetFloorRing.position.set(tx, 0.014, tz);

    // Subtle dashed drop-line below craft (starts cleanly under landing gear, never piercing thorax)
    const plumbArr = this.plumbGeo.attributes.position.array as Float32Array;
    plumbArr[0] = px; plumbArr[1] = Math.max(0.02, py - 0.14); plumbArr[2] = pz;
    plumbArr[3] = px; plumbArr[4] = 0.015; plumbArr[5] = pz;
    this.plumbGeo.attributes.position.needsUpdate = true;
    this.plumbLine.computeLineDistances();
    this.floorFootprint.position.set(px, 0.015, pz);

    const gePct = frame.physics?.ground_effect_pct ?? 0;
    this.geRing.position.set(px, 0.012, pz);
    (this.geRing.material as THREE.MeshBasicMaterial).opacity = gePct > 1.5 ? Math.min(0.42, gePct / 30.0) : 0.0;
    const geScale = 0.85 + Math.min(0.4, gePct / 40.0);
    this.geRing.scale.setScalar(geScale);

    // Multi-waypoint 3D markers when in waypoint mode
    this.flow.updateWaypointMarkers(
      frame.control_mode === 'waypoint',
      frame.session?.waypoints ?? [],
      frame.session?.waypoint_idx ?? 0,
      Boolean(frame.session?.waypoint_patrol),
    );

    // 3) Smooth Variable-Width 3D Flight Trail Ribbon & Ground Projection
    if (!isReplay && (frame.running || simStepped || this.trailSamples.length === 0)) {
      const last = this.trailSamples[this.trailSamples.length - 1];
      const moved = !last || Math.hypot(px - last.x, py - last.y, pz - last.z) > 0.03;
      if (moved) {
        this.trailSamples.push({
          x: px, y: py, z: pz,
          speed: Math.hypot(frame.vel[0], frame.vel[1], frame.vel[2]),
          power: frame.telemetry.power_W,
          stall: frame.telemetry.stall_ratio,
        });
        if (this.trailSamples.length > MAX_TRAIL) this.trailSamples.shift();
      }
    }
    const ribbonSamples = this.trailSamples.map((s) => {
      let norm = 0.5;
      if (this.trailColorMode === 'speed') norm = s.speed / 7.5;
      else if (this.trailColorMode === 'power') norm = s.power / 24.0;
      else if (this.trailColorMode === 'stall') norm = s.stall / 0.45;
      else norm = s.y / 6.0;
      return { x: s.x, y: s.y, z: s.z, color: colorFromScalar(norm) };
    });
    this.flow.updateFlightTrailRibbon(this.camera, ribbonSamples, this.showTrails);

    // 4) Volumetric Fresnel Thermal Column Animation
    const advanceFlow = !isReplay && (frame.running || simStepped);
    this.flow.updateThermal(
      Boolean(frame.physics?.thermal_on),
      frame.physics?.thermal_center ?? [3.5, 4.5],
      frame.t,
      advanceFlow,
    );

    // 6) Cranks, Pushrods & 7-Segment Articulated Abdomen
    this.crankFore.rotation.z = frame.psi_f;
    this.crankHind.rotation.z = frame.psi_h;
    this._pinF.set(-Math.sin(frame.psi_f) * 0.009, 0.033 + Math.cos(frame.psi_f) * 0.009, FORE_Z);
    this._pinH.set(-Math.sin(frame.psi_h) * 0.009, 0.033 + Math.cos(frame.psi_h) * 0.009, HIND_Z);

    const abdP = (frame.abd_act_deg[0] * DEG2RAD) / this.abdSegments.length;
    const abdY = (frame.abd_act_deg[1] * DEG2RAD) / this.abdSegments.length;
    for (let i = 0; i < this.abdSegments.length; i++) {
      const w = 0.6 + 0.7 * (i / this.abdSegments.length);
      this.abdSegments[i].rotation.set(abdP * w, abdY * w, 0);
    }

    // 7) 4 Flexible Venated Wings with Aeroelastic Bending & Pushrods (synced with ubet_sim.py)
    const ampScale = THREE.MathUtils.clamp(frame.f_act_hz / 2.2, 0, 1);
    const uAir = frame.telemetry.airspeed_mps;
    const cruiseW = 1 - Math.exp(-uAir / 2.2);
    const ampGain = 1.10 - 0.45 * cruiseW;
    const pitchTrimGain = 0.22 + 0.78 * cruiseW;
    const freqRatio = THREE.MathUtils.clamp(frame.f_act_hz / 12.0, 0, 1.15);
    const pronAmp = FEATH_NOM * freqRatio * cruiseW;
    const supAmp = FEATH_NOM * freqRatio + 86 * DEG2RAD * (1 - cruiseW) * THREE.MathUtils.clamp(frame.f_act_hz / 8.0, 0, 1);

    for (const wing of this.wings) {
      const psi = wing.isHind ? frame.psi_h : frame.psi_f;
      const baseDih = (wing.isHind ? 2.0 : 4.0) * DEG2RAD;
      const thetaBias = frame.theta_act_deg[wing.wIdx] * DEG2RAD;
      const ampMod = THREE.MathUtils.clamp(1.0 + ampGain * thetaBias, 0.48, 1.55);
      const thetaPitchEff = thetaBias * pitchTrimGain;
      const beta = baseDih + AMP_NOM * ampScale * ampMod * Math.cos(psi);
      const cosB = Math.cos(beta), sinB = Math.sin(beta);
      const cosG = Math.cos(CANT_RAD), sinG = Math.sin(CANT_RAD);
      const span = wing.isHind ? HIND_SPAN : FORE_SPAN;
      const zm = wing.isHind ? HIND_Z : FORE_Z;
      const ym = wing.isHind ? HIND_Y : FORE_Y;
      const degraded = frame.servo_health[wing.wIdx] < 0.85;
      const bendTipRad = (frame.structural?.wing_bend_deg?.[wing.wIdx] ?? 0) * DEG2RAD;

      // Fault Halo pulsing indicator
      wing.faultHalo.visible = degraded;
      if (degraded) wing.faultHalo.scale.setScalar(1.0 + 0.22 * Math.sin(frame.t * 18));

      // Crank pushrod linked to 15% span horn
      const rHorn = 0.15 * span;
      this._pHorn.set(
        wing.side * (ROOT_X + rHorn * cosB),
        ym + rHorn * sinB * cosG + 0.005,
        zm - rHorn * sinB * sinG,
      );
      this.alignRod(wing.pushrod, wing.isHind ? this._pinH : this._pinF, this._pHorn);

      const posArr = wing.geo.attributes.position.array as Float32Array;
      const colArr = wing.geo.attributes.color.array as Float32Array;
      this._pRoot.set(wing.side * ROOT_X, ym, zm + leOffsetAt(0, wing.isHind));
      const tipBendY = Math.sin(bendTipRad) * span * 0.35;
      this._pTip.set(
        wing.side * (ROOT_X + span * cosB),
        ym + span * sinB * cosG + tipBendY,
        zm - span * sinB * sinG + leOffsetAt(1, wing.isHind),
      );
      this.alignRod(wing.leadSpar, this._pRoot, this._pTip);
      const rMid = 0.72 * span;
      this._pMid.set(
        wing.side * (ROOT_X + rMid * cosB),
        ym + rMid * sinB * cosG + tipBendY * 0.5,
        zm - rMid * sinB * sinG + leOffsetAt(0.72, wing.isHind) - chordAt(0.72, wing.isHind) * 0.52,
      );
      this._pMidRoot.set(this._pRoot.x, this._pRoot.y, this._pRoot.z - 0.022);
      this.alignRod(wing.midSpar, this._pMidRoot, this._pMid);
      wing.rootActuator.rotation.x = Math.PI / 2 - thetaBias;

      const sinPsi = Math.sin(psi);
      const downMask = Math.max(0, sinPsi);
      const upMask = Math.max(0, -sinPsi);

      for (let i = 0; i <= this.NS; i++) {
        const s = i / this.NS;
        const r = s * span;
        const chord = chordAt(s, wing.isHind);
        const zLE = leOffsetAt(s, wing.isHind);
        const zQC = zLE - 0.25 * chord;
        const bendOff = tipBendY * (s * s);

        const sx = wing.side * (ROOT_X + r * cosB);
        const sy = ym + r * sinB * cosG + bendOff;
        const sz = zm - r * sinB * sinG;

        const tw = thetaPitchEff + (2.0 * DEG2RAD) * (1 - 0.5 * s) + (-pronAmp * downMask + supAmp * upMask) * (0.88 + 0.12 * s);
        const ct = Math.cos(tw), st = Math.sin(tw);

        const jStrip = Math.min(7, Math.floor(s * 8));
        const sd = frame.strips[wing.wIdx * 8 + jStrip];
        const rgb = this.showCpMap || degraded
          ? this.cpColor(sd ? sd.aoa : 6, sd ? sd.st : false, degraded)
          : (wing.isHind ? [0.84, 0.96, 0.92] : [0.84, 0.94, 1.0]);

        for (let j = 0; j <= this.NC; j++) {
          const u = j / this.NC;
          const dz0 = (0.25 - u) * chord;
          const camber = 0.045 * chord * 4 * u * (1 - u);
          const billow = 0.022 * chord * u * u * Math.tanh((sd ? sd.fy : 0) * 6.0);
          const hS = camber + billow;
          const locZ = sz + zQC + dz0 * ct - hS * st;
          const locN = dz0 * st + hS * ct;
          const vx = sx - wing.side * locN * sinB;
          const vy = sy + locN * cosB;

          const idx = i * (this.NC + 1) + j;
          posArr[idx * 3] = vx; posArr[idx * 3 + 1] = vy; posArr[idx * 3 + 2] = locZ;
          colArr[idx * 3] = rgb[0]; colArr[idx * 3 + 1] = rgb[1]; colArr[idx * 3 + 2] = rgb[2];
        }
      }
      wing.geo.attributes.position.needsUpdate = true;
      wing.geo.attributes.color.needsUpdate = true;
      wing.geo.computeVertexNormals();
      wing.tipWorld.copy(this._pTip).applyMatrix4(this.modelGroup.matrixWorld);
    }

    // 8) 4 Slim Translucent Wing-Aggregate Lift & Thrust Vectors (Default OFF, zero clutter)
    if (this.showVectors && frame.strips.length === 32) {
      const lifts: number[] = [0, 0, 0, 0];
      const thrusts: number[] = [0, 0, 0, 0];
      const stalled: boolean[] = [false, false, false, false];
      for (let w = 0; w < 4; w++) {
        const wing = this.wings[w];
        const psi = wing.isHind ? frame.psi_h : frame.psi_f;
        const thetaBias = frame.theta_act_deg[wing.wIdx] * DEG2RAD;
        const ampMod = THREE.MathUtils.clamp(1.0 + ampGain * thetaBias, 0.48, 1.55);
        const beta = (wing.isHind ? 2.0 : 4.0) * DEG2RAD + AMP_NOM * ampScale * ampMod * Math.cos(psi);
        const span = wing.isHind ? HIND_SPAN : FORE_SPAN;
        const zm = wing.isHind ? HIND_Z : FORE_Z;
        const ym = wing.isHind ? HIND_Y : FORE_Y;
        const bendTipRad = (frame.structural?.wing_bend_deg?.[wing.wIdx] ?? 0) * DEG2RAD;
        const tipBendY = Math.sin(bendTipRad) * span * 0.35;
        const s = 0.56;
        const r = s * span;
        this._wingOrigins[w].set(
          wing.side * (ROOT_X + r * Math.cos(beta)),
          ym + r * Math.sin(beta) * Math.cos(CANT_RAD) + tipBendY * (s * s),
          zm - r * Math.sin(beta) * Math.sin(CANT_RAD),
        ).applyMatrix4(this.modelGroup.matrixWorld);

        let stCnt = 0;
        for (let j = 0; j < 8; j++) {
          const sd = frame.strips[w * 8 + j];
          lifts[w] += sd.fy;
          thrusts[w] += sd.fz;
          if (sd.st) stCnt += 1;
        }
        stalled[w] = stCnt >= 3;
      }
      this.flow.updateWingVectors(true, this._wingOrigins, lifts, thrusts, stalled, this.craftRoot.quaternion);
    } else {
      this.flow.updateWingVectors(false, this._wingOrigins, [0, 0, 0, 0], [0, 0, 0, 0], [false, false, false, false], this.craftRoot.quaternion);
    }

    // 9) Independent Optical Wingtip Vortex Ribbons & 3D Ambient Wind Streamlines
    this.flow.vortexGroup.visible = this.showVortex;
    if (this.showVortex) {
      this.flow.updateVortexRibbons(
        this.camera,
        this.wings.map((w) => w.tipWorld),
        frame.wind_world,
        frame.f_act_hz,
        frame.telemetry.stall_ratio > 0.22,
        advanceFlow,
      );
    }

    this.flow.windGroup.visible = this.showWind;
    if (this.showWind) {
      this.flow.updateWindStreamlines(
        this.camera,
        frame.pos,
        frame.vel,
        frame.wind_world,
        frame.t,
        advanceFlow,
      );
    }

    if (!isReplay) this._lastSimT = frame.t;

    // 10) Smart Camera Modes (True Yaw-Chase + Compound-Eye FPV + Fixed Presets)
    this._smoothTarget.lerp(this.craftRoot.position, 0.16);
    if (this.cameraMode === 'fpv') {
      // First-person view from optical head looking forward (+Z in body frame)
      this._headWorld.set(0, 0.055 * VIS_SCALE, 0.22 * VIS_SCALE).applyMatrix4(this.craftRoot.matrixWorld);
      this._lookWorld.set(0, 0.03 * VIS_SCALE, 2.2).applyMatrix4(this.craftRoot.matrixWorld);
      this.camera.position.copy(this._headWorld);
      this.controls.target.copy(this._lookWorld);
      this.controls.enabled = false;
    } else {
      this.controls.enabled = true;
      if (this.cameraMode === 'chase' && !this._userOrbiting) {
        // Yaw-aligned chase camera strictly behind the dragonfly's tail!
        const yawRad = frame.euler_deg[2] * DEG2RAD;
        const distBack = 2.35;
        this._desPos.set(
          this._smoothTarget.x - Math.sin(yawRad) * distBack,
          Math.max(0.65, this._smoothTarget.y + 0.85),
          this._smoothTarget.z - Math.cos(yawRad) * distBack,
        );
        this.camera.position.lerp(this._desPos, 0.09);
        this.controls.target.copy(this._smoothTarget);
      } else {
        this._camDelta.subVectors(this._smoothTarget, this.controls.target);
        this.controls.target.copy(this._smoothTarget);
        this.camera.position.add(this._camDelta);
      }
    }
  }

  public setCameraPreset(preset: CameraPreset) {
    this.cameraMode = preset;
    this._userOrbiting = false;
    if (preset === 'fpv' || preset === 'chase') return;
    const offMap: Record<string, [number, number, number]> = {
      iso: [1.85, 0.95, 1.85],
      front: [0.0, 0.30, 2.35],
      side: [2.45, 0.25, 0.0],
      top: [0.0, 4.2, 0.01],
      wake: [-1.0, 0.65, -2.45],
    };
    const off = offMap[preset];
    if (off) {
      this.controls.target.copy(this._smoothTarget);
      this.camera.position.set(this._smoothTarget.x + off[0], this._smoothTarget.y + off[1], this._smoothTarget.z + off[2]);
    }
  }

  public resize() {
    const r = this.container.getBoundingClientRect();
    const w = Math.max(1, Math.floor(r.width));
    const h = Math.max(1, Math.floor(r.height));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  public render() {
    if (this.cameraMode !== 'fpv') this.controls.update();
    else this.camera.lookAt(this.controls.target);
    this.renderer.render(this.scene, this.camera);
  }

  public dispose() {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.controls.dispose();
    this.scene.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      const mats = Array.isArray(m.material) ? m.material : (m.material ? [m.material] : []);
      for (const mat of mats) mat.dispose();
    });
    if (this.scene.environment) this.scene.environment.dispose();
    this.renderer.dispose();
  }
}
