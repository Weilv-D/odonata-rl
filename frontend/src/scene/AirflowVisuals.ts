import * as THREE from 'three';

function createSoftParticleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const ctx = c.getContext('2d')!;
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0.0, 'rgba(255, 240, 210, 1.0)');
  grad.addColorStop(0.35, 'rgba(255, 190, 100, 0.55)');
  grad.addColorStop(0.75, 'rgba(245, 150, 45, 0.14)');
  grad.addColorStop(1.0, 'rgba(245, 150, 45, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createRibbonMaterial(opacity = 0.72, additive = false): THREE.ShaderMaterial {
  const useFog = !additive;
  return new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.merge([
      useFog ? THREE.UniformsLib.fog : {},
      { uOpacity: { value: opacity } },
    ]),
    fog: useFog,
    vertexShader: `
      attribute vec3 aColor;
      attribute float aAlpha;
      varying vec3 vColor;
      varying float vAlpha;
      varying vec2 vUv;
      ${useFog ? '#include <fog_pars_vertex>' : ''}
      void main() {
        vColor = aColor;
        vAlpha = aAlpha;
        vUv = uv;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        ${useFog ? '#include <fog_vertex>' : ''}
      }
    `,
    fragmentShader: `
      uniform float uOpacity;
      varying vec3 vColor;
      varying float vAlpha;
      varying vec2 vUv;
      ${useFog ? '#include <fog_pars_fragment>' : ''}
      void main() {
        // Soft Gaussian-like feather across ribbon width
        float edge = sin(clamp(vUv.y, 0.0, 1.0) * 3.14159265);
        float core = pow(edge, 1.35);
        float alpha = core * vAlpha * uOpacity;
        if (alpha < 0.008) discard;
        vec3 linCol = pow(max(vColor, vec3(0.0)), vec3(2.2));
        gl_FragColor = vec4(linCol, alpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        ${useFog ? '#include <fog_fragment>' : ''}
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

function createWindRibbonMaterial(opacity = 0.54): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uOpacity: { value: opacity },
      uColor: { value: new THREE.Color(0.42, 0.80, 0.95) },
    },
    vertexShader: `
      attribute float aAlpha;
      varying float vAlpha;
      varying vec2 vUv;
      void main() {
        vAlpha = aAlpha;
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uOpacity;
      uniform vec3 uColor;
      varying float vAlpha;
      varying vec2 vUv;
      void main() {
        float edge = sin(clamp(vUv.y, 0.0, 1.0) * 3.14159265);
        float core = pow(edge, 1.35);
        float alpha = core * vAlpha * uOpacity;
        if (alpha < 0.008) discard;
        vec3 linCol = pow(max(uColor, vec3(0.0)), vec3(2.2));
        gl_FragColor = vec4(linCol, alpha);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
}

interface VortexRibbon {
  isHind: boolean;
  mesh: THREE.Mesh;
  geo: THREE.BufferGeometry;
  pts: { x: number; y: number; z: number; st: boolean }[];
  validCount: number;
}

interface WindStreak {
  x: number;
  y: number;
  z: number;
  len: number;
  phase: number;
  speedMul: number;
}

interface ThermalParticle {
  angle: number;
  radius: number;
  y: number;
  speed: number;
  angVel: number;
}

/**
 * Precision optical airflow, wingtip vortex ribbons, smooth 3D trajectory ribbon,
 * volumetric thermal updraft column, and slim 4-wing aggregate aerodynamic vectors.
 */
export class AirflowVisuals {
  public readonly vortexGroup = new THREE.Group();
  public readonly windGroup = new THREE.Group();
  public readonly thermalGroup = new THREE.Group();
  public readonly vectorGroup = new THREE.Group();
  public readonly trailGroup = new THREE.Group();
  public readonly waypointGroup = new THREE.Group();

  // 4 Wingtip Vortex Shader Ribbons
  private readonly VLEN = 64;
  private ribbons: VortexRibbon[] = [];
  private vortexMat: THREE.ShaderMaterial;

  // 56 Tapered 3D Wind Streamline Ribbons (with spherical craft keep-out zone)
  private readonly WIND_N = 56;
  private windStreaks: WindStreak[] = [];
  private windGeo: THREE.BufferGeometry;
  private windMat: THREE.ShaderMaterial;

  // Volumetric Fresnel Thermal Sheath + 4 Helices + 120 Feathered Particles
  private thermalUniforms: { uTime: { value: number } };
  private thermalParticles: ThermalParticle[] = [];
  private thermalPartGeo: THREE.BufferGeometry;
  private thermalPartTex: THREE.CanvasTexture;
  private thermalHelixGroup = new THREE.Group();

  // Camera-facing Smooth Flight Trajectory Ribbon + Dashed Ground Track
  public readonly MAX_TRAIL = 360;
  private trailRibbonGeo: THREE.BufferGeometry;
  private trailRibbonMat: THREE.ShaderMaterial;
  private groundTrackGeo: THREE.BufferGeometry;
  private groundTrackLine: THREE.Line;
  private lastFlapHz = 12;
  private lastTrailSamples: { x: number; y: number; z: number; color: [number, number, number] }[] = [];
  private lastWindPos: [number, number, number] = [0, 2, 0];
  private lastWindVel: [number, number, number] = [0, 0, 0];
  private lastWindWorld: [number, number, number] = [0, 0, 0];
  private lastWindSimT = 0;

  // 4 Refined Translucent Wing-Aggregate Lift & Thrust Vectors (no spiky porcupine clutter)
  private vecShaftGeo: THREE.CylinderGeometry;
  private vecConeGeo: THREE.ConeGeometry;
  private liftVecs: { group: THREE.Group; shaft: THREE.Mesh; head: THREE.Mesh; mat: THREE.MeshBasicMaterial }[] = [];
  private thrustVecs: { group: THREE.Group; shaft: THREE.Mesh; head: THREE.Mesh; mat: THREE.MeshBasicMaterial }[] = [];

  // Multi-Waypoint 3D Markers (reusable pool — zero destroy/rebuild churn during patrol)
  private lastWpSig = '';
  private wpRingGeo: THREE.RingGeometry;
  private wpNodeGeo: THREE.OctahedronGeometry;
  private wpActiveRingMat: THREE.MeshBasicMaterial;
  private wpIdleRingMat: THREE.MeshBasicMaterial;
  private wpActiveStemMat: THREE.LineBasicMaterial;
  private wpIdleStemMat: THREE.LineBasicMaterial;
  private wpActiveNodeMat: THREE.MeshBasicMaterial;
  private wpIdleNodeMat: THREE.MeshBasicMaterial;
  private wpPool: {
    group: THREE.Group;
    ring: THREE.Mesh;
    stem: THREE.Line;
    stemGeo: THREE.BufferGeometry;
    node: THREE.Mesh;
  }[] = [];

  private _camPos = new THREE.Vector3();
  private _dir = new THREE.Vector3();
  private _toCam = new THREE.Vector3();
  private _side = new THREE.Vector3();
  private _pA = new THREE.Vector3();
  private _pB = new THREE.Vector3();
  private _upY = new THREE.Vector3(0, 1, 0);

  constructor(scene: THREE.Scene) {
    // 1) Wingtip Vortex Ribbons (silky low-opacity optical vortex core)
    this.vortexMat = createRibbonMaterial(0.52, true);
    for (let wi = 0; wi < 4; wi++) {
      const geo = this.allocateRibbonGeo(this.VLEN);
      const mesh = new THREE.Mesh(geo, this.vortexMat);
      mesh.frustumCulled = false;
      this.vortexGroup.add(mesh);
      const pts = Array.from({ length: this.VLEN }, () => ({ x: 0, y: 2.0, z: 0, st: false }));
      this.ribbons.push({ isHind: wi >= 2, mesh, geo, pts, validCount: 0 });
    }
    scene.add(this.vortexGroup);

    // 2) Independent 3D Wind Streamline Ribbons (uniform uColor avoids 224-vert color upload per frame)
    this.windMat = createWindRibbonMaterial(0.54);
    this.windGeo = new THREE.BufferGeometry();
    const wVerts = this.WIND_N * 4;
    this.windGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(wVerts * 3), 3));
    this.windGeo.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(wVerts), 1));
    const wUvs = new Float32Array(wVerts * 2);
    const wIdx: number[] = [];
    for (let i = 0; i < this.WIND_N; i++) {
      const base = i * 4;
      wUvs[base * 2] = 0; wUvs[base * 2 + 1] = 0;
      wUvs[(base + 1) * 2] = 0; wUvs[(base + 1) * 2 + 1] = 1;
      wUvs[(base + 2) * 2] = 1; wUvs[(base + 2) * 2 + 1] = 0;
      wUvs[(base + 3) * 2] = 1; wUvs[(base + 3) * 2 + 1] = 1;
      wIdx.push(base, base + 1, base + 2, base + 2, base + 1, base + 3);
      this.windStreaks.push({
        x: (Math.random() - 0.5) * 7.5,
        y: 0.4 + Math.random() * 4.0,
        z: (Math.random() - 0.5) * 7.5,
        len: 0.42 + Math.random() * 0.48,
        phase: Math.random() * Math.PI * 2,
        speedMul: 0.78 + Math.random() * 0.45,
      });
    }
    this.windGeo.setAttribute('uv', new THREE.BufferAttribute(wUvs, 2));
    this.windGeo.setIndex(wIdx);
    const windMesh = new THREE.Mesh(this.windGeo, this.windMat);
    windMesh.frustumCulled = false;
    this.windGroup.add(windMesh);
    scene.add(this.windGroup);

    // 3) Volumetric Fresnel Thermal Column (zero hard cylinder edges, feathered circular particles + helices)
    this.thermalGroup.visible = false;
    this.thermalUniforms = { uTime: { value: 0 } };
    const sheathMat = new THREE.ShaderMaterial({
      uniforms: this.thermalUniforms,
      vertexShader: `
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying vec3 vViewW;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vNormalW = normalize(mat3(modelMatrix) * normal);
          vViewW = normalize(cameraPosition - wp.xyz);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform float uTime;
        varying vec2 vUv;
        varying vec3 vNormalW;
        varying vec3 vViewW;
        void main() {
          float fresnel = pow(1.0 - abs(dot(normalize(vNormalW), normalize(vViewW))), 1.75);
          float vFade = smoothstep(0.0, 0.16, vUv.y) * smoothstep(1.0, 0.72, vUv.y);
          float wave = 0.65 + 0.35 * sin(vUv.y * 22.0 - uTime * 3.8 + vUv.x * 12.566);
          float alpha = fresnel * vFade * wave * 0.24;
          vec3 col = mix(vec3(0.95, 0.56, 0.14), vec3(1.0, 0.80, 0.42), vUv.y);
          gl_FragColor = vec4(pow(col, vec3(2.2)), alpha);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const sheath = new THREE.Mesh(new THREE.CylinderGeometry(2.15, 2.25, 9.6, 36, 1, true), sheathMat);
    sheath.position.set(0, 4.8, 0);
    this.thermalGroup.add(sheath);

    // Soft radial floor thermal disc
    const discMat = new THREE.ShaderMaterial({
      vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
      fragmentShader: `
        varying vec2 vUv;
        void main() {
          float r = length(vUv - 0.5) * 2.0;
          float glow = exp(-r * r * 2.6) * 0.22 + smoothstep(0.98, 0.88, r) * smoothstep(0.76, 0.88, r) * 0.26;
          if (r > 1.0) discard;
          vec3 col = pow(vec3(0.96, 0.62, 0.20), vec3(2.2));
          gl_FragColor = vec4(col, glow);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const floorDisc = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 4.8), discMat);
    floorDisc.rotation.x = -Math.PI / 2;
    floorDisc.position.y = 0.018;
    this.thermalGroup.add(floorDisc);

    // 4 Delicate Helical Updraft Filaments
    for (let h = 0; h < 4; h++) {
      const hPts: THREE.Vector3[] = [];
      const phase0 = (h * Math.PI) / 2;
      const rad = 0.85 + (h % 2) * 0.72;
      for (let k = 0; k <= 48; k++) {
        const u = k / 48;
        const ang = phase0 + u * Math.PI * 3.5;
        hPts.push(new THREE.Vector3(Math.cos(ang) * rad, 0.2 + u * 8.8, Math.sin(ang) * rad));
      }
      const hGeo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(hPts), 64, 0.014, 5, false);
      const hMat = new THREE.MeshBasicMaterial({
        color: h % 2 === 0 ? 0xf5a623 : 0xfcd38d,
        transparent: true,
        opacity: 0.20,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      this.thermalHelixGroup.add(new THREE.Mesh(hGeo, hMat));
    }
    this.thermalGroup.add(this.thermalHelixGroup);

    // 120 Soft Circular Radial-Gradient Rising Particles
    const PCOUNT = 120;
    const pPos = new Float32Array(PCOUNT * 3);
    for (let i = 0; i < PCOUNT; i++) {
      const tp: ThermalParticle = {
        angle: Math.random() * Math.PI * 2,
        radius: 0.25 + Math.sqrt(Math.random()) * 1.85,
        y: Math.random() * 9.2,
        speed: 0.045 + Math.random() * 0.05,
        angVel: 0.015 + Math.random() * 0.02,
      };
      this.thermalParticles.push(tp);
      pPos[i * 3] = Math.cos(tp.angle) * tp.radius;
      pPos[i * 3 + 1] = tp.y;
      pPos[i * 3 + 2] = Math.sin(tp.angle) * tp.radius;
    }
    this.thermalPartGeo = new THREE.BufferGeometry();
    this.thermalPartGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
    this.thermalPartTex = createSoftParticleTexture();
    const pMat = new THREE.PointsMaterial({
      map: this.thermalPartTex,
      size: 0.26,
      transparent: true,
      opacity: 0.68,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.thermalGroup.add(new THREE.Points(this.thermalPartGeo, pMat));
    this.thermalGroup.position.set(3.5, 0, 4.5);
    scene.add(this.thermalGroup);

    // 4) Smooth 3D Flight Trail Ribbon + Faint Dashed Ground Projection
    this.trailRibbonMat = createRibbonMaterial(0.82, false);
    this.trailRibbonGeo = this.allocateRibbonGeo(this.MAX_TRAIL);
    const trailMesh = new THREE.Mesh(this.trailRibbonGeo, this.trailRibbonMat);
    trailMesh.frustumCulled = false;
    this.trailGroup.add(trailMesh);

    this.groundTrackGeo = new THREE.BufferGeometry();
    this.groundTrackGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.MAX_TRAIL * 3), 3));
    this.groundTrackGeo.setDrawRange(0, 0);
    this.groundTrackLine = new THREE.Line(
      this.groundTrackGeo,
      new THREE.LineDashedMaterial({
        color: 0x38bdf8,
        dashSize: 0.18,
        gapSize: 0.12,
        transparent: true,
        opacity: 0.26,
        depthWrite: false,
      }),
    );
    this.groundTrackLine.frustumCulled = false;
    this.trailGroup.add(this.groundTrackLine);
    scene.add(this.trailGroup);

    // 5) 4 Slim Translucent Wing-Aggregate Lift & Thrust Vectors (Default OFF!)
    this.vecShaftGeo = new THREE.CylinderGeometry(0.0045, 0.0045, 1.0, 8);
    this.vecShaftGeo.translate(0, 0.5, 0);
    this.vecConeGeo = new THREE.ConeGeometry(0.015, 0.055, 10);
    this.vecConeGeo.translate(0, 0.0275, 0);
    for (let w = 0; w < 4; w++) {
      const lMat = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.72, depthWrite: false });
      const lGrp = new THREE.Group();
      const lShaft = new THREE.Mesh(this.vecShaftGeo, lMat);
      const lHead = new THREE.Mesh(this.vecConeGeo, lMat);
      lGrp.add(lShaft, lHead);
      lGrp.visible = false;
      this.vectorGroup.add(lGrp);
      this.liftVecs.push({ group: lGrp, shaft: lShaft, head: lHead, mat: lMat });

      const tMat = new THREE.MeshBasicMaterial({ color: 0xf5a623, transparent: true, opacity: 0.68, depthWrite: false });
      const tGrp = new THREE.Group();
      const tShaft = new THREE.Mesh(this.vecShaftGeo, tMat);
      const tHead = new THREE.Mesh(this.vecConeGeo, tMat);
      tGrp.add(tShaft, tHead);
      tGrp.visible = false;
      this.vectorGroup.add(tGrp);
      this.thrustVecs.push({ group: tGrp, shaft: tShaft, head: tHead, mat: tMat });
    }
    this.vectorGroup.visible = false;
    scene.add(this.vectorGroup);

    // 6) Multi-Waypoint 3D Markers Group (shared geometries & materials)
    this.wpRingGeo = new THREE.RingGeometry(0.14, 0.19, 24);
    this.wpNodeGeo = new THREE.OctahedronGeometry(0.068);
    this.wpActiveRingMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65, side: THREE.DoubleSide, depthWrite: false });
    this.wpIdleRingMat = new THREE.MeshBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false });
    this.wpActiveStemMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45, depthWrite: false });
    this.wpIdleStemMat = new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.22, depthWrite: false });
    this.wpActiveNodeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.82, wireframe: false, depthWrite: false });
    this.wpIdleNodeMat = new THREE.MeshBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.45, wireframe: true, depthWrite: false });
    scene.add(this.waypointGroup);
  }

  private allocateRibbonGeo(maxPts: number): THREE.BufferGeometry {
    const geo = new THREE.BufferGeometry();
    const vCnt = maxPts * 2;
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vCnt * 3), 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(vCnt * 3), 3));
    geo.setAttribute('aAlpha', new THREE.BufferAttribute(new Float32Array(vCnt), 1));
    const uvs = new Float32Array(vCnt * 2);
    for (let i = 0; i < maxPts; i++) {
      const u = i / Math.max(1, maxPts - 1);
      uvs[i * 4] = u; uvs[i * 4 + 1] = 0;
      uvs[i * 4 + 2] = u; uvs[i * 4 + 3] = 1;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    const idx: number[] = [];
    for (let i = 0; i < maxPts - 1; i++) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      idx.push(a, b, c, c, b, d);
    }
    geo.setIndex(idx);
    geo.setDrawRange(0, 0);
    return geo;
  }

  public resetVortexTrails(): void {
    for (const r of this.ribbons) {
      r.validCount = 0;
      r.geo.setDrawRange(0, 0);
    }
  }

  public clearFlightTrail(): void {
    this.trailRibbonGeo.setDrawRange(0, 0);
    this.groundTrackGeo.setDrawRange(0, 0);
  }

  public updateVortexRibbons(
    camera: THREE.Camera,
    tipsWorld: THREE.Vector3[],
    windWorld: [number, number, number],
    flapHz: number,
    isStall: boolean,
    advance: boolean,
    dt = 0.025,
  ): void {
    camera.getWorldPosition(this._camPos);
    this.lastFlapHz = flapHz;
    const flapFade = THREE.MathUtils.clamp(flapHz / 4.0, 0.0, 1.0);
    const scaleDt = THREE.MathUtils.clamp(dt / 0.025, 0.2, 2.5);

    for (let wi = 0; wi < 4; wi++) {
      const rb = this.ribbons[wi];
      if (advance) {
        const tip = tipsWorld[wi];
        const nextValid = Math.min(rb.pts.length, rb.validCount + 1);
        for (let k = nextValid - 1; k > 0; k--) {
          const prev = rb.pts[k - 1];
          rb.pts[k].x = prev.x + windWorld[0] * 0.017 * scaleDt;
          rb.pts[k].y = Math.max(0.05, prev.y + (-0.016 + windWorld[1] * 0.014) * scaleDt);
          rb.pts[k].z = prev.z + windWorld[2] * 0.017 * scaleDt;
          rb.pts[k].st = prev.st;
        }
        rb.pts[0].x = tip.x;
        rb.pts[0].y = tip.y;
        rb.pts[0].z = tip.z;
        rb.pts[0].st = isStall;
        rb.validCount = nextValid;
        // Light Laplacian smoothing on downstream spine removes 40 Hz / 12 Hz flapping zigzag kinks
        for (let k = 1; k < rb.validCount - 1; k++) {
          const p0 = rb.pts[k - 1];
          const p1 = rb.pts[k];
          const p2 = rb.pts[k + 1];
          p1.x = p1.x * 0.56 + (p0.x + p2.x) * 0.22;
          p1.y = p1.y * 0.56 + (p0.y + p2.y) * 0.22;
          p1.z = p1.z * 0.56 + (p0.z + p2.z) * 0.22;
        }
      }

      if (rb.validCount < 2) {
        rb.geo.setDrawRange(0, 0);
        continue;
      }

      const posArr = rb.geo.attributes.position.array as Float32Array;
      const colArr = rb.geo.attributes.aColor.array as Float32Array;
      const alpArr = rb.geo.attributes.aAlpha.array as Float32Array;
      const n = rb.validCount;

      for (let k = 0; k < n; k++) {
        const cur = rb.pts[k];
        const nxt = rb.pts[Math.min(n - 1, k + 1)];
        const prv = rb.pts[Math.max(0, k - 1)];
        this._pA.set(cur.x, cur.y, cur.z);
        this._dir.set(nxt.x - prv.x, nxt.y - prv.y, nxt.z - prv.z);
        if (this._dir.lengthSq() < 1e-8) this._dir.set(0, 0, -1);
        else this._dir.normalize();

        this._toCam.subVectors(this._camPos, this._pA).normalize();
        this._side.crossVectors(this._dir, this._toCam);
        if (this._side.lengthSq() < 1e-6) this._side.set(1, 0, 0);
        else this._side.normalize();

        const u = k / Math.max(1, this.VLEN - 1);
        const halfW = 0.005 + 0.026 * Math.pow(u, 0.75);
        const headIn = Math.min(1.0, k / 3.0);
        const alpha = headIn * Math.pow(1.0 - u, 2.15) * flapFade;

        const rCol = cur.st ? 0.96 : (rb.isHind ? 0.22 : 0.28);
        const gCol = cur.st ? 0.32 : (rb.isHind ? 0.88 : 0.78);
        const bCol = cur.st ? 0.26 : (rb.isHind ? 0.64 : 0.96);

        const v0 = k * 2;
        const v1 = v0 + 1;
        posArr[v0 * 3] = cur.x - this._side.x * halfW;
        posArr[v0 * 3 + 1] = cur.y - this._side.y * halfW;
        posArr[v0 * 3 + 2] = cur.z - this._side.z * halfW;
        posArr[v1 * 3] = cur.x + this._side.x * halfW;
        posArr[v1 * 3 + 1] = cur.y + this._side.y * halfW;
        posArr[v1 * 3 + 2] = cur.z + this._side.z * halfW;

        colArr[v0 * 3] = rCol; colArr[v0 * 3 + 1] = gCol; colArr[v0 * 3 + 2] = bCol;
        colArr[v1 * 3] = rCol; colArr[v1 * 3 + 1] = gCol; colArr[v1 * 3 + 2] = bCol;
        alpArr[v0] = alpha;
        alpArr[v1] = alpha;
      }

      rb.geo.setDrawRange(0, (n - 1) * 6);
      rb.geo.attributes.position.needsUpdate = true;
      rb.geo.attributes.aColor.needsUpdate = true;
      rb.geo.attributes.aAlpha.needsUpdate = true;
    }
  }

  public updateWindStreamlines(
    camera: THREE.Camera,
    craftPos: [number, number, number],
    craftVel: [number, number, number],
    windWorld: [number, number, number],
    simT: number,
    advance: boolean,
    dt = 0.025,
  ): void {
    this.lastWindPos = craftPos;
    this.lastWindVel = craftVel;
    this.lastWindWorld = windWorld;
    this.lastWindSimT = simT;

    camera.getWorldPosition(this._camPos);
    const [px, py, pz] = craftPos;
    const fx = windWorld[0] - craftVel[0] * 0.45;
    const fy = windWorld[1] - craftVel[1] * 0.45;
    const fz = windWorld[2] - craftVel[2] * 0.45;
    const fMag = Math.hypot(fx, fy, fz);
    const windMag = Math.hypot(windWorld[0], windWorld[1], windWorld[2]);

    const visFade = THREE.MathUtils.clamp((fMag - 0.18) / 0.85, 0.0, 1.0);
    this.windMat.uniforms.uOpacity.value = 0.54 * visFade;
    if (visFade < 0.01) {
      this.windGroup.visible = false;
      return;
    }
    const nx = fx / Math.max(0.1, fMag);
    const ny = fy / Math.max(0.1, fMag);
    const nz = fz / Math.max(0.1, fMag);

    const gustTint = THREE.MathUtils.clamp((windMag - 1.6) / 2.2, 0.0, 1.0);
    (this.windMat.uniforms.uColor.value as THREE.Color).setRGB(
      THREE.MathUtils.lerp(0.42, 0.96, gustTint),
      THREE.MathUtils.lerp(0.80, 0.66, gustTint),
      THREE.MathUtils.lerp(0.95, 0.28, gustTint),
    );

    const posArr = this.windGeo.attributes.position.array as Float32Array;
    const alpArr = this.windGeo.attributes.aAlpha.array as Float32Array;

    const KEEP_OUT_R = 0.82;
    const scaleDt = THREE.MathUtils.clamp(dt / 0.025, 0.2, 2.5);

    for (let i = 0; i < this.WIND_N; i++) {
      const st = this.windStreaks[i];
      if (advance) {
        const step = 0.022 * st.speedMul * scaleDt;
        st.x += fx * step;
        st.y += fy * step;
        st.z += fz * step;
      }

      let dx = st.x - px;
      let dy = st.y - py;
      let dz = st.z - pz;
      let dist = Math.hypot(dx, dy, dz);

      if (dist > 4.6 || st.y < 0.18 || st.y > py + 3.2) {
        // Respawn smoothly upwind inside sphere r <= 4.1m and recompute distance immediately (no flash inside keep-out)
        st.x = px + (Math.random() - 0.5) * 4.6 - nx * 1.9;
        st.y = Math.max(0.28, py + (Math.random() - 0.5) * 2.4);
        st.z = pz + (Math.random() - 0.5) * 4.6 - nz * 1.9;
        dx = st.x - px;
        dy = st.y - py;
        dz = st.z - pz;
        dist = Math.hypot(dx, dy, dz);
      }

      // Smooth keep-out fade around craft so wind streaks NEVER obstruct the dragonfly!
      const centerClear = THREE.MathUtils.smoothstep(dist, KEEP_OUT_R * 0.85, KEEP_OUT_R * 1.55);
      const outerFade = 1.0 - THREE.MathUtils.smoothstep(dist, 2.8, 4.5);
      const pulse = 0.65 + 0.35 * Math.sin(simT * 2.4 + st.phase);
      const alpha = visFade * centerClear * outerFade * pulse * 0.72;

      const streakLen = st.len * THREE.MathUtils.clamp(0.45 + fMag * 0.22, 0.4, 1.8);
      this._pA.set(st.x, st.y, st.z);
      this._pB.set(st.x - nx * streakLen, st.y - ny * streakLen, st.z - nz * streakLen);

      this._dir.set(nx, ny, nz);
      this._toCam.subVectors(this._camPos, this._pA).normalize();
      this._side.crossVectors(this._dir, this._toCam);
      if (this._side.lengthSq() < 1e-6) this._side.set(0, 1, 0);
      else this._side.normalize();

      const hwHead = 0.008;
      const hwTail = 0.0025;
      const base = i * 4;

      posArr[base * 3] = this._pA.x - this._side.x * hwHead;
      posArr[base * 3 + 1] = this._pA.y - this._side.y * hwHead;
      posArr[base * 3 + 2] = this._pA.z - this._side.z * hwHead;

      posArr[(base + 1) * 3] = this._pA.x + this._side.x * hwHead;
      posArr[(base + 1) * 3 + 1] = this._pA.y + this._side.y * hwHead;
      posArr[(base + 1) * 3 + 2] = this._pA.z + this._side.z * hwHead;

      posArr[(base + 2) * 3] = this._pB.x - this._side.x * hwTail;
      posArr[(base + 2) * 3 + 1] = this._pB.y - this._side.y * hwTail;
      posArr[(base + 2) * 3 + 2] = this._pB.z - this._side.z * hwTail;

      posArr[(base + 3) * 3] = this._pB.x + this._side.x * hwTail;
      posArr[(base + 3) * 3 + 1] = this._pB.y + this._side.y * hwTail;
      posArr[(base + 3) * 3 + 2] = this._pB.z + this._side.z * hwTail;

      alpArr[base] = alpha;
      alpArr[base + 1] = alpha;
      alpArr[base + 2] = alpha * 0.04;
      alpArr[base + 3] = alpha * 0.04;
    }

    this.windGeo.attributes.position.needsUpdate = true;
    this.windGeo.attributes.aAlpha.needsUpdate = true;
  }

  public updateThermal(
    visible: boolean,
    center: [number, number],
    simT: number,
    advance: boolean,
    dt = 0.025,
    radius = 2.2,
    updraftMps = 0,
  ): void {
    this.thermalGroup.visible = visible;
    if (!visible) return;
    this.thermalGroup.position.set(center[0], 0, center[1]);
    const rScale = THREE.MathUtils.clamp(radius / 2.2, 0.35, 3.0);
    this.thermalGroup.scale.set(rScale, 1, rScale);
    this.thermalUniforms.uTime.value = simT;
    if (advance) {
      const boost = 1.0 + THREE.MathUtils.clamp(updraftMps * 0.35, 0.0, 1.2);
      const scaleDt = THREE.MathUtils.clamp(dt / 0.025, 0.2, 2.5) * boost;
      this.thermalHelixGroup.rotation.y += 0.012 * scaleDt;
      const pa = this.thermalPartGeo.attributes.position.array as Float32Array;
      for (let i = 0; i < this.thermalParticles.length; i++) {
        const tp = this.thermalParticles[i];
        tp.y = (tp.y + tp.speed * scaleDt) % 9.2;
        tp.angle += tp.angVel * scaleDt;
        pa[i * 3] = Math.cos(tp.angle) * tp.radius;
        pa[i * 3 + 1] = tp.y;
        pa[i * 3 + 2] = Math.sin(tp.angle) * tp.radius;
      }
      this.thermalPartGeo.attributes.position.needsUpdate = true;
    }
  }

  public markTexturesDirty(): void {
    this.thermalPartTex.needsUpdate = true;
  }

  /** Lock vortex ribbon head vertex (index 0) directly onto interpolated wingtip positions each render frame. */
  public syncVortexHeads(camera: THREE.Camera, tipsWorld: THREE.Vector3[]): void {
    if (!this.vortexGroup.visible || tipsWorld.length < 4) return;
    camera.getWorldPosition(this._camPos);
    for (let wi = 0; wi < 4; wi++) {
      const rb = this.ribbons[wi];
      if (rb.validCount < 2) continue;
      const tip = tipsWorld[wi];
      rb.pts[0].x = tip.x;
      rb.pts[0].y = tip.y;
      rb.pts[0].z = tip.z;
      const nxt = rb.pts[1];
      this._pA.set(tip.x, tip.y, tip.z);
      this._dir.set(nxt.x - tip.x, nxt.y - tip.y, nxt.z - tip.z);
      if (this._dir.lengthSq() < 1e-8) this._dir.set(0, 0, -1);
      else this._dir.normalize();
      this._toCam.subVectors(this._camPos, this._pA).normalize();
      this._side.crossVectors(this._dir, this._toCam);
      if (this._side.lengthSq() < 1e-6) this._side.set(1, 0, 0);
      else this._side.normalize();

      const halfW = 0.005;
      const posArr = rb.geo.attributes.position.array as Float32Array;
      posArr[0] = tip.x - this._side.x * halfW;
      posArr[1] = tip.y - this._side.y * halfW;
      posArr[2] = tip.z - this._side.z * halfW;
      posArr[3] = tip.x + this._side.x * halfW;
      posArr[4] = tip.y + this._side.y * halfW;
      posArr[5] = tip.z + this._side.z * halfW;
      rb.geo.attributes.position.needsUpdate = true;
    }
  }

  public refreshBillboards(camera: THREE.Camera): void {
    if (this.trailGroup.visible && this.lastTrailSamples.length >= 2) {
      // Only re-orient the camera-facing 3D ribbon; never re-upload the flat non-billboard ground track!
      this.updateFlightTrailRibbon(camera, this.lastTrailSamples, true, false);
    }
    if (this.vortexGroup.visible) {
      this.updateVortexRibbons(camera, [], [0, 0, 0], this.lastFlapHz, false, false, 0.025);
    }
    if (this.windGroup.visible) {
      this.updateWindStreamlines(
        camera,
        this.lastWindPos,
        this.lastWindVel,
        this.lastWindWorld,
        this.lastWindSimT,
        false,
        0.025,
      );
    }
  }

  public updateFlightTrailRibbon(
    camera: THREE.Camera,
    samples: { x: number; y: number; z: number; color: [number, number, number] }[],
    show: boolean,
    updateGroundTrack = true,
  ): void {
    this.lastTrailSamples = samples;
    this.trailGroup.visible = show;
    if (!show || samples.length < 2) {
      this.trailRibbonGeo.setDrawRange(0, 0);
      this.groundTrackGeo.setDrawRange(0, 0);
      return;
    }

    camera.getWorldPosition(this._camPos);
    const n = Math.min(samples.length, this.MAX_TRAIL);
    const startIdx = samples.length - n;

    const posArr = this.trailRibbonGeo.attributes.position.array as Float32Array;
    const colArr = this.trailRibbonGeo.attributes.aColor.array as Float32Array;
    const alpArr = this.trailRibbonGeo.attributes.aAlpha.array as Float32Array;
    const gPos = updateGroundTrack ? (this.groundTrackGeo.attributes.position.array as Float32Array) : null;

    for (let i = 0; i < n; i++) {
      const s = samples[startIdx + i];
      const sPrv = samples[startIdx + Math.max(0, i - 1)];
      const sNxt = samples[startIdx + Math.min(n - 1, i + 1)];

      this._pA.set(s.x, s.y, s.z);
      this._dir.set(sNxt.x - sPrv.x, sNxt.y - sPrv.y, sNxt.z - sPrv.z);
      if (this._dir.lengthSq() < 1e-8) this._dir.set(0, 0, 1);
      else this._dir.normalize();

      this._toCam.subVectors(this._camPos, this._pA).normalize();
      this._side.crossVectors(this._dir, this._toCam);
      if (this._side.lengthSq() < 1e-6) this._side.set(1, 0, 0);
      else this._side.normalize();

      const progress = i / Math.max(1, n - 1); // 0=oldest, 1=newest
      const halfW = 0.008 + 0.011 * progress;
      const alpha = 0.08 + 0.84 * Math.pow(progress, 1.35);

      const v0 = i * 2;
      const v1 = v0 + 1;
      posArr[v0 * 3] = s.x - this._side.x * halfW;
      posArr[v0 * 3 + 1] = s.y - this._side.y * halfW;
      posArr[v0 * 3 + 2] = s.z - this._side.z * halfW;
      posArr[v1 * 3] = s.x + this._side.x * halfW;
      posArr[v1 * 3 + 1] = s.y + this._side.y * halfW;
      posArr[v1 * 3 + 2] = s.z + this._side.z * halfW;

      colArr[v0 * 3] = s.color[0]; colArr[v0 * 3 + 1] = s.color[1]; colArr[v0 * 3 + 2] = s.color[2];
      colArr[v1 * 3] = s.color[0]; colArr[v1 * 3 + 1] = s.color[1]; colArr[v1 * 3 + 2] = s.color[2];
      alpArr[v0] = alpha;
      alpArr[v1] = alpha;

      if (gPos) {
        gPos[i * 3] = s.x;
        gPos[i * 3 + 1] = 0.022;
        gPos[i * 3 + 2] = s.z;
      }
    }

    this.trailRibbonGeo.setDrawRange(0, (n - 1) * 6);
    this.trailRibbonGeo.attributes.position.needsUpdate = true;
    this.trailRibbonGeo.attributes.aColor.needsUpdate = true;
    this.trailRibbonGeo.attributes.aAlpha.needsUpdate = true;

    if (updateGroundTrack) {
      this.groundTrackGeo.setDrawRange(0, n);
      this.groundTrackGeo.attributes.position.needsUpdate = true;
      this.groundTrackLine.computeLineDistances();
    }
  }

  public updateWingVectors(
    show: boolean,
    origins: THREE.Vector3[],
    liftsN: number[],
    thrustsN: number[],
    stalled: boolean[],
    craftQuat: THREE.Quaternion,
  ): void {
    this.vectorGroup.visible = show;
    if (!show) return;

    for (let w = 0; w < 4; w++) {
      const lv = this.liftVecs[w];
      const tv = this.thrustVecs[w];
      const lLen = Math.min(0.75, Math.abs(liftsN[w]) * 0.42);
      if (lLen > 0.04) {
        lv.group.visible = true;
        lv.group.position.copy(origins[w]);
        this._dir.set(0, liftsN[w] >= 0 ? 1 : -1, 0).applyQuaternion(craftQuat).normalize();
        lv.group.quaternion.setFromUnitVectors(this._upY, this._dir);
        lv.shaft.scale.set(1, Math.max(0.02, lLen - 0.05), 1);
        lv.head.position.set(0, Math.max(0.02, lLen - 0.05), 0);
        lv.mat.color.setHex(stalled[w] ? 0xef4444 : 0x34d399);
      } else {
        lv.group.visible = false;
      }

      const tLen = Math.min(0.60, Math.abs(thrustsN[w]) * 0.48);
      if (tLen > 0.04) {
        tv.group.visible = true;
        tv.group.position.copy(origins[w]);
        this._dir.set(0, 0, thrustsN[w] >= 0 ? 1 : -1).applyQuaternion(craftQuat).normalize();
        tv.group.quaternion.setFromUnitVectors(this._upY, this._dir);
        tv.shaft.scale.set(1, Math.max(0.02, tLen - 0.05), 1);
        tv.head.position.set(0, Math.max(0.02, tLen - 0.05), 0);
        tv.mat.color.setHex(thrustsN[w] >= 0 ? 0xf5a623 : 0xef4444);
      } else {
        tv.group.visible = false;
      }
    }
  }

  public updateWaypointMarkers(
    visible: boolean,
    waypoints: [number, number, number][],
    activeIdx: number,
    patrol: boolean,
  ): void {
    this.waypointGroup.visible = visible && waypoints.length > 0;
    if (!this.waypointGroup.visible) return;
    let sig = `${patrol ? 1 : 0}:${activeIdx}:${waypoints.length}`;
    for (let i = 0; i < waypoints.length; i++) {
      const wp = waypoints[i];
      sig += `|${wp[0]},${wp[1]},${wp[2]}`;
    }
    if (sig === this.lastWpSig) return;
    this.lastWpSig = sig;

    // Grow reusable marker pool if needed (zero geometry/material churn on activeIdx advance!)
    while (this.wpPool.length < waypoints.length) {
      const g = new THREE.Group();
      const ring = new THREE.Mesh(this.wpRingGeo, this.wpIdleRingMat);
      ring.rotation.x = -Math.PI / 2;
      g.add(ring);

      const stemGeo = new THREE.BufferGeometry();
      stemGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
      const stem = new THREE.Line(stemGeo, this.wpIdleStemMat);
      stem.frustumCulled = false;
      g.add(stem);

      const node = new THREE.Mesh(this.wpNodeGeo, this.wpIdleNodeMat);
      g.add(node);

      this.waypointGroup.add(g);
      this.wpPool.push({ group: g, ring, stem, stemGeo, node });
    }

    for (let idx = 0; idx < this.wpPool.length; idx++) {
      const slot = this.wpPool[idx];
      if (idx >= waypoints.length) {
        slot.group.visible = false;
        continue;
      }
      slot.group.visible = true;
      const wp = waypoints[idx];
      const isActive = patrol && (activeIdx % waypoints.length) === idx;

      slot.ring.position.set(wp[0], 0.02, wp[2]);
      slot.ring.material = isActive ? this.wpActiveRingMat : this.wpIdleRingMat;

      const arr = slot.stemGeo.attributes.position.array as Float32Array;
      arr[0] = wp[0]; arr[1] = 0.02; arr[2] = wp[2];
      arr[3] = wp[0]; arr[4] = wp[1]; arr[5] = wp[2];
      slot.stemGeo.attributes.position.needsUpdate = true;
      slot.stem.material = isActive ? this.wpActiveStemMat : this.wpIdleStemMat;

      slot.node.position.set(wp[0], wp[1], wp[2]);
      slot.node.scale.setScalar(isActive ? 1.25 : 0.88);
      slot.node.material = isActive ? this.wpActiveNodeMat : this.wpIdleNodeMat;
    }
  }

  public dispose(): void {
    for (const slot of this.wpPool) {
      slot.stemGeo.dispose();
    }
    this.wpPool = [];
    this.wpRingGeo.dispose();
    this.wpNodeGeo.dispose();
    this.wpActiveRingMat.dispose();
    this.wpIdleRingMat.dispose();
    this.wpActiveStemMat.dispose();
    this.wpIdleStemMat.dispose();
    this.wpActiveNodeMat.dispose();
    this.wpIdleNodeMat.dispose();

    this.thermalGroup.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      if (m.material) {
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const mt of mats) mt.dispose();
      }
    });
    this.thermalPartTex.dispose();

    this.vecShaftGeo.dispose();
    this.vecConeGeo.dispose();
    for (const lv of this.liftVecs) lv.mat.dispose();
    for (const tv of this.thrustVecs) tv.mat.dispose();

    (this.groundTrackLine.material as THREE.Material).dispose();
    this.vortexMat.dispose();
    this.windMat.dispose();
    this.trailRibbonMat.dispose();
    this.windGeo.dispose();
    this.thermalPartGeo.dispose();
    this.trailRibbonGeo.dispose();
    this.groundTrackGeo.dispose();
    for (const r of this.ribbons) r.geo.dispose();
  }
}
