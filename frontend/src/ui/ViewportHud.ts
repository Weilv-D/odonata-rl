import type { SoundEngine } from '../audio/SoundEngine';
import type { ConsoleStore } from '../state/ConsoleStore';
import type {
  CameraPreset,
  RCArmState,
  RCFlightSubMode,
  SimFrame,
  TrailColorMode,
} from '../types';
import type { RCCockpit } from './RCCockpit';
import { HudOverlay } from './HudOverlay';

export interface ViewportHudCallbacks {
  onSelectCamera: (cam: CameraPreset) => void;
  onToggleLayer: (key: 'vectors' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments') => void;
  onTrailColorChange: (mode: TrailColorMode) => void;
}

const CAM_ITEMS: { id: CameraPreset; label: string }[] = [
  { id: 'chase', label: '尾随' },
  { id: 'fpv', label: 'FPV' },
  { id: 'iso', label: '等轴' },
  { id: 'front', label: '前视' },
  { id: 'side', label: '侧视' },
  { id: 'top', label: '顶视' },
  { id: 'wake', label: '尾迹' },
];

/** Clean, non-colliding 3D viewport HUD: flight status chip, conditional annunciators, instruments, RC sticks, camera bar. */
export class ViewportHud {
  private el: HTMLElement;
  private store: ConsoleStore;
  private sound: SoundEngine;
  private rcCockpit: RCCockpit;
  private cb: ViewportHudCallbacks;
  public overlay!: HudOverlay;

  constructor(
    viewportEl: HTMLElement,
    store: ConsoleStore,
    sound: SoundEngine,
    rcCockpit: RCCockpit,
    cb: ViewportHudCallbacks,
  ) {
    this.el = viewportEl;
    this.store = store;
    this.sound = sound;
    this.rcCockpit = rcCockpit;
    this.cb = cb;
    this.mountOverlays();
    this.bind();
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    return this.el.querySelector(sel) as T;
  }

  private mountOverlays(): void {
    const html = `
      <!-- Top-Left Minimal Flight Status Chip -->
      <div class="vp-status-bar">
        <div class="vp-chip primary" id="vp-main-chip">
          <span class="chip-mode" id="vp-task">Hover+Gust</span>
          <span class="chip-sep"></span>
          <span class="chip-env" id="vp-env">HOVER</span>
          <span class="chip-sep"></span>
          <span class="chip-meta" id="vp-pose">0.0, 2.0, 0.0 m</span>
          <span class="chip-sep"></span>
          <span class="chip-meta" id="vp-wind">风 0.0 m/s</span>
        </div>
      </div>

      <!-- Top-Center Conditional Safety Annunciators -->
      <div class="vp-annunc-rail">
        <span class="annunc danger" id="an-stall" hidden>失速抖振 STALL</span>
        <span class="annunc danger" id="an-fs" hidden>RC 失控保护 · 经典缓降</span>
        <span class="annunc danger" id="an-fault" hidden>单翼执行器降效</span>
        <span class="annunc warn" id="an-batt" hidden>电池低压 &lt;7.0V</span>
        <span class="annunc info" id="an-glide" hidden>无动力滑翔 GLIDE</span>
        <span class="annunc ok" id="an-ge" hidden>近地增升</span>
        <span class="annunc warn" id="an-th" hidden>热气流抬升</span>
        <span class="annunc info" id="an-replay" hidden>历史回放模式</span>
      </div>

      <!-- Top-Right Toggleable Aviation Horizon & Click-to-Fly Radar -->
      <div class="vp-instruments" id="vp-instruments">
        <div class="inst-box"><canvas id="vp-horizon-cv"></canvas></div>
        <div class="inst-box radar" title="点击指派 3D 航点 (Shift+点击追加)"><canvas id="vp-radar-cv"></canvas></div>
      </div>

      <!-- Contextual Mode-2 Dual-Stick RC Overlay (strictly RC mode only) -->
      <div class="rc-dock-overlay" id="vp-rc-overlay" hidden>
        <div class="gimbal-col">
          <div class="gimbal-well" id="rc-stick-l"><div class="gimbal-knob" id="rc-knob-l"></div></div>
          <span class="gimbal-cap">油门 / 偏航</span>
        </div>
        <div class="rc-mid-col">
          <div class="rc-readout" id="rc-ov-lcd">POS-HOLD · α=1.0 · ARMED</div>
          <div class="seg-3 compact">
            <button class="seg-opt active" data-ov-rcm="pos_hold">POS</button>
            <button class="seg-opt" data-ov-rcm="stabilize">STAB</button>
            <button class="seg-opt" data-ov-rcm="glide">GLIDE</button>
          </div>
          <div class="seg-3 compact">
            <button class="seg-opt danger-opt" data-ov-arm="kill">KILL</button>
            <button class="seg-opt active" data-ov-arm="armed">ARM</button>
            <button class="seg-opt" data-ov-arm="rth">RTH</button>
          </div>
        </div>
        <div class="gimbal-col">
          <div class="gimbal-well" id="rc-stick-r"><div class="gimbal-knob" id="rc-knob-r"></div></div>
          <span class="gimbal-cap">俯仰 / 滚转</span>
        </div>
      </div>

      <!-- Bottom-Center Compact Camera & Visual Layers Bar -->
      <div class="vp-bottom-bar">
        <div class="cam-strip" id="vp-cam-btns">
          ${CAM_ITEMS.map((c) => `<button class="bar-btn${c.id === 'chase' ? ' active' : ''}" data-cam="${c.id}">${c.label}</button>`).join('')}
        </div>
        <span class="bar-div"></span>
        <div class="layer-strip">
          <button class="bar-btn active" data-layer="vectors" title="气动力矢量">矢量</button>
          <button class="bar-btn active" data-layer="vortex" title="翼尖涡流尾迹">涡流</button>
          <button class="bar-btn" data-layer="cpMap" title="翼面压心/失速着色">压心</button>
          <button class="bar-btn active" data-layer="trails" title="3D 飞行轨迹">轨迹</button>
          <button class="bar-btn active" data-layer="refPath" title="参考航线">参考线</button>
          <button class="bar-btn active" data-layer="instruments" title="显示/隐藏姿态仪与雷达">仪表</button>
        </div>
        <select class="bar-select" id="vp-trail-col" title="飞行轨迹着色物理量">
          <option value="speed" selected>着色: 空速</option>
          <option value="power">着色: 功耗</option>
          <option value="stall">着色: 失速</option>
          <option value="altitude">着色: 高度</option>
        </select>
      </div>
    `;
    this.el.insertAdjacentHTML('beforeend', html);

    this.overlay = new HudOverlay(
      this.q<HTMLCanvasElement>('#vp-horizon-cv'),
      this.q<HTMLCanvasElement>('#vp-radar-cv'),
    );
    this.overlay.getWaypointAltM = () => this.store.waypointAltM;
    this.rcCockpit.bindVirtualSticks(
      this.q('#rc-stick-l'),
      this.q('#rc-knob-l'),
      this.q('#rc-stick-r'),
      this.q('#rc-knob-r'),
    );
  }

  private bind(): void {
    this.el.querySelectorAll<HTMLButtonElement>('#vp-cam-btns .bar-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cb.onSelectCamera(btn.dataset.cam as CameraPreset);
      });
    });

    this.el.querySelectorAll<HTMLButtonElement>('.layer-strip .bar-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cb.onToggleLayer(
          btn.dataset.layer as 'vectors' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments',
        );
      });
    });

    const selCol = this.q<HTMLSelectElement>('#vp-trail-col');
    selCol.addEventListener('change', () => {
      this.cb.onTrailColorChange(selCol.value as TrailColorMode);
    });

    this.el.querySelectorAll<HTMLButtonElement>('[data-ov-rcm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rcCockpit.setFlightMode(btn.dataset.ovRcm as RCFlightSubMode);
        this.sound.click();
      });
    });

    this.el.querySelectorAll<HTMLButtonElement>('[data-ov-arm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rcCockpit.setArmState(btn.dataset.ovArm as RCArmState);
        this.sound.click(true);
      });
    });
  }

  public syncUi(): void {
    this.el.querySelectorAll<HTMLButtonElement>('#vp-cam-btns .bar-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === this.store.cameraPreset);
    });
    const layers = this.store.layers;
    this.el.querySelectorAll<HTMLButtonElement>('.layer-strip .bar-btn').forEach((b) => {
      const k = b.dataset.layer as keyof typeof layers;
      b.classList.toggle('active', Boolean(layers[k]));
    });
    this.q<HTMLSelectElement>('#vp-trail-col').value = layers.trailColor;
    this.q('#vp-instruments').hidden = !layers.instruments;
    if (layers.instruments) {
      window.setTimeout(() => this.overlay.resize(), 20);
    }

    const isRc = this.store.activeFrame?.control_mode === 'rc';
    this.q('#vp-rc-overlay').hidden = !(isRc && this.store.showRcOverlay);
  }

  public syncFrame(f: SimFrame, liveTrail: [number, number, number][]): void {
    if (f.ref_path) this.overlay.setReferencePath(f.ref_path);
    if (this.store.layers.instruments) {
      this.overlay.draw(f, liveTrail);
    }

    // Determine crisp flight envelope label
    const isStall = f.telemetry.stall_ratio > 0.18;
    const isFs = Boolean(f.rc.failsafe && f.control_mode === 'rc');
    const isLowBatt = f.powertrain.low_voltage;
    const minH = Math.min(...f.servo_health);
    const isFault = minH < 0.9;
    const isGlide = f.glide_flag || Boolean(f.session?.glide_latched) || f.f_act_hz < 0.5;
    const isGe = f.physics.ground_effect_pct > 4.0;
    const isTh = f.physics.thermal_updraft_mps > 0.4;

    let envLabel = 'HOVER';
    if (this.store.isReplaying) envLabel = 'REPLAY';
    else if (f.control_mode === 'manual') envLabel = f.free_flight ? 'FREE' : 'RIG';
    else if (isFs) envLabel = 'FAILSAFE';
    else if (isStall) envLabel = 'STALL';
    else if (isGlide) envLabel = 'GLIDE';
    else if (f.telemetry.airspeed_mps > 2.2) envLabel = 'CRUISE';

    const clean0 = (v: number, d: number) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d);
    this.q('#vp-task').textContent = f.task_name;
    const envEl = this.q('#vp-env');
    envEl.textContent = envLabel;
    envEl.className = `chip-env ${isStall || isFs ? 'danger' : (isGlide ? 'info' : 'ok')}`;
    this.q('#vp-pose').textContent = `${clean0(f.pos[0], 1)}, ${clean0(f.pos[1], 2)}, ${clean0(f.pos[2], 1)} m`;
    const wMag = Math.hypot(f.wind_world[0], f.wind_world[1], f.wind_world[2]);
    this.q('#vp-wind').textContent = `风 ${wMag.toFixed(1)} m/s`;

    this.q('#an-stall').hidden = !isStall;
    this.q('#an-fs').hidden = !isFs;
    this.q('#an-fault').hidden = !isFault;
    this.q('#an-batt').hidden = !isLowBatt;
    this.q('#an-glide').hidden = !isGlide || f.control_mode === 'manual';
    this.q('#an-ge').hidden = !isGe;
    this.q('#an-th').hidden = !isTh;
    this.q('#an-replay').hidden = !this.store.isReplaying;

    if (isFs || isStall) this.sound.alertBeep(true);
    else if (isLowBatt) this.sound.alertBeep(false);

    // Sync RC overlay controls & visibility
    const showRc = f.control_mode === 'rc' && this.store.showRcOverlay;
    this.q('#vp-rc-overlay').hidden = !showRc;
    if (showRc) {
      this.q('#rc-ov-lcd').textContent = f.rc.failsafe
        ? 'FAILSAFE · 经典缓降'
        : `${f.rc.submode.toUpperCase()} · α=${f.rc.alpha_switch.toFixed(1)} · ${f.rc.arm_state.toUpperCase()}`;
      this.el.querySelectorAll<HTMLButtonElement>('[data-ov-rcm]').forEach((b) => {
        b.classList.toggle('active', b.dataset.ovRcm === f.rc.submode);
      });
      this.el.querySelectorAll<HTMLButtonElement>('[data-ov-arm]').forEach((b) => {
        b.classList.toggle('active', b.dataset.ovArm === f.rc.arm_state);
      });
    }
  }
}
