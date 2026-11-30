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
import { escHtml } from './dom';

export interface ViewportHudCallbacks {
  onSelectCamera: (cam: CameraPreset) => void;
  onToggleLayer: (key: 'vectors' | 'wind' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments') => void;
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

const TASK_ZH: Record<number, string> = {
  0: '悬停抗阵风',
  1: '全包线过渡',
  2: '3D 敏捷 8 字',
  3: '失速与容错',
};

/**
 * Restrained 3D viewport HUD:
 * - Minimal top-left anodized chip with inline Wind Direction Compass (no giant overhead 3D wind arrow)
 * - Debounced, zero-flicker avionics annunciators driven by AlertEngine
 * - Instruments (Horizon + Radar) collapsed by default to keep 3D dragonfly unobstructed
 * - Sleek bottom camera & independent visual layer bar (vectors, wind, vortex, cpMap, trails, refPath, instruments)
 */
export class ViewportHud {
  private el: HTMLElement;
  private store: ConsoleStore;
  private sound: SoundEngine;
  private rcCockpit: RCCockpit;
  private cb: ViewportHudCallbacks;
  public overlay!: HudOverlay;

  private lastAlertSig = '';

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
      <!-- Top-Left Minimal Anodized Status Chip + Inline Wind Compass -->
      <div class="vp-status-bar">
        <div class="vp-chip" id="vp-main-chip">
          <span class="chip-mode" id="vp-task">悬停抗阵风</span>
          <span class="chip-env ok" id="vp-env">悬停</span>
          <span class="chip-sep"></span>
          <span class="chip-meta" id="vp-pose">0.0, 2.00, 0.0 m</span>
          <span class="chip-sep"></span>
          <span class="wind-compass" title="当前来流风向与风速">
            <svg class="wind-arrow-svg" id="vp-wind-svg" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M8 2L11.5 13L8 10.5L4.5 13Z" fill="currentColor"/>
            </svg>
            <span id="vp-wind">0.0 m/s</span>
          </span>
        </div>
      </div>

      <!-- Debounced Zero-Flicker Safety Annunciators -->
      <div class="vp-annunc-rail" id="vp-annunc-rail"></div>

      <!-- Top-Right Toggleable Aviation Horizon & Radar (Hidden by default) -->
      <div class="vp-instruments" id="vp-instruments" hidden>
        <div class="inst-box oled-cavity"><canvas id="vp-horizon-cv"></canvas></div>
        <div class="inst-box oled-cavity radar" title="点击指派 3D 航点 (Shift+点击追加)"><canvas id="vp-radar-cv"></canvas></div>
      </div>

      <!-- Contextual Mode-2 Dual-Stick RC Overlay (strictly RC mode only) -->
      <div class="rc-dock-overlay" id="vp-rc-overlay" hidden>
        <div class="gimbal-col">
          <div class="gimbal-well" id="rc-stick-l"><div class="gimbal-knob" id="rc-knob-l"></div></div>
          <span class="gimbal-cap">油门 / 偏航</span>
        </div>
        <div class="rc-mid-col">
          <div class="rc-readout oled-cavity" id="rc-ov-lcd">POS-HOLD · α=1.0 · ARMED</div>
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

      <!-- Bottom-Center Sleek Camera & Visual Layer Bar -->
      <div class="vp-bottom-bar">
        <div class="cam-strip" id="vp-cam-btns">
          ${CAM_ITEMS.map((c) => `<button class="bar-btn${c.id === 'chase' ? ' active' : ''}" data-cam="${c.id}">${c.label}</button>`).join('')}
        </div>
        <span class="bar-div"></span>
        <div class="layer-strip">
          <button class="bar-btn" data-layer="vectors" title="四翼合升力与推力矢量（默认关闭）">矢量</button>
          <button class="bar-btn active" data-layer="wind" title="空间避让流光风流">风流</button>
          <button class="bar-btn active" data-layer="vortex" title="四翼尖渐变涡带">涡带</button>
          <button class="bar-btn" data-layer="cpMap" title="翼面攻角/失速着色">压心</button>
          <button class="bar-btn active" data-layer="trails" title="平滑 3D 飞行彩带">轨迹</button>
          <button class="bar-btn active" data-layer="refPath" title="参考航线">参考线</button>
          <button class="bar-btn" data-layer="instruments" title="展开/收起姿态仪与航点雷达">仪表</button>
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
          btn.dataset.layer as 'vectors' | 'wind' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments',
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
      window.setTimeout(() => this.overlay.resize(), 25);
    }

    const isRc = this.store.activeFrame?.control_mode === 'rc';
    this.q('#vp-rc-overlay').hidden = !(isRc && this.store.showRcOverlay);
  }

  public syncFrame(f: SimFrame, liveTrail: [number, number, number][]): void {
    if (f.ref_path) this.overlay.setReferencePath(f.ref_path);
    if (this.store.layers.instruments) {
      this.overlay.draw(f, liveTrail);
    }

    const clean0 = (v: number, d: number) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d);

    // Localized Chinese mode / task title
    let title = TASK_ZH[f.task_id] ?? f.task_name;
    if (f.control_mode === 'rc') title = `RC · ${f.rc.submode.toUpperCase()}`;
    else if (f.control_mode === 'waypoint') title = '航点自主巡航';
    else if (f.control_mode === 'manual') title = '风洞测力台架';

    // Flight envelope tag using debounced alert states
    const alerts = this.store.activeAlerts;
    const hasAlert = (id: string) => alerts.some((a) => a.id === id);

    let envLabel = '悬停';
    let envCls = 'ok';
    if (this.store.isReplaying) {
      envLabel = '回放';
      envCls = 'info';
    } else if (f.control_mode === 'manual') {
      envLabel = f.free_flight ? '自由飞' : '系留天平';
      envCls = 'info';
    } else if (hasAlert('failsafe')) {
      envLabel = '失控缓降';
      envCls = 'danger';
    } else if (hasAlert('stall')) {
      envLabel = '失速';
      envCls = 'danger';
    } else if (hasAlert('glide')) {
      envLabel = '滑翔';
      envCls = 'info';
    } else if (f.telemetry.airspeed_mps > 2.2) {
      envLabel = '巡航';
      envCls = 'ok';
    }

    this.q('#vp-task').textContent = title;
    const envEl = this.q('#vp-env');
    envEl.textContent = envLabel;
    envEl.className = `chip-env ${envCls}`;
    this.q('#vp-pose').textContent = `${clean0(f.pos[0], 1)}, ${clean0(f.pos[1], 2)}, ${clean0(f.pos[2], 1)} m`;

    // Inline Wind Compass rotation & speed
    const wx = f.wind_world[0];
    const wz = f.wind_world[2];
    const wMag = Math.hypot(wx, f.wind_world[1], wz);
    this.q('#vp-wind').textContent = `${wMag.toFixed(1)} m/s`;
    const windSvg = this.q('#vp-wind-svg');
    const windAngDeg = (Math.atan2(-wx, wz) * 180) / Math.PI;
    windSvg.style.transform = `rotate(${Math.round(windAngDeg)}deg)`;
    windSvg.style.opacity = wMag > 0.15 ? '1' : '0.3';
    windSvg.style.color = wMag > 2.4 ? 'var(--warn)' : 'var(--accent)';

    // Render debounced annunciators (never flickers!)
    const displayAlerts: { key: string; label: string; severity: string }[] = alerts.map((a) => ({
      key: a.id,
      label: a.label,
      severity: a.severity,
    }));
    if (this.store.isReplaying) {
      displayAlerts.unshift({ key: 'replay', label: '历史时间轴回放', severity: 'info' });
    }
    const sig = displayAlerts.map((a) => `${a.key}:${a.label}`).join('|');
    if (sig !== this.lastAlertSig) {
      this.lastAlertSig = sig;
      this.q('#vp-annunc-rail').innerHTML = displayAlerts
        .map((a) => `<span class="annunc ${a.severity}">${escHtml(a.label)}</span>`)
        .join('');
    }

    if (hasAlert('failsafe') || hasAlert('stall')) this.sound.alertBeep(true);
    else if (hasAlert('low_batt')) this.sound.alertBeep(false);

    // Sync RC overlay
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
