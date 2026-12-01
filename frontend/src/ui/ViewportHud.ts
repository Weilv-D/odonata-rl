import type { SoundEngine } from '../audio/SoundEngine';
import type { ConsoleStore } from '../state/ConsoleStore';
import type {
  CameraPreset,
  FlightAction,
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
  onRecenterCamera: () => void;
  onToggleLayer: (key: 'vectors' | 'wind' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments') => void;
  onTrailColorChange: (mode: TrailColorMode) => void;
  onFlightAction: (action: FlightAction) => void;
  onRestartBenchmark: () => void;
  onSwitchContinuous: () => void;
  onOpenReplay: () => void;
  onSetRcAlpha: (alpha: number) => void;
}

const CAM_ITEMS: { id: CameraPreset; label: string; key: string }[] = [
  { id: 'chase', label: '尾随', key: '1' },
  { id: 'fpv', label: 'FPV', key: '2' },
  { id: 'iso', label: '等轴', key: '3' },
  { id: 'front', label: '前视', key: '4' },
  { id: 'side', label: '侧视', key: '5' },
  { id: 'top', label: '顶视', key: '6' },
  { id: 'wake', label: '尾迹', key: '7' },
];

const TASK_ZH: Record<number, string> = {
  0: '悬停抗阵风',
  1: '全包线循环',
  2: '3D 敏捷 8 字',
  3: '失速与容错',
  4: '自由包线',
};

/**
 * Flight-Test 3D Viewport HUD:
 * - Top-left status chip + wind compass + contextual waypoint hint + debounced annunciators
 * - Top-right enlarged aviation instruments (196px / 248px toggleable) with radar range control & quick close
 * - Ergonomic Mode-2 RC dual-stick cockpit (split-corner default or center-docked, 152px / 188px sticks,
 *   live deflection vector, throttle meter, keycap feedback, CH6 α_RL switch, idle/kill quick-arm prompt)
 * - Two-pill responsive bottom camera & visual layer bar (zero horizontal scroll clipping) + chase recenter pill
 * - Independent left/right edge dock collapse handles + non-intrusive action toast
 */
export class ViewportHud {
  private el: HTMLElement;
  private store: ConsoleStore;
  private sound: SoundEngine;
  private rcCockpit: RCCockpit;
  private cb: ViewportHudCallbacks;
  public overlay!: HudOverlay;

  private lastAlertSig = '';
  private toastTimer: number | null = null;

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

  public dispose(): void {
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    this.overlay.dispose();
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    return this.el.querySelector(sel) as T;
  }

  private mountOverlays(): void {
    const html = `
      <!-- Independent Left / Right Dock Collapse Handles -->
      <button class="dock-edge-btn left" id="vp-toggle-left" title="展开 / 收起左侧控制栏 ([)">◂</button>
      <button class="dock-edge-btn right" id="vp-toggle-right" title="展开 / 收起右侧遥测栏 (])">▸</button>

      <!-- Top-Left Two-Row Structured Avionics Status Card + Flow-Stacked Hints & Annunciators -->
      <div class="vp-status-bar">
        <div class="vp-chip" id="vp-main-chip">
          <div class="chip-top-row">
            <span class="chip-mode" id="vp-task">悬停抗阵风</span>
            <span class="chip-env ok" id="vp-env">悬停</span>
            <span class="chip-clock" id="vp-clock">T+0.0s</span>
          </div>
          <div class="chip-bot-row">
            <span class="chip-metric"><em>ALT</em> <b id="vp-alt">2.00m</b></span>
            <span class="chip-sep"></span>
            <span class="chip-metric"><em>IAS</em> <b id="vp-ias">0.0m/s</b></span>
            <span class="chip-sep"></span>
            <span class="chip-metric" title="机体系坐标 (X, Z)"><em>XZ</em> <b id="vp-pose">0.0, 0.0</b></span>
            <span class="chip-sep"></span>
            <span class="wind-compass" title="当前来流风向与风速">
              <svg class="wind-arrow-svg" id="vp-wind-svg" viewBox="0 0 16 16" aria-hidden="true">
                <path d="M8 2L11.5 13L8 10.5L4.5 13Z" fill="currentColor"/>
              </svg>
              <span id="vp-wind">0.0 m/s</span>
            </span>
          </div>
        </div>

        <div class="vp-mode-tip" id="vp-wp-tip" hidden>
          <span class="tip-dot"></span>
          <span id="vp-wp-tip-txt">单击地面或雷达直接设航点 · 拖拽旋转视角</span>
        </div>

        <!-- Debounced Zero-Flicker Safety Annunciators (flow-stacked, never overlaps!) -->
        <div class="vp-annunc-rail" id="vp-annunc-rail"></div>
      </div>

      <!-- Non-intrusive Action Feedback Toast -->
      <div class="vp-toast" id="vp-toast" hidden></div>

      <!-- Contextual Crash / Timed Benchmark Scorecard Overlay -->
      <div class="vp-event-card" id="vp-event-card" hidden></div>

      <!-- Top-Right Enlarged Aviation Instruments (PFD Horizon + Tactical Waypoint Radar) -->
      <div class="vp-instruments size-md" id="vp-instruments" hidden>
        <div class="inst-toolbar">
          <span class="inst-title">航空仪表 · PFD / 雷达</span>
          <div class="inst-actions">
            <button class="inst-mini-btn" id="vp-radar-rng" title="切换雷达量程 (±8/12/18m)">±12m</button>
            <button class="inst-mini-btn" id="vp-inst-size" title="切换仪表盘尺寸 (标准 / 大屏)">放大</button>
            <button class="inst-mini-btn close" id="vp-inst-close" title="收起仪表盘 (I)">×</button>
          </div>
        </div>
        <div class="inst-stack">
          <div class="inst-card oled-cavity">
            <span class="inst-badge">姿态仪 PFD</span>
            <canvas id="vp-horizon-cv"></canvas>
          </div>
          <div class="inst-card oled-cavity radar" title="点击指派 3D 航点 (Shift+点击追加，滚轮缩放量程)">
            <span class="inst-badge">航点雷达</span>
            <canvas id="vp-radar-cv"></canvas>
          </div>
        </div>
      </div>

      <!-- Minimized RC Cockpit Restore Pill (shown only in RC mode when sticks are hidden) -->
      <button class="rc-restore-pill" id="vp-rc-restore" hidden>
        <span class="tip-dot"></span> 展开 RC 虚拟双摇杆
      </button>

      <!-- Ergonomic Mode-2 Dual-Stick RC Cockpit (Split Corners or Center Docked, md/lg sizing) -->
      <div class="rc-cockpit layout-split stick-md" id="vp-rc-overlay" hidden>
        <!-- Left Gimbal Card: Throttle + Yaw -->
        <div class="rc-stick-card left">
          <div class="rc-stick-hdr">
            <span class="rc-stick-title">左摇杆 · 油门 / 偏航</span>
            <button class="inst-mini-btn" id="rc-thr-mid" title="油门快速回中 (50%)">50%</button>
          </div>
          <div class="rc-gimbal-wrap">
            <div class="rc-thr-meter" title="油门通道 CH3">
              <div class="rc-thr-midline"></div>
              <div class="rc-thr-fill" id="rc-thr-fill" style="height:50%"></div>
            </div>
            <div class="gimbal-well" id="rc-stick-l" title="拖拽控制油门与偏航；双击油门回中">
              <svg class="gimbal-svg" viewBox="0 0 100 100" aria-hidden="true">
                <circle cx="50" cy="50" r="38" class="g-ring"/>
                <circle cx="50" cy="50" r="20" class="g-ring inner"/>
                <line x1="50" y1="8" x2="50" y2="92" class="g-axis"/>
                <line x1="8" y1="50" x2="92" y2="50" class="g-axis"/>
                <line x1="50" y1="50" x2="50" y2="50" class="g-vec" id="rc-vec-l"/>
              </svg>
              <span class="g-key top" data-rc-key="KeyR,ShiftLeft">R ↑</span>
              <span class="g-key bot" data-rc-key="KeyF,ControlLeft">F ↓</span>
              <span class="g-key lft" data-rc-key="KeyQ">Q ↺</span>
              <span class="g-key rgt" data-rc-key="KeyE">E ↻</span>
              <div class="gimbal-knob" id="rc-knob-l"><span class="knob-core"></span></div>
            </div>
          </div>
          <div class="rc-axis-val" id="rc-val-l">油门 50% · 偏航 +0.00</div>
        </div>

        <!-- Center RC Telemetry & Quick-Switch Console -->
        <div class="rc-center-hub">
          <div class="rc-hub-top">
            <div class="rc-readout oled-cavity" id="rc-ov-lcd">POS-HOLD · α=1.0 · ARMED</div>
            <div class="rc-hub-tools">
              <button class="inst-mini-btn" id="rc-ov-layout" title="切换左右分体 / 底部居中布局">居中</button>
              <button class="inst-mini-btn" id="rc-ov-size" title="切换摇杆尺寸 (标准 / 加大)">加大</button>
              <button class="inst-mini-btn close" id="rc-ov-hide" title="最小化虚拟摇杆">−</button>
            </div>
          </div>

          <div class="rc-safety-banner" id="rc-safety-banner" hidden>
            <span id="rc-safety-txt">飞行器处于停机/地面状态，摇杆暂不响应</span>
            <button class="inst-mini-btn accent" id="rc-safety-fix">一键解锁起飞</button>
          </div>

          <div class="rc-switch-grid">
            <div class="rc-sw-group">
              <span class="rc-sw-lbl">CH5 模式</span>
              <div class="seg-3 compact">
                <button class="seg-opt active" data-ov-rcm="pos_hold">POS</button>
                <button class="seg-opt" data-ov-rcm="stabilize">STAB</button>
                <button class="seg-opt" data-ov-rcm="glide">GLIDE</button>
              </div>
            </div>
            <div class="rc-sw-group">
              <span class="rc-sw-lbl">CH6 权重 α</span>
              <div class="seg-3 compact" id="rc-ov-alpha">
                <button class="seg-opt" data-ov-alpha="0">0.0</button>
                <button class="seg-opt" data-ov-alpha="0.5">0.5</button>
                <button class="seg-opt active" data-ov-alpha="1">1.0</button>
              </div>
            </div>
            <div class="rc-sw-group">
              <span class="rc-sw-lbl">CH8 安全</span>
              <div class="seg-3 compact">
                <button class="seg-opt danger-opt" data-ov-arm="kill">KILL</button>
                <button class="seg-opt active" data-ov-arm="armed">ARM</button>
                <button class="seg-opt" data-ov-arm="rth">RTH</button>
              </div>
            </div>
          </div>
        </div>

        <!-- Right Gimbal Card: Pitch + Roll -->
        <div class="rc-stick-card right">
          <div class="rc-stick-hdr">
            <span class="rc-stick-title">右摇杆 · 俯仰 / 滚转</span>
            <span class="rc-spring-tag">自动回中</span>
          </div>
          <div class="rc-gimbal-wrap">
            <div class="gimbal-well" id="rc-stick-r" title="拖拽控制前后俯仰与左右滚转">
              <svg class="gimbal-svg" viewBox="0 0 100 100" aria-hidden="true">
                <circle cx="50" cy="50" r="38" class="g-ring"/>
                <circle cx="50" cy="50" r="20" class="g-ring inner"/>
                <line x1="50" y1="8" x2="50" y2="92" class="g-axis"/>
                <line x1="8" y1="50" x2="92" y2="50" class="g-axis"/>
                <line x1="50" y1="50" x2="50" y2="50" class="g-vec" id="rc-vec-r"/>
              </svg>
              <span class="g-key top" data-rc-key="KeyW,ArrowUp">W 前</span>
              <span class="g-key bot" data-rc-key="KeyS,ArrowDown">S 后</span>
              <span class="g-key lft" data-rc-key="KeyA,ArrowLeft">A 左</span>
              <span class="g-key rgt" data-rc-key="KeyD,ArrowRight">D 右</span>
              <div class="gimbal-knob" id="rc-knob-r"><span class="knob-core"></span></div>
            </div>
          </div>
          <div class="rc-axis-val" id="rc-val-r">俯仰 +0.00 · 滚转 +0.00</div>
        </div>
      </div>

      <!-- Bottom-Center Responsive Two-Pill Camera & Visual Layer Bar -->
      <div class="vp-bottom-bar">
        <div class="vp-pill-group">
          <div class="cam-strip" id="vp-cam-btns">
            ${CAM_ITEMS.map((c) => `<button class="bar-btn${c.id === 'chase' ? ' active' : ''}" data-cam="${c.id}" title="快捷键 ${c.key}">${c.label}<sup class="kbd-sup">${c.key}</sup></button>`).join('')}
          </div>
          <button class="bar-btn recenter-btn" id="vp-recenter" hidden title="恢复镜头自动尾随 (或双击画布)">↺ 复位跟随</button>
        </div>

        <div class="vp-pill-group">
          <div class="layer-strip">
            <button class="bar-btn" data-layer="vectors" title="四翼合升力与推力矢量">矢量</button>
            <button class="bar-btn active" data-layer="wind" title="空间避让流光风流">风流</button>
            <button class="bar-btn active" data-layer="vortex" title="四翼尖渐变涡带">涡带</button>
            <button class="bar-btn" data-layer="cpMap" title="翼面攻角/失速着色">压心</button>
            <button class="bar-btn active" data-layer="trails" title="平滑 3D 飞行彩带">轨迹</button>
            <button class="bar-btn active" data-layer="refPath" title="参考航线">参考线</button>
            <button class="bar-btn inst-toggle" data-layer="instruments" title="展开/收起航空仪表与雷达 (I)">
              <span class="bar-dot"></span>仪表
            </button>
          </div>
          <select class="bar-select" id="vp-trail-col" title="飞行轨迹着色物理量">
            <option value="speed" selected>着色: 空速</option>
            <option value="power">着色: 功耗</option>
            <option value="stall">着色: 失速</option>
            <option value="altitude">着色: 高度</option>
          </select>
        </div>
      </div>
    `;
    this.el.insertAdjacentHTML('beforeend', html);

    this.overlay = new HudOverlay(
      this.q<HTMLCanvasElement>('#vp-horizon-cv'),
      this.q<HTMLCanvasElement>('#vp-radar-cv'),
    );
    this.overlay.getWaypointAltM = () => this.store.waypointAltM;
    this.overlay.onRadarRangeChange = (rng) => {
      this.q('#vp-radar-rng').textContent = `±${rng}m`;
    };

    this.rcCockpit.bindVirtualSticks({
      leftWell: this.q('#rc-stick-l'),
      leftKnob: this.q('#rc-knob-l'),
      leftVec: this.el.querySelector<SVGLineElement>('#rc-vec-l'),
      leftReadout: this.q('#rc-val-l'),
      leftThrFill: this.q('#rc-thr-fill'),
      rightWell: this.q('#rc-stick-r'),
      rightKnob: this.q('#rc-knob-r'),
      rightVec: this.el.querySelector<SVGLineElement>('#rc-vec-r'),
      rightReadout: this.q('#rc-val-r'),
      keyBadges: this.el.querySelectorAll<HTMLElement>('[data-rc-key]'),
    });
  }

  private bind(): void {
    // Independent left / right dock collapse handles
    this.q('#vp-toggle-left').addEventListener('click', () => {
      this.store.setUi({ leftCollapsed: !this.store.leftCollapsed });
      this.sound.click();
    });
    this.q('#vp-toggle-right').addEventListener('click', () => {
      this.store.setUi({ rightCollapsed: !this.store.rightCollapsed });
      this.sound.click();
    });

    // Instrument toolbar controls
    this.q('#vp-radar-rng').addEventListener('click', () => {
      const rng = this.overlay.cycleRadarRange();
      this.store.showToast(`雷达量程切换至 ±${rng} m`, 'info');
      this.sound.click();
    });
    this.q('#vp-inst-size').addEventListener('click', () => {
      const next = this.store.instrumentSize === 'md' ? 'lg' : 'md';
      this.store.setUi({ instrumentSize: next });
      this.store.showToast(next === 'lg' ? '仪表盘已切换至大屏模式 (248px)' : '仪表盘已切换至标准模式 (196px)', 'info');
      this.sound.click();
    });
    this.q('#vp-inst-close').addEventListener('click', () => {
      this.cb.onToggleLayer('instruments');
    });

    // Camera & layer bar
    this.el.querySelectorAll<HTMLButtonElement>('#vp-cam-btns .bar-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cb.onSelectCamera(btn.dataset.cam as CameraPreset);
      });
    });
    this.q('#vp-recenter').addEventListener('click', () => {
      this.cb.onRecenterCamera();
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

    // RC Cockpit controls
    this.q('#vp-rc-restore').addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: true });
      this.sound.click();
    });
    this.q('#rc-ov-hide').addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: false });
      this.sound.click();
    });
    this.q('#rc-ov-layout').addEventListener('click', () => {
      const next = this.store.rcLayout === 'split' ? 'docked' : 'split';
      this.store.setUi({ rcLayout: next });
      this.store.showToast(next === 'split' ? '摇杆已切换至左右分体悬浮' : '摇杆已切换至底部居中联体', 'info');
      this.sound.click();
    });
    this.q('#rc-ov-size').addEventListener('click', () => {
      const next = this.store.rcStickSize === 'md' ? 'lg' : 'md';
      this.store.setUi({ rcStickSize: next });
      this.store.showToast(next === 'lg' ? '遥控摇杆已切换至加大尺寸 (188px)' : '遥控摇杆已切换至标准尺寸 (152px)', 'info');
      this.sound.click();
    });
    this.q('#rc-thr-mid').addEventListener('click', () => {
      this.rcCockpit.centerThrottle();
      this.store.showToast('油门已回中 (50%)', 'info');
      this.sound.click();
    });
    this.q('#rc-safety-fix').addEventListener('click', () => {
      const f = this.store.activeFrame;
      if (f?.rc.arm_state === 'kill') {
        this.rcCockpit.setArmState('armed');
      }
      if (f?.flight_phase === 'IDLE' || f?.flight_phase === 'CRASHED') {
        this.cb.onFlightAction('takeoff');
      }
      this.store.showToast('已解锁并执行起飞', 'ok');
      this.sound.click(true);
    });

    this.el.querySelectorAll<HTMLButtonElement>('[data-ov-rcm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const m = btn.dataset.ovRcm as RCFlightSubMode;
        this.rcCockpit.setFlightMode(m);
        this.store.showToast(`RC 模式切换: ${m.toUpperCase()}`, 'info');
        this.sound.click();
      });
    });

    this.el.querySelectorAll<HTMLButtonElement>('[data-ov-alpha]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const v = Number(btn.dataset.ovAlpha);
        this.cb.onSetRcAlpha(v);
        this.store.showToast(`残差权重 α_RL = ${v.toFixed(1)}`, 'info');
        this.sound.click(true);
      });
    });

    this.el.querySelectorAll<HTMLButtonElement>('[data-ov-arm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const arm = btn.dataset.ovArm as RCArmState;
        this.rcCockpit.setArmState(arm);
        this.store.showToast(`CH8 状态: ${arm.toUpperCase()}`, arm === 'kill' ? 'warn' : 'info');
        this.sound.click(true);
      });
    });

    this.q('#vp-event-card').addEventListener('click', (ev) => {
      const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('[data-ev-act]');
      if (!btn) return;
      const act = btn.dataset.evAct;
      if (act === 'recover_air') this.cb.onFlightAction('reset_air');
      else if (act === 'recover_gnd') this.cb.onFlightAction('takeoff');
      else if (act === 'restart_bench') this.cb.onRestartBenchmark();
      else if (act === 'to_continuous') this.cb.onSwitchContinuous();
      else if (act === 'replay') this.cb.onOpenReplay();
      this.sound.click(true);
    });
  }

  public syncToast(): void {
    const t = this.store.toast;
    const el = this.q('#vp-toast');
    if (!t) {
      el.hidden = true;
      return;
    }
    el.textContent = t.text;
    el.className = `vp-toast ${t.tone} show`;
    el.hidden = false;
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      el.classList.remove('show');
      window.setTimeout(() => {
        if (!el.classList.contains('show')) el.hidden = true;
      }, 220);
    }, 2100);
  }

  public syncUi(): void {
    // Edge dock handles
    const btnL = this.q('#vp-toggle-left');
    const btnR = this.q('#vp-toggle-right');
    btnL.textContent = this.store.leftCollapsed ? '▸' : '◂';
    btnL.classList.toggle('collapsed', this.store.leftCollapsed);
    btnR.textContent = this.store.rightCollapsed ? '◂' : '▸';
    btnR.classList.toggle('collapsed', this.store.rightCollapsed);

    // Camera buttons & recenter pill
    this.el.querySelectorAll<HTMLButtonElement>('#vp-cam-btns .bar-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === this.store.cameraPreset);
    });
    const showRecenter = this.store.cameraPreset === 'chase' && this.store.cameraUserOrbiting;
    this.q('#vp-recenter').hidden = !showRecenter;

    // Layer buttons
    const layers = this.store.layers;
    this.el.querySelectorAll<HTMLButtonElement>('.layer-strip .bar-btn').forEach((b) => {
      const k = b.dataset.layer as keyof typeof layers;
      b.classList.toggle('active', Boolean(layers[k]));
    });
    const trailSel = this.q<HTMLSelectElement>('#vp-trail-col');
    trailSel.value = layers.trailColor;
    trailSel.hidden = !layers.trails;

    // Instruments container size & visibility
    const instEl = this.q('#vp-instruments');
    instEl.hidden = !layers.instruments;
    instEl.classList.toggle('size-md', this.store.instrumentSize === 'md');
    instEl.classList.toggle('size-lg', this.store.instrumentSize === 'lg');
    this.q('#vp-inst-size').textContent = this.store.instrumentSize === 'lg' ? '标准' : '放大';
    if (layers.instruments) {
      window.requestAnimationFrame(() => {
        this.overlay.resize();
        const f = this.store.activeFrame;
        if (f) this.overlay.draw(f);
      });
    }

    // Waypoint contextual hint
    const pm = this.store.primaryMode;
    const wpTip = this.q('#vp-wp-tip');
    wpTip.hidden = pm !== 'waypoint';
    if (pm === 'waypoint') {
      const modeTxt = this.store.waypointClickMode === 'append' ? '追加巡航点' : '单点直飞';
      this.q('#vp-wp-tip-txt').textContent = `单击地面或雷达 → ${modeTxt} (Y=${this.store.waypointAltM.toFixed(1)}m) · 拖拽旋转视角`;
    }

    // RC Cockpit layout, size & visibility
    const isRc = this.store.activeFrame?.control_mode === 'rc';
    const rcOverlay = this.q('#vp-rc-overlay');
    const showRc = Boolean(isRc && this.store.showRcOverlay);
    rcOverlay.hidden = !showRc;
    rcOverlay.classList.toggle('layout-split', this.store.rcLayout === 'split');
    rcOverlay.classList.toggle('layout-docked', this.store.rcLayout === 'docked');
    rcOverlay.classList.toggle('stick-md', this.store.rcStickSize === 'md');
    rcOverlay.classList.toggle('stick-lg', this.store.rcStickSize === 'lg');
    this.q('#rc-ov-layout').textContent = this.store.rcLayout === 'split' ? '居中' : '分体';
    this.q('#rc-ov-size').textContent = this.store.rcStickSize === 'lg' ? '标准' : '加大';
    this.q('#vp-rc-restore').hidden = !(isRc && !this.store.showRcOverlay);

    if (showRc) {
      window.requestAnimationFrame(() => this.rcCockpit.refreshStickGeometry());
    }
  }

  public syncFrame(f: SimFrame, liveTrail: [number, number, number][]): void {
    if (f.ref_path) this.overlay.setReferencePath(f.ref_path);
    if (this.store.layers.instruments) {
      this.overlay.draw(f, liveTrail);
    }

    const clean0 = (v: number, d: number) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d);

    let title = TASK_ZH[f.task_id] ?? f.task_name;
    if (f.control_mode === 'rc') title = `RC · ${f.rc.submode.toUpperCase()}`;
    else if (f.control_mode === 'waypoint') title = '航点自主巡航';
    else if (f.control_mode === 'manual') title = '风洞测力台架';

    const alerts = this.store.activeAlerts;
    const hasAlert = (id: string) => alerts.some((a) => a.id === id);

    let envLabel = '悬停';
    let envCls = 'ok';
    if (this.store.isReplaying) {
      envLabel = '回放';
      envCls = 'info';
    } else if (f.flight_phase === 'CRASHED') {
      envLabel = '坠机暂停';
      envCls = 'danger';
    } else if (f.flight_phase === 'IDLE') {
      envLabel = '地面待命';
      envCls = 'info';
    } else if (f.flight_phase === 'TAKEOFF') {
      envLabel = '自动起飞';
      envCls = 'info';
    } else if (f.flight_phase === 'LANDING') {
      envLabel = f.session?.low_batt_landing ? '低电迫降' : '受控降落';
      envCls = 'warn';
    } else if (f.flight_phase === 'RTH') {
      envLabel = '自动返航';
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
    this.q('#vp-clock').textContent = `T+${f.t.toFixed(1)}s`;
    this.q('#vp-alt').textContent = `${clean0(f.pos[1], 2)}m`;
    this.q('#vp-ias').textContent = `${f.telemetry.airspeed_mps.toFixed(1)}m/s`;
    this.q('#vp-pose').textContent = `${clean0(f.pos[0], 1)}, ${clean0(f.pos[2], 1)}`;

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

    // Render debounced annunciators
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

    // Sync Waypoint contextual tip on mode transitions too
    const wpTip = this.q('#vp-wp-tip');
    const isWp = f.control_mode === 'waypoint';
    wpTip.hidden = !isWp;
    if (isWp) {
      const modeTxt = this.store.waypointClickMode === 'append' ? '追加巡航点' : '单点直飞';
      this.q('#vp-wp-tip-txt').textContent = `单击地面或雷达 → ${modeTxt} (Y=${this.store.waypointAltM.toFixed(1)}m) · 拖拽旋转视角`;
    }

    // Sync RC overlay & safety banner
    const isRc = f.control_mode === 'rc';
    const showRc = isRc && this.store.showRcOverlay;
    const rcEl = this.q('#vp-rc-overlay');
    const wasRcHidden = rcEl.hidden;
    rcEl.hidden = !showRc;
    this.q('#vp-rc-restore').hidden = !(isRc && !this.store.showRcOverlay);
    if (showRc && wasRcHidden) {
      window.requestAnimationFrame(() => this.rcCockpit.refreshStickGeometry());
    }

    if (showRc) {
      const lcd = this.q('#rc-ov-lcd');
      lcd.textContent = f.rc.failsafe
        ? 'FAILSAFE · 经典缓降'
        : `${f.rc.submode.toUpperCase()} · α=${f.alpha_rl.toFixed(2)} · ${f.rc.arm_state.toUpperCase()}`;
      lcd.classList.toggle('danger-lcd', f.rc.failsafe || f.rc.arm_state === 'kill');

      this.el.querySelectorAll<HTMLButtonElement>('[data-ov-rcm]').forEach((b) => {
        b.classList.toggle('active', b.dataset.ovRcm === f.rc.submode);
      });
      this.el.querySelectorAll<HTMLButtonElement>('[data-ov-arm]').forEach((b) => {
        b.classList.toggle('active', b.dataset.ovArm === f.rc.arm_state);
      });
      const aSw = f.rc.alpha_switch;
      this.el.querySelectorAll<HTMLButtonElement>('[data-ov-alpha]').forEach((b) => {
        const target = Number(b.dataset.ovAlpha);
        const match = target === 0 ? aSw < 0.25 : (target === 1 ? aSw > 0.75 : (aSw >= 0.25 && aSw <= 0.75));
        b.classList.toggle('active', match);
      });

      const needsAction = f.rc.arm_state === 'kill' || f.flight_phase === 'IDLE';
      const banner = this.q('#rc-safety-banner');
      banner.hidden = !needsAction;
      if (needsAction) {
        this.q('#rc-safety-txt').textContent = f.rc.arm_state === 'kill'
          ? 'CH8 处于 KILL 停机态，电机已锁定'
          : '飞行器地面待命中，请先起飞再推杆';
        this.q('#rc-safety-fix').textContent = f.rc.arm_state === 'kill' ? '一键解锁' : '一键起飞';
      }
    }

    // Contextual Crash or Timed Benchmark Scorecard card
    const card = this.q('#vp-event-card');
    const br = f.benchmark_result;
    if (!this.store.isReplaying && br && br.completed) {
      const sig = `bench:${br.elapsed_s}:${br.survived}:${br.mean_pos_err_m}`;
      if (card.dataset.sig !== sig || card.hidden) {
        card.dataset.sig = sig;
        card.hidden = false;
        card.innerHTML = `
          <div class="ev-hdr">
            <span class="ev-badge ${br.survived ? 'ok' : 'danger'}">${br.survived ? '评测完成 · PASS' : '评测中止 · CRASH'}</span>
            <span class="ev-sub">${escHtml(br.task_name)} · ${br.duration_s.toFixed(0)}s</span>
          </div>
          <div class="ev-meta">${escHtml(br.policy_label)} · α_eff = ${br.alpha_rl.toFixed(2)}${br.crash_reason ? ` · ${escHtml(br.crash_reason)}` : ''}</div>
          <div class="ev-grid">
            <div><span>均位置误差</span><strong>${br.mean_pos_err_m.toFixed(3)} m</strong></div>
            <div><span>最大误差</span><strong>${br.max_pos_err_m.toFixed(3)} m</strong></div>
            <div><span>平均功耗</span><strong>${br.mean_power_W.toFixed(1)} W</strong></div>
            <div><span>失速占比</span><strong>${br.stall_pct.toFixed(1)}%</strong></div>
          </div>
          <div class="ev-actions">
            <button class="action-btn accent" data-ev-act="restart_bench">再测一次</button>
            <button class="action-btn" data-ev-act="to_continuous">切回持续飞行</button>
            ${this.store.recordedFrames.length >= 2 ? '<button class="action-btn" data-ev-act="replay">查看回放</button>' : ''}
          </div>
        `;
      }
    } else if (!this.store.isReplaying && f.flight_phase === 'CRASHED') {
      const sig = `crash:${f.crash_reason}:${this.store.recordedFrames.length >= 2 ? 1 : 0}`;
      if (card.dataset.sig !== sig || card.hidden) {
        card.dataset.sig = sig;
        card.hidden = false;
        card.innerHTML = `
          <div class="ev-hdr">
            <span class="ev-badge danger">飞行器坠机暂停</span>
            <span class="ev-sub">t = ${f.t.toFixed(1)} s</span>
          </div>
          <div class="ev-meta">${escHtml(f.crash_reason || '检测到严重姿态失控或触地冲击')}</div>
          <div class="ev-actions">
            <button class="action-btn accent" data-ev-act="recover_air">空中复飞</button>
            <button class="action-btn" data-ev-act="recover_gnd">地面重新起飞</button>
            ${this.store.recordedFrames.length >= 2 ? '<button class="action-btn" data-ev-act="replay">查看回放</button>' : ''}
          </div>
        `;
      }
    } else if (!card.hidden) {
      card.hidden = true;
      card.dataset.sig = '';
    }
  }
}
