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
import type { TrailFlatView } from '../scene/DragonflyScene';
import { HudOverlay } from './HudOverlay';
import { escHtml, setClass, setText } from './dom';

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
  getLiveTrail?: () => TrailFlatView;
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

const RC_MODE_ZH: Record<RCFlightSubMode, string> = {
  pos_hold: '定点悬停',
  stabilize: '增稳姿态',
  glide: '无动力滑翔',
};

function clean0(v: number, d: number): string {
  return (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d);
}

/**
 * Flight-Test 3D Viewport HUD with cached DOM refs, unwrapped wind compass,
 * replay-safe annunciators, and collision-free responsive layout.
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
  private toastHideTimer: number | null = null;
  private lastInstVis = false;
  private lastInstSize: string = 'md';
  private lastWindAngDeg: number | null = null;

  // Cached DOM references (zero per-frame querySelector overhead)
  private btnToggleL!: HTMLButtonElement;
  private btnToggleR!: HTMLButtonElement;
  private vpTask!: HTMLElement;
  private vpEnv!: HTMLElement;
  private vpClock!: HTMLElement;
  private vpAlt!: HTMLElement;
  private vpIas!: HTMLElement;
  private vpPose!: HTMLElement;
  private vpWind!: HTMLElement;
  private vpWindSvg!: HTMLElement;
  private vpWpTip!: HTMLElement;
  private vpWpTipTxt!: HTMLElement;
  private vpAnnuncRail!: HTMLElement;
  private vpToast!: HTMLElement;
  private vpOfflineBanner!: HTMLElement;
  private vpEventCard!: HTMLElement;
  private dismissedEventSig = '';
  private vpInstruments!: HTMLElement;
  private vpRadarRng!: HTMLButtonElement;
  private vpInstSize!: HTMLButtonElement;
  private vpRcRestore!: HTMLButtonElement;
  private vpRcOverlay!: HTMLElement;
  private rcOvLcd!: HTMLElement;
  private rcOvLayout!: HTMLButtonElement;
  private rcOvSize!: HTMLButtonElement;
  private rcSafetyBanner!: HTMLElement;
  private rcSafetyTxt!: HTMLElement;
  private rcSafetyFix!: HTMLButtonElement;
  private vpRecenter!: HTMLButtonElement;
  private vpTrailCol!: HTMLSelectElement;
  private camBtns!: NodeListOf<HTMLButtonElement>;
  private layerBtns!: NodeListOf<HTMLButtonElement>;
  private ovRcmBtns!: NodeListOf<HTMLButtonElement>;
  private ovAlphaBtns!: NodeListOf<HTMLButtonElement>;
  private ovArmBtns!: NodeListOf<HTMLButtonElement>;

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
    if (this.toastHideTimer !== null) window.clearTimeout(this.toastHideTimer);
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
            <span class="chip-metric" title="世界系坐标 (X, Z) 单位 m"><em>XZ</em> <b id="vp-pose">0.0, 0.0</b></span>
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

      <!-- Prominent Telemetry Offline / Reconnecting Banner -->
      <div class="vp-offline-banner" id="vp-offline-banner" hidden>
        <span class="tip-dot danger"></span>
        <span>测控链路已断开，正在自动重连仿真后端...</span>
      </div>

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
            <span class="inst-badge corner">航点雷达</span>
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
              <div class="rc-thr-fill" id="rc-thr-fill" style="transform:scaleY(0.5)"></div>
            </div>
            <div class="gimbal-well" id="rc-stick-l" title="拖拽控制油门与偏航；双击油门回中">
              <svg class="gimbal-svg" viewBox="0 0 100 100" aria-hidden="true">
                <circle cx="50" cy="50" r="38" class="g-ring"/>
                <circle cx="50" cy="50" r="20" class="g-ring inner"/>
                <line x1="50" y1="8" x2="50" y2="92" class="g-axis"/>
                <line x1="8" y1="50" x2="92" y2="50" class="g-axis"/>
                <line x1="50" y1="50" x2="50" y2="50" class="g-vec" id="rc-vec-l"/>
              </svg>
              <span class="g-key top" data-rc-key="KeyR,ShiftLeft,ShiftRight,PageUp">R ↑</span>
              <span class="g-key bot" data-rc-key="KeyF,KeyC,PageDown">F ↓</span>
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
            <div class="rc-readout oled-cavity" id="rc-ov-lcd">定点悬停 · α=1.00 · 已解锁</div>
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
                <button class="seg-opt active" data-ov-rcm="pos_hold">定点</button>
                <button class="seg-opt" data-ov-rcm="stabilize">增稳</button>
                <button class="seg-opt" data-ov-rcm="glide">滑翔</button>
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
                <button class="seg-opt danger-opt" data-ov-arm="kill">停机</button>
                <button class="seg-opt active" data-ov-arm="armed">解锁</button>
                <button class="seg-opt" data-ov-arm="rth">返航</button>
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

    this.btnToggleL = this.q<HTMLButtonElement>('#vp-toggle-left');
    this.btnToggleR = this.q<HTMLButtonElement>('#vp-toggle-right');
    this.vpTask = this.q('#vp-task');
    this.vpEnv = this.q('#vp-env');
    this.vpClock = this.q('#vp-clock');
    this.vpAlt = this.q('#vp-alt');
    this.vpIas = this.q('#vp-ias');
    this.vpPose = this.q('#vp-pose');
    this.vpWind = this.q('#vp-wind');
    this.vpWindSvg = this.q('#vp-wind-svg');
    this.vpWpTip = this.q('#vp-wp-tip');
    this.vpWpTipTxt = this.q('#vp-wp-tip-txt');
    this.vpAnnuncRail = this.q('#vp-annunc-rail');
    this.vpToast = this.q('#vp-toast');
    this.vpOfflineBanner = this.q('#vp-offline-banner');
    this.vpEventCard = this.q('#vp-event-card');
    this.vpInstruments = this.q('#vp-instruments');
    this.vpRadarRng = this.q<HTMLButtonElement>('#vp-radar-rng');
    this.vpInstSize = this.q<HTMLButtonElement>('#vp-inst-size');
    this.vpRcRestore = this.q<HTMLButtonElement>('#vp-rc-restore');
    this.vpRcOverlay = this.q('#vp-rc-overlay');
    this.rcOvLcd = this.q('#rc-ov-lcd');
    this.rcOvLayout = this.q<HTMLButtonElement>('#rc-ov-layout');
    this.rcOvSize = this.q<HTMLButtonElement>('#rc-ov-size');
    this.rcSafetyBanner = this.q('#rc-safety-banner');
    this.rcSafetyTxt = this.q('#rc-safety-txt');
    this.rcSafetyFix = this.q<HTMLButtonElement>('#rc-safety-fix');
    this.vpRecenter = this.q<HTMLButtonElement>('#vp-recenter');
    this.vpTrailCol = this.q<HTMLSelectElement>('#vp-trail-col');
    this.camBtns = this.el.querySelectorAll('#vp-cam-btns .bar-btn');
    this.layerBtns = this.el.querySelectorAll('.layer-strip .bar-btn');
    this.ovRcmBtns = this.el.querySelectorAll('[data-ov-rcm]');
    this.ovAlphaBtns = this.el.querySelectorAll('[data-ov-alpha]');
    this.ovArmBtns = this.el.querySelectorAll('[data-ov-arm]');

    this.overlay = new HudOverlay(
      this.q<HTMLCanvasElement>('#vp-horizon-cv'),
      this.q<HTMLCanvasElement>('#vp-radar-cv'),
    );
    this.overlay.getWaypointAltM = () => this.store.waypointAltM;
    this.overlay.onRadarRangeChange = (rng) => {
      setText(this.vpRadarRng, `±${rng}m`);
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
    this.btnToggleL.addEventListener('click', () => {
      this.store.setUi({ leftCollapsed: !this.store.leftCollapsed });
      this.sound.click();
    });
    this.btnToggleR.addEventListener('click', () => {
      this.store.setUi({ rightCollapsed: !this.store.rightCollapsed });
      this.sound.click();
    });

    this.vpRadarRng.addEventListener('click', () => {
      const rng = this.overlay.cycleRadarRange();
      this.store.showToast(`雷达量程切换至 ±${rng} m`, 'info');
      this.sound.click();
    });
    this.vpInstSize.addEventListener('click', () => {
      const next = this.store.instrumentSize === 'md' ? 'lg' : 'md';
      this.store.setUi({ instrumentSize: next });
      this.store.showToast(next === 'lg' ? '仪表盘已切换至大屏模式' : '仪表盘已切换至标准模式', 'info');
      this.sound.click();
    });
    this.q('#vp-inst-close').addEventListener('click', () => {
      this.cb.onToggleLayer('instruments');
    });

    this.camBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cb.onSelectCamera(btn.dataset.cam as CameraPreset);
      });
    });
    this.vpRecenter.addEventListener('click', () => {
      this.cb.onRecenterCamera();
    });

    this.layerBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.cb.onToggleLayer(
          btn.dataset.layer as 'vectors' | 'wind' | 'vortex' | 'cpMap' | 'trails' | 'refPath' | 'instruments',
        );
      });
    });

    this.vpTrailCol.addEventListener('change', () => {
      this.cb.onTrailColorChange(this.vpTrailCol.value as TrailColorMode);
      this.vpTrailCol.blur();
    });

    this.vpRcRestore.addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: true });
      this.sound.click();
    });
    this.q('#rc-ov-hide').addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: false });
      this.sound.click();
    });
    this.rcOvLayout.addEventListener('click', () => {
      const next = this.store.rcLayout === 'split' ? 'docked' : 'split';
      this.store.setUi({ rcLayout: next });
      this.store.showToast(next === 'split' ? '摇杆已切换至左右分体悬浮' : '摇杆已切换至底部居中联体', 'info');
      this.sound.click();
    });
    this.rcOvSize.addEventListener('click', () => {
      const next = this.store.rcStickSize === 'md' ? 'lg' : 'md';
      this.store.setUi({ rcStickSize: next });
      this.store.showToast(next === 'lg' ? '遥控摇杆已切换至加大尺寸' : '遥控摇杆已切换至标准尺寸', 'info');
      this.sound.click();
    });
    this.q('#rc-thr-mid').addEventListener('click', () => {
      this.rcCockpit.centerThrottle();
      this.store.showToast('油门已回中 (50%)', 'info');
      this.sound.click();
    });
    this.rcSafetyFix.addEventListener('click', () => {
      const f = this.store.activeFrame;
      const wasKilled = f?.rc.arm_state === 'kill';
      const wasRth = f?.rc.arm_state === 'rth';
      const onGround = Boolean(f?.physics?.on_ground) || (f ? f.pos[1] <= 0.28 : false);
      const needsTakeoff = f?.flight_phase === 'IDLE' || f?.flight_phase === 'CRASHED' || onGround;
      if (wasKilled || wasRth) {
        this.rcCockpit.setArmState('armed');
      }
      if (needsTakeoff) {
        this.cb.onFlightAction('takeoff');
      }
      this.store.showToast(
        needsTakeoff ? (wasKilled ? '已解锁并执行起飞' : '已执行自动起飞') : (wasRth ? '已退出返航，恢复手动接管' : '已解锁电机，可推杆飞行'),
        'ok',
      );
      this.sound.click(true);
    });

    this.ovRcmBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const m = btn.dataset.ovRcm as RCFlightSubMode;
        this.rcCockpit.setFlightMode(m);
        this.store.showToast(`RC 模式切换: ${RC_MODE_ZH[m]}`, 'info');
        this.sound.click();
      });
    });

    this.ovAlphaBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const v = Number(btn.dataset.ovAlpha);
        this.cb.onSetRcAlpha(v);
        this.store.showToast(`残差权重 α_RL = ${v.toFixed(1)}`, 'info');
        this.sound.click(true);
      });
    });

    this.ovArmBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const arm = btn.dataset.ovArm as RCArmState;
        this.rcCockpit.setArmState(arm);
        const lbl = arm === 'kill' ? '停机锁定 (KILL)' : (arm === 'rth' ? '自动返航 (RTH)' : '电机解锁 (ARMED)');
        this.store.showToast(`CH8 状态: ${lbl}`, arm === 'kill' ? 'warn' : 'info');
        this.sound.click(true);
      });
    });

    this.vpEventCard.addEventListener('click', (ev) => {
      const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('[data-ev-act]');
      if (!btn) return;
      const act = btn.dataset.evAct;
      if (act === 'dismiss') {
        this.dismissedEventSig = this.vpEventCard.dataset.sig ?? '';
        this.vpEventCard.hidden = true;
        this.sound.click();
        return;
      }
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
    const el = this.vpToast;
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    if (this.toastHideTimer !== null) window.clearTimeout(this.toastHideTimer);
    if (!t) {
      el.classList.remove('show');
      el.hidden = true;
      return;
    }
    setText(el, t.text);
    el.className = `vp-toast ${t.tone}`;
    el.hidden = false;
    window.requestAnimationFrame(() => {
      el.classList.add('show');
    });
    this.toastTimer = window.setTimeout(() => {
      el.classList.remove('show');
      this.toastHideTimer = window.setTimeout(() => {
        if (!el.classList.contains('show')) el.hidden = true;
      }, 220);
    }, 2100);
  }

  public syncUi(): void {
    this.vpOfflineBanner.hidden = this.store.linkStatus === 'online';

    setText(this.btnToggleL, this.store.leftCollapsed ? '▸' : '◂');
    this.btnToggleL.classList.toggle('collapsed', this.store.leftCollapsed);
    setText(this.btnToggleR, this.store.rightCollapsed ? '◂' : '▸');
    this.btnToggleR.classList.toggle('collapsed', this.store.rightCollapsed);

    this.camBtns.forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === this.store.cameraPreset);
    });
    const showRecenter = this.store.cameraPreset === 'chase' && this.store.cameraUserOrbiting;
    this.vpRecenter.hidden = !showRecenter;

    const layers = this.store.layers;
    this.layerBtns.forEach((b) => {
      const k = b.dataset.layer as keyof typeof layers;
      b.classList.toggle('active', Boolean(layers[k]));
    });
    if (this.vpTrailCol.value !== layers.trailColor) {
      this.vpTrailCol.value = layers.trailColor;
    }
    this.vpTrailCol.hidden = !layers.trails;

    // Instruments container size & visibility (only trigger canvas resize when visibility or size actually changed)
    const instChanged = layers.instruments !== this.lastInstVis || this.store.instrumentSize !== this.lastInstSize;
    this.lastInstVis = layers.instruments;
    this.lastInstSize = this.store.instrumentSize;

    this.vpInstruments.hidden = !layers.instruments;
    this.vpInstruments.classList.toggle('size-md', this.store.instrumentSize === 'md');
    this.vpInstruments.classList.toggle('size-lg', this.store.instrumentSize === 'lg');
    setText(this.vpInstSize, this.store.instrumentSize === 'lg' ? '标准' : '放大');
    if (!layers.instruments && instChanged) {
      this.overlay.cancelAnimations();
    } else if (layers.instruments && instChanged) {
      window.requestAnimationFrame(() => {
        this.overlay.resize();
        const f = this.store.activeFrame;
        if (f) this.overlay.draw(f, this.cb.getLiveTrail?.());
      });
    }

    // Waypoint contextual hint
    const pm = this.store.primaryMode;
    this.vpWpTip.hidden = pm !== 'waypoint';
    if (pm === 'waypoint') {
      const modeTxt = this.store.waypointClickMode === 'append' ? '追加巡航点' : '单点直飞';
      setText(this.vpWpTipTxt, `单击地面或雷达 → ${modeTxt} (Y=${this.store.waypointAltM.toFixed(1)}m) · 拖拽旋转视角`);
    }

    // RC Cockpit layout, size & visibility
    const isRc = this.store.activeFrame?.control_mode === 'rc';
    const showRc = Boolean(isRc && this.store.showRcOverlay);
    const prevLayout = this.vpRcOverlay.className;
    this.vpRcOverlay.hidden = !showRc;
    this.vpRcOverlay.classList.toggle('layout-split', this.store.rcLayout === 'split');
    this.vpRcOverlay.classList.toggle('layout-docked', this.store.rcLayout === 'docked');
    this.vpRcOverlay.classList.toggle('stick-md', this.store.rcStickSize === 'md');
    this.vpRcOverlay.classList.toggle('stick-lg', this.store.rcStickSize === 'lg');
    setText(this.rcOvLayout, this.store.rcLayout === 'split' ? '居中' : '分体');
    setText(this.rcOvSize, this.store.rcStickSize === 'lg' ? '标准' : '加大');
    this.vpRcRestore.hidden = !(isRc && !this.store.showRcOverlay);

    if (showRc && prevLayout !== this.vpRcOverlay.className) {
      window.requestAnimationFrame(() => this.rcCockpit.refreshStickGeometry());
    }
  }

  public syncFrame(
    f: SimFrame,
    liveTrail?: TrailFlatView | [number, number, number][],
    drawInstruments = true,
    syncDom = true,
  ): void {
    if (f.ref_path) this.overlay.setReferencePath(f.ref_path);
    if (drawInstruments && this.store.layers.instruments) {
      this.overlay.draw(f, liveTrail);
    }
    if (!syncDom) return;

    let title = TASK_ZH[f.task_id] ?? f.task_name;
    if (f.control_mode === 'rc') title = `RC · ${RC_MODE_ZH[f.rc.submode] ?? f.rc.submode.toUpperCase()}`;
    else if (f.control_mode === 'waypoint') title = '航点自主巡航';
    else if (f.control_mode === 'manual') title = '风洞测力台架';

    // Use visibleAlerts (automatically empty during Replay so live alerts never leak!)
    const alerts = this.store.visibleAlerts;
    const hasAlert = (id: string) => alerts.some((a) => a.id === id);

    let envLabel = '悬停';
    let envCls = 'ok';
    if (this.store.isReplaying) {
      envLabel = '历史回放';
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

    setText(this.vpTask, title);
    setText(this.vpEnv, envLabel);
    setClass(this.vpEnv, `chip-env ${envCls}`);
    setText(this.vpClock, `T+${f.t.toFixed(1)}s`);
    setText(this.vpAlt, `${clean0(f.pos[1], 2)}m`);
    setText(this.vpIas, `${f.telemetry.airspeed_mps.toFixed(1)}m/s`);
    setText(this.vpPose, `${clean0(f.pos[0], 1)}, ${clean0(f.pos[2], 1)}`);

    // Inline Wind Compass with continuous unwrapped angle (eliminates 358 deg wrap spin!)
    const wx = f.wind_world[0];
    const wz = f.wind_world[2];
    const wMag = Math.hypot(wx, f.wind_world[1], wz);
    setText(this.vpWind, `${wMag.toFixed(1)} m/s`);
    const rawDeg = (Math.atan2(-wx, wz) * 180) / Math.PI;
    if (this.lastWindAngDeg === null) {
      this.lastWindAngDeg = rawDeg;
    } else {
      let delta = rawDeg - (this.lastWindAngDeg % 360);
      while (delta > 180) delta -= 360;
      while (delta < -180) delta += 360;
      this.lastWindAngDeg += delta;
    }
    this.vpWindSvg.style.transform = `rotate(${this.lastWindAngDeg.toFixed(1)}deg)`;
    this.vpWindSvg.style.opacity = wMag > 0.15 ? '1' : '0.3';
    this.vpWindSvg.style.color = wMag > 2.4 ? 'var(--warn)' : 'var(--accent)';

    // Render debounced annunciators
    const displayAlerts: { key: string; label: string; severity: string }[] = alerts.map((a) => ({
      key: a.id,
      label: a.label,
      severity: a.severity,
    }));
    if (this.store.isReplaying) {
      displayAlerts.unshift({ key: 'replay', label: '历史时间轴回放 · 实时控制已暂停', severity: 'info' });
    }
    const sig = displayAlerts.map((a) => `${a.key}:${a.label}`).join('|');
    if (sig !== this.lastAlertSig) {
      this.lastAlertSig = sig;
      this.vpAnnuncRail.innerHTML = displayAlerts
        .map((a) => `<span class="annunc ${a.severity}">${escHtml(a.label)}</span>`)
        .join('');
    }

    if (!this.store.isReplaying) {
      if (hasAlert('failsafe') || hasAlert('stall')) this.sound.alertBeep(true);
      else if (hasAlert('low_batt')) this.sound.alertBeep(false);
    }

    // Sync Waypoint contextual tip on mode transitions too
    const isWp = f.control_mode === 'waypoint';
    this.vpWpTip.hidden = !isWp;
    if (isWp) {
      const modeTxt = this.store.waypointClickMode === 'append' ? '追加巡航点' : '单点直飞';
      setText(this.vpWpTipTxt, `单击地面或雷达 → ${modeTxt} (Y=${this.store.waypointAltM.toFixed(1)}m) · 拖拽旋转视角`);
    }

    // Sync RC overlay & safety banner
    const isRc = f.control_mode === 'rc';
    const showRc = isRc && this.store.showRcOverlay;
    const wasRcHidden = this.vpRcOverlay.hidden;
    this.vpRcOverlay.hidden = !showRc;
    this.vpRcRestore.hidden = !(isRc && !this.store.showRcOverlay);
    if (showRc && wasRcHidden) {
      window.requestAnimationFrame(() => this.rcCockpit.refreshStickGeometry());
    }

    if (showRc) {
      const armZh = f.rc.arm_state === 'kill' ? '停机' : (f.rc.arm_state === 'rth' ? '返航' : '解锁');
      setText(
        this.rcOvLcd,
        f.rc.failsafe
          ? '失控保护 · 经典缓降'
          : `${RC_MODE_ZH[f.rc.submode] ?? f.rc.submode} · α=${f.alpha_rl.toFixed(2)} · ${armZh}`,
      );
      this.rcOvLcd.classList.toggle('danger-lcd', f.rc.failsafe || f.rc.arm_state === 'kill');

      this.ovRcmBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.ovRcm === f.rc.submode);
      });
      this.ovArmBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.ovArm === f.rc.arm_state);
      });
      const aSw = f.rc.alpha_switch;
      this.ovAlphaBtns.forEach((b) => {
        const target = Number(b.dataset.ovAlpha);
        const match = target === 0 ? aSw < 0.25 : (target === 1 ? aSw > 0.75 : (aSw >= 0.25 && aSw <= 0.75));
        b.classList.toggle('active', match);
      });

      const needsAction =
        f.rc.arm_state === 'kill'
        || f.rc.arm_state === 'rth'
        || f.rc.failsafe
        || f.flight_phase === 'IDLE'
        || f.flight_phase === 'CRASHED';
      this.rcSafetyBanner.hidden = !needsAction;
      if (needsAction) {
        const isHwLink = f.rc.source === 'sbus' || f.rc.source === 'crsf' || f.rc.source === 'hil';
        const canRecoverFailsafeIdle = f.rc.failsafe && !isHwLink && f.flight_phase === 'IDLE';
        this.rcSafetyFix.hidden = f.rc.failsafe && !canRecoverFailsafeIdle;
        if (f.rc.failsafe) {
          setText(this.rcSafetyTxt, canRecoverFailsafeIdle ? '失控保护已安全着陆，可一键恢复起飞' : 'RC 失控保护激活中，摇杆已旁路（经典底座缓降）');
          if (canRecoverFailsafeIdle) setText(this.rcSafetyFix, '解除保护并起飞');
        } else if (f.flight_phase === 'CRASHED') {
          setText(this.rcSafetyTxt, '飞行器已坠机暂停，请先复飞解锁');
          setText(this.rcSafetyFix, '复飞并解锁');
        } else if (f.rc.arm_state === 'kill') {
          setText(this.rcSafetyTxt, 'CH8 处于停机锁定态，电机无输出');
          setText(this.rcSafetyFix, f.flight_phase === 'IDLE' ? '解锁并起飞' : '一键解锁');
        } else if (f.rc.arm_state === 'rth') {
          setText(this.rcSafetyTxt, f.flight_phase === 'IDLE' ? 'CH8 仍处于返航挡位，已停机待命' : 'CH8 自动返航接管中，摇杆输入已屏蔽');
          setText(this.rcSafetyFix, f.flight_phase === 'IDLE' ? '退出返航并起飞' : '退出返航接管');
        } else {
          setText(this.rcSafetyTxt, '飞行器地面待命中，请推油门或点击一键起飞');
          setText(this.rcSafetyFix, '一键起飞');
        }
      }
    }

    // Contextual Crash or Timed Benchmark Scorecard card (with dismiss support)
    const card = this.vpEventCard;
    const br = f.benchmark_result;
    const hasReplay = this.store.recordedCount >= 2;
    if (!this.store.isReplaying && br && br.completed) {
      const sigEv = `bench:${br.elapsed_s}:${br.survived}:${br.mean_pos_err_m}:${hasReplay ? 1 : 0}`;
      if (this.dismissedEventSig !== sigEv && (card.dataset.sig !== sigEv || card.hidden)) {
        card.dataset.sig = sigEv;
        card.hidden = false;
        card.innerHTML = `
          <div class="ev-hdr">
            <span class="ev-badge ${br.survived ? 'ok' : 'danger'}">${br.survived ? '评测完成 · 通过' : '评测中止 · 坠机'}</span>
            <span class="ev-sub">${escHtml(br.task_name)} · ${br.duration_s.toFixed(0)}s</span>
            <button class="inst-mini-btn close" data-ev-act="dismiss" title="暂时关闭卡片">×</button>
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
            ${hasReplay ? '<button class="action-btn" data-ev-act="replay">查看回放</button>' : ''}
          </div>
        `;
      }
    } else if (!this.store.isReplaying && f.flight_phase === 'CRASHED') {
      const sigEv = `crash:${f.crash_reason}:${hasReplay ? 1 : 0}`;
      if (this.dismissedEventSig !== sigEv && (card.dataset.sig !== sigEv || card.hidden)) {
        card.dataset.sig = sigEv;
        card.hidden = false;
        card.innerHTML = `
          <div class="ev-hdr">
            <span class="ev-badge danger">飞行器坠机暂停</span>
            <span class="ev-sub">t = ${f.t.toFixed(1)} s</span>
            <button class="inst-mini-btn close" data-ev-act="dismiss" title="暂时关闭卡片">×</button>
          </div>
          <div class="ev-meta">${escHtml(f.crash_reason || '检测到严重姿态失控或触地冲击')}</div>
          <div class="ev-actions">
            <button class="action-btn accent" data-ev-act="recover_air">空中复飞</button>
            <button class="action-btn" data-ev-act="recover_gnd">地面重新起飞</button>
            ${hasReplay ? '<button class="action-btn" data-ev-act="replay">查看回放</button>' : ''}
          </div>
        `;
      }
    } else {
      if (!card.hidden) {
        card.hidden = true;
        card.dataset.sig = '';
      }
      this.dismissedEventSig = '';
    }
  }
}
