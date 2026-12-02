import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type {
  FlightAction,
  LeftDockTab,
  ManualCmd,
  ManualPreset,
  RCArmState,
  RCFlightSubMode,
  RunMode,
  WaypointClickMode,
} from '../types';
import type { RCCockpit } from './RCCockpit';
import { downloadBlob, escHtml, fmtSigned, isRangeDragging, markDragAwareRange, setText, syncRangeValue, updateRangeFill } from './dom';

export interface LeftDockCallbacks {
  onClearTrails: () => void;
  onResetComplete: () => void;
}

const TASK_META: { id: number; name: string; desc: string }[] = [
  { id: 0, name: '悬停抗阵风', desc: 'Dryden 湍流 + 阵风冲击（可持续无限悬停）' },
  { id: 1, name: '全包线循环', desc: '持续模式飞闭环跑道 / 定时模式飞论文直线基准' },
  { id: 2, name: '3D 敏捷 8 字', desc: '无限循环三维李萨如轨迹 + 协调压坡度' },
  { id: 3, name: '失速与容错', desc: '大攻角失速改出 + 单舵机降效容错' },
  { id: 4, name: '自由包线', desc: '实时调节目标空速、高度、航向与无动力滑翔' },
];

const OVERRIDE_ZH: Record<string, string> = {
  WIND_TUNNEL: '风洞开环直驱',
  EMERGENCY_KILL: '紧急停机切断',
  GROUND_IDLE: '地面待命停机',
  CRASHED: '坠机暂停',
  LOW_BATTERY_LANDING: '低电自动迫降',
  RC_KILL: 'RC 紧急停机',
  RC_FAILSAFE: 'RC 失控保护回退经典',
  RC_STABILIZE: 'RC 姿态直控',
  RC_GLIDE: 'RC 无动力滑翔',
  NO_COMPATIBLE_POLICY: '无兼容 RL 权重（经典运行）',
  CLASSICAL_SELECTED: '经典底座模式',
  PURE_RL_ACTIVE: '纯 RL 端到端控制 (α=1.0)',
  LIFECYCLE_CLASSICAL_GUARD: '起降/返航经典保护',
};

const WING_LABELS = ['FL 前左', 'FR 前右', 'HL 后左', 'HR 后右'];

const PHASE_ZH: Record<string, string> = {
  IDLE: '地面待命',
  TAKEOFF: '自动起飞',
  FLYING: '飞行中',
  LANDING: '受控降落',
  RTH: '自动返航',
  CRASHED: '坠机暂停',
};

const RC_SRC_ZH: Record<string, string> = {
  virtual: '虚拟摇杆',
  keyboard: '键盘',
  gamepad: '手柄',
  sbus: 'SBUS 硬件',
  crsf: 'CRSF 硬件',
  hil: 'HIL 硬件',
};

function formatClock(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return mins > 0 ? `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}` : `${rem.toFixed(1)} s`;
}

/**
 * Clean 2-Axis Left Command Dock (zero duplication across modes):
 *   Tab 1 [飞行控制]:
 *     1. Global Control Law & Policy Selector (shared across Auto / Waypoint / RC, displays α_set vs α_eff)
 *     2. Mode-Specific Mission Panel (Auto Continuous/Timed + T0-T4 | RC 8-CH | Waypoint | Wind Tunnel)
 *     3. Unified Global Flight Lifecycle Bar (Takeoff / Land / RTH / Air Reset / Ground Idle / Clear Trail)
 *   Tab 2 [扰动与故障]:
 *     1. Free-Flight Atmosphere & Gusts (explicitly isolated from Wind Tunnel)
 *     2. Stall & Single-Servo Fault Lab (Inject/Recover Stall + 4-wing health/stuck fault)
 *     3. Plant Mass/Aero Scaling (RMA verification)
 *     4. High-Fidelity 500 Hz Physics Toggles
 */
export class LeftDock {
  private el: HTMLElement;
  private store: ConsoleStore;
  private client: SimClient;
  private sound: SoundEngine;
  private rcCockpit: RCCockpit;
  private cb: LeftDockCallbacks;

  private selectedFaultWing = -1;
  private lastWpSignature = '';
  private lastWtLogSig = '';
  private lastPolicySig = '';
  private lastBoundsRef: unknown = null;
  private benchDurationS = 10;
  private domCache = new Map<string, HTMLElement>();
  private chkCooldown = new WeakMap<HTMLInputElement, number>();
  private lastEpTransform = '';

  // Cached NodeLists (zero querySelectorAll overhead during 60Hz sync!)
  private tabBtns!: NodeListOf<HTMLButtonElement>;
  private modeSecs!: NodeListOf<HTMLElement>;
  private alphaSegBtns!: NodeListOf<HTMLButtonElement>;
  private runModeBtns!: NodeListOf<HTMLButtonElement>;
  private benchDurBtns!: NodeListOf<HTMLButtonElement>;
  private taskBtns!: NodeListOf<HTMLButtonElement>;
  private rcSubBtns!: NodeListOf<HTMLButtonElement>;
  private rcArmBtns!: NodeListOf<HTMLButtonElement>;
  private wpClickBtns!: NodeListOf<HTMLButtonElement>;
  private factBtns!: NodeListOf<HTMLButtonElement>;
  private faultWingBtns!: NodeListOf<HTMLButtonElement>;

  private syncCheckbox(el: HTMLInputElement, val: boolean): void {
    const until = this.chkCooldown.get(el);
    if (until !== undefined && performance.now() < until) return;
    if (el.checked !== val) el.checked = val;
  }

  private lockCheckbox(el: HTMLInputElement): void {
    this.chkCooldown.set(el, performance.now() + 260);
  }

  constructor(
    container: HTMLElement,
    store: ConsoleStore,
    client: SimClient,
    sound: SoundEngine,
    rcCockpit: RCCockpit,
    cb: LeftDockCallbacks,
  ) {
    this.el = container;
    this.store = store;
    this.client = client;
    this.sound = sound;
    this.rcCockpit = rcCockpit;
    this.cb = cb;
    this.render();
    this.bind();
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    let hit = this.domCache.get(sel);
    if (!hit) {
      hit = this.el.querySelector(sel) as HTMLElement;
      if (hit) this.domCache.set(sel, hit);
    }
    return hit as T;
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="dock-tabs">
        <button class="dock-tab active" data-ltab="control">飞行控制</button>
        <button class="dock-tab" data-ltab="environment">扰动与故障 <span class="tab-badge" id="ld-env-badge" hidden>0</span></button>
      </div>

      <div class="dock-scroll">
        <!-- TAB 1: UNIFIED FLIGHT CONTROL -->
        <div class="dock-pane active" id="lp-control">

          <!-- 1) GLOBAL CONTROL LAW & POLICY CARD (Unified across Auto / Waypoint / RC) -->
          <section class="panel-sec" id="ld-global-ctrl">
            <div class="sec-hdr">
              <span class="sec-title">飞控策略与残差权重 α_RL</span>
              <span class="sec-meta" id="ld-alpha-eff-badge">生效 α=0.00</span>
            </div>
            <div id="ld-ctrl-body">
              <div class="policy-row">
                <select class="policy-select" id="ld-policy-sel" title="热切换飞控策略权重">
                  <option value="classical">仅经典底座 (α=0)</option>
                </select>
                <button class="action-btn icon-sq" id="ld-policy-refresh" title="重新扫描磁盘策略权重 (零重启热发现)">↻</button>
              </div>
              <div class="policy-spec" id="ld-policy-spec" hidden></div>
              <div class="policy-hint" id="ld-policy-msg" hidden></div>
              <div class="seg-3" id="ld-alpha-seg" style="margin-top:8px">
                <button class="seg-opt" data-a="0">0.0 经典</button>
                <button class="seg-opt" data-a="0.5">0.5 混合</button>
                <button class="seg-opt active" data-a="1">1.0 全RL</button>
              </div>
              <div class="ctrl-row" style="margin-top:8px">
                <div class="ctrl-hdr">
                  <span>设定权重 α_set (0=经典 → 1=全RL)</span>
                  <span class="mono-val accent-text" id="ld-alpha-val">1.00</span>
                </div>
                <input class="flat-range" type="range" id="ld-alpha-sl" min="0" max="1" step="0.05" value="1" />
              </div>
            </div>
            <div class="mode-notice" id="ld-ctrl-wt-note" hidden>
              风洞台架采用开环直驱参数控制，闭环飞控策略已自动旁路（α_eff = 0）。
            </div>
          </section>

          <!-- 2A. AUTONOMOUS MODE (Continuous Infinite vs Explicit Timed Benchmark + T0..T4) -->
          <div class="mode-section" data-for-mode="autonomous">
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">运行机制与实时指标</span>
                <span class="sec-meta" id="ld-ep-time">持续 0.0 s</span>
              </div>
              <div class="seg-2" id="ld-runmode-seg">
                <button class="seg-opt active" data-rm="continuous">持续飞行 (∞)</button>
                <button class="seg-opt" data-rm="timed">定时评测</button>
              </div>
              <div class="bench-bar" id="ld-bench-bar" hidden>
                <div class="seg-3 compact" id="ld-bench-dur">
                  <button class="seg-opt active" data-dur="10">10s</button>
                  <button class="seg-opt" data-dur="30">30s</button>
                  <button class="seg-opt" data-dur="60">60s</button>
                </div>
                <button class="action-btn accent" id="ld-bench-start">开始评测</button>
              </div>
              <div class="meter-track" id="ld-ep-track" style="margin-top:8px" hidden>
                <div class="meter-fill scale-bar ok" id="ld-ep-bar" style="transform:scaleX(0)"></div>
              </div>
              <div class="kv-strip oled-strip" style="margin-top:8px">
                <div class="kv-item"><span>均误差</span><strong id="ld-stat-err">0.00m</strong></div>
                <div class="kv-item"><span>均功耗</span><strong id="ld-stat-pwr">0.0W</strong></div>
                <div class="kv-item"><span>失速率</span><strong id="ld-stat-st">0.0%</strong></div>
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">自主飞行科目</span>
                <span class="sec-meta">T0–T4</span>
              </div>
              <div class="task-list" id="ld-task-list">
                ${TASK_META.map((t) => `
                  <button class="task-item${t.id === 0 ? ' active' : ''}" data-task="${t.id}">
                    <span class="task-idx">T${t.id}</span>
                    <span class="task-info">
                      <strong>${t.name}</strong>
                      <small>${t.desc}</small>
                    </span>
                  </button>
                `).join('')}
              </div>

              <!-- T4 Free Envelope interactive sliders -->
              <div class="free-env-box" id="ld-free-env" hidden>
                <div class="ctrl-row">
                  <div class="ctrl-hdr"><span>目标空速 V_cmd</span><span class="mono-val" id="fe-v-spd">0.0 m/s</span></div>
                  <input class="flat-range" type="range" id="fe-spd" min="0" max="6.5" step="0.25" value="0" />
                </div>
                <div class="ctrl-row">
                  <div class="ctrl-hdr"><span>目标高度 H_cmd</span><span class="mono-val" id="fe-v-alt">2.2 m</span></div>
                  <input class="flat-range" type="range" id="fe-alt" min="0.8" max="6.0" step="0.2" value="2.2" />
                </div>
                <div class="ctrl-row">
                  <div class="ctrl-hdr"><span>悬停航向角</span><span class="mono-val" id="fe-v-yaw">0°</span></div>
                  <input class="flat-range" type="range" id="fe-yaw" min="-180" max="180" step="10" value="0" />
                </div>
                <label class="switch-row"><span>无动力滑翔指令 (0 Hz Glide)</span><input type="checkbox" id="fe-glide" /></label>
              </div>
            </section>
          </div>

          <!-- 2B. RC TELEOPERATION MODE (No duplicate α_RL or reset!) -->
          <div class="mode-section" data-for-mode="rc" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">8 通道 RC 发射机</span>
                <span class="sec-meta" id="ld-rc-gp">键盘 / 触控</span>
              </div>
              <div class="kv-strip oled-strip">
                <div class="kv-item"><span>信号源</span><strong id="ld-rc-src">VIRTUAL</strong></div>
                <div class="kv-item"><span>RSSI</span><strong id="ld-rc-rssi">100%</strong></div>
                <div class="kv-item"><span>CH6 档位</span><strong id="ld-rc-aeff">1.00</strong></div>
              </div>
              <button class="action-btn full" id="ld-toggle-sticks" style="margin-top:8px">隐藏虚拟双摇杆</button>
              <div class="btn-row-2" style="margin-top:6px">
                <button class="action-btn" id="ld-rc-layout" title="切换左右贴角分体 / 底部居中联体">布局: 左右分体</button>
                <button class="action-btn" id="ld-rc-size" title="切换遥控摇杆尺寸 (152px / 188px)">摇杆: 标准</button>
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">CH5 飞行手感模式</span><span class="sec-meta">三段开关</span></div>
              <div class="seg-3" id="ld-rc-submode">
                <button class="seg-opt active" data-rcm="pos_hold">定点悬停</button>
                <button class="seg-opt" data-rcm="stabilize">增稳姿态</button>
                <button class="seg-opt" data-rcm="glide">无动力滑翔</button>
              </div>

              <div class="sec-hdr" style="margin-top:10px"><span class="sec-title">CH8 安全解锁 / 返航</span><span class="sec-meta">安全通道</span></div>
              <div class="seg-3" id="ld-rc-arm">
                <button class="seg-opt danger-opt" data-arm="kill">停机锁定</button>
                <button class="seg-opt active" data-arm="armed">解锁飞行</button>
                <button class="seg-opt" data-arm="rth">自动返航</button>
              </div>

              <div class="ctrl-row" style="margin-top:10px">
                <div class="ctrl-hdr">
                  <span>CH7 相位旋钮 ΔΦ (增稳态)</span>
                  <span class="mono-val" id="ld-rc-dphi-val">90°</span>
                </div>
                <input class="flat-range" type="range" id="ld-rc-dphi" min="0" max="180" step="5" value="90" />
              </div>

              <button class="action-btn danger full" id="ld-fs-toggle" style="margin-top:8px">模拟 RC 链路失控</button>
              <p class="hint-text"><b>W/S</b> 前后 · <b>A/D</b> 左右 · <b>Q/E</b> 偏航 · <b>R/F</b> 升降（亦可用 Shift/C）；支持直插 USB 手柄 / 航模控。CH6 融合权重与上方全局 α_RL 联动。</p>
            </section>
          </div>

          <!-- 2C. WAYPOINT MISSION MODE (No duplicate α_RL!) -->
          <div class="mode-section" data-for-mode="waypoint" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">当前目标航点</span>
                <span class="sec-meta accent-text" id="ld-wp-dist">距目标 0.0 m</span>
              </div>
              <div class="kv-strip oled-strip">
                <div class="kv-item"><span>目标 X (m)</span><strong id="ld-wp-x">0.0</strong></div>
                <div class="kv-item"><span>目标 Y (m)</span><strong id="ld-wp-y">2.2</strong></div>
                <div class="kv-item"><span>目标 Z (m)</span><strong id="ld-wp-z">4.0</strong></div>
              </div>
              <div class="ctrl-row" style="margin-top:10px">
                <div class="ctrl-hdr"><span>场地 / 雷达点击行为</span><span class="mono-val" id="ld-wp-alt-val">Y = 2.2 m</span></div>
                <div class="seg-2" id="ld-wp-click-mode">
                  <button class="seg-opt active" data-wcm="direct">单点直飞</button>
                  <button class="seg-opt" data-wcm="append">追加巡航点</button>
                </div>
                <input class="flat-range" type="range" id="ld-wp-alt" min="0.5" max="9.0" step="0.2" value="2.2" style="margin-top:7px" />
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">航点队列管理</span>
                <span class="sec-meta" id="ld-wp-count">4 航点</span>
              </div>
              <div class="wp-add-row">
                <label class="axis-inp" title="X 轴坐标 (m)"><span>X</span><input class="num-inp" type="number" id="wp-in-x" value="2.0" step="0.5" min="-20" max="20" /></label>
                <label class="axis-inp" title="Y 飞行高度 (m)"><span>Y</span><input class="num-inp" type="number" id="wp-in-y" value="2.2" step="0.2" min="0.5" max="9.0" /></label>
                <label class="axis-inp" title="Z 轴坐标 (m)"><span>Z</span><input class="num-inp" type="number" id="wp-in-z" value="3.0" step="0.5" min="-20" max="20" /></label>
                <button class="action-btn accent" id="ld-wp-add">添加</button>
              </div>
              <div class="wp-list" id="ld-wp-list" style="margin-top:7px"></div>
              <div class="btn-row-3" style="margin-top:8px">
                <button class="action-btn accent" id="ld-wp-patrol">开始巡航</button>
                <button class="action-btn" id="ld-wp-default">默认航线</button>
                <button class="action-btn" id="ld-wp-clear">清空</button>
              </div>
              <p class="hint-text">航点模式下<b>直接单击 3D 地面</b>或右侧雷达即可设点；点击队列中任意航点可立即直飞。</p>
            </section>
          </div>

          <!-- 2D. WIND TUNNEL BENCH MODE -->
          <div class="mode-section" data-for-mode="manual" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">风洞配平预设 (实时同步标定表)</span>
                <span class="sec-meta" id="ld-wt-rig-tag">系留天平</span>
              </div>
              <div class="btn-row-4" id="ld-wt-presets">
                <button class="action-btn" data-preset="hover">悬停</button>
                <button class="action-btn" data-preset="cruise">巡航</button>
                <button class="action-btn" data-preset="glide">滑翔</button>
                <button class="action-btn danger" data-preset="stall">失速</button>
              </div>
              <label class="switch-row" style="margin-top:6px">
                <span>固定在六维测力天平 (Tethered)</span>
                <input type="checkbox" id="ld-wt-tether" checked />
              </label>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">独立风洞来流与姿态参数</span></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>基准扑频 f</span><span class="mono-val" id="wt-v-freq">10.5 Hz</span></div><input class="flat-range" type="range" id="wt-freq" min="0" max="16.5" step="0.25" value="10.5" /></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>前后翼相移 ΔΦ</span><span class="mono-val" id="wt-v-dphi">90°</span></div><input class="flat-range" type="range" id="wt-dphi" min="0" max="180" step="0.5" value="90" /></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>风洞来流空速 U∞</span><span class="mono-val" id="wt-v-air">5.5 m/s</span></div><input class="flat-range" type="range" id="wt-air" min="0" max="11" step="0.2" value="5.5" /></div>
              <div class="ctrl-row">
                <div class="ctrl-hdr"><span>机身迎角 / 滚转</span><span class="mono-val" id="wt-v-att">+20° / 0°</span></div>
                <div class="dual-range">
                  <input class="flat-range" type="range" id="wt-pitch" min="-15" max="42" step="1" value="20" />
                  <input class="flat-range" type="range" id="wt-roll" min="-30" max="30" step="1" value="0" />
                </div>
              </div>
              <details class="sub-disclosure">
                <summary>四翼变距与尾腹 6-DoF 微调</summary>
                <div class="ctrl-row"><div class="ctrl-hdr"><span>前翼 θ_FL / θ_FR</span><span class="mono-val" id="wt-v-fore">+4° / +4°</span></div>
                  <div class="dual-range"><input class="flat-range" type="range" id="wt-fl" min="-30" max="30" step="1" value="4" /><input class="flat-range" type="range" id="wt-fr" min="-30" max="30" step="1" value="4" /></div>
                </div>
                <div class="ctrl-row"><div class="ctrl-hdr"><span>后翼 θ_HL / θ_HR</span><span class="mono-val" id="wt-v-hind">+4° / +4°</span></div>
                  <div class="dual-range"><input class="flat-range" type="range" id="wt-hl" min="-30" max="30" step="1" value="4" /><input class="flat-range" type="range" id="wt-hr" min="-30" max="30" step="1" value="4" /></div>
                </div>
                <div class="ctrl-row"><div class="ctrl-hdr"><span>尾腹俯仰 / 偏航</span><span class="mono-val" id="wt-v-abd">0° / 0°</span></div>
                  <div class="dual-range"><input class="flat-range" type="range" id="wt-abdp" min="-25" max="25" step="1" value="0" /><input class="flat-range" type="range" id="wt-abdy" min="-25" max="25" step="1" value="0" /></div>
                </div>
              </details>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">六维天平与测点记录</span>
                <span class="sec-meta ok-text" id="wt-lw-ratio">L/W 1.00</span>
              </div>
              <div class="oled-cavity data-box">
                <div class="dt-row"><span>合外力 F (x,y,z)</span><strong class="mono-val" id="wt-bal-f">0.00 / 1.96 / 0.00 N</strong></div>
                <div class="dt-row"><span>合力矩 M (x,y,z)</span><strong class="mono-val" id="wt-bal-m">0.000 / 0.000 / 0.000 N·m</strong></div>
              </div>
              <div class="btn-row-3" style="margin-top:8px">
                <button class="action-btn accent" id="wt-rec-pt">记入测点</button>
                <button class="action-btn" id="wt-exp-csv" disabled>导出 CSV</button>
                <button class="action-btn" id="wt-clr-pts">清空</button>
              </div>
              <div class="wt-table oled-cavity" id="wt-log-box" style="margin-top:7px">
                <div class="empty-note inline">点击「记入测点」采样当前风洞工况</div>
              </div>
            </section>
          </div>

          <!-- 3) UNIFIED GLOBAL FLIGHT LIFECYCLE BAR (Available in Auto / Waypoint / RC) -->
          <section class="panel-sec" id="ld-lifecycle-sec">
            <div class="sec-hdr">
              <span class="sec-title">全局起降与状态控制</span>
              <span class="sec-meta" id="ld-phase-meta">飞行中</span>
            </div>
            <button class="action-btn warn full" id="ld-abort-hold" hidden style="margin-bottom:6px">中止起降/返航 · 悬停接管</button>
            <div class="lifecycle-grid">
              <button class="action-btn accent" data-fact="takeoff">起飞</button>
              <button class="action-btn" data-fact="land">降落</button>
              <button class="action-btn" data-fact="rth">返航</button>
              <button class="action-btn" data-fact="reset_air">空中复位</button>
              <button class="action-btn" data-fact="reset_ground">地面待命</button>
              <button class="action-btn" id="ld-clear-trail">清轨迹</button>
            </div>
            <button class="action-btn danger full" data-fact="emergency_kill" style="margin-top:6px" title="立即切断四翼驱动电机动力">紧急停机 (KILL)</button>
          </section>
        </div>

        <!-- TAB 2: DISTURBANCES, FAULTS & PHYSICS (Cleanly separated!) -->
        <div class="dock-pane" id="lp-environment">
          <div class="env-summary-bar" id="env-summary-bar">
            <span id="env-active-summary">当前处于标称大气与健康机体状态</span>
            <button class="inline-btn accent" id="env-reset-all" title="一键恢复默认风场、清除舵机故障并重置质量/气动至 1.00×">全部恢复标称</button>
          </div>
          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">大气风场与可调阵风</span>
              <span class="sec-meta" id="env-wind-mode">任务默认</span>
            </div>
            <div class="mode-notice" id="env-wt-isolated" hidden>
              当前处于风洞台架模式，此区仅作用于自由飞行，与风洞来流严格隔离。
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>Dryden 湍流强度 σ</span><span class="mono-val" id="env-v-turb">0.85 m/s</span></div>
              <input class="flat-range" type="range" id="env-turb" min="0" max="2.0" step="0.05" value="0.85" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>常值侧风 Wx / 迎风 Wz</span><span class="mono-val" id="env-v-wbase">+0.8 / 0.0 m/s</span></div>
              <div class="dual-range">
                <input class="flat-range" type="range" id="env-wx" min="-3.5" max="3.5" step="0.1" value="0.8" />
                <input class="flat-range" type="range" id="env-wz" min="-3.5" max="3.5" step="0.1" value="0" />
              </div>
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>阵风幅值 / 方向角</span><span class="mono-val" id="env-v-gust">3.2 m/s · 75°</span></div>
              <div class="dual-range">
                <input class="flat-range" type="range" id="env-gust-mag" min="1.0" max="5.0" step="0.2" value="3.2" />
                <input class="flat-range" type="range" id="env-gust-ang" min="0" max="360" step="15" value="75" />
              </div>
            </div>
            <div class="btn-row-2" style="margin-top:8px">
              <button class="action-btn danger" id="env-gust">注入阵风冲击</button>
              <button class="action-btn" id="env-wind-rst">恢复默认风场</button>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">失速演练与单舵机故障</span>
              <span class="sec-meta" id="env-fault-tag">全部正常</span>
            </div>
            <div class="btn-row-2" style="margin-bottom:8px">
              <button class="action-btn danger" id="env-stall">注入大攻角失速</button>
              <button class="action-btn" id="env-stall-rec">失速改出复位</button>
            </div>
            <div class="wing-grid" id="env-fault-wings">
              ${WING_LABELS.map((lbl, idx) => `
                <button class="wing-btn" data-fw="${idx}">
                  <span>${lbl}</span>
                  <strong id="env-wh-${idx}">100%</strong>
                </button>
              `).join('')}
            </div>
            <div class="ctrl-row" style="margin-top:8px">
              <div class="ctrl-hdr"><span>健康度 / 卡死偏置角</span><span class="mono-val" id="env-v-fparams">30% · +8°</span></div>
              <div class="dual-range">
                <input class="flat-range" type="range" id="env-fhealth" min="0" max="80" step="5" value="30" />
                <input class="flat-range" type="range" id="env-fstuck" min="-20" max="20" step="2" value="8" />
              </div>
            </div>
            <button class="action-btn full" id="env-fault-clear" style="margin-top:8px">恢复全部四翼健康 (100%)</button>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">动力学参数漂移 (隐式辨识联动)</span>
              <button class="inline-btn" id="env-scale-rst">恢复 1.0×</button>
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>整机质量缩放 k_m</span><span class="mono-val" id="env-v-mass">1.00×</span></div>
              <input class="flat-range" type="range" id="env-mass" min="0.75" max="1.35" step="0.05" value="1.00" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>气动升力缩放 k_a</span><span class="mono-val" id="env-v-aero">1.00×</span></div>
              <input class="flat-range" type="range" id="env-aero" min="0.75" max="1.35" step="0.05" value="1.00" />
            </div>
            <div class="sub-hint">当前真值推重比 k_a/k_m = <b id="env-tw-true">1.00</b>（可对照右侧辅助物理估计器）</div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr"><span class="sec-title">高保真物理机制</span><span class="sec-meta">500 Hz</span></div>
            <label class="switch-row"><span>四翼往复惯性反冲</span><input type="checkbox" id="phy-recoil" checked /></label>
            <label class="switch-row"><span>近地增升效应 (Ground Effect)</span><input type="checkbox" id="phy-ge" checked /></label>
            <label class="switch-row"><span>大气边界层风切变 U(y)</span><input type="checkbox" id="phy-shear" /></label>
            <label class="switch-row"><span>上升热气流柱 (Thermal)</span><input type="checkbox" id="phy-thermal" /></label>
            <label class="switch-row"><span>机载 IMU 传感器噪声</span><input type="checkbox" id="phy-noise" /></label>
          </section>
        </div>
      </div>
    `;
  }

  private bind(): void {
    // Cache all NodeLists once (zero querySelectorAll during 60Hz sync!)
    this.tabBtns = this.el.querySelectorAll<HTMLButtonElement>('.dock-tab');
    this.modeSecs = this.el.querySelectorAll<HTMLElement>('.mode-section');
    this.alphaSegBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-alpha-seg .seg-opt');
    this.runModeBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-runmode-seg .seg-opt');
    this.benchDurBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-bench-dur .seg-opt');
    this.taskBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-task-list .task-item');
    this.rcSubBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-submode .seg-opt');
    this.rcArmBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-arm .seg-opt');
    this.wpClickBtns = this.el.querySelectorAll<HTMLButtonElement>('#ld-wp-click-mode .seg-opt');
    this.factBtns = this.el.querySelectorAll<HTMLButtonElement>('[data-fact]');
    this.faultWingBtns = this.el.querySelectorAll<HTMLButtonElement>('#env-fault-wings .wing-btn');

    this.el.querySelectorAll<HTMLInputElement>('input[type="range"]').forEach(markDragAwareRange);
    // Release focus on pointer-toggled checkboxes so Space/WASD/shortcuts are never hijacked (F-P2-03)
    this.el.querySelectorAll<HTMLInputElement>('input[type="checkbox"]').forEach((chk) => {
      chk.addEventListener('click', () => chk.blur());
    });

    this.tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.store.setUi({ leftTab: btn.dataset.ltab as LeftDockTab });
        this.sound.click();
      });
    });

    // Global Policy Hot-Swap & Live Catalog Refresh
    const polSel = this.q<HTMLSelectElement>('#ld-policy-sel');
    polSel.addEventListener('change', () => {
      if (this.store.isReplaying) {
        polSel.value = this.store.activeFrame?.policy_id ?? 'classical';
        this.store.showToast('历史回放模式下不可切换实时策略', 'warn');
        return;
      }
      if (!this.client.isOnline) {
        polSel.value = this.store.activeFrame?.policy_id ?? 'classical';
        this.store.showToast('测控链路未连接，策略未切换', 'warn');
        return;
      }
      const pid = polSel.value;
      const optTxt = polSel.selectedOptions[0]?.textContent ?? pid;
      this.client.selectPolicy(pid);
      this.store.addLog('info', 'CTRL', `切换飞控策略权重: ${pid}`);
      this.store.showToast(`策略已切换: ${optTxt}`, 'ok');
      this.sound.click(true);
      polSel.blur();
    });
    this.q('#ld-policy-refresh').addEventListener('click', () => {
      this.client.refreshPolicies();
      this.store.showToast('已重新扫描本地策略权重目录', 'info');
      this.sound.click();
    });

    // Unified Global α_RL selector & slider (syncs Auto, Waypoint, and RC CH6 without quantization fights)
    const applyGlobalAlpha = (v: number) => {
      if (this.store.isReplaying) return;
      this.rcCockpit.alphaSwitch = v;
      this.client.setAlphaRl(v);
      this.store.resetLiveMetrics();
    };
    this.alphaSegBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.store.isReplaying) return;
        const v = Number(btn.dataset.a);
        applyGlobalAlpha(v);
        this.store.addLog('info', 'CTRL', `设置全局融合权重 α_RL = ${v.toFixed(2)}`);
        this.sound.click(true);
      });
    });
    const alphaSl = this.q<HTMLInputElement>('#ld-alpha-sl');
    alphaSl.addEventListener('input', () => {
      const v = Number(alphaSl.value);
      setText(this.q('#ld-alpha-val'), v.toFixed(2));
      applyGlobalAlpha(v);
    });

    // Run Mode (Continuous Infinite vs Timed Benchmark)
    this.runModeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.store.isReplaying || !this.client.isOnline) return;
        const rm = btn.dataset.rm as RunMode;
        const wasT4 = this.store.activeFrame?.task_id === 4;
        this.cb.onClearTrails();
        this.client.setRunMode(rm, this.benchDurationS);
        this.store.resetLiveMetrics();
        if (rm === 'timed' && wasT4) {
          this.store.showToast('定时评测支持 T0–T3，已自动切换至 T3 基准', 'info');
        }
        this.store.addLog('info', 'SYS', rm === 'continuous' ? '切换至持续无限飞行模式' : `切换至定时评测模式 (${this.benchDurationS}s)`);
        this.sound.click(true);
      });
    });
    this.benchDurBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.benchDurationS = Number(btn.dataset.dur) || 10;
        this.benchDurBtns.forEach((b) => {
          b.classList.toggle('active', Number(b.dataset.dur) === this.benchDurationS);
        });
        this.client.setParams({ benchmark_duration_s: this.benchDurationS });
        this.sound.click();
      });
    });
    this.q('#ld-bench-start').addEventListener('click', () => {
      if (this.store.isReplaying || !this.client.isOnline) return;
      const tid = Math.min(3, this.store.activeFrame?.task_id ?? 0);
      this.cb.onClearTrails();
      this.client.startBenchmark(tid, this.benchDurationS);
      this.cb.onResetComplete();
      this.store.addLog('info', 'SYS', `启动 T${tid} 定时评测 (${this.benchDurationS}s)`);
      this.sound.click(true);
    });

    // 5 Autonomous Tasks (T0-T4)
    this.taskBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.store.isReplaying || !this.client.isOnline) return;
        const tid = Number(btn.dataset.task);
        this.cb.onClearTrails();
        if (tid === 4 && this.store.activeFrame?.run_mode === 'timed') {
          this.client.setRunMode('continuous');
        }
        this.client.reset(tid, false);
        this.cb.onResetComplete();
        this.sound.click(true);
      });
    });

    // T4 Free Envelope controls
    const feSpd = this.q<HTMLInputElement>('#fe-spd');
    const feAlt = this.q<HTMLInputElement>('#fe-alt');
    const feYaw = this.q<HTMLInputElement>('#fe-yaw');
    const feGlide = this.q<HTMLInputElement>('#fe-glide');
    feSpd.addEventListener('input', () => {
      const v = Number(feSpd.value);
      setText(this.q('#fe-v-spd'), `${v.toFixed(1)} m/s`);
      this.client.setFreeEnv({ target_speed: v });
    });
    feAlt.addEventListener('input', () => {
      const v = Number(feAlt.value);
      setText(this.q('#fe-v-alt'), `${v.toFixed(1)} m`);
      this.client.setFreeEnv({ target_alt: v });
    });
    feYaw.addEventListener('input', () => {
      const v = Number(feYaw.value);
      setText(this.q('#fe-v-yaw'), `${Math.round(v)}°`);
      this.client.setFreeEnv({ target_yaw_deg: v });
    });
    feGlide.addEventListener('change', () => {
      this.lockCheckbox(feGlide);
      this.client.setFreeEnv({ glide: feGlide.checked });
      this.sound.click();
    });

    // Global Flight Lifecycle Actions (with replay lock, offline check & RC CH8 arm sync)
    this.factBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.store.isReplaying) {
          this.store.showToast('历史回放模式下请先退出回放再下发指令', 'warn');
          return;
        }
        if (!this.client.isOnline) {
          this.store.showToast('测控链路未连接，指令未下发', 'warn');
          return;
        }
        const act = btn.dataset.fact as FlightAction;
        if (act === 'reset_air' || act === 'reset_ground') {
          this.cb.onClearTrails();
          this.cb.onResetComplete();
        }
        if (act === 'emergency_kill') {
          this.rcCockpit.syncArmState('kill');
        } else if (act === 'takeoff' || act === 'reset_air' || act === 'recover_crash') {
          this.rcCockpit.prepareForTakeoff();
        }
        this.client.sendFlightAction(act);
        this.store.addLog(act === 'emergency_kill' ? 'warn' : 'info', act === 'emergency_kill' ? 'SAFETY' : 'CTRL', `执行飞行动作: ${btn.textContent}`);
        this.store.showToast(`指令已下发: ${btn.textContent}`, act === 'emergency_kill' ? 'danger' : 'info');
        this.sound.click(true);
      });
    });
    this.q('#ld-abort-hold').addEventListener('click', () => {
      if (!this.client.isOnline || this.store.isReplaying) return;
      if (this.rcCockpit.armState === 'rth') {
        this.rcCockpit.syncArmState('armed');
      }
      this.client.sendFlightAction('abort_hold');
      this.store.addLog('info', 'CTRL', '已中止起降/返航并切回空中悬停接管');
      this.store.showToast('已中止起降/返航，恢复空中飞行', 'ok');
      this.sound.click(true);
    });
    this.q('#ld-clear-trail').addEventListener('click', () => {
      this.cb.onClearTrails();
      this.store.showToast('已清除飞行轨迹与统计', 'info');
      this.sound.click();
    });

    // RC Controls
    this.q('#ld-toggle-sticks').addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: !this.store.showRcOverlay });
      this.sound.click();
    });
    this.q('#ld-rc-layout').addEventListener('click', () => {
      const next = this.store.rcLayout === 'split' ? 'docked' : 'split';
      this.store.setUi({ rcLayout: next });
      this.store.showToast(next === 'split' ? '遥控摇杆：左右分体悬浮' : '遥控摇杆：底部居中联体', 'info');
      this.sound.click();
    });
    this.q('#ld-rc-size').addEventListener('click', () => {
      const next = this.store.rcStickSize === 'md' ? 'lg' : 'md';
      this.store.setUi({ rcStickSize: next });
      this.store.showToast(next === 'lg' ? '遥控摇杆：加大尺寸 (188px)' : '遥控摇杆：标准尺寸 (152px)', 'info');
      this.sound.click();
    });
    this.rcSubBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const m = btn.dataset.rcm as RCFlightSubMode;
        this.rcCockpit.setFlightMode(m);
        this.store.addLog('info', 'CTRL', `RC CH5 切换至 ${m.toUpperCase()}`);
        this.sound.click();
      });
    });
    this.rcArmBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const a = btn.dataset.arm as RCArmState;
        this.rcCockpit.setArmState(a);
        this.store.addLog(a === 'kill' ? 'warn' : 'info', 'SAFETY', `RC CH8 状态切换至 ${a.toUpperCase()}`);
        this.sound.click(true);
      });
    });
    const rcDphi = this.q<HTMLInputElement>('#ld-rc-dphi');
    rcDphi.addEventListener('input', () => {
      const deg = Number(rcDphi.value);
      setText(this.q('#ld-rc-dphi-val'), `${Math.round(deg)}°`);
      this.rcCockpit.setDphiDeg(deg);
    });
    this.q('#ld-fs-toggle').addEventListener('click', () => {
      if (!this.client.isOnline) return;
      const cur = Boolean(this.store.activeFrame?.rc?.failsafe);
      this.client.setFailsafe(!cur);
      if (!cur) this.sound.alertBeep(true);
      else this.sound.click(true);
    });

    // Waypoint controls
    this.wpClickBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.store.setUi({ waypointClickMode: btn.dataset.wcm as WaypointClickMode });
        this.sound.click();
      });
    });
    const wpAlt = this.q<HTMLInputElement>('#ld-wp-alt');
    wpAlt.addEventListener('input', () => {
      const alt = Number(wpAlt.value);
      setText(this.q('#ld-wp-alt-val'), `Y = ${alt.toFixed(1)} m`);
      this.store.setUi({ waypointAltM: alt });
    });
    this.q('#ld-wp-add').addEventListener('click', () => {
      const parseClamp = (id: string, def: number, lo: number, hi: number) => {
        const inp = this.q<HTMLInputElement>(id);
        const rawStr = inp.value.trim();
        const raw = rawStr === '' ? Number.NaN : Number(rawStr);
        const val = Number.isFinite(raw) ? Math.max(lo, Math.min(hi, raw)) : def;
        inp.value = String(val);
        return val;
      };
      const [xzLo, xzHi] = this.store.configBounds?.waypoint_xz ?? [-20, 20];
      const [yLo, yHi] = this.store.configBounds?.waypoint_y ?? [0.5, 9.0];
      const x = parseClamp('#wp-in-x', 0, xzLo, xzHi);
      const y = parseClamp('#wp-in-y', 2.2, yLo, yHi);
      const z = parseClamp('#wp-in-z', 0, xzLo, xzHi);
      if (this.store.isReplaying || !this.client.isOnline) {
        this.store.showToast('当前离线或处于回放态，航点未下发', 'warn');
        return;
      }
      this.client.setWaypoint([x, y, z], true);
      this.store.addLog('info', 'CTRL', `新增航点 (${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}) m`);
      this.sound.click(true);
    });
    this.q('#ld-wp-list').addEventListener('click', (ev) => {
      const target = ev.target as HTMLElement;
      const delBtn = target.closest<HTMLButtonElement>('[data-wp-del]');
      if (delBtn) {
        const idx = Number(delBtn.dataset.wpDel);
        this.client.deleteWaypoint(idx);
        this.store.addLog('info', 'CTRL', `删除航点 WP${idx + 1}`);
        this.sound.click();
        return;
      }
      const goRow = target.closest<HTMLElement>('[data-wp-go]');
      if (goRow) {
        const idx = Number(goRow.dataset.wpGo);
        this.client.gotoWaypoint(idx);
        this.store.addLog('info', 'CTRL', `指派直飞航点 WP${idx + 1}`);
        this.sound.click(true);
      }
    });
    this.q('#ld-wp-patrol').addEventListener('click', () => {
      const active = Boolean(this.store.activeFrame?.session?.waypoint_patrol);
      this.client.setPatrol(!active);
      this.store.addLog('info', 'CTRL', active ? '停止多点闭环巡航' : '启动多点闭环巡航');
      this.sound.click(true);
    });
    this.q('#ld-wp-default').addEventListener('click', () => {
      this.client.resetWaypoints();
      this.sound.click();
    });
    this.q('#ld-wp-clear').addEventListener('click', () => {
      this.client.clearWaypoints();
      this.sound.click();
    });

    // Wind tunnel presets, tether, 11 sliders & test-point logger
    this.el.querySelectorAll<HTMLButtonElement>('#ld-wt-presets button').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.preset as ManualPreset;
        this.client.setManualPreset(p);
        this.store.addLog('info', 'ENV', `风洞台架切换工况预设: ${p.toUpperCase()}`);
        this.sound.click(true);
      });
    });
    const wtTether = this.q<HTMLInputElement>('#ld-wt-tether');
    wtTether.addEventListener('change', () => {
      this.lockCheckbox(wtTether);
      this.client.setParams({ free_flight: !wtTether.checked });
      this.sound.click();
    });

    const wtMap: [string, keyof ManualCmd][] = [
      ['#wt-freq', 'freq'], ['#wt-dphi', 'dphi_deg'], ['#wt-air', 'airspeed'],
      ['#wt-pitch', 'body_pitch_deg'], ['#wt-roll', 'body_roll_deg'],
      ['#wt-fl', 'theta_FL_deg'], ['#wt-fr', 'theta_FR_deg'],
      ['#wt-hl', 'theta_HL_deg'], ['#wt-hr', 'theta_HR_deg'],
      ['#wt-abdp', 'abd_pitch_deg'], ['#wt-abdy', 'abd_yaw_deg'],
    ];
    for (const [sel, key] of wtMap) {
      const inp = this.q<HTMLInputElement>(sel);
      inp.addEventListener('input', () => {
        const v = Number(inp.value);
        if (key === 'freq') this.q('#wt-v-freq').textContent = `${v.toFixed(2)} Hz`;
        else if (key === 'dphi_deg') this.q('#wt-v-dphi').textContent = `${Math.round(v)}°`;
        else if (key === 'airspeed') this.q('#wt-v-air').textContent = `${v.toFixed(1)} m/s`;
        else if (key === 'body_pitch_deg' || key === 'body_roll_deg') {
          this.q('#wt-v-att').textContent = `${fmtSigned(Number(this.q<HTMLInputElement>('#wt-pitch').value), 0)}° / ${fmtSigned(Number(this.q<HTMLInputElement>('#wt-roll').value), 0)}°`;
        } else if (key === 'theta_FL_deg' || key === 'theta_FR_deg') {
          this.q('#wt-v-fore').textContent = `${fmtSigned(Number(this.q<HTMLInputElement>('#wt-fl').value), 0)}° / ${fmtSigned(Number(this.q<HTMLInputElement>('#wt-fr').value), 0)}°`;
        } else if (key === 'theta_HL_deg' || key === 'theta_HR_deg') {
          this.q('#wt-v-hind').textContent = `${fmtSigned(Number(this.q<HTMLInputElement>('#wt-hl').value), 0)}° / ${fmtSigned(Number(this.q<HTMLInputElement>('#wt-hr').value), 0)}°`;
        } else if (key === 'abd_pitch_deg' || key === 'abd_yaw_deg') {
          this.q('#wt-v-abd').textContent = `${fmtSigned(Number(this.q<HTMLInputElement>('#wt-abdp').value), 0)}° / ${fmtSigned(Number(this.q<HTMLInputElement>('#wt-abdy').value), 0)}°`;
        }
        this.client.setManual({ [key]: v });
      });
    }

    this.q('#wt-rec-pt').addEventListener('click', () => {
      const s = this.store.recordWindTunnelSample();
      if (s) this.store.showToast(`已记录测点 #${s.id} (L/W = ${s.lwRatio.toFixed(2)})`, 'ok');
      this.sound.click(true);
    });
    this.q('#wt-clr-pts').addEventListener('click', () => {
      this.store.clearWindTunnelSamples();
      this.sound.click();
    });
    this.q('#wt-exp-csv').addEventListener('click', () => {
      const pts = this.store.windTunnelSamples;
      if (pts.length === 0) return;
      const hdr = 'id,freq_hz,dphi_deg,airspeed_mps,pitch_deg,lift_N,L_over_W,thrust_N,power_W,stall_pct';
      const rows = [...pts].reverse().map((p) => [
        p.id, p.freq.toFixed(2), p.dphi.toFixed(1), p.airspeed.toFixed(1), p.pitch.toFixed(1),
        p.liftN.toFixed(3), p.lwRatio.toFixed(3), p.thrustN.toFixed(3), p.powerW.toFixed(2), p.stallPct,
      ].join(','));
      downloadBlob(`odonata_windtunnel_${Date.now()}.csv`, [hdr, ...rows].join('\n'), 'text/csv');
      this.sound.click(true);
    });

    // One-click reset all disturbances
    this.q('#env-reset-all').addEventListener('click', () => {
      if (!this.client.isOnline) {
        this.store.showToast('测控链路未连接，指令未下发', 'warn');
        return;
      }
      this.selectedFaultWing = -1;
      this.client.resetAllDisturbances();
      this.store.addLog('ok', 'ENV', '一键恢复全部标称环境（默认风场 / 四翼100% / 1.00×质量气动）');
      this.store.showToast('已一键恢复全部标称环境', 'ok');
      this.sound.click(true);
    });

    // Environment tab: Wind + adjustable Gust
    const envTurb = this.q<HTMLInputElement>('#env-turb');
    envTurb.addEventListener('input', () => {
      const v = Number(envTurb.value);
      this.q('#env-v-turb').textContent = `${v.toFixed(2)} m/s`;
      this.client.setTurbSigma(v);
    });
    const sendWind = () => {
      const wx = Number(this.q<HTMLInputElement>('#env-wx').value);
      const wz = Number(this.q<HTMLInputElement>('#env-wz').value);
      this.q('#env-v-wbase').textContent = `${fmtSigned(wx, 1)} / ${fmtSigned(wz, 1)} m/s`;
      this.client.setWind([wx, 0, wz]);
    };
    this.q('#env-wx').addEventListener('input', sendWind);
    this.q('#env-wz').addEventListener('input', sendWind);

    const updateGustLabel = () => {
      const m = Number(this.q<HTMLInputElement>('#env-gust-mag').value);
      const a = Number(this.q<HTMLInputElement>('#env-gust-ang').value);
      this.q('#env-v-gust').textContent = `${m.toFixed(1)} m/s · ${Math.round(a)}°`;
    };
    this.q('#env-gust-mag').addEventListener('input', updateGustLabel);
    this.q('#env-gust-ang').addEventListener('input', updateGustLabel);
    this.q('#env-gust').addEventListener('click', () => {
      if (!this.client.isOnline) {
        this.store.showToast('测控链路未连接，阵风未注入', 'warn');
        return;
      }
      const m = Number(this.q<HTMLInputElement>('#env-gust-mag').value);
      const a = Number(this.q<HTMLInputElement>('#env-gust-ang').value);
      this.client.triggerGust(m, a, 1.5);
      this.store.addLog('warn', 'ENV', `注入 1-cos 阵风冲击 (${m.toFixed(1)} m/s, 方向 ${Math.round(a)}°)`);
      this.store.showToast(`注入阵风冲击 ${m.toFixed(1)} m/s (${Math.round(a)}°)`, 'warn');
      this.sound.click(true);
    });
    this.q('#env-wind-rst').addEventListener('click', () => {
      if (!this.client.isOnline) return;
      this.client.resetWind();
      this.store.addLog('info', 'ENV', '恢复当前任务默认风场配置');
      this.store.showToast('已恢复默认风场配置', 'info');
      this.sound.click();
    });

    // Stall & Single-Servo Fault Lab
    this.q('#env-stall').addEventListener('click', () => {
      if (!this.client.isOnline) {
        this.store.showToast('测控链路未连接，指令未下发', 'warn');
        return;
      }
      this.client.triggerStall();
      this.store.addLog('warn', 'ENV', '注入大攻角 (+38°) 失速扰动');
      this.store.showToast('已注入 +38° 大攻角失速扰动', 'warn');
      this.sound.click(true);
    });
    this.q('#env-stall-rec').addEventListener('click', () => {
      if (!this.client.isOnline) return;
      this.client.recoverStall();
      this.store.addLog('ok', 'ENV', '执行失速改出复位');
      this.store.showToast('失速改出复位完成', 'ok');
      this.sound.click(true);
    });

    const fHealth = this.q<HTMLInputElement>('#env-fhealth');
    const fStuck = this.q<HTMLInputElement>('#env-fstuck');
    const emitFaultIfSelected = () => {
      const pct = Number(fHealth.value);
      const deg = Number(fStuck.value);
      setText(this.q('#env-v-fparams'), `${pct}% · ${fmtSigned(deg, 0)}°`);
      if (this.selectedFaultWing >= 0) {
        this.client.setFault(this.selectedFaultWing, pct / 100, deg);
      }
    };
    fHealth.addEventListener('input', emitFaultIfSelected);
    fStuck.addEventListener('input', emitFaultIfSelected);

    this.faultWingBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!this.client.isOnline) {
          this.store.showToast('测控链路未连接，指令未下发', 'warn');
          return;
        }
        const wi = Number(btn.dataset.fw);
        if (this.selectedFaultWing === wi) {
          // Clicking the already-faulted wing toggles it cleanly back to 100% healthy
          this.selectedFaultWing = -1;
          this.client.setFault(-1, 1.0, 0.0);
          this.store.addLog('ok', 'SAFETY', `已恢复 ${WING_LABELS[wi]} 执行器至 100%`);
          this.store.showToast(`${WING_LABELS[wi]} 已恢复健康 (100%)`, 'ok');
          this.sound.click();
          return;
        }
        this.selectedFaultWing = wi;
        const pct = Number(fHealth.value);
        const deg = Number(fStuck.value);
        this.client.setFault(this.selectedFaultWing, pct / 100, deg);
        this.store.addLog('error', 'SAFETY', `手动注入 ${WING_LABELS[this.selectedFaultWing]} 故障 (健康度 ${pct}%, 卡死 ${fmtSigned(deg, 0)}°)`);
        this.store.showToast(`注入 ${WING_LABELS[wi]} 故障 (${pct}%) · 再点恢复`, 'danger');
        this.sound.click(true);
      });
    });
    this.q('#env-fault-clear').addEventListener('click', () => {
      this.selectedFaultWing = -1;
      this.client.setFault(-1, 1.0, 0.0);
      this.store.addLog('ok', 'SAFETY', '手动恢复全部四翼执行器至 100%');
      this.sound.click();
    });

    // Plant Perturbation (Mass / Aero scaling)
    const envMass = this.q<HTMLInputElement>('#env-mass');
    const envAero = this.q<HTMLInputElement>('#env-aero');
    envMass.addEventListener('input', () => {
      const km = Number(envMass.value);
      this.q('#env-v-mass').textContent = `${km.toFixed(2)}×`;
      this.client.setPlantScale(km, undefined);
    });
    envAero.addEventListener('input', () => {
      const ka = Number(envAero.value);
      this.q('#env-v-aero').textContent = `${ka.toFixed(2)}×`;
      this.client.setPlantScale(undefined, ka);
    });
    this.q('#env-scale-rst').addEventListener('click', () => {
      this.client.resetPlantScale();
      this.store.addLog('info', 'ENV', '质量与气动缩放恢复至标称 1.00×');
      this.sound.click();
    });

    // Physics switches
    const phyBindings: [string, string, string][] = [
      ['#phy-recoil', 'inertial_recoil', '四翼惯性反冲'],
      ['#phy-ge', 'ground_effect', '近地增升效应'],
      ['#phy-shear', 'boundary_shear', '边界层风切变'],
      ['#phy-thermal', 'thermal', '上升热气流柱'],
      ['#phy-noise', 'sensor_noise', '机载 IMU 噪声'],
    ];
    for (const [sel, key, label] of phyBindings) {
      const chk = this.q<HTMLInputElement>(sel);
      chk.addEventListener('change', () => {
        this.lockCheckbox(chk);
        this.client.setPhysics({ [key]: chk.checked });
        this.store.addLog('info', 'ENV', `${label}: ${chk.checked ? '开启' : '关闭'}`);
        this.sound.click();
      });
    }
  }

  private applyBoundsFromConfig(): void {
    const b = this.store.configBounds;
    if (!b || b === this.lastBoundsRef) return;
    this.lastBoundsRef = b;
    const setRange = (sel: string, pair?: [number, number]) => {
      if (!pair) return;
      const el = this.el.querySelector<HTMLInputElement>(sel);
      if (!el) return;
      el.min = String(pair[0]);
      el.max = String(pair[1]);
      if (el.type === 'range') {
        updateRangeFill(el);
      }
    };
    const m = b.manual;
    if (m) {
      setRange('#wt-freq', m.freq);
      setRange('#wt-dphi', m.dphi_deg);
      setRange('#wt-air', m.airspeed);
      setRange('#wt-pitch', m.body_pitch_deg);
      setRange('#wt-roll', m.body_roll_deg);
      setRange('#wt-fl', m.theta_FL_deg);
      setRange('#wt-fr', m.theta_FR_deg);
      setRange('#wt-hl', m.theta_HL_deg);
      setRange('#wt-hr', m.theta_HR_deg);
      setRange('#wt-abdp', m.abd_pitch_deg);
      setRange('#wt-abdy', m.abd_yaw_deg);
    }
    setRange('#ld-alpha-sl', b.alpha_rl);
    setRange('#env-turb', b.turb_sigma);
    setRange('#env-wx', b.wind_base);
    setRange('#env-wz', b.wind_base);
    setRange('#env-mass', b.mass_scale);
    setRange('#env-aero', b.aero_scale);
    setRange('#env-fstuck', b.fault_stuck_deg);
    setRange('#wp-in-x', b.waypoint_xz);
    setRange('#wp-in-z', b.waypoint_xz);
    setRange('#wp-in-y', b.waypoint_y);
    setRange('#ld-wp-alt', b.waypoint_y);
    if (b.free_env) {
      setRange('#fe-spd', b.free_env.target_speed);
      setRange('#fe-alt', b.free_env.target_alt);
      setRange('#fe-yaw', b.free_env.target_yaw_deg);
    }
  }

  public sync(): void {
    this.applyBoundsFromConfig();
    if (this.store.leftCollapsed || this.store.zenMode) return;

    const tab = this.store.leftTab;
    this.tabBtns.forEach((b) => {
      b.classList.toggle('active', b.dataset.ltab === tab);
    });
    this.q('#lp-control').classList.toggle('active', tab === 'control');
    this.q('#lp-environment').classList.toggle('active', tab === 'environment');

    const pm = this.store.primaryMode;
    this.modeSecs.forEach((sec) => {
      sec.hidden = sec.dataset.forMode !== pm;
    });
    this.q('#ld-ctrl-body').hidden = pm === 'manual';
    this.q('#ld-ctrl-wt-note').hidden = pm !== 'manual';
    this.q('#ld-lifecycle-sec').hidden = pm === 'manual';
    this.q('#env-wt-isolated').hidden = pm !== 'manual';

    // Always keep waypoint alt label updated even before first frame
    if (tab === 'control' && pm === 'waypoint') {
      syncRangeValue(this.q<HTMLInputElement>('#ld-wp-alt'), this.store.waypointAltM);
      setText(this.q('#ld-wp-alt-val'), `Y = ${this.store.waypointAltM.toFixed(1)} m`);
    }

    // Populate Policy dropdown whenever catalog changes
    const pols = this.store.policies;
    const polSig = pols.map((p) => `${p.id}:${p.compatible}`).join('|');
    if (pols.length > 0 && polSig !== this.lastPolicySig) {
      this.lastPolicySig = polSig;
      const sel = this.q<HTMLSelectElement>('#ld-policy-sel');
      sel.innerHTML = pols.map((p) => (
        `<option value="${escHtml(p.id)}"${p.compatible ? '' : ' disabled'}>${escHtml(p.label)}${p.compatible ? '' : ' [不兼容]'}</option>`
      )).join('');
    }

    const f = this.store.activeFrame;
    if (!f) return;
    const sess = f.session;

    // Active disturbance counter badge on tab header (always lightweight)
    const minH = Math.min(...f.servo_health);
    const activeTags: string[] = [];
    if (sess?.wind_user_override) activeTags.push('自定义风场');
    if (minH < 0.95) activeTags.push('舵机故障');
    if (sess && (Math.abs((sess.mass_scale ?? 1) - 1) > 0.01 || Math.abs((sess.aero_scale ?? 1) - 1) > 0.01)) {
      activeTags.push('质量/气动漂移');
    }
    if (f.physics.boundary_shear_on) activeTags.push('风切变');
    if (f.physics.thermal_on) activeTags.push('热气流');
    if (f.sensors.noise_on) activeTags.push('IMU噪声');
    const badge = this.q('#ld-env-badge');
    badge.hidden = activeTags.length === 0;
    setText(badge, String(activeTags.length));
    badge.classList.toggle('danger', minH < 0.95);

    if (tab === 'environment') {
      // --- Tab 2: Environment, Plant Scale & Faults sync (drag-aware!) ---
      if (sess) {
        const wmEl = this.q('#env-wind-mode');
        setText(wmEl, sess.wind_user_override ? '手动覆盖' : '任务默认');
        wmEl.classList.toggle('accent-text', sess.wind_user_override);
        const slTurb = this.q<HTMLInputElement>('#env-turb');
        const slWx = this.q<HTMLInputElement>('#env-wx');
        const slWz = this.q<HTMLInputElement>('#env-wz');
        syncRangeValue(slTurb, sess.turb_sigma);
        syncRangeValue(slWx, sess.wind_base[0]);
        syncRangeValue(slWz, sess.wind_base[2]);
        if (!isRangeDragging(slTurb)) setText(this.q('#env-v-turb'), `${sess.turb_sigma.toFixed(2)} m/s`);
        if (!isRangeDragging(slWx) && !isRangeDragging(slWz)) {
          setText(this.q('#env-v-wbase'), `${fmtSigned(sess.wind_base[0], 1)} / ${fmtSigned(sess.wind_base[2], 1)} m/s`);
        }

        const km = sess.mass_scale ?? 1.0;
        const ka = sess.aero_scale ?? 1.0;
        const slMass = this.q<HTMLInputElement>('#env-mass');
        const slAero = this.q<HTMLInputElement>('#env-aero');
        syncRangeValue(slMass, km);
        syncRangeValue(slAero, ka);
        if (!isRangeDragging(slMass)) setText(this.q('#env-v-mass'), `${km.toFixed(2)}×`);
        if (!isRangeDragging(slAero)) setText(this.q('#env-v-aero'), `${ka.toFixed(2)}×`);
        setText(this.q('#env-tw-true'), (ka / Math.max(0.5, km)).toFixed(2));

        this.selectedFaultWing = sess.fault_wing;
        if (sess.fault_wing >= 0) {
          const slFh = this.q<HTMLInputElement>('#env-fhealth');
          const slFs = this.q<HTMLInputElement>('#env-fstuck');
          syncRangeValue(slFh, Math.round(sess.fault_health * 100));
          syncRangeValue(slFs, Math.round(sess.fault_stuck_deg));
          if (!isRangeDragging(slFh) && !isRangeDragging(slFs)) {
            setText(this.q('#env-v-fparams'), `${Math.round(sess.fault_health * 100)}% · ${fmtSigned(sess.fault_stuck_deg, 0)}°`);
          }
        }
      }

      const ftEl = this.q('#env-fault-tag');
      setText(ftEl, minH < 0.95 ? `降效 (${Math.round(minH * 100)}%)` : '全部正常');
      ftEl.classList.toggle('danger-text', minH < 0.95);
      this.faultWingBtns.forEach((b) => {
        const wi = Number(b.dataset.fw);
        const hPct = Math.round((f.servo_health[wi] ?? 1) * 100);
        setText(this.q(`#env-wh-${wi}`), `${hPct}%`);
        b.classList.toggle('degraded', hPct < 95);
        b.classList.toggle('active', wi === this.selectedFaultWing);
      });

      this.syncCheckbox(this.q<HTMLInputElement>('#phy-recoil'), f.physics.inertial_recoil_on);
      this.syncCheckbox(this.q<HTMLInputElement>('#phy-ge'), f.physics.ground_effect_on);
      this.syncCheckbox(this.q<HTMLInputElement>('#phy-shear'), f.physics.boundary_shear_on);
      this.syncCheckbox(this.q<HTMLInputElement>('#phy-thermal'), f.physics.thermal_on);
      this.syncCheckbox(this.q<HTMLInputElement>('#phy-noise'), f.sensors.noise_on);

      const sumEl = this.q('#env-active-summary');
      setText(
        sumEl,
        activeTags.length > 0
          ? `激活 ${activeTags.length} 项：${activeTags.slice(0, 3).join(' · ')}${activeTags.length > 3 ? '…' : ''}`
          : '当前处于标称大气与健康机体状态',
      );
      sumEl.classList.toggle('warn-text', activeTags.length > 0);
      return;
    }

    const replaying = this.store.isReplaying;

    // --- Tab 1: Global Policy & α_RL Sync (only when not wind tunnel) ---
    if (pm !== 'manual') {
      const polSel = this.q<HTMLSelectElement>('#ld-policy-sel');
      polSel.disabled = replaying;
      if (f.policy_id && polSel.value !== f.policy_id) {
        for (let i = 0; i < polSel.options.length; i++) {
          if (polSel.options[i].value === f.policy_id) {
            polSel.value = f.policy_id;
            break;
          }
        }
      }
      const polMsg = this.q('#ld-policy-msg');
      const overrideNote = f.alpha_override_reason ? (OVERRIDE_ZH[f.alpha_override_reason] ?? f.alpha_override_reason) : '';
      const msgTxt = f.policy_status_msg || overrideNote;
      polMsg.hidden = !msgTxt;
      setText(polMsg, msgTxt);

      const polSpecEl = this.q('#ld-policy-spec');
      const activePol = pols.find((p) => p.id === f.policy_id);
      if (activePol && activePol.id !== 'classical' && activePol.compatible) {
        polSpecEl.hidden = false;
        setText(polSpecEl, `${activePol.encoder.toUpperCase()}-H${activePol.history_len} · ${activePol.base_mode} · ${activePol.actor_params.toLocaleString()} params`);
      } else {
        polSpecEl.hidden = true;
      }

      const alphaSet = sess?.alpha_rl_setting ?? f.alpha_rl;
      const effBadge = this.q('#ld-alpha-eff-badge');
      setText(effBadge, `生效 α=${f.alpha_rl.toFixed(2)}`);
      effBadge.classList.toggle('accent-text', f.alpha_rl > 0.01);
      const alphaSl = this.q<HTMLInputElement>('#ld-alpha-sl');
      alphaSl.disabled = replaying;
      syncRangeValue(alphaSl, alphaSet);
      if (!isRangeDragging(alphaSl)) {
        setText(this.q('#ld-alpha-val'), alphaSet.toFixed(2));
      }
      this.alphaSegBtns.forEach((b) => {
        const target = Number(b.dataset.a);
        const match = target === 0
          ? alphaSet < 0.03
          : (target === 1 ? alphaSet > 0.97 : (alphaSet >= 0.35 && alphaSet <= 0.65));
        b.classList.toggle('active', match);
        b.disabled = replaying;
      });

      // Global Lifecycle Phase Sync
      const phase = f.flight_phase ?? 'FLYING';
      setText(this.q('#ld-phase-meta'), PHASE_ZH[phase] ?? phase);
      const abortBtn = this.q<HTMLButtonElement>('#ld-abort-hold');
      const canAbort = !replaying && (phase === 'TAKEOFF' || phase === 'LANDING' || phase === 'RTH');
      abortBtn.hidden = !canAbort;
      if (canAbort) {
        const pZh = phase === 'TAKEOFF' ? '起飞' : (phase === 'RTH' ? '返航' : '降落');
        setText(abortBtn, `中止${pZh} · 立即悬停接管`);
      }
      this.factBtns.forEach((b) => {
        const act = b.dataset.fact;
        b.disabled = replaying;
        if (act === 'emergency_kill') {
          b.classList.toggle('active', f.alpha_override_reason === 'EMERGENCY_KILL');
          return;
        }
        const onGround = Boolean(f.physics?.on_ground) || f.pos[1] <= 0.28;
        const isPrimary =
          ((phase === 'IDLE' || phase === 'CRASHED' || (phase === 'FLYING' && onGround)) && (act === 'takeoff' || act === 'reset_air'))
          || (phase === 'FLYING' && !onGround && (act === 'land' || act === 'rth'));
        const isActivePhase =
          (phase === 'TAKEOFF' && act === 'takeoff')
          || (phase === 'LANDING' && act === 'land')
          || (phase === 'RTH' && act === 'rth');
        b.classList.toggle('accent', isPrimary || isActivePhase);
        b.classList.toggle('active', isActivePhase);
      });
    }

    // --- Mode-Specific Sync (strictly ONLY the active mode section!) ---
    if (pm === 'autonomous') {
      const isTimed = f.run_mode === 'timed';
      this.runModeBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.rm === (f.run_mode ?? 'continuous'));
        b.disabled = replaying;
      });
      this.q('#ld-bench-bar').hidden = !isTimed;
      this.q('#ld-ep-track').hidden = !isTimed;
      if (isTimed) {
        const dur = Math.max(1, f.benchmark_duration_s || 10);
        this.benchDurationS = dur;
        this.benchDurBtns.forEach((b) => {
          b.classList.toggle('active', Math.abs(Number(b.dataset.dur) - dur) < 0.5);
        });
        const epNorm = Math.max(0, Math.min(1, f.ep_t / dur));
        setText(this.q('#ld-ep-time'), `${f.ep_t.toFixed(1)} / ${dur.toFixed(0)} s`);
        const nextTr = `scaleX(${epNorm.toFixed(3)})`;
        if (nextTr !== this.lastEpTransform) {
          this.lastEpTransform = nextTr;
          this.q('#ld-ep-bar').style.transform = nextTr;
        }
      } else {
        setText(this.q('#ld-ep-time'), `持续 ${formatClock(f.ep_t)}`);
      }

      const m = this.store.liveMetrics;
      const mn = Math.max(1, m.n);
      setText(this.q('#ld-stat-err'), `${(m.posErr / mn).toFixed(2)}m`);
      setText(this.q('#ld-stat-pwr'), `${(m.powerW / mn).toFixed(1)}W`);
      setText(this.q('#ld-stat-st'), `${(m.stallPct / mn).toFixed(1)}%`);

      this.taskBtns.forEach((b) => {
        const tid = Number(b.dataset.task);
        b.classList.toggle('active', tid === f.task_id);
        b.disabled = replaying || (isTimed && tid === 4);
      });
      this.q('#ld-free-env').hidden = f.task_id !== 4 || isTimed;
      if (f.task_id === 4 && sess?.free_env) {
        const feSpd = this.q<HTMLInputElement>('#fe-spd');
        const feAlt = this.q<HTMLInputElement>('#fe-alt');
        const feYaw = this.q<HTMLInputElement>('#fe-yaw');
        syncRangeValue(feSpd, sess.free_env.target_speed);
        syncRangeValue(feAlt, sess.free_env.target_alt);
        syncRangeValue(feYaw, sess.free_env.target_yaw_deg);
        if (!isRangeDragging(feSpd)) setText(this.q('#fe-v-spd'), `${sess.free_env.target_speed.toFixed(1)} m/s`);
        if (!isRangeDragging(feAlt)) setText(this.q('#fe-v-alt'), `${sess.free_env.target_alt.toFixed(1)} m`);
        if (!isRangeDragging(feYaw)) setText(this.q('#fe-v-yaw'), `${Math.round(sess.free_env.target_yaw_deg)}°`);
        this.syncCheckbox(this.q<HTMLInputElement>('#fe-glide'), Boolean(sess.free_env.glide));
      }
      return;
    }

    if (pm === 'rc') {
      setText(
        this.q('#ld-rc-gp'),
        this.store.gamepadName ? `手柄: ${this.store.gamepadName.slice(0, 14)}` : '键盘 / 触控',
      );
      setText(this.q('#ld-rc-src'), RC_SRC_ZH[f.rc.source] ?? f.rc.source.toUpperCase());
      setText(this.q('#ld-rc-rssi'), `${f.rc.rssi_pct}%`);
      setText(this.q('#ld-rc-aeff'), f.rc.alpha_switch.toFixed(2));
      setText(this.q('#ld-toggle-sticks'), this.store.showRcOverlay ? '隐藏虚拟双摇杆' : '显示虚拟双摇杆');
      setText(this.q('#ld-rc-layout'), this.store.rcLayout === 'split' ? '布局: 左右分体' : '布局: 底部居中');
      setText(this.q('#ld-rc-size'), this.store.rcStickSize === 'lg' ? '摇杆: 加大' : '摇杆: 标准');

      this.rcSubBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.rcm === f.rc.submode);
      });
      this.rcArmBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.arm === f.rc.arm_state);
      });
      const rcDphiSl = this.q<HTMLInputElement>('#ld-rc-dphi');
      syncRangeValue(rcDphiSl, Math.round(f.rc.dphi_knob_deg));
      if (!isRangeDragging(rcDphiSl)) {
        setText(this.q('#ld-rc-dphi-val'), `${Math.round(f.rc.dphi_knob_deg)}°`);
      }
      const fsBtn = this.q<HTMLButtonElement>('#ld-fs-toggle');
      setText(fsBtn, f.rc.failsafe ? '恢复 RC 链路' : '模拟 RC 链路失控');
      fsBtn.classList.toggle('active', f.rc.failsafe);
      return;
    }

    if (pm === 'waypoint') {
      this.wpClickBtns.forEach((b) => {
        b.classList.toggle('active', b.dataset.wcm === this.store.waypointClickMode);
      });
      const awp = sess?.active_waypoint ?? f.target_pos;
      const dist = Math.hypot(awp[0] - f.pos[0], awp[1] - f.pos[1], awp[2] - f.pos[2]);
      setText(this.q('#ld-wp-dist'), `距目标 ${dist.toFixed(2)} m`);
      setText(this.q('#ld-wp-x'), awp[0].toFixed(1));
      setText(this.q('#ld-wp-y'), awp[1].toFixed(1));
      setText(this.q('#ld-wp-z'), awp[2].toFixed(1));

      const wps = sess?.waypoints ?? [];
      setText(this.q('#ld-wp-count'), `${wps.length} 航点`);
      const patrolBtn = this.q<HTMLButtonElement>('#ld-wp-patrol');
      setText(patrolBtn, sess?.waypoint_patrol ? '停止巡航' : '开始巡航');
      patrolBtn.classList.toggle('active', Boolean(sess?.waypoint_patrol));

      let wpSig = `${sess?.waypoint_patrol ? 1 : 0}:${sess?.waypoint_idx ?? 0}:${wps.length}`;
      for (let i = 0; i < wps.length; i++) {
        wpSig += `|${wps[i][0]},${wps[i][1]},${wps[i][2]}`;
      }
      if (wpSig !== this.lastWpSignature) {
        this.lastWpSignature = wpSig;
        const listEl = this.q('#ld-wp-list');
        if (wps.length === 0) {
          listEl.innerHTML = '<div class="empty-note inline">队列为空，输入坐标或点击场地添加航点</div>';
        } else {
          listEl.innerHTML = wps.map((w, i) => {
            const isCur = Boolean(sess?.waypoint_patrol) && (sess.waypoint_idx % wps.length) === i;
            return (
              `<div class="wp-row${isCur ? ' active' : ''}" data-wp-go="${i}" title="点击立即飞往 WP${i + 1}">` +
              `<span>WP${i + 1}</span>` +
              `<code>${w[0].toFixed(1)}, ${w[1].toFixed(1)}, ${w[2].toFixed(1)} m</code>` +
              `<button class="wp-del" data-wp-del="${i}" title="删除此航点">×</button>` +
              `</div>`
            );
          }).join('');
        }
      }
      return;
    }

    // --- Wind tunnel sync (pm === 'manual') ---
    const wtPts = this.store.windTunnelSamples;
    const wtSig = `${wtPts.length}:${wtPts[0]?.id ?? 0}`;
    if (wtSig !== this.lastWtLogSig) {
      this.lastWtLogSig = wtSig;
      this.q<HTMLButtonElement>('#wt-exp-csv').disabled = wtPts.length === 0;
      const box = this.q('#wt-log-box');
      if (wtPts.length === 0) {
        box.innerHTML = '<div class="empty-note inline">点击「记入测点」采样当前风洞工况</div>';
      } else {
        box.innerHTML =
          `<div class="dt-row dt-3 head"><span># · 扑频/相移/空速</span><span>L/W</span><span>功耗/失速</span></div>` +
          wtPts.map((p) => (
            `<div class="dt-row dt-3"><span>#${p.id} ${p.freq.toFixed(0)}Hz/${Math.round(p.dphi)}°/${p.airspeed.toFixed(1)}m/s</span>` +
            `<strong class="mono-val ${p.lwRatio >= 0.95 ? 'ok-text' : 'warn-text'}">${p.lwRatio.toFixed(2)}</strong>` +
            `<span class="mono-val">${p.powerW.toFixed(1)}W · ${p.stallPct}%</span></div>`
          )).join('');
      }
    }

    if (sess?.manual) {
      const mCmd = sess.manual;
      const slFreq = this.q<HTMLInputElement>('#wt-freq');
      const slDphi = this.q<HTMLInputElement>('#wt-dphi');
      const slAir = this.q<HTMLInputElement>('#wt-air');
      const slPitch = this.q<HTMLInputElement>('#wt-pitch');
      const slRoll = this.q<HTMLInputElement>('#wt-roll');
      const slFl = this.q<HTMLInputElement>('#wt-fl');
      const slFr = this.q<HTMLInputElement>('#wt-fr');
      const slHl = this.q<HTMLInputElement>('#wt-hl');
      const slHr = this.q<HTMLInputElement>('#wt-hr');
      const slAbdp = this.q<HTMLInputElement>('#wt-abdp');
      const slAbdy = this.q<HTMLInputElement>('#wt-abdy');

      syncRangeValue(slFreq, mCmd.freq);
      syncRangeValue(slDphi, mCmd.dphi_deg);
      syncRangeValue(slAir, mCmd.airspeed);
      syncRangeValue(slPitch, mCmd.body_pitch_deg);
      syncRangeValue(slRoll, mCmd.body_roll_deg);
      syncRangeValue(slFl, mCmd.theta_FL_deg);
      syncRangeValue(slFr, mCmd.theta_FR_deg);
      syncRangeValue(slHl, mCmd.theta_HL_deg);
      syncRangeValue(slHr, mCmd.theta_HR_deg);
      syncRangeValue(slAbdp, mCmd.abd_pitch_deg);
      syncRangeValue(slAbdy, mCmd.abd_yaw_deg);

      if (!isRangeDragging(slFreq)) setText(this.q('#wt-v-freq'), `${mCmd.freq.toFixed(2)} Hz`);
      if (!isRangeDragging(slDphi)) setText(this.q('#wt-v-dphi'), `${mCmd.dphi_deg.toFixed(1)}°`);
      if (!isRangeDragging(slAir)) setText(this.q('#wt-v-air'), `${mCmd.airspeed.toFixed(1)} m/s`);
      if (!isRangeDragging(slPitch) && !isRangeDragging(slRoll)) {
        setText(this.q('#wt-v-att'), `${fmtSigned(mCmd.body_pitch_deg, 0)}° / ${fmtSigned(mCmd.body_roll_deg, 0)}°`);
      }
      if (!isRangeDragging(slFl) && !isRangeDragging(slFr)) {
        setText(this.q('#wt-v-fore'), `${fmtSigned(mCmd.theta_FL_deg, 0)}° / ${fmtSigned(mCmd.theta_FR_deg, 0)}°`);
      }
      if (!isRangeDragging(slHl) && !isRangeDragging(slHr)) {
        setText(this.q('#wt-v-hind'), `${fmtSigned(mCmd.theta_HL_deg, 0)}° / ${fmtSigned(mCmd.theta_HR_deg, 0)}°`);
      }
      if (!isRangeDragging(slAbdp) && !isRangeDragging(slAbdy)) {
        setText(this.q('#wt-v-abd'), `${fmtSigned(mCmd.abd_pitch_deg, 0)}° / ${fmtSigned(mCmd.abd_yaw_deg, 0)}°`);
      }
    }
    this.syncCheckbox(this.q<HTMLInputElement>('#ld-wt-tether'), !f.free_flight);
    setText(this.q('#ld-wt-rig-tag'), f.free_flight ? '自由释放' : '系留天平');
    const bf = f.physics.balance_force_N;
    const bm = f.physics.balance_torque_Nm;
    const lw = f.telemetry.lift_total_N / Math.max(0.1, f.telemetry.weight_N);
    setText(this.q('#wt-lw-ratio'), `L/W ${lw.toFixed(2)}`);
    setText(this.q('#wt-bal-f'), `${bf[0].toFixed(2)} / ${bf[1].toFixed(2)} / ${bf[2].toFixed(2)} N`);
    setText(this.q('#wt-bal-m'), `${bm[0].toFixed(3)} / ${bm[1].toFixed(3)} / ${bm[2].toFixed(3)} N·m`);
  }
}
