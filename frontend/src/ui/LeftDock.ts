import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type {
  LeftDockTab,
  ManualCmd,
  ManualPreset,
  RCArmState,
  RCFlightSubMode,
} from '../types';
import type { RCCockpit } from './RCCockpit';
import { escHtml, fmtSigned, markDragAwareRange, syncRangeValue } from './dom';

export interface LeftDockCallbacks {
  onClearTrails: () => void;
  onResetComplete: () => void;
}

const TASK_META: { id: number; name: string; desc: string }[] = [
  { id: 0, name: '悬停抗阵风', desc: 'Dryden 湍流 + 3.0 m/s 突发阵风' },
  { id: 1, name: '全包线过渡', desc: '悬停 ↔ 巡航 ↔ 滑翔 + ΔΦ 扫频' },
  { id: 2, name: '3D 敏捷 8 字', desc: '三维李萨如轨迹 + 协调压坡度' },
  { id: 3, name: '失速与容错', desc: '大攻角失速改出 + 单舵机降效' },
];

const WING_LABELS = ['FL 前左', 'FR 前右', 'HL 后左', 'HR 后右'];

/** Mode-contextual Left Command Dock: only 2 clean tabs (操控 | 环境) with zero duplicated controls. */
export class LeftDock {
  private el: HTMLElement;
  private store: ConsoleStore;
  private client: SimClient;
  private sound: SoundEngine;
  private rcCockpit: RCCockpit;
  private cb: LeftDockCallbacks;

  // Last remembered fault wing selector (UI selection before applying or reflecting backend)
  private selectedFaultWing = -1;
  private lastWpSignature = '';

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
    return this.el.querySelector(sel) as T;
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="dock-tabs">
        <button class="dock-tab active" data-ltab="control">操控</button>
        <button class="dock-tab" data-ltab="environment">环境与故障</button>
      </div>

      <div class="dock-scroll">
        <!-- TAB 1: MODE-CONTEXTUAL CONTROL -->
        <div class="dock-pane active" id="lp-control">

          <!-- A. AUTONOMOUS MODE (Residual RL / Classical) -->
          <div class="mode-section" data-for-mode="autonomous">
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">控制律与残差融合</span>
                <span class="sec-meta" id="ld-policy-tag">GRU-H20</span>
              </div>
              <div class="seg-2" id="ld-auto-ctrl">
                <button class="seg-opt active" data-ac="residual_rl">残差 RL</button>
                <button class="seg-opt" data-ac="classical">经典底座</button>
              </div>
              <div class="ctrl-row" style="margin-top:12px">
                <div class="ctrl-hdr">
                  <span>安全融合增益 α_RL</span>
                  <span class="mono-val" id="ld-alpha-val">1.00</span>
                </div>
                <input class="flat-range" type="range" id="ld-alpha-sl" min="0" max="1" step="0.05" value="1" />
                <div class="chip-row" id="ld-alpha-chips">
                  <button class="mini-chip" data-a="0">0.0 经典</button>
                  <button class="mini-chip" data-a="0.5">0.5 混合</button>
                  <button class="mini-chip active" data-a="1">1.0 全RL</button>
                </div>
              </div>
              <div class="inline-meter" style="margin-top:10px">
                <div class="ctrl-hdr">
                  <span>动态底座门控 g_eff</span>
                  <span class="mono-val" id="ld-gate-val">1.00</span>
                </div>
                <div class="meter-track"><div class="meter-fill accent" id="ld-gate-bar" style="width:100%"></div></div>
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">飞行基准任务</span>
                <span class="sec-meta">4 TASKS</span>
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
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">复位与起飞</span></div>
              <div class="btn-row-3">
                <button class="action-btn" id="ld-reset-air">空中复位</button>
                <button class="action-btn" id="ld-reset-gnd">地面起飞</button>
                <button class="action-btn" id="ld-clear-trail">清空轨迹</button>
              </div>
            </section>
          </div>

          <!-- B. RC TELEOPERATION MODE -->
          <div class="mode-section" data-for-mode="rc" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">8 通道 RC 飞手面板</span>
                <span class="sec-meta" id="ld-rc-gp">键盘 / 触控</span>
              </div>
              <div class="kv-strip">
                <div class="kv-item"><span>信号源</span><strong id="ld-rc-src">VIRTUAL</strong></div>
                <div class="kv-item"><span>RSSI</span><strong id="ld-rc-rssi">100%</strong></div>
                <div class="kv-item"><span>当前 α</span><strong id="ld-rc-aeff">1.00</strong></div>
              </div>
              <button class="action-btn full" id="ld-toggle-sticks" style="margin-top:8px">隐藏虚拟双摇杆</button>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">CH5 飞行模式</span><span class="sec-meta">3-POS</span></div>
              <div class="seg-3" id="ld-rc-submode">
                <button class="seg-opt active" data-rcm="pos_hold">POS-HOLD</button>
                <button class="seg-opt" data-rcm="stabilize">STABILIZE</button>
                <button class="seg-opt" data-rcm="glide">GLIDE</button>
              </div>

              <div class="sec-hdr" style="margin-top:12px"><span class="sec-title">CH6 残差增益档位</span><span class="sec-meta">FALLBACK</span></div>
              <div class="seg-3" id="ld-rc-alpha">
                <button class="seg-opt" data-rca="0">0.0 经典</button>
                <button class="seg-opt" data-rca="0.5">0.5 混合</button>
                <button class="seg-opt active" data-rca="1">1.0 全RL</button>
              </div>

              <div class="sec-hdr" style="margin-top:12px"><span class="sec-title">CH8 安全状态</span><span class="sec-meta">SAFETY</span></div>
              <div class="seg-3" id="ld-rc-arm">
                <button class="seg-opt danger-opt" data-arm="kill">KILL 停机</button>
                <button class="seg-opt active" data-arm="armed">ARMED</button>
                <button class="seg-opt" data-arm="rth">RTH 返航</button>
              </div>

              <div class="ctrl-row" style="margin-top:12px">
                <div class="ctrl-hdr">
                  <span>CH7 手动相位旋钮 ΔΦ</span>
                  <span class="mono-val" id="ld-rc-dphi-val">90°</span>
                </div>
                <input class="flat-range" type="range" id="ld-rc-dphi" min="0" max="180" step="5" value="90" />
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">链路保护与按键</span></div>
              <div class="btn-row-2">
                <button class="action-btn danger" id="ld-fs-toggle">模拟 RC 失控</button>
                <button class="action-btn" id="ld-rc-reset">空中复位</button>
              </div>
              <p class="hint-text">Mode-2 键盘：<b>W/S</b> 前后 · <b>A/D</b> 左右 · <b>Q/E</b> 偏航 · <b>R/F</b> 升降；直插手柄自动接管。</p>
            </section>
          </div>

          <!-- C. WAYPOINT MISSION MODE -->
          <div class="mode-section" data-for-mode="waypoint" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">3D 航点指派</span>
                <span class="sec-meta" id="ld-wp-dist">0.0 m</span>
              </div>
              <div class="kv-strip">
                <div class="kv-item"><span>目标 X</span><strong id="ld-wp-x">0.0</strong></div>
                <div class="kv-item"><span>目标 Y</span><strong id="ld-wp-y">2.2</strong></div>
                <div class="kv-item"><span>目标 Z</span><strong id="ld-wp-z">4.0</strong></div>
              </div>
              <div class="ctrl-row" style="margin-top:10px">
                <div class="ctrl-hdr">
                  <span>点击新增航点高度 Y</span>
                  <span class="mono-val" id="ld-wp-alt-val">2.2 m</span>
                </div>
                <input class="flat-range" type="range" id="ld-wp-alt" min="0.8" max="6.0" step="0.2" value="2.2" />
              </div>
              <div class="ctrl-row" style="margin-top:10px">
                <div class="ctrl-hdr">
                  <span>跟踪策略融合 α_RL</span>
                  <span class="mono-val" id="ld-wp-alpha-val">1.00</span>
                </div>
                <input class="flat-range" type="range" id="ld-wp-alpha" min="0" max="1" step="0.05" value="1" />
              </div>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">巡航航点队列</span>
                <span class="sec-meta" id="ld-wp-count">4 PTS</span>
              </div>
              <div class="wp-list" id="ld-wp-list"></div>
              <div class="btn-row-3" style="margin-top:8px">
                <button class="action-btn accent" id="ld-wp-patrol">开始巡航</button>
                <button class="action-btn" id="ld-wp-default">默认航线</button>
                <button class="action-btn" id="ld-wp-clear">清空</button>
              </div>
              <p class="hint-text">按住 <b>Shift + 点击 3D 地面</b> 或 <b>点击右上角雷达</b> 直飞；雷达按住 Shift 可追加队列。</p>
            </section>
          </div>

          <!-- D. WIND TUNNEL BENCH MODE -->
          <div class="mode-section" data-for-mode="manual" hidden>
            <section class="panel-sec">
              <div class="sec-hdr">
                <span class="sec-title">台架工况预设</span>
                <span class="sec-meta" id="ld-wt-rig-tag">系留天平</span>
              </div>
              <div class="btn-row-3" id="ld-wt-presets">
                <button class="action-btn" data-preset="cruise">巡航基准</button>
                <button class="action-btn danger" data-preset="stall">大攻角失速</button>
                <button class="action-btn" data-preset="glide">零频滑翔</button>
              </div>
              <label class="switch-row" style="margin-top:8px">
                <span>固定在六维测力天平上 (Tethered)</span>
                <input type="checkbox" id="ld-wt-tether" checked />
              </label>
            </section>

            <section class="panel-sec">
              <div class="sec-hdr"><span class="sec-title">主气动与姿态参数</span></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>基准扑频 f</span><span class="mono-val" id="wt-v-freq">11.5 Hz</span></div><input class="flat-range" type="range" id="wt-freq" min="0" max="16.5" step="0.25" value="11.5" /></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>前后翼相移 ΔΦ</span><span class="mono-val" id="wt-v-dphi">90°</span></div><input class="flat-range" type="range" id="wt-dphi" min="0" max="180" step="5" value="90" /></div>
              <div class="ctrl-row"><div class="ctrl-hdr"><span>来流空速 U∞</span><span class="mono-val" id="wt-v-air">5.5 m/s</span></div><input class="flat-range" type="range" id="wt-air" min="0" max="11" step="0.2" value="5.5" /></div>
              <div class="ctrl-row">
                <div class="ctrl-hdr"><span>机身迎角 / 滚转</span><span class="mono-val" id="wt-v-att">+6° / 0°</span></div>
                <div class="dual-range">
                  <input class="flat-range" type="range" id="wt-pitch" min="-15" max="42" step="1" value="6" />
                  <input class="flat-range" type="range" id="wt-roll" min="-30" max="30" step="1" value="0" />
                </div>
              </div>
              <details class="sub-disclosure">
                <summary>四翼变距角与尾腹微调 (6-DoF)</summary>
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
              <div class="sec-hdr"><span class="sec-title">六维天平实测 (体坐标系)</span></div>
              <div class="data-table">
                <div class="dt-row"><span>合外力 F (x, y, z)</span><strong class="mono-val" id="wt-bal-f">0.00 / 1.96 / 0.00 N</strong></div>
                <div class="dt-row"><span>合力矩 M (x, y, z)</span><strong class="mono-val" id="wt-bal-m">0.000 / 0.000 / 0.000 N·m</strong></div>
              </div>
            </section>
          </div>
        </div>

        <!-- TAB 2: ENVIRONMENT, DISTURBANCES & FAULTS -->
        <div class="dock-pane" id="lp-environment">
          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">大气风场与扰动</span>
              <span class="sec-meta" id="env-wind-mode">任务默认</span>
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>Dryden 湍流强度 σ</span><span class="mono-val" id="env-v-turb">0.85 m/s</span></div>
              <input class="flat-range" type="range" id="env-turb" min="0" max="2.0" step="0.05" value="0.85" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-hdr"><span>常值风 Wx (侧) / Wz (迎)</span><span class="mono-val" id="env-v-wbase">+0.8 / 0.0 m/s</span></div>
              <div class="dual-range">
                <input class="flat-range" type="range" id="env-wx" min="-3.5" max="3.5" step="0.1" value="0.8" />
                <input class="flat-range" type="range" id="env-wz" min="-3.5" max="3.5" step="0.1" value="0" />
              </div>
            </div>
            <div class="btn-row-3" style="margin-top:8px">
              <button class="action-btn danger" id="env-gust">注入阵风</button>
              <button class="action-btn danger" id="env-stall">注入失速</button>
              <button class="action-btn" id="env-wind-rst">默认风场</button>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">单舵机降效故障注入</span>
              <span class="sec-meta" id="env-fault-tag">全部正常</span>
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
              <div class="ctrl-hdr"><span>目标健康度</span><span class="mono-val" id="env-v-fhealth">30%</span></div>
              <input class="flat-range" type="range" id="env-fhealth" min="0" max="80" step="5" value="30" />
            </div>
            <button class="action-btn full" id="env-fault-clear" style="margin-top:8px">恢复全部四翼健康 (100%)</button>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr"><span class="sec-title">耦合动力学开关</span><span class="sec-meta">500 Hz</span></div>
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
    // Mark all range inputs drag-aware
    this.el.querySelectorAll<HTMLInputElement>('input[type="range"]').forEach(markDragAwareRange);

    // Dock tabs
    this.el.querySelectorAll<HTMLButtonElement>('.dock-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.store.setUi({ leftTab: btn.dataset.ltab as LeftDockTab });
        this.sound.click();
      });
    });

    // Autonomous controller toggle (RL vs Classical)
    this.el.querySelectorAll<HTMLButtonElement>('#ld-auto-ctrl .seg-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        const ac = btn.dataset.ac as 'residual_rl' | 'classical';
        this.client.setMode(ac, true);
        this.sound.click(true);
      });
    });

    // Autonomous alpha slider + quick chips
    const alphaSl = this.q<HTMLInputElement>('#ld-alpha-sl');
    alphaSl.addEventListener('input', () => {
      const v = Number(alphaSl.value);
      this.q('#ld-alpha-val').textContent = v.toFixed(2);
      this.client.setAlphaRl(v);
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-alpha-chips .mini-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        const v = Number(btn.dataset.a);
        this.client.setAlphaRl(v);
        if (v > 0 && this.store.activeFrame?.control_mode === 'classical') {
          this.client.setMode('residual_rl', true);
        }
        this.sound.click();
      });
    });

    // 4 Benchmark tasks
    this.el.querySelectorAll<HTMLButtonElement>('#ld-task-list .task-item').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tid = Number(btn.dataset.task);
        this.cb.onClearTrails();
        const mode = this.store.activeFrame?.control_mode;
        if (mode !== 'classical' && mode !== 'residual_rl') {
          this.client.setMode('residual_rl', true);
        }
        this.client.reset(tid, false);
        this.cb.onResetComplete();
        this.sound.click(true);
      });
    });

    // Reset & clear buttons
    this.q('#ld-reset-air').addEventListener('click', () => {
      this.cb.onClearTrails();
      this.client.reset(undefined, false);
      this.cb.onResetComplete();
      this.sound.click(true);
    });
    this.q('#ld-reset-gnd').addEventListener('click', () => {
      this.cb.onClearTrails();
      this.client.reset(undefined, true);
      this.cb.onResetComplete();
      this.sound.click(true);
    });
    this.q('#ld-clear-trail').addEventListener('click', () => {
      this.cb.onClearTrails();
      this.sound.click();
    });

    // RC Controls
    this.q('#ld-toggle-sticks').addEventListener('click', () => {
      this.store.setUi({ showRcOverlay: !this.store.showRcOverlay });
      this.sound.click();
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-submode .seg-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rcCockpit.setFlightMode(btn.dataset.rcm as RCFlightSubMode);
        this.sound.click();
      });
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-alpha .seg-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rcCockpit.setAlphaSwitch(Number(btn.dataset.rca));
        this.sound.click();
      });
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-arm .seg-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rcCockpit.setArmState(btn.dataset.arm as RCArmState);
        this.sound.click(true);
      });
    });
    const rcDphi = this.q<HTMLInputElement>('#ld-rc-dphi');
    rcDphi.addEventListener('input', () => {
      const deg = Number(rcDphi.value);
      this.q('#ld-rc-dphi-val').textContent = `${Math.round(deg)}°`;
      this.rcCockpit.setDphiDeg(deg);
    });
    this.q('#ld-fs-toggle').addEventListener('click', () => {
      const cur = Boolean(this.store.activeFrame?.rc?.failsafe);
      this.client.setFailsafe(!cur);
      if (!cur) this.sound.alertBeep(true);
      else this.sound.click(true);
    });
    this.q('#ld-rc-reset').addEventListener('click', () => {
      this.cb.onClearTrails();
      this.client.reset(undefined, false);
      this.cb.onResetComplete();
      this.sound.click(true);
    });

    // Waypoint controls
    const wpAlt = this.q<HTMLInputElement>('#ld-wp-alt');
    wpAlt.addEventListener('input', () => {
      const alt = Number(wpAlt.value);
      this.store.setUi({ waypointAltM: alt });
    });
    const wpAlpha = this.q<HTMLInputElement>('#ld-wp-alpha');
    wpAlpha.addEventListener('input', () => {
      const v = Number(wpAlpha.value);
      this.q('#ld-wp-alpha-val').textContent = v.toFixed(2);
      this.client.setAlphaRl(v);
    });
    this.q('#ld-wp-patrol').addEventListener('click', () => {
      const active = Boolean(this.store.activeFrame?.session?.waypoint_patrol);
      this.client.setPatrol(!active);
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

    // Wind tunnel presets & tether
    this.el.querySelectorAll<HTMLButtonElement>('#ld-wt-presets button').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.client.setManualPreset(btn.dataset.preset as ManualPreset);
        this.sound.click(true);
      });
    });
    const wtTether = this.q<HTMLInputElement>('#ld-wt-tether');
    wtTether.addEventListener('change', () => {
      this.client.setParams({ free_flight: !wtTether.checked });
      this.sound.click();
    });

    // Wind tunnel 11 sliders (strictly only active while visible in manual mode)
    const wtMap: [string, keyof ManualCmd][] = [
      ['#wt-freq', 'freq'],
      ['#wt-dphi', 'dphi_deg'],
      ['#wt-air', 'airspeed'],
      ['#wt-pitch', 'body_pitch_deg'],
      ['#wt-roll', 'body_roll_deg'],
      ['#wt-fl', 'theta_FL_deg'],
      ['#wt-fr', 'theta_FR_deg'],
      ['#wt-hl', 'theta_HL_deg'],
      ['#wt-hr', 'theta_HR_deg'],
      ['#wt-abdp', 'abd_pitch_deg'],
      ['#wt-abdy', 'abd_yaw_deg'],
    ];
    for (const [sel, key] of wtMap) {
      const inp = this.q<HTMLInputElement>(sel);
      inp.addEventListener('input', () => {
        this.client.setManual({ [key]: Number(inp.value) });
      });
    }

    // Environment tab controls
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
    this.q('#env-gust').addEventListener('click', () => { this.client.triggerGust(); this.sound.click(true); });
    this.q('#env-stall').addEventListener('click', () => { this.client.triggerStall(); this.sound.click(true); });
    this.q('#env-wind-rst').addEventListener('click', () => { this.client.resetWind(); this.sound.click(); });

    // Fault injection
    const fHealth = this.q<HTMLInputElement>('#env-fhealth');
    fHealth.addEventListener('input', () => {
      const pct = Number(fHealth.value);
      this.q('#env-v-fhealth').textContent = `${pct}%`;
      if (this.selectedFaultWing >= 0) {
        this.client.setFault(this.selectedFaultWing, pct / 100, 8.0);
      }
    });
    this.el.querySelectorAll<HTMLButtonElement>('#env-fault-wings .wing-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.selectedFaultWing = Number(btn.dataset.fw);
        const pct = Number(fHealth.value);
        this.client.setFault(this.selectedFaultWing, pct / 100, 8.0);
        this.sound.click(true);
      });
    });
    this.q('#env-fault-clear').addEventListener('click', () => {
      this.selectedFaultWing = -1;
      this.client.setFault(-1, 1.0, 0.0);
      this.sound.click();
    });

    // Physics switches
    const phyBindings: [string, string][] = [
      ['#phy-recoil', 'inertial_recoil'],
      ['#phy-ge', 'ground_effect'],
      ['#phy-shear', 'boundary_shear'],
      ['#phy-thermal', 'thermal'],
      ['#phy-noise', 'sensor_noise'],
    ];
    for (const [sel, key] of phyBindings) {
      const chk = this.q<HTMLInputElement>(sel);
      chk.addEventListener('change', () => {
        this.client.setPhysics({ [key]: chk.checked });
        this.sound.click();
      });
    }
  }

  public sync(): void {
    // 1) Left dock tab state
    this.el.querySelectorAll<HTMLButtonElement>('.dock-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.ltab === this.store.leftTab);
    });
    this.q('#lp-control').classList.toggle('active', this.store.leftTab === 'control');
    this.q('#lp-environment').classList.toggle('active', this.store.leftTab === 'environment');

    // 2) Show only the active primary mode's control section
    const pm = this.store.primaryMode;
    this.el.querySelectorAll<HTMLElement>('.mode-section').forEach((sec) => {
      sec.hidden = sec.dataset.forMode !== pm;
    });

    const f = this.store.activeFrame;
    if (!f) return;
    const sess = f.session;

    // --- Autonomous sync ---
    const isClassical = f.control_mode === 'classical';
    this.q('#ld-policy-tag').textContent = f.policy_loaded
      ? `${(f.rma?.encoder || 'gru').toUpperCase()}-H${f.rma?.history_len ?? 20}`
      : '底座模式';
    this.el.querySelectorAll<HTMLButtonElement>('#ld-auto-ctrl .seg-opt').forEach((b) => {
      b.classList.toggle('active', b.dataset.ac === (isClassical ? 'classical' : 'residual_rl'));
    });

    const alphaSet = sess?.alpha_rl_setting ?? f.alpha_rl;
    syncRangeValue(this.q<HTMLInputElement>('#ld-alpha-sl'), alphaSet);
    this.q('#ld-alpha-val').textContent = isClassical ? '0.00 (已旁路)' : alphaSet.toFixed(2);
    this.el.querySelectorAll<HTMLButtonElement>('#ld-alpha-chips .mini-chip').forEach((b) => {
      b.classList.toggle('active', !isClassical && Math.abs(Number(b.dataset.a) - alphaSet) < 0.03);
    });

    const gate = sess?.base_gate ?? 1.0;
    this.q('#ld-gate-val').textContent = gate.toFixed(2);
    this.q('#ld-gate-bar').style.width = `${Math.round(gate * 100)}%`;

    this.el.querySelectorAll<HTMLButtonElement>('#ld-task-list .task-item').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.task) === f.task_id);
    });

    // --- RC sync ---
    this.q('#ld-rc-gp').textContent = this.store.gamepadName
      ? `手柄: ${this.store.gamepadName.slice(0, 14)}`
      : '键盘 / 触控';
    this.q('#ld-rc-src').textContent = f.rc.source.toUpperCase();
    this.q('#ld-rc-rssi').textContent = `${f.rc.rssi_pct}%`;
    this.q('#ld-rc-aeff').textContent = f.alpha_rl.toFixed(2);
    this.q('#ld-toggle-sticks').textContent = this.store.showRcOverlay ? '隐藏虚拟双摇杆' : '显示虚拟双摇杆';

    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-submode .seg-opt').forEach((b) => {
      b.classList.toggle('active', b.dataset.rcm === f.rc.submode);
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-alpha .seg-opt').forEach((b) => {
      b.classList.toggle('active', Math.abs(Number(b.dataset.rca) - f.rc.alpha_switch) < 0.05);
    });
    this.el.querySelectorAll<HTMLButtonElement>('#ld-rc-arm .seg-opt').forEach((b) => {
      b.classList.toggle('active', b.dataset.arm === f.rc.arm_state);
    });
    syncRangeValue(this.q<HTMLInputElement>('#ld-rc-dphi'), Math.round(f.rc.dphi_knob_deg));
    this.q('#ld-rc-dphi-val').textContent = `${Math.round(f.rc.dphi_knob_deg)}°`;
    const fsBtn = this.q<HTMLButtonElement>('#ld-fs-toggle');
    fsBtn.textContent = f.rc.failsafe ? '恢复 RC 链路' : '模拟 RC 失控';
    fsBtn.classList.toggle('active', f.rc.failsafe);

    // --- Waypoint sync ---
    const awp = sess?.active_waypoint ?? f.target_pos;
    const dist = Math.hypot(awp[0] - f.pos[0], awp[1] - f.pos[1], awp[2] - f.pos[2]);
    this.q('#ld-wp-dist').textContent = `距目标 ${dist.toFixed(2)} m`;
    this.q('#ld-wp-x').textContent = awp[0].toFixed(1);
    this.q('#ld-wp-y').textContent = awp[1].toFixed(1);
    this.q('#ld-wp-z').textContent = awp[2].toFixed(1);
    syncRangeValue(this.q<HTMLInputElement>('#ld-wp-alt'), this.store.waypointAltM);
    this.q('#ld-wp-alt-val').textContent = `${this.store.waypointAltM.toFixed(1)} m`;
    syncRangeValue(this.q<HTMLInputElement>('#ld-wp-alpha'), alphaSet);
    this.q('#ld-wp-alpha-val').textContent = alphaSet.toFixed(2);

    const wps = sess?.waypoints ?? [];
    this.q('#ld-wp-count').textContent = `${wps.length} 航点`;
    const patrolBtn = this.q<HTMLButtonElement>('#ld-wp-patrol');
    patrolBtn.textContent = sess?.waypoint_patrol ? '停止巡航' : '开始巡航';
    patrolBtn.classList.toggle('active', Boolean(sess?.waypoint_patrol));

    const wpSig = `${sess?.waypoint_patrol ? 1 : 0}:${sess?.waypoint_idx ?? 0}:${JSON.stringify(wps)}`;
    if (wpSig !== this.lastWpSignature) {
      this.lastWpSignature = wpSig;
      const listEl = this.q('#ld-wp-list');
      if (wps.length === 0) {
        listEl.innerHTML = '<div class="empty-note">队列为空，Shift+点击地面或点击雷达添加航点</div>';
      } else {
        listEl.innerHTML = wps.map((w, i) => {
          const isCur = Boolean(sess?.waypoint_patrol) && (sess.waypoint_idx % wps.length) === i;
          return `<div class="wp-row${isCur ? ' active' : ''}"><span>WP${i + 1}</span><code>${w[0].toFixed(1)}, ${w[1].toFixed(1)}, ${w[2].toFixed(1)} m</code></div>`;
        }).join('');
      }
    }

    // --- Wind tunnel sync (bidirectional from backend session.manual!) ---
    if (sess?.manual) {
      const m = sess.manual;
      syncRangeValue(this.q<HTMLInputElement>('#wt-freq'), m.freq);
      syncRangeValue(this.q<HTMLInputElement>('#wt-dphi'), m.dphi_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-air'), m.airspeed);
      syncRangeValue(this.q<HTMLInputElement>('#wt-pitch'), m.body_pitch_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-roll'), m.body_roll_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-fl'), m.theta_FL_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-fr'), m.theta_FR_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-hl'), m.theta_HL_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-hr'), m.theta_HR_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-abdp'), m.abd_pitch_deg);
      syncRangeValue(this.q<HTMLInputElement>('#wt-abdy'), m.abd_yaw_deg);

      this.q('#wt-v-freq').textContent = `${m.freq.toFixed(2)} Hz`;
      this.q('#wt-v-dphi').textContent = `${Math.round(m.dphi_deg)}°`;
      this.q('#wt-v-air').textContent = `${m.airspeed.toFixed(1)} m/s`;
      this.q('#wt-v-att').textContent = `${fmtSigned(m.body_pitch_deg, 0)}° / ${fmtSigned(m.body_roll_deg, 0)}°`;
      this.q('#wt-v-fore').textContent = `${fmtSigned(m.theta_FL_deg, 0)}° / ${fmtSigned(m.theta_FR_deg, 0)}°`;
      this.q('#wt-v-hind').textContent = `${fmtSigned(m.theta_HL_deg, 0)}° / ${fmtSigned(m.theta_HR_deg, 0)}°`;
      this.q('#wt-v-abd').textContent = `${fmtSigned(m.abd_pitch_deg, 0)}° / ${fmtSigned(m.abd_yaw_deg, 0)}°`;
    }
    this.q<HTMLInputElement>('#ld-wt-tether').checked = !f.free_flight;
    this.q('#ld-wt-rig-tag').textContent = f.free_flight ? '自由释放' : '系留天平';
    const bf = f.physics.balance_force_N;
    const bm = f.physics.balance_torque_Nm;
    this.q('#wt-bal-f').textContent = `${bf[0].toFixed(2)} / ${bf[1].toFixed(2)} / ${bf[2].toFixed(2)} N`;
    this.q('#wt-bal-m').textContent = `${bm[0].toFixed(3)} / ${bm[1].toFixed(3)} / ${bm[2].toFixed(3)} N·m`;

    // --- Environment & Faults sync ---
    if (sess) {
      this.q('#env-wind-mode').textContent = sess.wind_user_override ? '手动覆盖' : '任务默认';
      this.q('#env-wind-mode').classList.toggle('accent-text', sess.wind_user_override);
      syncRangeValue(this.q<HTMLInputElement>('#env-turb'), sess.turb_sigma);
      syncRangeValue(this.q<HTMLInputElement>('#env-wx'), sess.wind_base[0]);
      syncRangeValue(this.q<HTMLInputElement>('#env-wz'), sess.wind_base[2]);
      this.q('#env-v-turb').textContent = `${sess.turb_sigma.toFixed(2)} m/s`;
      this.q('#env-v-wbase').textContent = `${fmtSigned(sess.wind_base[0], 1)} / ${fmtSigned(sess.wind_base[2], 1)} m/s`;

      this.selectedFaultWing = sess.fault_wing;
      if (sess.fault_wing >= 0) {
        syncRangeValue(this.q<HTMLInputElement>('#env-fhealth'), Math.round(sess.fault_health * 100));
        this.q('#env-v-fhealth').textContent = `${Math.round(sess.fault_health * 100)}%`;
      }
    }

    const minH = Math.min(...f.servo_health);
    this.q('#env-fault-tag').textContent = minH < 0.95 ? `降效 (${Math.round(minH * 100)}%)` : '全部正常';
    this.q('#env-fault-tag').classList.toggle('danger-text', minH < 0.95);
    this.el.querySelectorAll<HTMLButtonElement>('#env-fault-wings .wing-btn').forEach((b) => {
      const wi = Number(b.dataset.fw);
      const hPct = Math.round((f.servo_health[wi] ?? 1) * 100);
      this.q(`#env-wh-${wi}`).textContent = `${hPct}%`;
      b.classList.toggle('degraded', hPct < 95);
      b.classList.toggle('active', wi === this.selectedFaultWing);
    });

    // Physics switches synced from backend
    this.q<HTMLInputElement>('#phy-recoil').checked = f.physics.inertial_recoil_on;
    this.q<HTMLInputElement>('#phy-ge').checked = f.physics.ground_effect_on;
    this.q<HTMLInputElement>('#phy-shear').checked = f.physics.boundary_shear_on;
    this.q<HTMLInputElement>('#phy-thermal').checked = f.physics.thermal_on;
    this.q<HTMLInputElement>('#phy-noise').checked = f.sensors.noise_on;

    // Suppress unused helper lint if needed
    void escHtml;
  }
}
