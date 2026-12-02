import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type { RightDockTab, SimFrame } from '../types';
import { ScopesRenderer, type ScopeVisibility } from './Scopes';
import { downloadBlob, escHtml, fmtSigned, markDragAwareRange, setClass, setText, updateRangeFill } from './dom';

export interface RightDockCallbacks {
  onSaveGhost: () => void;
  onClearGhost: () => void;
  onReplayExit: () => void;
}

const RC_SRC_ZH: Record<string, string> = {
  virtual: '虚拟摇杆',
  keyboard: '键盘',
  gamepad: '手柄',
  sbus: 'SBUS 硬件',
  crsf: 'CRSF 硬件',
  hil: 'HIL 硬件',
};

const EXP_TASK_ZH: Record<string, string> = {
  'Hover+Gust': 'T0 悬停抗风',
  'Envelope+dPhi': 'T1 包线相移',
  'AgileTraj': 'T2 敏捷 8 字',
  'Stall+Fault': 'T3 失速容错',
};

/**
 * Clean 3-tab Right Analysis Dock with cached DOM refs, strict visibility gating,
 * O(1) recorder telemetry, and fixed experiment benchmark table rendering.
 */
export class RightDock {
  private el: HTMLElement;
  private store: ConsoleStore;
  private client: SimClient;
  private sound: SoundEngine;
  private cb: RightDockCallbacks;
  public scopes!: ScopesRenderer;

  private lastExpRendered = false;
  private lastGhostRefreshN = -1;
  private lastStyleVal = new WeakMap<HTMLElement, string>();

  private setTransform(el: HTMLElement, val: string): void {
    if (this.lastStyleVal.get(el) !== val) {
      this.lastStyleVal.set(el, val);
      el.style.transform = val;
    }
  }

  private setLeft(el: HTMLElement, val: string): void {
    if (this.lastStyleVal.get(el) !== val) {
      this.lastStyleVal.set(el, val);
      el.style.left = val;
    }
  }

  // Cached DOM references (zero per-frame querySelector overhead)
  private tabBtns!: NodeListOf<HTMLButtonElement>;
  private paneTel!: HTMLElement;
  private paneAir!: HTMLElement;
  private paneLab!: HTMLElement;

  // Tab 1 refs
  private kpiErr!: HTMLElement;
  private kpiAir!: HTMLElement;
  private kpiFdphi!: HTMLElement;
  private kpiDphiU!: HTMLElement;
  private kpiAtt!: HTMLElement;
  private kpiAoaU!: HTMLElement;
  private kpiPwr!: HTMLElement;
  private kpiLw!: HTMLElement;
  private rdWingDphi!: HTMLElement;
  private wingCells: { cell: HTMLElement; th: HTMLElement; bm: HTMLElement; hp: HTMLElement; st: HTMLElement; hb: HTMLElement }[] = [];
  private rcBusSec!: HTMLElement;
  private rcBusTag!: HTMLElement;
  private rdLiftVal!: HTMLElement;
  private rdLf!: HTMLElement;
  private rdLh!: HTMLElement;
  private rdRec!: HTMLElement;
  private rdSt!: HTMLElement;
  private rdAlphaTag!: HTMLElement;
  private resDrawer!: HTMLDetailsElement;
  private rmaDrawer!: HTMLDetailsElement;
  private rmaBrief!: HTMLElement;
  private rmaWxE!: HTMLElement;
  private rmaWxT!: HTMLElement;
  private rmaWzE!: HTMLElement;
  private rmaWzT!: HTMLElement;
  private rmaTwE!: HTMLElement;
  private rmaTwT!: HTMLElement;
  private rmaWings: { txt: HTMLElement; bar: HTMLElement; mk: HTMLElement }[] = [];

  // Tab 2 refs
  private rdBattInf!: HTMLInputElement;
  private battInfGuardUntil = 0;
  private afSoc!: HTMLElement;
  private afSocBar!: HTMLElement;
  private afVolt!: HTMLElement;
  private afCurr!: HTMLElement;
  private afTemp!: HTMLElement;
  private afEnd!: HTMLElement;
  private afLoadPct!: HTMLElement;
  private afLoadBar!: HTMLElement;
  private afBf!: HTMLElement;
  private afBh!: HTMLElement;
  private afFlex!: HTMLElement;
  private afHealth!: HTMLElement;
  private afImuTag!: HTMLElement;
  private imuGRaw!: HTMLElement;
  private imuGFlt!: HTMLElement;
  private imuGObs!: HTMLElement;
  private imuARaw!: HTMLElement;
  private imuAFlt!: HTMLElement;

  // Tab 3 refs
  private labRecCount!: HTMLElement;
  private labRecToggle!: HTMLButtonElement;
  private labReplayPlay!: HTMLButtonElement;
  private labReplayExit!: HTMLButtonElement;
  private labReplaySl!: HTMLInputElement;
  private labReplayLbl!: HTMLElement;
  private labRecSummary!: HTMLElement;
  private labExpCsv!: HTMLButtonElement;
  private labExpJson!: HTMLButtonElement;
  private labGhostBox!: HTMLElement;
  private labGhostTag!: HTMLElement;
  private labExpBox!: HTMLElement;

  constructor(
    container: HTMLElement,
    store: ConsoleStore,
    client: SimClient,
    sound: SoundEngine,
    cb: RightDockCallbacks,
  ) {
    this.el = container;
    this.store = store;
    this.client = client;
    this.sound = sound;
    this.cb = cb;
    this.render();
    this.scopes = new ScopesRenderer(
      this.q<HTMLCanvasElement>('#sc-force-cv'),
      this.q<HTMLCanvasElement>('#sc-res-cv'),
      this.q<HTMLCanvasElement>('#sc-rc-cv'),
      this.q<HTMLCanvasElement>('#sc-uvlm-cv'),
    );
    this.bind();
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    return this.el.querySelector(sel) as T;
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="dock-tabs">
        <button class="dock-tab active" data-rtab="telemetry">飞行遥测</button>
        <button class="dock-tab" data-rtab="airframe">机体系统</button>
        <button class="dock-tab" data-rtab="lab">实验与回放</button>
      </div>

      <div class="dock-scroll">
        <!-- TAB 1: FLIGHT TELEMETRY & RL DIAGNOSTICS -->
        <div class="dock-pane active" id="rp-telemetry">
          <section class="panel-sec">
            <div class="kpi-grid kpi-6 oled-cavity">
              <div class="kpi-item">
                <span class="kpi-label">位置误差</span>
                <div class="kpi-num"><strong id="kpi-err">0.00</strong><small>m</small></div>
              </div>
              <div class="kpi-item">
                <span class="kpi-label">相对空速</span>
                <div class="kpi-num"><strong id="kpi-air">0.0</strong><small>m/s</small></div>
              </div>
              <div class="kpi-item">
                <span class="kpi-label">扑频 / 相移</span>
                <div class="kpi-num"><strong id="kpi-fdphi">12.0</strong><small id="kpi-dphi-u">Hz · 90°</small></div>
              </div>
              <div class="kpi-item">
                <span class="kpi-label">姿态 / 攻角</span>
                <div class="kpi-num"><strong id="kpi-att">0°/0°</strong><small id="kpi-aoa-u">α 0°</small></div>
              </div>
              <div class="kpi-item">
                <span class="kpi-label">气动功率</span>
                <div class="kpi-num"><strong id="kpi-pwr">0.0</strong><small>W</small></div>
              </div>
              <div class="kpi-item">
                <span class="kpi-label">升重比 L/W</span>
                <div class="kpi-num"><strong id="kpi-lw">1.00</strong><small>×mg</small></div>
              </div>
            </div>
          </section>

          <!-- Real-Time 4-Wing Aerodynamic & Servo Topology Card -->
          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">四翼实时变距与舵机态势</span>
              <span class="sec-meta" id="rd-wing-dphi">尾腹 0° / 0°</span>
            </div>
            <div class="wing-topo oled-cavity">
              ${[
                { idx: 0, code: 'FL', name: '前左' },
                { idx: 1, code: 'FR', name: '前右' },
                { idx: 2, code: 'HL', name: '后左' },
                { idx: 3, code: 'HR', name: '后右' },
              ].map((w) => `
                <div class="wing-cell" id="rd-wc-${w.idx}">
                  <div class="wc-top">
                    <span class="wc-code">${w.code} <em>${w.name}</em><span class="wc-stall-tag" id="rd-wst-${w.idx}" hidden>失速</span></span>
                    <strong class="wc-theta" id="rd-wth-${w.idx}">+0.0°</strong>
                  </div>
                  <div class="meter-track thin"><div class="meter-fill scale-bar ok" id="rd-whb-${w.idx}" style="transform:scaleX(1)"></div></div>
                  <div class="wc-bot">
                    <span id="rd-wbm-${w.idx}">0.00 N·m</span>
                    <b id="rd-whp-${w.idx}">100%</b>
                  </div>
                </div>
              `).join('')}
            </div>
          </section>

          <section class="panel-sec" id="rd-rc-bus-sec" hidden>
            <div class="sec-hdr">
              <span class="sec-title">8 通道 RC PWM 总线</span>
              <span class="sec-meta" id="rd-rc-bus-tag">虚拟摇杆 · 100%</span>
            </div>
            <div class="scope-box tall oled-cavity"><canvas id="sc-rc-cv"></canvas></div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">四翼升力与惯性反冲</span>
              <span class="sec-meta" id="rd-lift-val">1.96 N</span>
            </div>
            <div class="scope-box oled-cavity"><canvas id="sc-force-cv"></canvas></div>
            <div class="sub-metrics">
              <span>前翼 <b id="rd-lf">0.98</b>N</span>
              <span>后翼 <b id="rd-lh">0.98</b>N</span>
              <span>反冲 <b id="rd-rec">0.00</b>N</span>
              <span>失速 <b id="rd-st">0%</b></span>
            </div>
          </section>

          <section class="panel-sec">
            <details class="diag-drawer" id="rd-res-drawer" open>
              <summary class="diag-summary">
                <span class="sec-title">8-DoF 残差增量 Δu_RL</span>
                <span class="sec-meta" id="rd-alpha-tag">α 1.00</span>
              </summary>
              <div class="scope-box short oled-cavity" style="margin-top:7px"><canvas id="sc-res-cv"></canvas></div>
            </details>
          </section>

          <!-- Auxiliary Physical Estimator: Collapsed by default with live 1-line summary in header! -->
          <section class="panel-sec">
            <details class="diag-drawer" id="rd-rma-drawer">
              <summary class="diag-summary">
                <span class="sec-title">辅助物理估计器 (隐式辨识)</span>
                <span class="sec-meta accent-text" id="rd-rma-brief">Tw 1.00 · H 100%</span>
              </summary>
              <div class="diag-body">
                <div class="data-table">
                  <div class="dt-row dt-3 head"><span>物理量 (辅助监督头)</span><span>估计值</span><span>真值</span></div>
                  <div class="dt-row dt-3"><span>侧风 Wx (m/s)</span><strong class="mono-val accent-text" id="rma-wx-e">0.00</strong><span class="mono-val muted" id="rma-wx-t">0.00</span></div>
                  <div class="dt-row dt-3"><span>迎风 Wz (m/s)</span><strong class="mono-val accent-text" id="rma-wz-e">0.00</strong><span class="mono-val muted" id="rma-wz-t">0.00</span></div>
                  <div class="dt-row dt-3"><span>等效推重比 k_a/k_m</span><strong class="mono-val" id="rma-tw-e">1.00</strong><span class="mono-val muted" id="rma-tw-t">1.00</span></div>
                </div>
                <div class="rma-wings" id="rd-rma-wings">
                  ${['FL', 'FR', 'HL', 'HR'].map((w, i) => `
                    <div class="rma-w-col">
                      <div class="rma-w-top"><span>${w}</span><b id="rma-h-txt-${i}">100%</b></div>
                      <div class="meter-track"><div class="meter-fill scale-bar accent" id="rma-h-bar-${i}" style="transform:scaleX(1)"></div><div class="meter-mark" id="rma-h-mk-${i}" style="left:98%"></div></div>
                    </div>
                  `).join('')}
                </div>
                <div class="sub-hint">白刻线为真实舵机健康度，蓝条为在线估计值</div>
              </div>
            </details>
          </section>
        </div>

        <!-- TAB 2: AIRFRAME, POWERTRAIN & ANTI-ALIASED IMU -->
        <div class="dock-pane" id="rp-airframe">
          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">2S 450mAh LiPo 电驱链</span>
              <div style="display:flex;align-items:center;gap:6px">
                <label class="inline-chk" title="开启后电池保持 100%，不触发低电迫降"><input type="checkbox" id="rd-batt-inf" /> 无限</label>
                <button class="inline-btn" id="rd-batt-rst">换电 100%</button>
              </div>
            </div>
            <div class="inline-meter">
              <div class="ctrl-hdr"><span>剩余电量 SoC</span><span class="mono-val" id="af-soc">100.0%</span></div>
              <div class="meter-track"><div class="meter-fill scale-bar ok" id="af-soc-bar" style="transform:scaleX(1)"></div></div>
            </div>
            <div class="oled-cavity data-box" style="margin-top:8px">
              <div class="dt-row"><span>负载电压</span><strong class="mono-val" id="af-volt">8.35 V</strong></div>
              <div class="dt-row"><span>母线电流 / 电功率</span><strong class="mono-val" id="af-curr">0.00 A · 0.0 W</strong></div>
              <div class="dt-row"><span>电机温升</span><strong class="mono-val" id="af-temp">26.0 °C</strong></div>
              <div class="dt-row"><span>已耗容量 / 预计续航</span><strong class="mono-val" id="af-end">0.0 mAh · 12.0 min</strong></div>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">碳纤翼根弯矩与载荷包线</span>
              <span class="sec-meta" id="af-load-pct">0% 极限</span>
            </div>
            <div class="meter-track"><div class="meter-fill scale-bar ok" id="af-load-bar" style="transform:scaleX(0)"></div></div>
            <div class="oled-cavity data-box" style="margin-top:8px">
              <div class="dt-row"><span>前翼根弯矩 FL / FR</span><strong class="mono-val" id="af-bf">0.000 / 0.000 N·m</strong></div>
              <div class="dt-row"><span>后翼根弯矩 HL / HR</span><strong class="mono-val" id="af-bh">0.000 / 0.000 N·m</strong></div>
              <div class="dt-row"><span>叶尖弹性弯曲 前 / 后</span><strong class="mono-val" id="af-flex">0.0° / 0.0°</strong></div>
              <div class="dt-row"><span>四翼舵机状态</span><strong class="mono-val" id="af-health">100% 正常</strong></div>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">500 Hz 抗混叠 IMU (12 Hz LPF)</span>
              <span class="sec-meta" id="af-imu-tag">洁净信号</span>
            </div>
            <div class="oled-cavity data-box compact">
              <div class="dt-row"><span>陀螺原始 (rad/s)</span><code id="imu-g-raw">0.00, 0.00, 0.00</code></div>
              <div class="dt-row"><span>陀螺滤波 (12Hz)</span><code class="accent-text" id="imu-g-flt">0.00, 0.00, 0.00</code></div>
              <div class="dt-row"><span>陀螺观测 (RL入)</span><code id="imu-g-obs">0.00, 0.00, 0.00</code></div>
              <div class="dt-row"><span>加计原始 (m/s²)</span><code id="imu-a-raw">0.0, 9.8, 0.0</code></div>
              <div class="dt-row"><span>加计滤波 (12Hz)</span><code class="accent-text" id="imu-a-flt">0.0, 9.8, 0.0</code></div>
            </div>
          </section>
        </div>

        <!-- TAB 3: RECORDER, AUTO-PLAY REPLAY, A/B GHOST & SCIENCE -->
        <div class="dock-pane" id="rp-lab">
          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">飞行录制与时间轴回放</span>
              <span class="sec-meta" id="lab-rec-count">0 帧</span>
            </div>
            <div class="btn-row-3">
              <button class="action-btn danger" id="lab-rec-toggle">开始录制</button>
              <button class="action-btn accent" id="lab-replay-play" disabled>播放回放</button>
              <button class="action-btn" id="lab-rec-clear">清空</button>
            </div>
            <div class="replay-bar" style="margin-top:8px">
              <button class="inline-btn" id="lab-replay-exit" disabled>返回实时</button>
              <select class="tb-select compact-sel" id="lab-replay-spd" title="回放倍速">
                <option value="0.5">0.5×</option>
                <option value="1" selected>1.0×</option>
                <option value="2">2.0×</option>
              </select>
              <span class="mono-val" id="lab-replay-lbl" style="margin-left:auto">实时流</span>
            </div>
            <input class="flat-range" type="range" id="lab-replay-sl" min="0" max="0" step="1" value="0" data-no-dbl-reset="true" disabled style="margin-top:6px" />
            <div class="sub-hint" id="lab-rec-summary">尚未录制飞行数据</div>
            <div class="btn-row-2" style="margin-top:8px">
              <button class="action-btn" id="lab-exp-csv" disabled>导出 CSV</button>
              <button class="action-btn" id="lab-exp-json" disabled>导出 JSON</button>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">A/B 幽灵轨迹对照</span>
              <span class="sec-meta" id="lab-ghost-tag">未锁定</span>
            </div>
            <div class="btn-row-2">
              <button class="action-btn accent" id="lab-ghost-save">锁定当前基线</button>
              <button class="action-btn" id="lab-ghost-clear">清除对照</button>
            </div>
            <div class="ghost-panel oled-cavity data-box" id="lab-ghost-box" style="margin-top:8px">
              <div class="empty-note inline">先运行经典底座数秒并锁定基线，再切残差 RL 对比误差与功耗。</div>
            </div>
          </section>

          <section class="panel-sec">
            <div class="sec-hdr">
              <span class="sec-title">UVLM 标定与多任务基准</span>
              <span class="sec-meta">标定基准</span>
            </div>
            <div class="scope-box oled-cavity"><canvas id="sc-uvlm-cv"></canvas></div>
            <div class="exp-box oled-cavity data-box" id="lab-exp-box" style="margin-top:8px">
              <div class="empty-note inline">正在读取实验结果...</div>
            </div>
          </section>
        </div>
      </div>
    `;

    this.tabBtns = this.el.querySelectorAll('.dock-tab');
    this.paneTel = this.q('#rp-telemetry');
    this.paneAir = this.q('#rp-airframe');
    this.paneLab = this.q('#rp-lab');

    this.kpiErr = this.q('#kpi-err');
    this.kpiAir = this.q('#kpi-air');
    this.kpiFdphi = this.q('#kpi-fdphi');
    this.kpiDphiU = this.q('#kpi-dphi-u');
    this.kpiAtt = this.q('#kpi-att');
    this.kpiAoaU = this.q('#kpi-aoa-u');
    this.kpiPwr = this.q('#kpi-pwr');
    this.kpiLw = this.q('#kpi-lw');
    this.rdWingDphi = this.q('#rd-wing-dphi');
    for (let wi = 0; wi < 4; wi++) {
      this.wingCells.push({
        cell: this.q(`#rd-wc-${wi}`),
        th: this.q(`#rd-wth-${wi}`),
        bm: this.q(`#rd-wbm-${wi}`),
        hp: this.q(`#rd-whp-${wi}`),
        st: this.q(`#rd-wst-${wi}`),
        hb: this.q(`#rd-whb-${wi}`),
      });
    }
    this.rcBusSec = this.q('#rd-rc-bus-sec');
    this.rcBusTag = this.q('#rd-rc-bus-tag');
    this.rdLiftVal = this.q('#rd-lift-val');
    this.rdLf = this.q('#rd-lf');
    this.rdLh = this.q('#rd-lh');
    this.rdRec = this.q('#rd-rec');
    this.rdSt = this.q('#rd-st');
    this.rdAlphaTag = this.q('#rd-alpha-tag');
    this.resDrawer = this.q<HTMLDetailsElement>('#rd-res-drawer');
    this.rmaDrawer = this.q<HTMLDetailsElement>('#rd-rma-drawer');
    this.rmaBrief = this.q('#rd-rma-brief');
    this.rmaWxE = this.q('#rma-wx-e');
    this.rmaWxT = this.q('#rma-wx-t');
    this.rmaWzE = this.q('#rma-wz-e');
    this.rmaWzT = this.q('#rma-wz-t');
    this.rmaTwE = this.q('#rma-tw-e');
    this.rmaTwT = this.q('#rma-tw-t');
    for (let i = 0; i < 4; i++) {
      this.rmaWings.push({
        txt: this.q(`#rma-h-txt-${i}`),
        bar: this.q(`#rma-h-bar-${i}`),
        mk: this.q(`#rma-h-mk-${i}`),
      });
    }

    this.rdBattInf = this.q<HTMLInputElement>('#rd-batt-inf');
    this.afSoc = this.q('#af-soc');
    this.afSocBar = this.q('#af-soc-bar');
    this.afVolt = this.q('#af-volt');
    this.afCurr = this.q('#af-curr');
    this.afTemp = this.q('#af-temp');
    this.afEnd = this.q('#af-end');
    this.afLoadPct = this.q('#af-load-pct');
    this.afLoadBar = this.q('#af-load-bar');
    this.afBf = this.q('#af-bf');
    this.afBh = this.q('#af-bh');
    this.afFlex = this.q('#af-flex');
    this.afHealth = this.q('#af-health');
    this.afImuTag = this.q('#af-imu-tag');
    this.imuGRaw = this.q('#imu-g-raw');
    this.imuGFlt = this.q('#imu-g-flt');
    this.imuGObs = this.q('#imu-g-obs');
    this.imuARaw = this.q('#imu-a-raw');
    this.imuAFlt = this.q('#imu-a-flt');

    this.labRecCount = this.q('#lab-rec-count');
    this.labRecToggle = this.q<HTMLButtonElement>('#lab-rec-toggle');
    this.labReplayPlay = this.q<HTMLButtonElement>('#lab-replay-play');
    this.labReplayExit = this.q<HTMLButtonElement>('#lab-replay-exit');
    this.labReplaySl = this.q<HTMLInputElement>('#lab-replay-sl');
    this.labReplayLbl = this.q('#lab-replay-lbl');
    this.labRecSummary = this.q('#lab-rec-summary');
    this.labExpCsv = this.q<HTMLButtonElement>('#lab-exp-csv');
    this.labExpJson = this.q<HTMLButtonElement>('#lab-exp-json');
    this.labGhostBox = this.q('#lab-ghost-box');
    this.labGhostTag = this.q('#lab-ghost-tag');
    this.labExpBox = this.q('#lab-exp-box');

    markDragAwareRange(this.labReplaySl);
  }

  private getScopeVisibility(f: SimFrame | null): ScopeVisibility {
    if (this.store.rightCollapsed || this.store.zenMode) {
      return { force: false, residual: false, rc: false, uvlm: false };
    }
    const tab = this.store.rightTab;
    return {
      force: tab === 'telemetry',
      residual: tab === 'telemetry' && this.resDrawer.open,
      rc: tab === 'telemetry' && f?.control_mode === 'rc',
      uvlm: tab === 'lab',
    };
  }

  private bind(): void {
    this.tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.store.setUi({ rightTab: btn.dataset.rtab as RightDockTab });
        this.sound.click();
        window.requestAnimationFrame(() => {
          this.resizeScopes();
          const f = this.store.activeFrame;
          if (f) this.syncFrame(f, this.store.isReplaying, this.store.replaySlice);
          if (this.store.rightTab === 'lab') {
            this.syncRecorder();
            if (this.store.ghost) this.syncGhost();
          }
        });
      });
    });

    this.resDrawer.addEventListener('toggle', () => {
      if (this.resDrawer.open) {
        window.requestAnimationFrame(() => this.resizeScopes());
      }
    });

    this.rmaDrawer.addEventListener('toggle', () => {
      if (this.rmaDrawer.open && this.store.activeFrame) {
        this.syncRmaTable(this.store.activeFrame);
      }
    });

    this.q('#rd-batt-rst').addEventListener('click', () => {
      if (!this.client.isOnline) {
        this.store.showToast('测控链路未连接，无法换电', 'warn');
        return;
      }
      this.client.resetBattery();
      this.store.addLog('ok', 'SYS', '2S 450mAh LiPo 电池已更换至 100% SoC');
      this.store.showToast('已更换满电 2S LiPo 电池 (100%)', 'ok');
      this.sound.click(true);
    });

    this.rdBattInf.addEventListener('click', () => this.rdBattInf.blur());
    this.rdBattInf.addEventListener('change', () => {
      this.battInfGuardUntil = performance.now() + 260;
      this.rdBattInf.blur();
      this.client.setInfiniteBattery(this.rdBattInf.checked);
      this.store.addLog('info', 'SYS', this.rdBattInf.checked ? '已切换至无限电量台架模式' : '已恢复 2S LiPo 真实耗电与低电迫降保护');
      this.store.showToast(this.rdBattInf.checked ? '已开启无限电量模式' : '已恢复真实电池耗电', 'info');
      this.sound.click();
    });

    this.labRecToggle.addEventListener('click', () => {
      this.store.toggleRecording();
      this.store.showToast(
        this.store.isRecording ? '开始录制飞行遥测帧' : `录制已停止 (${this.store.recordedCount} 帧)`,
        this.store.isRecording ? 'warn' : 'ok',
      );
      this.sound.click(true);
    });
    this.labReplayPlay.addEventListener('click', () => {
      this.store.toggleReplayPlay();
      this.sound.click(true);
    });
    this.labReplayExit.addEventListener('click', () => {
      this.store.setReplayMode(false);
      this.cb.onReplayExit();
      this.sound.click();
    });
    this.q('#lab-replay-spd').addEventListener('change', (ev) => {
      const sel = ev.target as HTMLSelectElement;
      this.store.setReplaySpeed(Number(sel.value));
      this.sound.click();
      sel.blur();
    });
    this.q('#lab-rec-clear').addEventListener('click', () => {
      this.store.clearRecording();
      this.cb.onReplayExit();
      this.sound.click();
    });
    this.labReplaySl.addEventListener('input', () => {
      this.store.scrubReplay(Number(this.labReplaySl.value));
    });

    this.labExpCsv.addEventListener('click', () => {
      const frames = this.store.getRecordedFramesArray();
      if (frames.length === 0) return;
      const hdr = 't,mode,x,y,z,vx,vy,vz,pitch_deg,roll_deg,yaw_deg,freq_hz,dphi_deg,lift_N,thrust_N,power_W,elec_W,soc_pct,pos_err_m,stall_ratio,alpha_rl';
      const rows = frames.map((f) => [
        f.t, f.control_mode, ...f.pos, ...f.vel, ...f.euler_deg, f.f_act_hz, f.dphi_actual_deg,
        f.telemetry.lift_total_N, f.telemetry.thrust_N, f.telemetry.power_W,
        f.powertrain.elec_power_W, f.powertrain.soc_pct, f.telemetry.pos_err_m, f.telemetry.stall_ratio,
        f.alpha_rl,
      ].join(','));
      downloadBlob(`odonata_m200_${Date.now()}.csv`, [hdr, ...rows].join('\n'), 'text/csv');
      this.sound.click(true);
    });
    this.labExpJson.addEventListener('click', () => {
      const frames = this.store.getRecordedFramesArray();
      if (frames.length === 0) return;
      downloadBlob(`odonata_m200_${Date.now()}.json`, JSON.stringify(frames, null, 2), 'application/json');
      this.sound.click(true);
    });

    this.q('#lab-ghost-save').addEventListener('click', () => this.cb.onSaveGhost());
    this.q('#lab-ghost-clear').addEventListener('click', () => this.cb.onClearGhost());

    this.labExpBox.addEventListener('click', (ev) => {
      const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('#lab-exp-retry');
      if (!btn) return;
      this.lastExpRendered = false;
      this.labExpBox.innerHTML = '<div class="empty-note inline">正在重新读取实验结果...</div>';
      void this.client.fetchExperimentsSummary();
      this.sound.click();
    });
  }

  public dispose(): void {
    this.scopes.dispose();
  }

  public clearScopeHistory(): void {
    this.scopes.clearHistory();
  }

  public resizeScopes(): void {
    this.scopes.resize();
    const f = this.store.activeFrame;
    if (f) {
      this.scopes.redrawCurrent(
        f,
        this.store.expSummary?.uvlm?.cruise_sweep ?? null,
        this.store.replaySlice,
        this.getScopeVisibility(f),
      );
    }
  }

  public syncUiTabs(): void {
    this.tabBtns.forEach((b) => {
      b.classList.toggle('active', b.dataset.rtab === this.store.rightTab);
    });
    this.paneTel.classList.toggle('active', this.store.rightTab === 'telemetry');
    this.paneAir.classList.toggle('active', this.store.rightTab === 'airframe');
    this.paneLab.classList.toggle('active', this.store.rightTab === 'lab');
  }

  public syncRecorder(): void {
    const n = this.store.recordedCount;
    const isRec = this.store.isRecording;
    const isRep = this.store.isReplaying;
    const isPlaying = this.store.replayPlaying;

    setText(this.labRecCount, `${n} 帧 (${this.store.recordedDurationS.toFixed(1)}s)`);
    setText(this.labRecToggle, isRec ? '停止录制' : '开始录制');
    this.labRecToggle.classList.toggle('active', isRec);

    this.labReplayPlay.disabled = n < 2;
    setText(this.labReplayPlay, isPlaying ? '暂停回放' : '播放回放');
    this.labReplayPlay.classList.toggle('active', isPlaying);

    this.labReplayExit.disabled = !isRep;
    this.labExpCsv.disabled = n === 0;
    this.labExpJson.disabled = n === 0;

    const sl = this.labReplaySl;
    sl.max = String(Math.max(0, n - 1));
    sl.disabled = n < 2;
    if (isRep) {
      sl.value = String(this.store.replayIndex);
      updateRangeFill(sl);
      const rf = this.store.getRecordedFrame(this.store.replayIndex);
      setText(this.labReplayLbl, rf ? `#${this.store.replayIndex} · ${rf.t.toFixed(2)}s` : '回放');
    } else {
      sl.value = '0';
      updateRangeFill(sl);
      setText(this.labReplayLbl, '实时流');
    }

    if (n > 0) {
      const meanErr = this.store.recErrSum / n;
      const meanPwr = this.store.recPowerSum / n;
      setText(
        this.labRecSummary,
        `均误差 ${meanErr.toFixed(2)}m · 均功耗 ${meanPwr.toFixed(1)}W · 峰值翼载 ${this.store.recMaxLoad.toFixed(0)}%`,
      );
    } else {
      setText(this.labRecSummary, '尚未录制飞行数据');
    }
  }

  public syncGhost(): void {
    const g = this.store.ghost;
    if (!g) {
      setText(this.labGhostTag, '未锁定');
      this.labGhostBox.innerHTML = '<div class="empty-note inline">先运行经典底座数秒并锁定基线，再切残差 RL 对比误差与功耗。</div>';
      return;
    }
    setText(this.labGhostTag, g.label);
    const n = Math.max(1, this.store.liveMetrics.n);
    const curErr = this.store.liveMetrics.posErr / n;
    const curPwr = this.store.liveMetrics.powerW / n;
    const curSt = this.store.liveMetrics.stallPct / n;
    const dErr = curErr - g.meanPosErr;
    const dPwr = curPwr - g.meanPowerW;
    const dSt = curSt - g.meanStallPct;

    const fmtDelta = (d: number, unit: string, digits = 2) => {
      const eps = Math.pow(10, -digits) * 0.5;
      const cls = Math.abs(d) < eps ? 'muted' : (d < 0 ? 'ok-text' : 'danger-text');
      return `<span class="mono-val ${cls}">${fmtSigned(d, digits)}${unit}</span>`;
    };

    this.labGhostBox.innerHTML = `
      <div class="dt-row dt-3 head"><span>指标</span><span>基线 / 当前</span><span>变化 Δ</span></div>
      <div class="dt-row dt-3"><span>位置误差</span><span class="mono-val">${g.meanPosErr.toFixed(2)} / <b>${curErr.toFixed(2)}m</b></span>${fmtDelta(dErr, 'm', 2)}</div>
      <div class="dt-row dt-3"><span>气动功耗</span><span class="mono-val">${g.meanPowerW.toFixed(1)} / <b>${curPwr.toFixed(1)}W</b></span>${fmtDelta(dPwr, 'W', 1)}</div>
      <div class="dt-row dt-3"><span>失速占比</span><span class="mono-val">${g.meanStallPct.toFixed(1)} / <b>${curSt.toFixed(1)}%</b></span>${fmtDelta(dSt, '%', 1)}</div>
    `;
  }

  public syncExperiments(): void {
    const exp = this.store.expSummary;
    if (!exp) {
      if (this.store.expLoadFailed) {
        this.labExpBox.innerHTML =
          '<div class="empty-note inline">离线实验数据加载失败 <button class="inline-btn" id="lab-exp-retry" style="margin-left:6px">重试</button></div>';
      }
      return;
    }
    if (this.lastExpRendered) return;
    this.lastExpRendered = true;

    const parts: string[] = [];
    if (exp.uvlm) {
      const c = exp.uvlm.calibrated_params;
      parts.push(`<div class="exp-line"><span>UVLM 标定</span><code>opt ΔΦ=${escHtml(c.optimal_phase_deg)}° · dw=${escHtml(c.wake_downwash_gain)}</code></div>`);
    }
    if (exp.sysid) {
      const s = exp.sysid.servo_identified;
      const l = exp.sysid.loadcell_identified;
      parts.push(`<div class="exp-line"><span>台架 SysID</span><code>τ=${(Number(s.tau_s) * 1000).toFixed(1)}ms · td=${(Number(s.delay_s) * 1000).toFixed(0)}ms · R²=${escHtml(l.r2_lift)}</code></div>`);
    }
    if (exp.rl_ablation) {
      const rl = exp.rl_ablation;
      const encInfo = rl.encoder_type ? ` · ${escHtml(rl.encoder_type.toUpperCase())}-H${escHtml(rl.history_len ?? 20)}` : '';
      parts.push(`<div class="exp-line"><span>部署策略</span><code>${(rl.actor_params ?? 0).toLocaleString()} params${encInfo}</code></div>`);

      // Support both real rl_ablation_summary.json (asymmetric_residual / classical_base) and legacy aggregated_results
      const rows: string[] = [];
      if (rl.asymmetric_residual && rl.classical_base) {
        for (const tn of Object.keys(rl.asymmetric_residual)) {
          const pr = rl.asymmetric_residual[tn];
          const cl = rl.classical_base[tn];
          if (!pr || !cl) continue;
          const errM = Number(pr.pos_err_m ?? 0);
          const retRl = Number(pr.return_mean ?? 0);
          const retCl = Number(cl.return_mean ?? 0);
          const tLabel = EXP_TASK_ZH[tn] ?? tn;
          rows.push(
            `<div class="dt-row dt-3"><span>${escHtml(tLabel)}</span><span class="mono-val">${errM.toFixed(3)}m</span><span class="mono-val ok-text">${retRl.toFixed(0)} vs ${retCl.toFixed(0)}</span></div>`,
          );
        }
      } else if (rl.aggregated_results?.asymmetric_residual_ppo && rl.aggregated_results?.classical_baseline) {
        for (const tn of Object.keys(rl.aggregated_results.asymmetric_residual_ppo)) {
          const pr = rl.aggregated_results.asymmetric_residual_ppo[tn];
          const cl = rl.aggregated_results.classical_baseline[tn];
          if (!pr || !cl) continue;
          const tLabel = EXP_TASK_ZH[tn] ?? tn;
          rows.push(
            `<div class="dt-row dt-3"><span>${escHtml(tLabel)}</span><span class="mono-val">${Number(pr.pos_err_m_mean ?? 0).toFixed(3)}m</span><span class="mono-val ok-text">${Number(pr.return_mean_mean ?? 0).toFixed(0)} vs ${Number(cl.return_mean_mean ?? 0).toFixed(0)}</span></div>`,
          );
        }
      }
      if (rows.length > 0) {
        parts.push(`<div class="dt-row dt-3 head" style="margin-top:5px"><span>基准任务</span><span>均误差</span><span>RL vs 经典</span></div>${rows.join('')}`);
      }
    }
    this.labExpBox.innerHTML = parts.join('') || '<div class="empty-note inline">暂无离线实验记录</div>';
  }

  private syncRmaTable(f: SimFrame): void {
    if (!f.rma) return;
    setText(this.rmaWxE, f.rma.available ? fmtSigned(f.rma.wind_est_mps[0], 2) : '—');
    setText(this.rmaWxT, fmtSigned(f.rma.wind_true_mps[0], 2));
    setText(this.rmaWzE, f.rma.available ? fmtSigned(f.rma.wind_est_mps[2], 2) : '—');
    setText(this.rmaWzT, fmtSigned(f.rma.wind_true_mps[2], 2));
    setText(this.rmaTwE, f.rma.available ? f.rma.tw_est.toFixed(2) : '—');
    setText(this.rmaTwT, f.rma.tw_true.toFixed(2));

    for (let i = 0; i < 4; i++) {
      const he = f.rma.available ? (f.rma.health_est[i] ?? 1) : 0;
      const ht = f.rma.health_true[i] ?? 1;
      const rw = this.rmaWings[i];
      setText(rw.txt, f.rma.available ? `${Math.round(he * 100)}%` : '—');
      this.setTransform(rw.bar, `scaleX(${Math.max(0, Math.min(1, he)).toFixed(3)})`);
      setClass(rw.bar, `meter-fill scale-bar ${he < 0.7 ? 'danger' : 'accent'}`);
      this.setLeft(rw.mk, `${Math.max(2, Math.min(98, Math.round(ht * 100)))}%`);
    }
  }

  public syncFrame(
    f: SimFrame,
    isReplay: boolean,
    replaySlice: SimFrame[] | null,
    drawScopes = true,
    syncDom = true,
  ): void {
    const showRc = f.control_mode === 'rc';
    if (this.rcBusSec.hidden === showRc) {
      this.rcBusSec.hidden = !showRc;
      if (showRc) {
        window.requestAnimationFrame(() => this.resizeScopes());
      }
    }

    const vis = this.getScopeVisibility(f);
    // Always ingest live force sample into O(1) ring buffer; stagger 2D canvas rasterization at ~30 Hz
    if (drawScopes) {
      this.scopes.pushAndDraw(f, this.store.expSummary?.uvlm?.cruise_sweep ?? null, isReplay ? (replaySlice ?? [f]) : null, vis);
    } else if (!isReplay) {
      this.scopes.pushSampleOnly(f);
    }

    if (!syncDom || this.store.rightCollapsed || this.store.zenMode) return;

    const tab = this.store.rightTab;

    if (tab === 'telemetry') {
      // Primary Semantic KPIs
      setText(this.kpiErr, f.telemetry.pos_err_m.toFixed(2));
      setClass(this.kpiErr, f.telemetry.pos_err_m > 1.2 ? 'danger-text' : (f.telemetry.pos_err_m > 0.45 ? 'warn-text' : 'ok-text'));

      setText(this.kpiAir, f.telemetry.airspeed_mps.toFixed(1));
      setText(this.kpiFdphi, f.f_act_hz.toFixed(1));
      setText(this.kpiDphiU, `Hz · ${Math.round(f.dphi_actual_deg)}°`);
      setText(this.kpiAtt, `${f.euler_deg[0].toFixed(0)}°/${f.euler_deg[1].toFixed(0)}°`);
      setText(this.kpiAoaU, `α ${f.telemetry.max_aoa_deg.toFixed(0)}°`);
      setClass(this.kpiAoaU, f.telemetry.max_aoa_deg > 28 ? 'danger-text' : (f.telemetry.max_aoa_deg > 22 ? 'warn-text' : ''));

      setText(this.kpiPwr, f.telemetry.power_W.toFixed(1));
      setClass(this.kpiPwr, f.telemetry.power_W > 18 ? 'warn-text' : '');

      const lwVal = f.telemetry.lift_total_N / Math.max(0.1, f.telemetry.weight_N);
      setText(this.kpiLw, lwVal.toFixed(2));
      setClass(this.kpiLw, (lwVal >= 0.85 && lwVal <= 1.25) ? 'ok-text' : (lwVal < 0.6 ? 'danger-text' : 'warn-text'));

      // Real-time 4-Wing Topology Card (authoritative per-wing stall even when strips=off!)
      setText(this.rdWingDphi, `尾腹 ${fmtSigned(f.abd_act_deg[0] ?? 0, 0)}° / ${fmtSigned(f.abd_act_deg[1] ?? 0, 0)}°`);
      const wingStall: [boolean, boolean, boolean, boolean] = f.telemetry.wing_stalled
        ? [
            Boolean(f.telemetry.wing_stalled[0]),
            Boolean(f.telemetry.wing_stalled[1]),
            Boolean(f.telemetry.wing_stalled[2]),
            Boolean(f.telemetry.wing_stalled[3]),
          ]
        : [false, false, false, false];
      if (!f.telemetry.wing_stalled && f.strips && f.strips.length > 0) {
        for (let i = 0; i < f.strips.length; i++) {
          const s = f.strips[i];
          if (s.st && s.w >= 0 && s.w < 4) wingStall[s.w] = true;
        }
      }
      for (let wi = 0; wi < 4; wi++) {
        const th = f.theta_act_deg[wi] ?? 0;
        const hRatio = Math.max(0, Math.min(1, f.servo_health[wi] ?? 1));
        const hPct = Math.round(hRatio * 100);
        const bm = f.structural.root_bending_Nm[wi] ?? 0;
        const wc = this.wingCells[wi];
        wc.cell.classList.toggle('stalled', wingStall[wi]);
        wc.cell.classList.toggle('faulted', hPct < 95);
        wc.st.hidden = !wingStall[wi];
        setText(wc.th, `${fmtSigned(th, 1)}°`);
        setText(wc.bm, `${bm.toFixed(2)} N·m`);
        setText(wc.hp, `${hPct}%`);
        setClass(wc.hp, hPct < 95 ? 'danger-text' : 'ok-text');
        this.setTransform(wc.hb, `scaleX(${hRatio.toFixed(3)})`);
        setClass(wc.hb, `meter-fill scale-bar ${hPct < 70 ? 'danger' : (hPct < 95 ? 'warn' : 'ok')}`);
      }

      if (showRc) {
        const srcZh = RC_SRC_ZH[f.rc.source] ?? f.rc.source.toUpperCase();
        setText(this.rcBusTag, `${srcZh} · RSSI ${f.rc.rssi_pct}%`);
      }

      setText(this.rdLiftVal, `${f.telemetry.lift_total_N.toFixed(2)} N`);
      setText(this.rdLf, f.telemetry.lift_fore_N.toFixed(2));
      setText(this.rdLh, f.telemetry.lift_hind_N.toFixed(2));
      setText(this.rdRec, fmtSigned(f.physics.recoil_y_N, 2));
      setText(this.rdSt, `${Math.round(f.telemetry.stall_ratio * 100)}%`);
      setText(this.rdAlphaTag, `α_RL ${f.alpha_rl.toFixed(2)}`);

      if (f.rma) {
        const minHe = Math.min(...f.rma.health_est);
        setText(
          this.rmaBrief,
          f.rma.available
            ? `Wx${fmtSigned(f.rma.wind_est_mps[0], 1)} · Tw${f.rma.tw_est.toFixed(2)} · H${Math.round(minHe * 100)}%`
            : '未加载',
        );
        if (this.rmaDrawer.open) {
          this.syncRmaTable(f);
        }
      }
      return;
    }

    if (tab === 'airframe') {
      // Tab 2: Powertrain (unified battery thresholds with TopBar & infinite-battery bench presentation)
      const pw = f.powertrain;
      const infBatt = Boolean(f.session?.infinite_battery);
      if (performance.now() >= this.battInfGuardUntil) {
        this.rdBattInf.checked = infBatt;
      }
      setText(this.afSoc, infBatt ? '∞ (100%)' : `${pw.soc_pct.toFixed(1)}%`);
      const socNorm = infBatt ? 1.0 : Math.max(0, Math.min(1, pw.soc_pct / 100));
      this.setTransform(this.afSocBar, `scaleX(${socNorm.toFixed(3)})`);
      setClass(
        this.afSocBar,
        `meter-fill scale-bar ${infBatt ? 'accent' : (pw.low_voltage || pw.soc_pct < 15 ? 'danger' : (pw.soc_pct < 30 ? 'warn' : 'ok'))}`,
      );
      setText(this.afVolt, `${pw.voltage_V.toFixed(2)} V`);
      setClass(this.afVolt, `mono-val ${!infBatt && pw.low_voltage ? 'danger-text' : ''}`);
      setText(this.afCurr, `${pw.current_A.toFixed(2)} A · ${pw.elec_power_W.toFixed(1)} W`);
      setText(this.afTemp, `${pw.motor_temp_C.toFixed(1)} °C`);
      setText(this.afEnd, infBatt ? '0.0 mAh · ∞ min' : `${pw.mah_used.toFixed(1)} mAh · ${pw.endurance_min.toFixed(1)} min`);

      // Tab 2: Structural (all 4 wing tips: max |L/R| for fore & hind, showing asymmetric roll/fault clearly)
      const st = f.structural;
      setText(this.afLoadPct, `${st.root_load_pct.toFixed(0)}% 极限`);
      this.setTransform(this.afLoadBar, `scaleX(${Math.max(0, Math.min(1, st.root_load_pct / 100)).toFixed(3)})`);
      setClass(this.afLoadBar, `meter-fill scale-bar ${st.root_load_pct > 85 ? 'danger' : (st.root_load_pct > 60 ? 'warn' : 'ok')}`);
      setText(this.afBf, `${st.root_bending_Nm[0].toFixed(3)} / ${st.root_bending_Nm[1].toFixed(3)} N·m`);
      setText(this.afBh, `${st.root_bending_Nm[2].toFixed(3)} / ${st.root_bending_Nm[3].toFixed(3)} N·m`);
      const wb = st.wing_bend_deg;
      setText(this.afFlex, `${wb[0].toFixed(1)}°/${wb[1].toFixed(1)}° · ${wb[2].toFixed(1)}°/${wb[3].toFixed(1)}°`);
      const minH = Math.min(...f.servo_health);
      setText(this.afHealth, minH < 0.95 ? `单翼降效 (${Math.round(minH * 100)}%)` : '100% 正常');
      setClass(this.afHealth, `mono-val ${minH < 0.95 ? 'danger-text' : 'ok-text'}`);

      // Tab 2: Anti-Aliased IMU
      const sn = f.sensors;
      setText(this.afImuTag, sn.noise_on ? '含噪模拟' : '洁净信号');
      const gf = sn.gyro_filt ?? sn.gyro_true;
      const af = sn.accel_filt ?? sn.accel_true;
      setText(this.imuGRaw, `${sn.gyro_true[0].toFixed(2)}, ${sn.gyro_true[1].toFixed(2)}, ${sn.gyro_true[2].toFixed(2)}`);
      setText(this.imuGFlt, `${gf[0].toFixed(2)}, ${gf[1].toFixed(2)}, ${gf[2].toFixed(2)}`);
      setText(this.imuGObs, `${sn.gyro_meas[0].toFixed(2)}, ${sn.gyro_meas[1].toFixed(2)}, ${sn.gyro_meas[2].toFixed(2)}`);
      setText(this.imuARaw, `${sn.accel_true[0].toFixed(1)}, ${sn.accel_true[1].toFixed(1)}, ${sn.accel_true[2].toFixed(1)}`);
      setText(this.imuAFlt, `${af[0].toFixed(1)}, ${af[1].toFixed(1)}, ${af[2].toFixed(1)}`);
      return;
    }

    if (tab === 'lab' && this.store.ghost) {
      const mn = this.store.liveMetrics.n;
      if (mn < this.lastGhostRefreshN || mn - this.lastGhostRefreshN >= 10) {
        this.lastGhostRefreshN = mn;
        this.syncGhost();
      }
    }
  }
}
