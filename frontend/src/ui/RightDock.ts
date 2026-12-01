import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type { RightDockTab, SimFrame } from '../types';
import { ScopesRenderer } from './Scopes';
import { downloadBlob, escHtml, fmtSigned } from './dom';

export interface RightDockCallbacks {
  onSaveGhost: () => void;
  onClearGhost: () => void;
  onReplayExit: () => void;
}

/**
 * Clean 3-tab Right Analysis Dock with precision OLED cavities & collapsible diagnostics:
 * - 飞行遥测: Recessed OLED primary KPIs + Lift Scope + collapsible 8-DoF Residual (default open)
 *            + collapsible GRU-H20 RMA Estimator (default collapsed with live 1-line summary in header)
 * - 机体系统: 2S LiPo chain, Carbon spar bending envelope, 500 Hz Anti-Aliased IMU
 * - 实验与回放: Auto-play Replay deck (Play/Pause/Speed/Scrub/Stats/Export) + A/B Ghost + Science benchmarks
 */
export class RightDock {
  private el: HTMLElement;
  private store: ConsoleStore;
  private client: SimClient;
  private sound: SoundEngine;
  private cb: RightDockCallbacks;
  public scopes!: ScopesRenderer;

  private lastExpRendered = false;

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
                <span class="kpi-label">俯仰 / 滚转 · <span id="kpi-aoa-u">AoA 0°</span></span>
                <div class="kpi-num"><strong id="kpi-att">0° / 0°</strong></div>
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
              <span class="sec-meta" id="rd-wing-dphi">ΔΦ 90° · 尾腹 0°/0°</span>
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
                    <span class="wc-code">${w.code} <em>${w.name}</em></span>
                    <strong class="wc-theta" id="rd-wth-${w.idx}">+0.0°</strong>
                  </div>
                  <div class="meter-track thin"><div class="meter-fill ok" id="rd-whb-${w.idx}" style="width:100%"></div></div>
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
              <span class="sec-meta" id="rd-rc-bus-tag">VIRTUAL · 100%</span>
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
                  <div class="dt-row head"><span>物理量 (辅助监督头)</span><span>估计值</span><span>真值</span></div>
                  <div class="dt-row"><span>侧风 Wx (m/s)</span><strong class="mono-val accent-text" id="rma-wx-e">0.00</strong><span class="mono-val muted" id="rma-wx-t">0.00</span></div>
                  <div class="dt-row"><span>迎风 Wz (m/s)</span><strong class="mono-val accent-text" id="rma-wz-e">0.00</strong><span class="mono-val muted" id="rma-wz-t">0.00</span></div>
                  <div class="dt-row"><span>等效推重比 k_a/k_m</span><strong class="mono-val" id="rma-tw-e">1.00</strong><span class="mono-val muted" id="rma-tw-t">1.00</span></div>
                </div>
                <div class="rma-wings" id="rd-rma-wings">
                  ${['FL', 'FR', 'HL', 'HR'].map((w, i) => `
                    <div class="rma-w-col">
                      <div class="rma-w-top"><span>${w}</span><b id="rma-h-txt-${i}">100%</b></div>
                      <div class="meter-track"><div class="meter-fill accent" id="rma-h-bar-${i}" style="width:100%"></div><div class="meter-mark" id="rma-h-mk-${i}" style="left:98%"></div></div>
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
              <div class="meter-track"><div class="meter-fill ok" id="af-soc-bar" style="width:100%"></div></div>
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
            <div class="meter-track"><div class="meter-fill ok" id="af-load-bar" style="width:0%"></div></div>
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
              <span class="sec-meta" id="af-imu-tag">无噪声</span>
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
            <input class="flat-range" type="range" id="lab-replay-sl" min="0" max="0" step="1" value="0" disabled style="margin-top:6px" />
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
              <span class="sec-meta">SCIENCE</span>
            </div>
            <div class="scope-box oled-cavity"><canvas id="sc-uvlm-cv"></canvas></div>
            <div class="exp-box oled-cavity data-box" id="lab-exp-box" style="margin-top:8px">
              <div class="empty-note inline">正在读取实验结果...</div>
            </div>
          </section>
        </div>
      </div>
    `;
  }

  private bind(): void {
    this.el.querySelectorAll<HTMLButtonElement>('.dock-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.store.setUi({ rightTab: btn.dataset.rtab as RightDockTab });
        this.sound.click();
        window.setTimeout(() => this.resizeScopes(), 30);
      });
    });

    this.q('#rd-res-drawer').addEventListener('toggle', () => {
      window.setTimeout(() => this.resizeScopes(), 25);
    });

    this.q('#rd-batt-rst').addEventListener('click', () => {
      this.client.resetBattery();
      this.store.addLog('ok', 'SYS', '2S 450mAh LiPo 电池已更换至 100% SoC');
      this.store.showToast('已更换满电 2S LiPo 电池 (100%)', 'ok');
      this.sound.click(true);
    });
    const infChk = this.q<HTMLInputElement>('#rd-batt-inf');
    infChk.addEventListener('change', () => {
      this.client.setInfiniteBattery(infChk.checked);
      this.store.addLog('info', 'SYS', infChk.checked ? '已切换至无限电量台架模式' : '已恢复 2S LiPo 真实耗电与低电迫降保护');
      this.store.showToast(infChk.checked ? '已开启无限电量模式' : '已恢复真实电池耗电', 'info');
      this.sound.click();
    });

    // Recorder & Auto-play Replay
    this.q('#lab-rec-toggle').addEventListener('click', () => {
      this.store.toggleRecording();
      this.store.showToast(this.store.isRecording ? '开始录制飞行遥测帧' : `录制已停止 (${this.store.recordedFrames.length} 帧)`, this.store.isRecording ? 'warn' : 'ok');
      this.sound.click(true);
    });
    this.q('#lab-replay-play').addEventListener('click', () => {
      this.store.toggleReplayPlay();
      this.sound.click(true);
    });
    this.q('#lab-replay-exit').addEventListener('click', () => {
      this.store.setReplayMode(false);
      this.cb.onReplayExit();
      this.sound.click();
    });
    this.q('#lab-replay-spd').addEventListener('change', (ev) => {
      this.store.setReplaySpeed(Number((ev.target as HTMLSelectElement).value));
      this.sound.click();
    });
    this.q('#lab-rec-clear').addEventListener('click', () => {
      this.store.clearRecording();
      this.cb.onReplayExit();
      this.sound.click();
    });
    const slReplay = this.q<HTMLInputElement>('#lab-replay-sl');
    slReplay.addEventListener('input', () => {
      this.store.scrubReplay(Number(slReplay.value));
    });

    this.q('#lab-exp-csv').addEventListener('click', () => {
      const frames = this.store.recordedFrames;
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
    this.q('#lab-exp-json').addEventListener('click', () => {
      const frames = this.store.recordedFrames;
      if (frames.length === 0) return;
      downloadBlob(`odonata_m200_${Date.now()}.json`, JSON.stringify(frames, null, 2), 'application/json');
      this.sound.click(true);
    });

    this.q('#lab-ghost-save').addEventListener('click', () => this.cb.onSaveGhost());
    this.q('#lab-ghost-clear').addEventListener('click', () => this.cb.onClearGhost());
  }

  public dispose(): void {
    this.scopes.dispose();
  }

  public resizeScopes(): void {
    this.scopes.resize();
    const f = this.store.activeFrame;
    if (f) {
      this.scopes.redrawCurrent(f, this.store.expSummary?.uvlm?.cruise_sweep ?? null, this.store.replaySlice);
    }
  }

  public syncUiTabs(): void {
    this.el.querySelectorAll<HTMLButtonElement>('.dock-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.rtab === this.store.rightTab);
    });
    this.q('#rp-telemetry').classList.toggle('active', this.store.rightTab === 'telemetry');
    this.q('#rp-airframe').classList.toggle('active', this.store.rightTab === 'airframe');
    this.q('#rp-lab').classList.toggle('active', this.store.rightTab === 'lab');
  }

  public syncRecorder(): void {
    const frames = this.store.recordedFrames;
    const n = frames.length;
    const isRec = this.store.isRecording;
    const isRep = this.store.isReplaying;
    const isPlaying = this.store.replayPlaying;

    this.q('#lab-rec-count').textContent = `${n} 帧 (${(n / 40).toFixed(1)}s)`;
    const btnRec = this.q<HTMLButtonElement>('#lab-rec-toggle');
    btnRec.textContent = isRec ? '停止录制' : '开始录制';
    btnRec.classList.toggle('active', isRec);

    const btnPlay = this.q<HTMLButtonElement>('#lab-replay-play');
    btnPlay.disabled = n < 2;
    btnPlay.textContent = isPlaying ? '暂停回放' : '播放回放';
    btnPlay.classList.toggle('active', isPlaying);

    this.q<HTMLButtonElement>('#lab-replay-exit').disabled = !isRep;
    this.q<HTMLButtonElement>('#lab-exp-csv').disabled = n === 0;
    this.q<HTMLButtonElement>('#lab-exp-json').disabled = n === 0;

    const sl = this.q<HTMLInputElement>('#lab-replay-sl');
    sl.max = String(Math.max(0, n - 1));
    sl.disabled = n < 2;
    if (isRep) {
      sl.value = String(this.store.replayIndex);
      const rf = frames[this.store.replayIndex];
      this.q('#lab-replay-lbl').textContent = rf ? `#${this.store.replayIndex} · ${rf.t.toFixed(2)}s` : '回放';
    } else {
      this.q('#lab-replay-lbl').textContent = '实时流';
    }

    if (n > 0) {
      let sumErr = 0;
      let sumPwr = 0;
      let maxLoad = 0;
      for (const fr of frames) {
        sumErr += fr.telemetry.pos_err_m;
        sumPwr += fr.telemetry.power_W;
        if (fr.structural.root_load_pct > maxLoad) maxLoad = fr.structural.root_load_pct;
      }
      this.q('#lab-rec-summary').textContent =
        `均误差 ${(sumErr / n).toFixed(2)}m · 均功耗 ${(sumPwr / n).toFixed(1)}W · 峰值翼载 ${maxLoad.toFixed(0)}%`;
    } else {
      this.q('#lab-rec-summary').textContent = '尚未录制飞行数据';
    }
  }

  public syncGhost(): void {
    const g = this.store.ghost;
    const box = this.q('#lab-ghost-box');
    const tag = this.q('#lab-ghost-tag');
    if (!g) {
      tag.textContent = '未锁定';
      box.innerHTML = '<div class="empty-note inline">先运行经典底座数秒并锁定基线，再切残差 RL 对比误差与功耗。</div>';
      return;
    }
    tag.textContent = g.label;
    const n = Math.max(1, this.store.liveMetrics.n);
    const curErr = this.store.liveMetrics.posErr / n;
    const curPwr = this.store.liveMetrics.powerW / n;
    const curSt = this.store.liveMetrics.stallPct / n;
    const dErr = curErr - g.meanPosErr;
    const dPwr = curPwr - g.meanPowerW;
    const dSt = curSt - g.meanStallPct;

    const fmtDelta = (d: number, unit: string, digits = 2) => {
      const cls = d <= 0 ? 'ok-text' : 'danger-text';
      return `<span class="mono-val ${cls}">${fmtSigned(d, digits)}${unit}</span>`;
    };

    box.innerHTML = `
      <div class="dt-row head"><span>指标</span><span>基线 / 当前</span><span>变化 Δ</span></div>
      <div class="dt-row"><span>位置误差</span><span class="mono-val">${g.meanPosErr.toFixed(2)} / <b>${curErr.toFixed(2)}m</b></span>${fmtDelta(dErr, 'm', 2)}</div>
      <div class="dt-row"><span>气动功耗</span><span class="mono-val">${g.meanPowerW.toFixed(1)} / <b>${curPwr.toFixed(1)}W</b></span>${fmtDelta(dPwr, 'W', 1)}</div>
      <div class="dt-row"><span>失速占比</span><span class="mono-val">${g.meanStallPct.toFixed(1)} / <b>${curSt.toFixed(1)}%</b></span>${fmtDelta(dSt, '%', 1)}</div>
    `;
  }

  public syncExperiments(): void {
    const exp = this.store.expSummary;
    if (!exp || this.lastExpRendered) return;
    this.lastExpRendered = true;

    const parts: string[] = [];
    if (exp.uvlm) {
      const c = exp.uvlm.calibrated_params;
      parts.push(`<div class="exp-line"><span>UVLM 标定</span><code>opt ΔΦ=${c.optimal_phase_deg}° · dw=${c.wake_downwash_gain}</code></div>`);
    }
    if (exp.sysid) {
      const s = exp.sysid.servo_identified;
      const l = exp.sysid.loadcell_identified;
      parts.push(`<div class="exp-line"><span>台架 SysID</span><code>τ=${(s.tau_s * 1000).toFixed(1)}ms · td=${(s.delay_s * 1000).toFixed(0)}ms · R²=${l.r2_lift}</code></div>`);
    }
    if (exp.rl_ablation) {
      const agg = exp.rl_ablation.aggregated_results;
      parts.push(`<div class="exp-line"><span>部署策略</span><code>${exp.rl_ablation.actor_params.toLocaleString()} params</code></div>`);
      const rows = Object.keys(agg.asymmetric_residual_ppo || {}).map((tn) => {
        const pr = agg.asymmetric_residual_ppo[tn];
        const cl = agg.classical_baseline[tn];
        return `<div class="dt-row"><span>${escHtml(tn)}</span><span class="mono-val">${pr.pos_err_m_mean.toFixed(3)}m</span><span class="mono-val ok-text">${pr.return_mean_mean.toFixed(0)} vs ${cl.return_mean_mean.toFixed(0)}</span></div>`;
      }).join('');
      if (rows) {
        parts.push(`<div class="dt-row head" style="margin-top:5px"><span>基准任务</span><span>误差</span><span>RL vs 经典</span></div>${rows}`);
      }
    }
    this.q('#lab-exp-box').innerHTML = parts.join('') || '<div class="empty-note inline">暂无离线实验记录</div>';
  }

  public syncFrame(f: SimFrame, isReplay: boolean, replaySlice: SimFrame[] | null): void {
    const rcSec = this.q('#rd-rc-bus-sec');
    const showRc = f.control_mode === 'rc';
    if (rcSec.hidden === showRc) {
      rcSec.hidden = !showRc;
      if (showRc) window.setTimeout(() => this.scopes.resize(), 20);
    }

    this.scopes.pushAndDraw(f, this.store.expSummary?.uvlm?.cruise_sweep ?? null, isReplay ? (replaySlice ?? [f]) : null);

    // Primary Semantic KPIs
    const errEl = this.q('#kpi-err');
    errEl.textContent = f.telemetry.pos_err_m.toFixed(2);
    errEl.className = f.telemetry.pos_err_m > 1.2 ? 'danger-text' : (f.telemetry.pos_err_m > 0.45 ? 'warn-text' : 'ok-text');

    this.q('#kpi-air').textContent = f.telemetry.airspeed_mps.toFixed(1);
    this.q('#kpi-fdphi').textContent = f.f_act_hz.toFixed(1);
    this.q('#kpi-dphi-u').textContent = `Hz · ${Math.round(f.dphi_actual_deg)}°`;
    this.q('#kpi-att').textContent = `${f.euler_deg[0].toFixed(0)}° / ${f.euler_deg[1].toFixed(0)}°`;
    const aoaEl = this.q('#kpi-aoa-u');
    aoaEl.textContent = `AoA ${f.telemetry.max_aoa_deg.toFixed(0)}°`;
    aoaEl.className = f.telemetry.max_aoa_deg > 28 ? 'danger-text' : (f.telemetry.max_aoa_deg > 22 ? 'warn-text' : '');

    const pwrEl = this.q('#kpi-pwr');
    pwrEl.textContent = f.telemetry.power_W.toFixed(1);
    pwrEl.className = f.telemetry.power_W > 18 ? 'warn-text' : '';

    const lwVal = f.telemetry.lift_total_N / Math.max(0.1, f.telemetry.weight_N);
    const lwEl = this.q('#kpi-lw');
    lwEl.textContent = lwVal.toFixed(2);
    lwEl.className = (lwVal >= 0.85 && lwVal <= 1.25) ? 'ok-text' : (lwVal < 0.6 ? 'danger-text' : 'warn-text');

    // Real-time 4-Wing Topology Card
    this.q('#rd-wing-dphi').textContent = `ΔΦ ${Math.round(f.dphi_actual_deg)}° · 尾腹 ${fmtSigned(f.abd_act_deg[0] ?? 0, 0)}°/${fmtSigned(f.abd_act_deg[1] ?? 0, 0)}°`;
    const wingStall = [false, false, false, false];
    if (f.strips) {
      for (const s of f.strips) {
        if (s.st && s.w >= 0 && s.w < 4) wingStall[s.w] = true;
      }
    }
    for (let wi = 0; wi < 4; wi++) {
      const th = f.theta_act_deg[wi] ?? 0;
      const hPct = Math.round((f.servo_health[wi] ?? 1) * 100);
      const bm = f.structural.root_bending_Nm[wi] ?? 0;
      const cell = this.q(`#rd-wc-${wi}`);
      cell.classList.toggle('stalled', wingStall[wi]);
      cell.classList.toggle('faulted', hPct < 95);
      this.q(`#rd-wth-${wi}`).textContent = `${fmtSigned(th, 1)}°`;
      this.q(`#rd-wbm-${wi}`).textContent = `${bm.toFixed(2)} N·m`;
      const hpEl = this.q(`#rd-whp-${wi}`);
      hpEl.textContent = wingStall[wi] ? 'STALL' : `${hPct}%`;
      hpEl.className = wingStall[wi] || hPct < 95 ? 'danger-text' : 'ok-text';
      const hb = this.q(`#rd-whb-${wi}`);
      hb.style.width = `${hPct}%`;
      hb.className = `meter-fill ${hPct < 70 ? 'danger' : (hPct < 95 ? 'warn' : 'ok')}`;
    }

    this.q('#rd-rc-bus-tag').textContent = `${f.rc.source.toUpperCase()} · RSSI ${f.rc.rssi_pct}%`;

    this.q('#rd-lift-val').textContent = `${f.telemetry.lift_total_N.toFixed(2)} N`;
    this.q('#rd-lf').textContent = f.telemetry.lift_fore_N.toFixed(2);
    this.q('#rd-lh').textContent = f.telemetry.lift_hind_N.toFixed(2);
    this.q('#rd-rec').textContent = fmtSigned(f.physics.recoil_y_N, 2);
    this.q('#rd-st').textContent = `${Math.round(f.telemetry.stall_ratio * 100)}%`;

    this.q('#rd-alpha-tag').textContent = `α_RL ${f.alpha_rl.toFixed(2)}`;

    // Live RMA Estimator (updates both collapsed 1-line summary AND expanded table)
    if (f.rma) {
      const minHe = Math.min(...f.rma.health_est);
      this.q('#rd-rma-brief').textContent = f.rma.available
        ? `Wx${fmtSigned(f.rma.wind_est_mps[0], 1)} · Tw${f.rma.tw_est.toFixed(2)} · H${Math.round(minHe * 100)}%`
        : '未加载';

      this.q('#rma-wx-e').textContent = f.rma.available ? fmtSigned(f.rma.wind_est_mps[0], 2) : '—';
      this.q('#rma-wx-t').textContent = fmtSigned(f.rma.wind_true_mps[0], 2);
      this.q('#rma-wz-e').textContent = f.rma.available ? fmtSigned(f.rma.wind_est_mps[2], 2) : '—';
      this.q('#rma-wz-t').textContent = fmtSigned(f.rma.wind_true_mps[2], 2);
      this.q('#rma-tw-e').textContent = f.rma.available ? f.rma.tw_est.toFixed(2) : '—';
      this.q('#rma-tw-t').textContent = f.rma.tw_true.toFixed(2);

      for (let i = 0; i < 4; i++) {
        const he = f.rma.available ? (f.rma.health_est[i] ?? 1) : 0;
        const ht = f.rma.health_true[i] ?? 1;
        this.q(`#rma-h-txt-${i}`).textContent = f.rma.available ? `${Math.round(he * 100)}%` : '—';
        const bar = this.q(`#rma-h-bar-${i}`);
        bar.style.width = `${Math.round(he * 100)}%`;
        bar.className = `meter-fill ${he < 0.7 ? 'danger' : 'accent'}`;
        this.q(`#rma-h-mk-${i}`).style.left = `${Math.max(2, Math.min(98, Math.round(ht * 100)))}%`;
      }
    }

    // Tab 2: Powertrain
    const pw = f.powertrain;
    const infBatt = Boolean(f.session?.infinite_battery);
    this.q<HTMLInputElement>('#rd-batt-inf').checked = infBatt;
    this.q('#af-soc').textContent = infBatt ? '∞ (100%)' : `${pw.soc_pct.toFixed(1)}%`;
    const socBar = this.q('#af-soc-bar');
    socBar.style.width = `${Math.max(0, Math.min(100, pw.soc_pct))}%`;
    socBar.className = `meter-fill ${pw.low_voltage ? 'danger' : (pw.soc_pct < 30 ? 'warn' : 'ok')}`;
    this.q('#af-volt').textContent = `${pw.voltage_V.toFixed(2)} V`;
    this.q('#af-volt').className = `mono-val ${pw.low_voltage ? 'danger-text' : ''}`;
    this.q('#af-curr').textContent = `${pw.current_A.toFixed(2)} A · ${pw.elec_power_W.toFixed(1)} W`;
    this.q('#af-temp').textContent = `${pw.motor_temp_C.toFixed(1)} °C`;
    this.q('#af-end').textContent = `${pw.mah_used.toFixed(1)} mAh · ${pw.endurance_min.toFixed(1)} min`;

    // Tab 2: Structural
    const st = f.structural;
    this.q('#af-load-pct').textContent = `${st.root_load_pct.toFixed(0)}% 极限`;
    const loadBar = this.q('#af-load-bar');
    loadBar.style.width = `${Math.min(100, st.root_load_pct)}%`;
    loadBar.className = `meter-fill ${st.root_load_pct > 85 ? 'danger' : (st.root_load_pct > 60 ? 'warn' : 'ok')}`;
    this.q('#af-bf').textContent = `${st.root_bending_Nm[0].toFixed(3)} / ${st.root_bending_Nm[1].toFixed(3)} N·m`;
    this.q('#af-bh').textContent = `${st.root_bending_Nm[2].toFixed(3)} / ${st.root_bending_Nm[3].toFixed(3)} N·m`;
    this.q('#af-flex').textContent = `${st.wing_bend_deg[0].toFixed(1)}° / ${st.wing_bend_deg[2].toFixed(1)}°`;
    const minH = Math.min(...f.servo_health);
    const hEl = this.q('#af-health');
    hEl.textContent = minH < 0.95 ? `单翼降效 (${Math.round(minH * 100)}%)` : '100% 正常';
    hEl.className = `mono-val ${minH < 0.95 ? 'danger-text' : 'ok-text'}`;

    // Tab 2: Anti-Aliased IMU
    const sn = f.sensors;
    this.q('#af-imu-tag').textContent = sn.noise_on ? '含噪模拟' : '洁净信号';
    this.q('#imu-g-raw').textContent = sn.gyro_true.map((v) => v.toFixed(2)).join(', ');
    this.q('#imu-g-flt').textContent = (sn.gyro_filt ?? sn.gyro_true).map((v) => v.toFixed(2)).join(', ');
    this.q('#imu-g-obs').textContent = sn.gyro_meas.map((v) => v.toFixed(2)).join(', ');
    this.q('#imu-a-raw').textContent = sn.accel_true.map((v) => v.toFixed(1)).join(', ');
    this.q('#imu-a-flt').textContent = (sn.accel_filt ?? sn.accel_true).map((v) => v.toFixed(1)).join(', ');

    if (this.store.ghost && this.store.liveMetrics.n % 10 === 0) {
      this.syncGhost();
    }
  }
}
