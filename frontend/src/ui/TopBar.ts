import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type { PrimaryMode } from '../types';
import { setClass, setText } from './dom';

export interface TopBarCallbacks {
  onModeSwitch: (mode: PrimaryMode) => void;
  onToggleRun: () => void;
  onStepOnce: () => void;
  onToggleSfx: () => void;
  onToggleZen: () => void;
  onToggleHelp: () => void;
  onJumpBattery: () => void;
  onJumpPolicy: () => void;
}

const PHASE_LABEL: Record<string, [string, string]> = {
  IDLE: ['地面待命', 'idle'],
  TAKEOFF: ['起飞中', 'info'],
  FLYING: ['飞行中', 'flying'],
  LANDING: ['降落中', 'warn'],
  RTH: ['自动返航', 'info'],
  CRASHED: ['坠机暂停', 'danger'],
};

/** Top 50px Flight Test Station header: identity, live status pills (link/phase/battery/alpha), 4-mode switcher, transport. */
export class TopBar {
  private el: HTMLElement;
  private store: ConsoleStore;
  private client: SimClient;
  private sound: SoundEngine;
  private cb: TopBarCallbacks;

  private modeBtns!: NodeListOf<HTMLButtonElement>;
  private linkBadge!: HTMLElement;
  private phasePill!: HTMLElement;
  private battPill!: HTMLButtonElement;
  private policyPill!: HTMLButtonElement;
  private recPill!: HTMLElement;
  private btnRun!: HTMLButtonElement;
  private btnStep!: HTMLButtonElement;
  private selScale!: HTMLSelectElement;
  private btnSfx!: HTMLButtonElement;
  private btnZen!: HTMLButtonElement;

  constructor(
    container: HTMLElement,
    store: ConsoleStore,
    client: SimClient,
    sound: SoundEngine,
    cb: TopBarCallbacks,
  ) {
    this.el = container;
    this.store = store;
    this.client = client;
    this.sound = sound;
    this.cb = cb;
    this.render();
    this.bind();
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="tb-brand">
        <svg class="brand-glyph" viewBox="0 0 28 28" aria-hidden="true">
          <path d="M14 5v18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
          <path d="M14 10L3.5 6.8L14 13L24.5 6.8Z" fill="currentColor" opacity="0.92"/>
          <path d="M14 14.2L4.8 16.5L14 17.5L23.2 16.5Z" fill="currentColor" opacity="0.6"/>
        </svg>
        <div class="brand-meta">
          <span class="brand-name">ODONATA-M200</span>
          <span class="brand-sub">四翼仿生飞行器测控站</span>
        </div>
        <span class="status-pill connecting" id="tb-link" title="遥测链路速率与 3D 渲染帧率">连接中</span>
        <span class="status-pill phase-pill idle" id="tb-phase">待机</span>
        <button class="status-pill clickable batt-pill idle" id="tb-batt" title="2S LiPo 剩余电量 · 点击跳转换电/无限电设置">⚡ --</button>
        <button class="status-pill clickable alpha-pill base" id="tb-alpha-pill" title="当前生效控制律权重 α_eff · 点击跳转策略控制">待同步</button>
        <span class="status-pill rec-pill" id="tb-rec-pill" hidden>● REC 0</span>
      </div>

      <nav class="mode-seg" id="tb-modes" aria-label="主控模式">
        <button class="seg-btn active" data-pmode="autonomous">自主飞行</button>
        <button class="seg-btn" data-pmode="rc">RC 遥控</button>
        <button class="seg-btn" data-pmode="waypoint">航点任务</button>
        <button class="seg-btn" data-pmode="manual">风洞台架</button>
      </nav>

      <div class="tb-actions">
        <button class="tb-btn primary" id="tb-run" title="运行 / 暂停 (Space)">⏳ 连接中</button>
        <button class="tb-btn" id="tb-step" title="暂停态单步推进 (.)">⏭ 单步</button>
        <select class="tb-select" id="tb-scale" title="仿真时间倍率">
          <option value="0.1">0.1×</option>
          <option value="0.25">0.25×</option>
          <option value="0.5">0.5×</option>
          <option value="1" selected>1.0×</option>
          <option value="2">2.0×</option>
        </select>
        <span class="tb-div"></span>
        <button class="tb-btn" id="tb-sfx" title="仿生扑翼与告警音效">音效</button>
        <button class="tb-btn" id="tb-zen" title="专注全屏视图 (H)">专注</button>
        <button class="tb-btn icon" id="tb-help" title="快捷键与操作指南 (?)">?</button>
      </div>
    `;

    this.modeBtns = this.el.querySelectorAll('#tb-modes .seg-btn');
    this.linkBadge = this.el.querySelector('#tb-link')!;
    this.phasePill = this.el.querySelector('#tb-phase')!;
    this.battPill = this.el.querySelector('#tb-batt')!;
    this.policyPill = this.el.querySelector('#tb-alpha-pill')!;
    this.recPill = this.el.querySelector('#tb-rec-pill')!;
    this.btnRun = this.el.querySelector('#tb-run')!;
    this.btnStep = this.el.querySelector('#tb-step')!;
    this.selScale = this.el.querySelector('#tb-scale')!;
    this.btnSfx = this.el.querySelector('#tb-sfx')!;
    this.btnZen = this.el.querySelector('#tb-zen')!;
  }

  private bind(): void {
    this.modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (this.store.isReplaying) {
          this.store.showToast('历史回放中，请先退出回放再切换模式', 'warn');
          return;
        }
        const pm = btn.dataset.pmode as PrimaryMode;
        this.cb.onModeSwitch(pm);
      });
    });

    this.battPill.addEventListener('click', () => this.cb.onJumpBattery());
    this.policyPill.addEventListener('click', () => this.cb.onJumpPolicy());
    this.btnRun.addEventListener('click', () => {
      if (this.store.isReplaying) {
        this.store.toggleReplayPlay();
        this.sound.click();
        return;
      }
      this.cb.onToggleRun();
    });
    this.btnStep.addEventListener('click', () => {
      if (this.store.isReplaying) {
        this.store.scrubReplay(this.store.replayIndex + 1);
        this.sound.click();
        return;
      }
      this.cb.onStepOnce();
    });
    this.selScale.addEventListener('change', () => {
      this.client.setTimeScale(Number(this.selScale.value));
      this.sound.click();
      this.selScale.blur();
    });
    this.btnSfx.addEventListener('click', () => this.cb.onToggleSfx());
    this.btnZen.addEventListener('click', () => this.cb.onToggleZen());
    this.el.querySelector('#tb-help')!.addEventListener('click', () => this.cb.onToggleHelp());
  }

  public sync(): void {
    const f = this.store.activeFrame;
    const pm = this.store.primaryMode;
    const online = this.store.linkStatus === 'online';
    const replaying = this.store.isReplaying;

    this.modeBtns.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.pmode === pm);
      btn.disabled = replaying;
    });

    // Link status + live FPS/telemetry telemetry pill
    const st = this.store.linkStatus;
    setClass(this.linkBadge, `status-pill ${st}`);
    if (st === 'online') {
      const hzPart = this.store.telemetryHz > 0 ? `${this.store.telemetryHz}Hz` : '在线';
      const fpsPart = this.store.renderFps > 0 ? ` · ${this.store.renderFps}fps` : '';
      setText(this.linkBadge, `${hzPart}${fpsPart}`);
    } else if (st === 'reconnecting') {
      setText(this.linkBadge, '重连中');
    } else {
      setText(this.linkBadge, '连接中');
    }

    // Recording / Replay pill
    if (this.store.isRecording) {
      this.recPill.hidden = false;
      setClass(this.recPill, 'status-pill rec-pill recording');
      setText(this.recPill, `● REC ${this.store.recordedCount}`);
    } else if (replaying) {
      this.recPill.hidden = false;
      setClass(this.recPill, 'status-pill rec-pill replaying');
      setText(this.recPill, `回放 #${this.store.replayIndex}`);
    } else {
      this.recPill.hidden = true;
    }

    if (f) {
      const phase = f.flight_phase ?? 'FLYING';
      let [pTxt, pCls] = PHASE_LABEL[phase] ?? ['飞行中', 'flying'];
      if (phase === 'FLYING' && f.control_mode === 'manual') {
        pTxt = f.free_flight ? '风洞自由' : '风洞系留';
      } else if (phase === 'LANDING' && f.session?.low_batt_landing) {
        pTxt = '低电迫降';
      }
      setClass(this.phasePill, `status-pill phase-pill ${pCls}`);
      setText(this.phasePill, f.run_mode === 'timed' && f.control_mode !== 'manual' ? `评测 · ${pTxt}` : pTxt);

      // Always-visible 2S LiPo battery pill (unified thresholds: <15% or lowV danger, <30% warn)
      const inf = Boolean(f.session?.infinite_battery);
      const soc = f.powertrain?.soc_pct ?? 100;
      const lowV = Boolean(f.powertrain?.low_voltage);
      const bCls = inf ? 'info' : (lowV || soc < 15 ? 'danger' : (soc < 30 ? 'warn' : 'ok'));
      setClass(this.battPill, `status-pill clickable batt-pill ${bCls}`);
      setText(this.battPill, inf ? '⚡ ∞' : `⚡ ${Math.round(soc)}%`);

      // Always-visible effective control law / alpha pill (surfaces safety override reason cleanly)
      const isRl = f.alpha_rl > 0.01 && f.control_mode !== 'manual';
      const ov = f.alpha_override_reason;
      const isSafetyOverride = Boolean(ov && ov !== 'CLASSICAL_SELECTED' && ov !== 'WIND_TUNNEL');
      setClass(this.policyPill, `status-pill clickable alpha-pill ${isRl ? 'rl' : (isSafetyOverride ? 'warn' : 'base')}`);
      setText(
        this.policyPill,
        f.control_mode === 'manual'
          ? '开环直驱'
          : (isRl ? `RL α=${f.alpha_rl.toFixed(2)}` : (isSafetyOverride ? '经典 (安全接管)' : '经典底座')),
      );
      this.policyPill.title = ov
        ? `当前生效 α_eff = ${f.alpha_rl.toFixed(2)} (${ov}) · 点击跳转策略控制`
        : `当前生效控制律权重 α_eff = ${f.alpha_rl.toFixed(2)} · 点击跳转策略控制`;

      if (replaying) {
        this.btnRun.classList.toggle('active', this.store.replayPlaying);
        setText(this.btnRun, this.store.replayPlaying ? '⏸ 回放中' : '▶ 回放暂停');
        this.btnStep.classList.remove('subtle');
        this.selScale.disabled = true;
      } else {
        this.btnRun.classList.toggle('active', f.running && online);
        setText(this.btnRun, !online ? '⚠ 离线' : (f.running ? '⏸ 运行中' : '▶ 已暂停'));
        this.btnStep.classList.toggle('subtle', f.running);
        this.selScale.disabled = !online;
      }

      const scaleStr = String(f.time_scale);
      if (this.selScale.value !== scaleStr) {
        for (let i = 0; i < this.selScale.options.length; i++) {
          const o = this.selScale.options[i];
          if (Math.abs(Number(o.value) - f.time_scale) < 0.02) {
            this.selScale.value = o.value;
            break;
          }
        }
      }
    } else {
      setClass(this.phasePill, 'status-pill phase-pill idle');
      setText(this.phasePill, online ? '初始化' : '未连接');
      setClass(this.battPill, 'status-pill clickable batt-pill idle');
      setText(this.battPill, '⚡ --');
      setClass(this.policyPill, 'status-pill clickable alpha-pill base');
      setText(this.policyPill, '待同步');
      this.btnRun.classList.remove('active');
      setText(this.btnRun, online ? '⏳ 等待帧' : '⏳ 连接中');
      this.selScale.disabled = true;
    }

    this.btnSfx.classList.toggle('active', this.store.sfxEnabled);
    this.btnZen.classList.toggle('active', this.store.zenMode);
  }
}
