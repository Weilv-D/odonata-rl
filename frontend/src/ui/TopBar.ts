import type { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import type { ConsoleStore } from '../state/ConsoleStore';
import type { PrimaryMode } from '../types';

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
        <span class="status-pill connecting" id="tb-link">连接中</span>
        <span class="status-pill phase-pill flying" id="tb-phase">飞行中</span>
        <button class="status-pill clickable batt-pill ok" id="tb-batt" title="2S LiPo 剩余电量 · 点击跳转换电/无限电设置">⚡ 100%</button>
        <button class="status-pill clickable alpha-pill" id="tb-alpha-pill" title="当前生效控制律权重 α_eff · 点击跳转策略控制">α 0.00</button>
        <span class="status-pill rec-pill" id="tb-rec-pill" hidden>● REC 0</span>
      </div>

      <nav class="mode-seg" id="tb-modes" aria-label="主控模式">
        <button class="seg-btn active" data-pmode="autonomous">自主飞行</button>
        <button class="seg-btn" data-pmode="rc">RC 遥控</button>
        <button class="seg-btn" data-pmode="waypoint">航点任务</button>
        <button class="seg-btn" data-pmode="manual">风洞台架</button>
      </nav>

      <div class="tb-actions">
        <button class="tb-btn primary active" id="tb-run" title="运行 / 暂停 (Space)">⏸ 运行中</button>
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
    this.selScale = this.el.querySelector('#tb-scale')!;
    this.btnSfx = this.el.querySelector('#tb-sfx')!;
    this.btnZen = this.el.querySelector('#tb-zen')!;
  }

  private bind(): void {
    this.modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const pm = btn.dataset.pmode as PrimaryMode;
        this.cb.onModeSwitch(pm);
      });
    });

    this.battPill.addEventListener('click', () => this.cb.onJumpBattery());
    this.policyPill.addEventListener('click', () => this.cb.onJumpPolicy());
    this.btnRun.addEventListener('click', () => this.cb.onToggleRun());
    this.el.querySelector('#tb-step')!.addEventListener('click', () => this.cb.onStepOnce());
    this.selScale.addEventListener('change', () => {
      this.client.setTimeScale(Number(this.selScale.value));
      this.sound.click();
    });
    this.btnSfx.addEventListener('click', () => this.cb.onToggleSfx());
    this.btnZen.addEventListener('click', () => this.cb.onToggleZen());
    this.el.querySelector('#tb-help')!.addEventListener('click', () => this.cb.onToggleHelp());
  }

  public sync(): void {
    const f = this.store.activeFrame;
    const pm = this.store.primaryMode;

    this.modeBtns.forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.pmode === pm);
    });

    // Link status
    const st = this.store.linkStatus;
    this.linkBadge.className = `status-pill ${st}`;
    if (st === 'online') {
      this.linkBadge.textContent = this.store.telemetryHz > 0 ? `在线 ${this.store.telemetryHz}Hz` : '在线';
    } else if (st === 'reconnecting') {
      this.linkBadge.textContent = '重连中';
    } else {
      this.linkBadge.textContent = '连接中';
    }

    // Recording pill
    if (this.store.isRecording) {
      this.recPill.hidden = false;
      this.recPill.className = 'status-pill rec-pill recording';
      this.recPill.textContent = `● REC ${this.store.recordedFrames.length}`;
    } else if (this.store.isReplaying) {
      this.recPill.hidden = false;
      this.recPill.className = 'status-pill rec-pill replaying';
      this.recPill.textContent = `回放 #${this.store.replayIndex}`;
    } else {
      this.recPill.hidden = true;
    }

    if (f) {
      const phaseMap: Record<string, [string, string]> = {
        IDLE: ['地面待命', 'idle'],
        TAKEOFF: ['起飞中', 'info'],
        FLYING: [f.control_mode === 'manual' ? (f.free_flight ? '风洞自由' : '风洞系留') : '飞行中', 'flying'],
        LANDING: [f.session?.low_batt_landing ? '低电迫降' : '降落中', 'warn'],
        RTH: ['自动返航', 'info'],
        CRASHED: ['坠机暂停', 'danger'],
      };
      const [pTxt, pCls] = phaseMap[f.flight_phase ?? 'FLYING'] ?? ['飞行中', 'flying'];
      this.phasePill.className = `status-pill phase-pill ${pCls}`;
      this.phasePill.textContent = f.run_mode === 'timed' && f.control_mode !== 'manual' ? `评测 · ${pTxt}` : pTxt;

      // Always-visible 2S LiPo battery pill
      const inf = Boolean(f.session?.infinite_battery);
      const soc = f.powertrain?.soc_pct ?? 100;
      const lowV = Boolean(f.powertrain?.low_voltage);
      const bCls = inf ? 'info' : (lowV || soc < 15 ? 'danger' : (soc < 35 ? 'warn' : 'ok'));
      this.battPill.className = `status-pill clickable batt-pill ${bCls}`;
      this.battPill.textContent = inf ? '⚡ ∞' : `⚡ ${Math.round(soc)}%`;

      // Always-visible effective control law / alpha pill
      const isRl = f.alpha_rl > 0.01 && f.control_mode !== 'manual';
      this.policyPill.className = `status-pill clickable alpha-pill ${isRl ? 'rl' : 'base'}`;
      this.policyPill.textContent = f.control_mode === 'manual'
        ? '开环直驱'
        : (isRl ? `RL α=${f.alpha_rl.toFixed(2)}` : '经典底座');

      this.btnRun.classList.toggle('active', f.running);
      this.btnRun.textContent = f.running ? '⏸ 运行中' : '▶ 已暂停';
      const stepBtn = this.el.querySelector<HTMLButtonElement>('#tb-step');
      if (stepBtn) {
        stepBtn.classList.toggle('subtle', f.running);
      }
      const scaleStr = String(f.time_scale);
      if (this.selScale.value !== scaleStr) {
        const opts = Array.from(this.selScale.options);
        const match = opts.find((o) => Math.abs(Number(o.value) - f.time_scale) < 0.02);
        if (match) this.selScale.value = match.value;
      }
    }

    this.btnSfx.classList.toggle('active', this.store.sfxEnabled);
    this.btnZen.classList.toggle('active', this.store.zenMode);
  }
}
