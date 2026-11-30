import type { SoundEngine } from '../audio/SoundEngine';
import type { LogCategory } from '../state/AlertEngine';
import type { ConsoleStore } from '../state/ConsoleStore';
import { downloadBlob, escHtml } from './dom';

type CatFilter = 'ALL' | LogCategory;

/** Collapsible bottom flight-test event log drawer (30px ticker when collapsed, 186px terminal when expanded). */
export class LogDrawer {
  private el: HTMLElement;
  private store: ConsoleStore;
  private sound: SoundEngine;

  private catFilter: CatFilter = 'ALL';
  private warnOnly = false;
  private searchQuery = '';
  private lastLogIdRendered = -1;
  private lastOpenState = false;

  constructor(container: HTMLElement, store: ConsoleStore, sound: SoundEngine) {
    this.el = container;
    this.store = store;
    this.sound = sound;
    this.render();
    this.bind();
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    return this.el.querySelector(sel) as T;
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="log-bar" id="log-bar">
        <button class="log-toggle" id="log-toggle" title="展开/收起系统日志 (L)">
          <span class="led-dot" id="log-led"></span>
          <span class="log-title">系统日志</span>
          <span class="log-chevron" id="log-chev">▲</span>
        </button>

        <div class="log-ticker" id="log-ticker">等待遥测链路事件...</div>

        <div class="log-badges">
          <span class="log-cnt warn" id="log-warn-cnt" hidden>0 告警</span>
          <span class="log-cnt err" id="log-err-cnt" hidden>0 错误</span>
          <span class="log-kbd">L</span>
        </div>
      </div>

      <div class="log-body" id="log-body" hidden>
        <div class="log-toolbar">
          <div class="log-cats" id="log-cats">
            <button class="log-pill active" data-cat="ALL">全部</button>
            <button class="log-pill" data-cat="SAFETY">安全</button>
            <button class="log-pill" data-cat="CTRL">飞控</button>
            <button class="log-pill" data-cat="ENV">环境</button>
            <button class="log-pill" data-cat="SYS">系统</button>
          </div>
          <div class="log-tools-r">
            <button class="log-pill" id="log-warn-only">仅告警/错误</button>
            <input class="log-search" id="log-search" type="text" placeholder="筛选关键字..." />
            <button class="inline-btn" id="log-export">导出</button>
            <button class="inline-btn" id="log-clear">清空</button>
          </div>
        </div>
        <div class="log-stream oled-cavity" id="log-stream"></div>
      </div>
    `;
  }

  private bind(): void {
    const toggle = () => {
      this.store.setUi({ logDrawerOpen: !this.store.logDrawerOpen });
      this.sound.click();
    };
    this.q('#log-toggle').addEventListener('click', toggle);
    this.q('#log-ticker').addEventListener('click', toggle);

    this.el.querySelectorAll<HTMLButtonElement>('#log-cats .log-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.catFilter = btn.dataset.cat as CatFilter;
        this.el.querySelectorAll('#log-cats .log-pill').forEach((b) => b.classList.toggle('active', b === btn));
        this.renderList(true);
        this.sound.click();
      });
    });

    const warnBtn = this.q<HTMLButtonElement>('#log-warn-only');
    warnBtn.addEventListener('click', () => {
      this.warnOnly = !this.warnOnly;
      warnBtn.classList.toggle('active', this.warnOnly);
      this.renderList(true);
      this.sound.click();
    });

    const searchInp = this.q<HTMLInputElement>('#log-search');
    searchInp.addEventListener('input', () => {
      this.searchQuery = searchInp.value.trim().toLowerCase();
      this.renderList(true);
    });

    this.q('#log-clear').addEventListener('click', () => {
      this.store.clearLogs();
      this.sound.click();
    });

    this.q('#log-export').addEventListener('click', () => {
      const lines = this.store.logs.map(
        (l) => `[${l.wallTime}] [T+${l.simTime.toFixed(2)}s] [${l.level.toUpperCase()}] [${l.category}] ${l.message}`,
      );
      downloadBlob(`odonata_m200_events_${Date.now()}.log`, lines.join('\n'), 'text/plain');
      this.sound.click(true);
    });
  }

  public sync(): void {
    const open = this.store.logDrawerOpen;
    this.el.classList.toggle('open', open);
    this.q('#log-body').hidden = !open;
    this.q('#log-chev').textContent = open ? '▼' : '▲';

    const logs = this.store.logs;
    const latest = logs[logs.length - 1];
    let warns = 0;
    let errs = 0;
    for (const l of logs) {
      if (l.level === 'warn') warns++;
      else if (l.level === 'error') errs++;
    }

    const wEl = this.q('#log-warn-cnt');
    wEl.hidden = warns === 0;
    wEl.textContent = `${warns} 告警`;

    const eEl = this.q('#log-err-cnt');
    eEl.hidden = errs === 0;
    eEl.textContent = `${errs} 错误`;

    const led = this.q('#log-led');
    led.className = `led-dot ${errs > 0 ? 'danger' : (warns > 0 ? 'warn' : 'ok')}`;

    const ticker = this.q('#log-ticker');
    if (latest) {
      ticker.innerHTML =
        `<span class="lt-time">${latest.wallTime}</span>` +
        `<span class="lt-cat ${latest.level}">${latest.category}</span>` +
        `<span class="lt-msg">${escHtml(latest.message)}</span>`;
    } else {
      ticker.textContent = '暂无日志事件';
    }

    const latestId = latest?.id ?? 0;
    if (open && (latestId !== this.lastLogIdRendered || !this.lastOpenState)) {
      this.renderList(false);
      this.lastLogIdRendered = latestId;
    }
    this.lastOpenState = open;
  }

  private renderList(forceScrollReset: boolean): void {
    const stream = this.q('#log-stream');
    const wasNearBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 24;

    const filtered = this.store.logs.filter((l) => {
      if (this.catFilter !== 'ALL' && l.category !== this.catFilter) return false;
      if (this.warnOnly && l.level !== 'warn' && l.level !== 'error') return false;
      if (this.searchQuery && !l.message.toLowerCase().includes(this.searchQuery)) return false;
      return true;
    });

    if (filtered.length === 0) {
      stream.innerHTML = '<div class="log-empty">无匹配日志记录</div>';
      return;
    }

    stream.innerHTML = filtered
      .map(
        (l) =>
          `<div class="log-row ${l.level}">` +
          `<span class="lr-t">${l.wallTime}</span>` +
          `<span class="lr-sim">T+${l.simTime.toFixed(1)}s</span>` +
          `<span class="lr-cat">${l.category}</span>` +
          `<span class="lr-msg">${escHtml(l.message)}</span>` +
          `</div>`,
      )
      .join('');

    if (wasNearBottom || forceScrollReset) {
      stream.scrollTop = stream.scrollHeight;
    }
  }
}
