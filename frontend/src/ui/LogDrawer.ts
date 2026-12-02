import type { SoundEngine } from '../audio/SoundEngine';
import type { LogCategory, LogEntry } from '../state/AlertEngine';
import type { ConsoleStore } from '../state/ConsoleStore';
import { downloadBlob, escHtml, setClass, setText } from './dom';

type CatFilter = 'ALL' | LogCategory;

/** Collapsible bottom flight-test event log drawer with cached DOM refs and incremental row appends. */
export class LogDrawer {
  private el: HTMLElement;
  private store: ConsoleStore;
  private sound: SoundEngine;

  private catFilter: CatFilter = 'ALL';
  private warnOnly = false;
  private searchQuery = '';
  private lastLogIdRendered = -1;
  private lastTickerLogId = -1;
  private lastLogLen = -1;
  private lastOpenState = false;

  // Cached DOM references (zero per-sync querySelector overhead)
  private logBody!: HTMLElement;
  private logChev!: HTMLElement;
  private warnCnt!: HTMLElement;
  private errCnt!: HTMLElement;
  private ledEl!: HTMLElement;
  private tickerEl!: HTMLElement;
  private streamEl!: HTMLElement;
  private catBtns!: NodeListOf<HTMLButtonElement>;

  constructor(container: HTMLElement, store: ConsoleStore, sound: SoundEngine) {
    this.el = container;
    this.store = store;
    this.sound = sound;
    this.render();
    this.bind();
  }

  private render(): void {
    this.el.innerHTML = `
      <div class="log-bar" id="log-bar">
        <button class="log-toggle" id="log-toggle" title="展开/收起系统日志 (L)">
          <span class="led-dot ok" id="log-led"></span>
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

    this.logBody = this.el.querySelector('#log-body')!;
    this.logChev = this.el.querySelector('#log-chev')!;
    this.warnCnt = this.el.querySelector('#log-warn-cnt')!;
    this.errCnt = this.el.querySelector('#log-err-cnt')!;
    this.ledEl = this.el.querySelector('#log-led')!;
    this.tickerEl = this.el.querySelector('#log-ticker')!;
    this.streamEl = this.el.querySelector('#log-stream')!;
    this.catBtns = this.el.querySelectorAll('#log-cats .log-pill');
  }

  private bind(): void {
    const toggle = () => {
      this.store.setUi({ logDrawerOpen: !this.store.logDrawerOpen });
      this.sound.click();
    };
    this.el.querySelector('#log-toggle')!.addEventListener('click', toggle);
    this.tickerEl.addEventListener('click', toggle);

    this.catBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.catFilter = btn.dataset.cat as CatFilter;
        this.catBtns.forEach((b) => b.classList.toggle('active', b === btn));
        this.renderList(true);
        this.sound.click();
      });
    });

    const warnBtn = this.el.querySelector<HTMLButtonElement>('#log-warn-only')!;
    warnBtn.addEventListener('click', () => {
      this.warnOnly = !this.warnOnly;
      warnBtn.classList.toggle('active', this.warnOnly);
      this.renderList(true);
      this.sound.click();
    });

    const searchInp = this.el.querySelector<HTMLInputElement>('#log-search')!;
    searchInp.addEventListener('input', () => {
      this.searchQuery = searchInp.value.trim().toLowerCase();
      this.renderList(true);
    });

    this.el.querySelector('#log-clear')!.addEventListener('click', () => {
      this.store.clearLogs();
      this.sound.click();
    });

    this.el.querySelector('#log-export')!.addEventListener('click', () => {
      const lines = this.store.logs.map(
        (l) => `[${l.wallTime}] [T+${l.simTime.toFixed(2)}s] [${l.level.toUpperCase()}] [${l.category}] ${l.message}`,
      );
      downloadBlob(`odonata_m200_events_${Date.now()}.log`, lines.join('\n'), 'text/plain');
      this.sound.click(true);
    });
  }

  private matchesFilter(l: LogEntry): boolean {
    if (this.catFilter !== 'ALL' && l.category !== this.catFilter) return false;
    if (this.warnOnly && l.level !== 'warn' && l.level !== 'error') return false;
    if (this.searchQuery && !l.message.toLowerCase().includes(this.searchQuery)) return false;
    return true;
  }

  private createRowElement(l: LogEntry): HTMLDivElement {
    const row = document.createElement('div');
    row.className = `log-row ${l.level}`;
    row.dataset.logId = String(l.id);
    row.innerHTML =
      `<span class="lr-t">${l.wallTime}</span>` +
      `<span class="lr-sim">T+${l.simTime.toFixed(1)}s</span>` +
      `<span class="lr-cat">${l.category}</span>` +
      `<span class="lr-msg">${escHtml(l.message)}</span>`;
    return row;
  }

  public sync(): void {
    const open = this.store.logDrawerOpen;
    if (open !== this.lastOpenState) {
      this.el.classList.toggle('open', open);
      this.logBody.hidden = !open;
      setText(this.logChev, open ? '▼' : '▲');
    }

    const logs = this.store.logs;
    const latest = logs[logs.length - 1];
    const latestId = latest?.id ?? 0;

    if (latestId !== this.lastTickerLogId || logs.length !== this.lastLogLen) {
      this.lastTickerLogId = latestId;
      this.lastLogLen = logs.length;

      let warns = 0;
      let errs = 0;
      for (let i = 0; i < logs.length; i++) {
        const lv = logs[i].level;
        if (lv === 'warn') warns++;
        else if (lv === 'error') errs++;
      }

      this.warnCnt.hidden = warns === 0;
      setText(this.warnCnt, `${warns} 告警`);
      this.errCnt.hidden = errs === 0;
      setText(this.errCnt, `${errs} 错误`);
      setClass(this.ledEl, `led-dot ${errs > 0 ? 'danger' : (warns > 0 ? 'warn' : 'ok')}`);

      if (latest) {
        this.tickerEl.innerHTML =
          `<span class="lt-time">${latest.wallTime}</span>` +
          `<span class="lt-cat ${latest.level}">${latest.category}</span>` +
          `<span class="lt-msg">${escHtml(latest.message)}</span>`;
      } else {
        setText(this.tickerEl, '暂无日志事件');
      }
    }

    if (open) {
      if (!this.lastOpenState || latestId < this.lastLogIdRendered || logs.length === 0) {
        this.renderList(false);
        this.lastLogIdRendered = latestId;
      } else if (latestId > this.lastLogIdRendered) {
        this.appendNewRows(logs);
        this.lastLogIdRendered = latestId;
      }
    }
    this.lastOpenState = open;
  }

  private scrollRafId: number | null = null;
  private cachedOldestId = -1;

  private scheduleScrollToBottom(): void {
    if (this.scrollRafId !== null) return;
    this.scrollRafId = requestAnimationFrame(() => {
      this.scrollRafId = null;
      this.streamEl.scrollTop = this.streamEl.scrollHeight;
    });
  }

  private appendNewRows(logs: LogEntry[]): void {
    const stream = this.streamEl;
    const wasNearBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 28;
    const oldestId = logs.length > 0 ? logs[0].id : -1;
    // If store evicted old logs beyond 400 cap, drop matching stale DOM rows cleanly
    if (this.cachedOldestId > 0 && oldestId > this.cachedOldestId) {
      while (stream.firstElementChild) {
        const rowId = Number((stream.firstElementChild as HTMLElement).dataset.logId ?? 0);
        if (rowId > 0 && rowId < oldestId) {
          stream.removeChild(stream.firstElementChild);
        } else {
          break;
        }
      }
    }
    this.cachedOldestId = oldestId;

    const frag = document.createDocumentFragment();
    let appended = 0;
    for (let i = logs.length - 1; i >= 0; i--) {
      if (logs[i].id <= this.lastLogIdRendered) break;
      if (this.matchesFilter(logs[i])) {
        frag.insertBefore(this.createRowElement(logs[i]), frag.firstChild);
        appended += 1;
      }
    }
    if (appended === 0) return;
    if (stream.firstElementChild?.classList.contains('log-empty')) {
      stream.innerHTML = '';
    }
    stream.appendChild(frag);
    while (stream.childElementCount > 400) {
      stream.removeChild(stream.firstElementChild!);
    }
    if (wasNearBottom) {
      this.scheduleScrollToBottom();
    }
  }

  private renderList(forceScrollReset: boolean): void {
    const stream = this.streamEl;
    const wasNearBottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 28;
    this.cachedOldestId = this.store.logs.length > 0 ? this.store.logs[0].id : -1;

    const filtered = this.store.logs.filter((l) => this.matchesFilter(l));
    if (filtered.length === 0) {
      stream.innerHTML = '<div class="log-empty">无匹配日志记录</div>';
      return;
    }

    const frag = document.createDocumentFragment();
    for (let i = 0; i < filtered.length; i++) {
      frag.appendChild(this.createRowElement(filtered[i]));
    }
    stream.innerHTML = '';
    stream.appendChild(frag);

    if (wasNearBottom || forceScrollReset) {
      this.scheduleScrollToBottom();
    }
  }
}
