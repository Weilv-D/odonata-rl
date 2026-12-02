import './styles.css';
import { SoundEngine } from './audio/SoundEngine';
import { SimClient } from './net/SimClient';
import { DragonflyScene } from './scene/DragonflyScene';
import { ConsoleStore } from './state/ConsoleStore';
import type { CameraPreset, FlightAction, PrimaryMode, SimFrame } from './types';
import { LeftDock } from './ui/LeftDock';
import { LogDrawer } from './ui/LogDrawer';
import { RCCockpit } from './ui/RCCockpit';
import { RightDock } from './ui/RightDock';
import { TopBar } from './ui/TopBar';
import { ViewportHud } from './ui/ViewportHud';
import { isTextEntryElement } from './ui/dom';

const CAM_KEYS: CameraPreset[] = ['chase', 'fpv', 'iso', 'front', 'side', 'top', 'wake'];

const CAM_ZH: Record<CameraPreset, string> = {
  chase: '尾随视角',
  fpv: 'FPV 第一人称',
  iso: '等轴视角',
  front: '前视视角',
  side: '侧视视角',
  top: '顶视视角',
  wake: '尾迹视角',
};

const ACTION_ZH: Record<FlightAction, string> = {
  takeoff: '自动起飞',
  land: '受控降落',
  rth: '自动返航',
  reset_air: '空中复飞',
  reset_ground: '地面待命',
  emergency_kill: '紧急停机',
  recover_crash: '坠机复飞',
  abort_hold: '悬停接管',
};

function mountShell(root: HTMLElement): void {
  root.innerHTML = `
    <div class="app-shell">
      <header class="topbar" id="topbar"></header>
      <div class="workspace" id="workspace">
        <aside class="dock" id="left-dock"></aside>
        <div class="center-col">
          <main class="viewport" id="viewport-wrap">
            <canvas id="canvas3d"></canvas>
          </main>
          <section class="log-drawer" id="log-drawer"></section>
        </div>
        <aside class="dock right" id="right-dock"></aside>
      </div>
    </div>

    <div class="modal-backdrop" id="help-modal" hidden>
      <div class="modal-card">
        <div class="modal-hdr">
          <h3>快捷键与操作指南</h3>
          <button class="inline-btn" id="help-close">关闭 [ESC]</button>
        </div>
        <div class="kbd-grid">
          <kbd>Space</kbd><span>运行 / 暂停仿真（回放态下为播放/暂停；RC 遥控模式防误触）</span>
          <kbd>.</kbd><span>暂停态单步推进 50 Hz 控制周期（回放态步进 1 帧）</span>
          <kbd>W A S D / 方向键</kbd><span>RC 遥控：前后俯仰 / 左右滚转（支持平滑斜坡）</span>
          <kbd>Q / E</kbd><span>RC 遥控：左偏航 / 右偏航</span>
          <kbd>R / F / Shift / C</kbd><span>RC 遥控：上升(加油门) / 下降(减油门)，亦支持 PgUp/PgDn</span>
          <kbd>单击地面 / 雷达</kbd><span>航点模式直接指派目标；自主模式按住 Shift + 点击地面</span>
          <kbd>1 - 7</kbd><span>切换镜头视角（尾随 / FPV / 等轴 / 前 / 侧 / 顶 / 尾迹）</span>
          <kbd>双击 3D 画布</kbd><span>快速复位当前镜头跟随姿态</span>
          <kbd>I</kbd><span>展开 / 收起右上角航空仪表盘与雷达</span>
          <kbd>[ / ]</kbd><span>分别折叠或展开左侧控制栏 / 右侧遥测栏</span>
          <kbd>H</kbd><span>切换专注全屏视图（同时收起左右侧栏）</span>
          <kbd>L</kbd><span>展开 / 收起底部系统日志抽屉</span>
          <kbd>双击任意滑块</kbd><span>一键恢复该参数的标称默认值（时间轴滑块除外）</span>
          <kbd>? / /</kbd><span>打开 / 关闭本帮助窗口</span>
        </div>
      </div>
    </div>
  `;
}

function bootstrap(): void {
  const appEl = document.getElementById('app')!;
  mountShell(appEl);

  const store = new ConsoleStore();
  const client = new SimClient(store);
  const sound = new SoundEngine();

  const workspaceEl = document.getElementById('workspace')!;
  const viewportEl = document.getElementById('viewport-wrap')!;
  const helpModalEl = document.getElementById('help-modal')!;

  const scene3d = new DragonflyScene(
    document.getElementById('canvas3d') as HTMLCanvasElement,
    viewportEl,
  );
  scene3d.getWaypointAltM = () => store.waypointAltM;
  scene3d.showVectors = store.layers.vectors;
  scene3d.showWind = store.layers.wind;
  scene3d.showVortex = store.layers.vortex;
  scene3d.showCpMap = store.layers.cpMap;
  scene3d.showTrails = store.layers.trails;
  scene3d.showRefPath = store.layers.refPath;
  scene3d.onOrbitStateChange = (orbiting) => {
    store.setUi({ cameraUserOrbiting: orbiting });
  };
  // V-P1-05: Ingest every 100 Hz WS frame straight into 18 ms timestamp jitter buffer (zero 3:2 60/100 Hz stutter)
  client.onRawLiveFrame = (frame, wallMs) => {
    if (!store.isReplaying) {
      scene3d.pushKinematicSample(frame, wallMs);
    }
  };

  const rcCockpit = new RCCockpit(
    (payload) => {
      client.send(payload as unknown as Record<string, unknown>, true);
    },
    (gpName) => {
      store.setUi({ gamepadName: gpName });
      if (gpName) {
        store.addLog('ok', 'SYS', `检测到外接手柄: ${gpName.slice(0, 28)}`);
        store.showToast(`已连接手柄: ${gpName.slice(0, 24)}`, 'ok');
      }
    },
    () => {
      client.sendRcHeartbeat();
    },
  );

  const switchPrimaryMode = (pm: PrimaryMode) => {
    if (store.isReplaying) {
      store.showToast('历史回放模式下不可切换实时模式，请先退出回放', 'warn');
      return;
    }
    if (!client.isOnline) {
      store.showToast('测控链路未连接，无法切换模式', 'warn');
      return;
    }
    if (pm === 'autonomous') {
      client.setParams({ primary_mode: 'auto', free_flight: true });
      store.showToast('切换至自主飞行模式', 'info');
    } else if (pm === 'rc') {
      client.setParams({ primary_mode: 'rc', free_flight: true });
      store.showToast('切换至 RC 遥控模式 (WASD/QE/RF 或拖拽双摇杆)', 'info');
    } else if (pm === 'waypoint') {
      client.setParams({ primary_mode: 'waypoint', free_flight: true });
      store.showToast('切换至航点任务模式 (单击地面或雷达设点)', 'info');
    } else {
      client.setParams({ primary_mode: 'wind_tunnel', free_flight: false });
      store.showToast('切换至风洞测力台架模式', 'info');
    }
    store.setUi({ leftTab: 'control' });
    sound.click(true);
  };

  const toggleRun = () => {
    if (store.isReplaying) {
      store.toggleReplayPlay();
      sound.click(true);
      return;
    }
    if (!client.isOnline) {
      store.showToast('测控链路未连接', 'warn');
      return;
    }
    const cur = store.activeFrame?.running ?? true;
    client.setRunning(!cur);
    store.addLog('info', 'SYS', cur ? '仿真已暂停' : '仿真恢复运行');
    store.showToast(cur ? '仿真已暂停' : '仿真继续运行', 'info');
    sound.click(true);
  };

  const selectCamera = (cam: CameraPreset) => {
    store.setUi({ cameraPreset: cam, cameraUserOrbiting: false });
    scene3d.setCameraPreset(cam);
    store.showToast(`镜头: ${CAM_ZH[cam]}`, 'info');
    sound.click();
  };

  const refreshStaticVisuals = () => {
    const f = store.activeFrame;
    if (f && (!f.running || store.isReplaying)) {
      scene3d.updateFromFrame(f, true);
    }
  };

  const topBar = new TopBar(document.getElementById('topbar')!, store, client, sound, {
    onModeSwitch: switchPrimaryMode,
    onToggleRun: toggleRun,
    onStepOnce: () => {
      if (store.isReplaying) {
        store.scrubReplay(store.replayIndex + 1);
      } else {
        client.stepOnce();
      }
      sound.click();
    },
    onToggleSfx: () => {
      const next = !store.sfxEnabled;
      sound.setEnabled(next);
      store.setUi({ sfxEnabled: next });
      store.showToast(next ? '仿生音效已开启' : '仿生音效已静音', 'info');
    },
    onToggleZen: () => {
      const next = !store.zenMode;
      store.setUi({ zenMode: next });
      store.showToast(next ? '进入专注全屏视图 (按 H 退出)' : '已恢复双侧工具栏', 'info');
      sound.click();
    },
    onToggleHelp: () => {
      store.setUi({ helpOpen: !store.helpOpen });
    },
    onJumpBattery: () => {
      store.setUi({ rightTab: 'airframe', rightCollapsed: false });
      sound.click();
    },
    onJumpPolicy: () => {
      store.setUi({ leftTab: 'control', leftCollapsed: false });
      sound.click();
    },
  });

  const leftDock = new LeftDock(document.getElementById('left-dock')!, store, client, sound, rcCockpit, {
    onClearTrails: () => {
      scene3d.clearTrails();
      rightDock.clearScopeHistory();
      store.resetLiveMetrics();
    },
    onResetComplete: () => {
      store.alertEngine.reset();
      if (store.isReplaying) store.setReplayMode(false);
    },
  });

  const rightDock = new RightDock(document.getElementById('right-dock')!, store, client, sound, {
    onSaveGhost: () => {
      const saved = store.saveGhost(scene3d.getLiveTrailPoints());
      if (saved && store.ghost) {
        scene3d.setGhostTrail(store.ghost.points);
        vpHud.overlay.setGhostPoints(store.ghost.points);
        store.showToast(`已锁定基线 [${store.ghost.label}]`, 'ok');
        sound.click(true);
      } else {
        store.showToast('飞行轨迹点不足，请运行数秒后再锁定基线', 'warn');
      }
    },
    onClearGhost: () => {
      store.clearGhost();
      scene3d.setGhostTrail(null);
      vpHud.overlay.setGhostPoints(null);
      store.showToast('已清除幽灵对照基线', 'info');
      sound.click();
    },
    onReplayExit: () => {
      // Force live reference path re-sync upon returning from historical replay (F-P2-04)
      lastSyncedRefPathVer = -1;
      const live = store.liveFrame;
      if (live) {
        const wingAudioActive = live.running && live.flight_phase !== 'IDLE' && live.flight_phase !== 'CRASHED';
        sound.updateWingbeat(live.f_act_hz, wingAudioActive);
      }
    },
  });

  const logDrawer = new LogDrawer(document.getElementById('log-drawer')!, store, sound);

  const vpHud = new ViewportHud(viewportEl, store, sound, rcCockpit, {
    onSelectCamera: selectCamera,
    onRecenterCamera: () => {
      scene3d.setCameraPreset(store.cameraPreset);
      store.setUi({ cameraUserOrbiting: false });
      store.showToast('已恢复镜头自动尾随', 'info');
      sound.click();
    },
    onToggleLayer: (key) => {
      const next = !store.layers[key];
      store.setLayers({ [key]: next });
      scene3d.showVectors = store.layers.vectors;
      scene3d.showWind = store.layers.wind;
      scene3d.showVortex = store.layers.vortex;
      scene3d.showCpMap = store.layers.cpMap;
      scene3d.showTrails = store.layers.trails;
      scene3d.showRefPath = store.layers.refPath;
      if (key === 'vectors' || key === 'cpMap') {
        client.setIncludeStrips(store.layers.vectors || store.layers.cpMap);
      }
      refreshStaticVisuals();
      sound.click();
    },
    onTrailColorChange: (mode) => {
      store.setLayers({ trailColor: mode });
      scene3d.trailColorMode = mode;
      refreshStaticVisuals();
      sound.click();
    },
    onFlightAction: (action) => {
      if (store.isReplaying) {
        store.showToast('历史回放模式下请先退出回放再执行飞行指令', 'warn');
        return;
      }
      if (action === 'reset_air' || action === 'takeoff') {
        scene3d.clearTrails();
        rightDock.clearScopeHistory();
        store.resetLiveMetrics();
        store.alertEngine.reset();
      }
      if (action === 'emergency_kill') {
        rcCockpit.syncArmState('kill');
      } else if (action === 'takeoff' || action === 'reset_air' || action === 'recover_crash') {
        rcCockpit.prepareForTakeoff();
      } else if (action === 'abort_hold' && rcCockpit.armState === 'rth') {
        rcCockpit.syncArmState('armed');
      }
      client.sendFlightAction(action);
      store.addLog('info', 'CTRL', `视口快捷动作: ${ACTION_ZH[action] ?? action}`);
    },
    onRestartBenchmark: () => {
      const f = store.activeFrame;
      const tid = Math.min(3, f?.task_id ?? 0);
      const dur = f?.benchmark_duration_s ?? 10;
      scene3d.clearTrails();
      rightDock.clearScopeHistory();
      store.resetLiveMetrics();
      store.alertEngine.reset();
      client.startBenchmark(tid, dur);
      store.addLog('info', 'SYS', `重新启动 T${tid} 定时评测 (${dur}s)`);
    },
    onSwitchContinuous: () => {
      scene3d.clearTrails();
      rightDock.clearScopeHistory();
      store.resetLiveMetrics();
      client.setRunMode('continuous');
      client.sendFlightAction('reset_air');
      store.addLog('info', 'SYS', '切回持续无限飞行模式');
    },
    onOpenReplay: () => {
      store.setUi({ rightTab: 'lab', rightCollapsed: false });
      store.setReplayMode(true, Math.max(0, store.recordedCount - 1));
    },
    onSetRcAlpha: (v) => {
      client.setAlphaRl(v);
      rcCockpit.setAlphaSwitch(v < 0.25 ? 0 : (v < 0.75 ? 0.5 : 1));
      store.resetLiveMetrics();
    },
    getLiveTrail: () => scene3d.getLiveTrailFlat(),
  });

  // Click-to-Fly 3D Waypoints (honors user's Direct vs Append click mode!)
  const handleWaypointPick = (pos: [number, number, number], forceAppend = false) => {
    if (store.isReplaying) {
      store.showToast('历史回放模式下不可下发航点', 'warn');
      return;
    }
    if (!client.isOnline) {
      store.showToast('测控链路未连接，航点未下发', 'warn');
      return;
    }
    const append = forceAppend || store.waypointClickMode === 'append';
    sound.click(true);
    client.setWaypoint(pos, append);
    const label = append ? '追加巡航点' : '直飞航点';
    store.addLog('info', 'CTRL', `${label} (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}) m`);
    store.showToast(`${label}: (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}) m`, 'ok');
  };
  scene3d.onGroundWaypointClick = (pos) => handleWaypointPick(pos, false);
  vpHud.overlay.onRadarWaypointClick = handleWaypointPick;

  client.onDisconnect = () => {
    sound.silence();
    rcCockpit.resetVirtualDrag(false);
    topBar.sync();
    vpHud.syncUi();
  };
  client.onReconnect = () => {
    scene3d.clearTrails();
    rightDock.clearScopeHistory();
    store.handleReconnectReset();
  };

  // Debounced workspace layout sync — ONLY runs when dock/zen/drawer geometry actually changes!
  let lastLayoutSig = '';
  let layoutResizeTimer: number | null = null;
  const syncWorkspaceLayout = () => {
    const sig = `${store.zenMode ? 1 : 0}:${store.leftCollapsed ? 1 : 0}:${store.rightCollapsed ? 1 : 0}:${store.logDrawerOpen ? 1 : 0}`;
    if (sig === lastLayoutSig) return;
    lastLayoutSig = sig;
    workspaceEl.classList.toggle('zen', store.zenMode);
    workspaceEl.classList.toggle('left-collapsed', store.leftCollapsed);
    workspaceEl.classList.toggle('right-collapsed', store.rightCollapsed);
    if (layoutResizeTimer !== null) window.clearTimeout(layoutResizeTimer);
    layoutResizeTimer = window.setTimeout(() => {
      layoutResizeTimer = null;
      scene3d.resize();
      rightDock.resizeScopes();
      vpHud.overlay.resize();
      rcCockpit.refreshStickGeometry();
      // F-P2-02: Redraw cleared 2D canvases immediately when paused or offline after layout collapse/zen transition
      const f = store.activeFrame;
      if (f) {
        if (store.layers.instruments) {
          vpHud.overlay.draw(f, scene3d.getLiveTrailFlat());
        }
        rightDock.syncFrame(f, store.isReplaying, store.replaySlice, true, true);
      }
    }, 210);
  };

  // rAF-coalesced frame state & lossless multi-rate UI cadence scheduler
  let pendingFrame: SimFrame | null = null;
  let wasRcMode = false;
  let lastSyncedRefPathVer = -1;
  let lastReplayRefIdx = -1;
  let lastSessionObj: unknown = null;
  let sessionRev = 0;
  let lastUiStateSig = '';
  let lastDomSyncMs = 0;
  let lastHudDrawMs = 0;
  let lastScopeDrawMs = 0;
  let canvasSlot = 0; // 0 = HudOverlay slot, 1 = Scopes slot (staggered 30 Hz so no frame draws both)

  const syncRcCockpitMode = (f: SimFrame | null) => {
    const isRc = Boolean(f && f.control_mode === 'rc');
    rcCockpit.active = isRc;
    // Keep backend RC watchdog alive via ~4 Hz heartbeat when modal/replay/pause/crashed suppresses 30Hz stick loop
    rcCockpit.heartbeatOnly = isRc && (
      store.isReplaying
      || store.helpOpen
      || !f!.running
      || f!.flight_phase === 'CRASHED'
    );
  };

  const consumeFrame = (f: SimFrame) => {
    const nowMs = performance.now();
    const isRc = f.control_mode === 'rc';
    const isWp = f.control_mode === 'waypoint';
    const isAuto = f.control_mode === 'residual_rl' || f.control_mode === 'classical';
    const enteredRc = isRc && !wasRcMode;
    wasRcMode = isRc;

    syncRcCockpitMode(f);
    rcCockpit.syncSwitchesFromTelemetry(f.rc, enteredRc);
    scene3d.directWaypointClick = isWp && !store.isReplaying;
    scene3d.blockGroundClick = isRc || f.control_mode === 'manual' || store.isReplaying;
    vpHud.overlay.allowRadarClick = (isWp || isAuto) && !store.isReplaying;
    // F-P2-04: Autonomous mode requires Shift+Click on radar (matching 3D ground & help text)
    vpHud.overlay.requireShiftForRadarClick = isAuto && !isWp;
    viewportEl.classList.toggle('wp-pick-cursor', isWp && !store.isReplaying);

    // Zero-drop ref_path sync: live tracks store.refPathVersion; replay restores historical ref_path per frame
    if (store.isReplaying) {
      if (store.replayIndex !== lastReplayRefIdx) {
        lastReplayRefIdx = store.replayIndex;
        const histRef = store.getReplayRefPath(store.replayIndex);
        scene3d.setReferencePath(histRef);
        vpHud.overlay.setReferencePath(histRef);
      }
      lastSyncedRefPathVer = -1;
    } else {
      lastReplayRefIdx = -1;
      if (store.refPathVersion !== lastSyncedRefPathVer) {
        lastSyncedRefPathVer = store.refPathVersion;
        scene3d.setReferencePath(store.latestRefPath);
        vpHud.overlay.setReferencePath(store.latestRefPath);
      }
    }

    // 3D scene & bionic audio always run at full display cadence (60/120/144 Hz)
    scene3d.updateFromFrame(f, store.isReplaying);
    const wingAudioActive = f.running && !store.isReplaying && f.flight_phase !== 'IDLE' && f.flight_phase !== 'CRASHED';
    sound.updateWingbeat(f.f_act_hz, wingAudioActive);

    // F-P1-02 & F-P2-01: Comprehensive edge-triggered state signature (no paused 60 FPS throttle bypass!)
    if (f.session !== lastSessionObj) {
      lastSessionObj = f.session;
      sessionRev += 1;
    }
    const alertIds = store.visibleAlerts.map((a) => a.id).join(',');
    const ph = f.physics;
    const phyBits = `${ph.inertial_recoil_on ? 1 : 0}${ph.ground_effect_on ? 1 : 0}${ph.boundary_shear_on ? 1 : 0}${ph.thermal_on ? 1 : 0}${f.sensors.noise_on ? 1 : 0}`;
    const repIdxSig = store.isReplaying ? store.replayIndex : -1;
    const uiStateSig = `${f.control_mode}|${f.flight_phase}|${f.running ? 1 : 0}|${f.run_mode}|${f.task_id}|${f.policy_id}|${f.alpha_rl.toFixed(2)}|${f.alpha_override_reason}|${f.rc.arm_state}|${f.rc.submode}|${f.rc.alpha_switch.toFixed(1)}|${f.rc.failsafe ? 1 : 0}|${repIdxSig}|${alertIds}|${f.benchmark_result?.completed ? 1 : 0}|${sessionRev}|${phyBits}`;
    const forceImmediate = uiStateSig !== lastUiStateSig;
    if (forceImmediate) {
      lastUiStateSig = uiStateSig;
    }

    // Numeric DOM readouts: 20 Hz steady-state while running, edge-only when paused (0 ms latency on state transitions)
    const doDom = forceImmediate || (f.running && nowMs - lastDomSyncMs >= 48);
    if (doDom) {
      lastDomSyncMs = nowMs;
      topBar.sync();
      leftDock.sync();
    }

    // 2D Canvases: staggered ~30 Hz alternating between HudOverlay and Scopes while running; edge-only when paused
    let drawHud = forceImmediate;
    let drawScopes = forceImmediate;
    if (!forceImmediate && f.running) {
      const hudDue = store.layers.instruments && (nowMs - lastHudDrawMs >= 32);
      const scopesDue = !store.rightCollapsed && !store.zenMode && (nowMs - lastScopeDrawMs >= 32);
      if (hudDue && scopesDue) {
        if (canvasSlot === 0) {
          drawHud = true;
          canvasSlot = 1;
        } else {
          drawScopes = true;
          canvasSlot = 0;
        }
      } else if (hudDue) {
        drawHud = true;
        canvasSlot = 1;
      } else if (scopesDue) {
        drawScopes = true;
        canvasSlot = 0;
      }
    }
    if (drawHud) lastHudDrawMs = nowMs;
    if (drawScopes) lastScopeDrawMs = nowMs;

    rightDock.syncFrame(f, store.isReplaying, store.replaySlice, drawScopes, doDom);
    // Zero-GC flat Float32Array trail view passed directly to 2D radar
    const liveTrail = (drawHud && store.layers.instruments) ? scene3d.getLiveTrailFlat() : undefined;
    vpHud.syncFrame(f, liveTrail, drawHud, doDom);
  };

  // Single deterministic store subscription
  store.subscribe((ev) => {
    if (ev === 'link') {
      topBar.sync();
      vpHud.syncUi();
      return;
    }
    if (ev === 'toast') {
      vpHud.syncToast();
      return;
    }
    if (ev === 'logs') {
      logDrawer.sync();
      return;
    }
    if (ev === 'experiments') {
      rightDock.syncExperiments();
      rightDock.resizeScopes();
      return;
    }
    if (ev === 'recorder') {
      syncRcCockpitMode(store.activeFrame);
      topBar.sync();
      leftDock.sync();
      rightDock.syncRecorder();
      return;
    }
    if (ev === 'ghost') {
      rightDock.syncGhost();
      return;
    }
    if (ev === 'ui') {
      lastUiStateSig = ''; // Force immediate full DOM + 2D canvas sync on tab/dock/layer changes
      if (store.configBounds) {
        const bounds = {
          xz: store.configBounds.waypoint_xz ?? ([-20, 20] as [number, number]),
          y: store.configBounds.waypoint_y ?? ([0.5, 9.0] as [number, number]),
        };
        scene3d.waypointBounds = bounds;
        vpHud.overlay.waypointBounds = bounds;
      }
      syncWorkspaceLayout();
      helpModalEl.hidden = !store.helpOpen;
      const curF = store.activeFrame;
      syncRcCockpitMode(curF);
      topBar.sync();
      leftDock.sync();
      rightDock.syncUiTabs();
      // F-P2-02: Sync RightDock active tab values & scopes immediately when paused/offline (e.g. battery pill click)
      if (curF) {
        rightDock.syncFrame(curF, store.isReplaying, store.replaySlice, true, true);
      }
      vpHud.syncUi();
      logDrawer.sync();
      return;
    }
    if (ev === 'frame') {
      pendingFrame = store.activeFrame;
    }
  });

  document.getElementById('help-close')!.addEventListener('click', () => store.setUi({ helpOpen: false }));
  helpModalEl.addEventListener('click', (e) => {
    if (e.target === helpModalEl) store.setUi({ helpOpen: false });
  });

  // Global Keyboard Shortcuts (Escape-first, modal-isolated, modifier-safe, focus-safe & RC-safe)
  window.addEventListener('keydown', (e) => {
    if (store.helpOpen) {
      if (e.key === 'Escape' || e.key === '?' || e.key === '/') {
        e.preventDefault();
        store.setUi({ helpOpen: false });
      }
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isTextEntryElement(e.target)) {
      return;
    }

    const isRc = store.activeFrame?.control_mode === 'rc' && !store.isReplaying;
    if (e.code === 'Space') {
      e.preventDefault();
      if (isRc) return;
      toggleRun();
      return;
    }
    if (e.key >= '1' && e.key <= '7') {
      selectCamera(CAM_KEYS[Number(e.key) - 1]);
      return;
    }
    if (e.key === '?' || e.key === '/') {
      e.preventDefault();
      store.setUi({ helpOpen: true });
      return;
    }
    // Avoid stray single-letter UI toggles while actively flying in RC mode
    if (isRc) return;

    if (e.key === '.') {
      if (store.isReplaying) {
        store.scrubReplay(store.replayIndex + 1);
      } else {
        client.stepOnce();
      }
      sound.click();
    } else if (e.key.toLowerCase() === 'l') {
      store.setUi({ logDrawerOpen: !store.logDrawerOpen });
      sound.click();
    } else if (e.key.toLowerCase() === 'h') {
      store.setUi({ zenMode: !store.zenMode });
      sound.click();
    } else if (e.key.toLowerCase() === 'i') {
      const next = !store.layers.instruments;
      store.setLayers({ instruments: next });
      store.showToast(next ? '已展开航空仪表盘' : '已收起航空仪表盘', 'info');
      sound.click();
    } else if (e.key === '[') {
      store.setUi({ leftCollapsed: !store.leftCollapsed });
      sound.click();
    } else if (e.key === ']') {
      store.setUi({ rightCollapsed: !store.rightCollapsed });
      sound.click();
    }
  });

  const onVisibilityChange = () => {
    if (document.hidden) {
      rcCockpit.clearKeyboardState();
      rcCockpit.resetVirtualDrag(true);
    }
  };
  document.addEventListener('visibilitychange', onVisibilityChange);

  window.addEventListener('resize', () => {
    scene3d.resize();
    rightDock.resizeScopes();
    const overlayResized = vpHud.overlay.resize();
    rcCockpit.refreshStickGeometry();
    const f = store.activeFrame;
    if (overlayResized && f && store.layers.instruments) {
      vpHud.overlay.draw(f, scene3d.getLiveTrailFlat());
    }
  });

  // Main unified rAF loop: fault-isolated, exact-dt replay pacing, coalesced frame ingest, 3D render & FPS meter
  let rafId = 0;
  let fpsCount = 0;
  let fpsStamp = performance.now();
  let lastRafMs = performance.now();
  let replaySimAccum = 0;
  let lastRafErrAt = 0;

  const animate = (nowMs: number) => {
    rafId = requestAnimationFrame(animate);
    try {
      const dtS = Math.min(0.1, Math.max(0, (nowMs - lastRafMs) * 0.001));
      lastRafMs = nowMs;

      // Exact timestamp-accurate replay advancement (handles 0.1x..2.0x recordings without 5x slow-mo distortion)
      if (store.isReplaying && store.replayPlaying && store.recordedCount >= 2) {
        replaySimAccum += dtS * store.replaySpeed;
        let steps = 0;
        let idx = store.replayIndex;
        const total = store.recordedCount;
        while (idx + 1 < total) {
          const fCur = store.getRecordedFrame(idx);
          const fNext = store.getRecordedFrame(idx + 1);
          const rawDt = fCur && fNext ? fNext.t - fCur.t : 0.01;
          const fallbackDt = 1 / Math.max(10, fCur?.stream_hz ?? 100);
          const frameDt = rawDt > 0.0005 ? Math.min(0.25, rawDt) : fallbackDt;
          if (replaySimAccum >= frameDt) {
            replaySimAccum -= frameDt;
            idx += 1;
            steps += 1;
          } else {
            break;
          }
        }
        if (steps > 0) {
          store.advanceReplayFrame(steps);
        }
      } else {
        replaySimAccum = 0;
      }

      // Apply latest coalesced telemetry frame right before WebGL render
      if (pendingFrame !== null) {
        const f = pendingFrame;
        pendingFrame = null;
        consumeFrame(f);
      }

      scene3d.render();

      fpsCount += 1;
      if (nowMs - fpsStamp >= 1000) {
        const fps = Math.round((fpsCount * 1000) / (nowMs - fpsStamp));
        fpsCount = 0;
        fpsStamp = nowMs;
        store.setRenderFps(fps);
      }
    } catch (err) {
      const tErr = performance.now();
      if (tErr - lastRafErrAt > 3000) {
        lastRafErrAt = tErr;
        store.addLog('error', 'SYS', `渲染帧异常已隔离: ${String(err)}`);
      }
    }
  };
  rafId = requestAnimationFrame(animate);

  window.addEventListener('beforeunload', () => {
    cancelAnimationFrame(rafId);
    if (layoutResizeTimer !== null) window.clearTimeout(layoutResizeTimer);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    client.dispose();
    rcCockpit.dispose();
    vpHud.dispose();
    rightDock.dispose();
    scene3d.dispose();
    sound.dispose();
  });

  store.addLog('info', 'SYS', 'ODONATA-M200 测控站初始化完成，正在连接仿真后端...');
  syncWorkspaceLayout();
  vpHud.syncUi();
  logDrawer.sync();
  client.connect();
}

bootstrap();
