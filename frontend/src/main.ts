import './styles.css';
import { SoundEngine } from './audio/SoundEngine';
import { SimClient } from './net/SimClient';
import { DragonflyScene } from './scene/DragonflyScene';
import { ConsoleStore } from './state/ConsoleStore';
import type { CameraPreset, PrimaryMode } from './types';
import { LeftDock } from './ui/LeftDock';
import { LogDrawer } from './ui/LogDrawer';
import { RCCockpit } from './ui/RCCockpit';
import { RightDock } from './ui/RightDock';
import { TopBar } from './ui/TopBar';
import { ViewportHud } from './ui/ViewportHud';

const CAM_KEYS: CameraPreset[] = ['chase', 'fpv', 'iso', 'front', 'side', 'top', 'wake'];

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
          <kbd>Space</kbd><span>运行 / 暂停仿真（RC 遥控模式禁用以防误触）</span>
          <kbd>.</kbd><span>暂停态下单步推进 (500 Hz 物理切片)</span>
          <kbd>L</kbd><span>展开 / 收起底部系统日志抽屉</span>
          <kbd>W A S D</kbd><span>RC 遥控：前后俯仰 / 左右滚转</span>
          <kbd>Q / E</kbd><span>RC 遥控：左偏航 / 右偏航</span>
          <kbd>R / F</kbd><span>RC 遥控：上升(加油门) / 下降(减油门)</span>
          <kbd>Shift + 点击地面</kbd><span>在 3D 场地直接指派或追加目标航点</span>
          <kbd>1 - 7</kbd><span>切换镜头视角（尾随 / FPV / 等轴 / 前 / 侧 / 顶 / 尾迹）</span>
          <kbd>H</kbd><span>切换专注全屏视图（收起左右侧栏）</span>
          <kbd>?</kbd><span>打开 / 关闭本帮助窗口</span>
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

  const rcCockpit = new RCCockpit(
    (payload) => client.send(payload as unknown as Record<string, unknown>),
    (gpName) => {
      store.setUi({ gamepadName: gpName });
      if (gpName) store.addLog('ok', 'SYS', `检测到外接手柄: ${gpName.slice(0, 28)}`);
    },
  );

  let lastAutonomousCtrl: 'residual_rl' | 'classical' = 'residual_rl';

  const switchPrimaryMode = (pm: PrimaryMode) => {
    if (pm === 'autonomous') {
      client.setMode(lastAutonomousCtrl, true);
    } else if (pm === 'rc') {
      client.setMode('rc', true);
    } else if (pm === 'waypoint') {
      client.setMode('waypoint', true);
    } else {
      client.setMode('manual', false);
    }
    store.setUi({ leftTab: 'control' });
    sound.click(true);
  };

  const toggleRun = () => {
    const cur = store.activeFrame?.running ?? true;
    client.setRunning(!cur);
    store.addLog('info', 'SYS', cur ? '仿真已暂停' : '仿真恢复运行');
    sound.click(true);
  };

  const selectCamera = (cam: CameraPreset) => {
    store.setUi({ cameraPreset: cam });
    scene3d.setCameraPreset(cam);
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
      client.stepOnce();
      sound.click();
    },
    onToggleSfx: () => {
      const next = !store.sfxEnabled;
      sound.setEnabled(next);
      store.setUi({ sfxEnabled: next });
    },
    onToggleZen: () => {
      store.setUi({ zenMode: !store.zenMode });
      sound.click();
    },
    onToggleHelp: () => {
      store.setUi({ helpOpen: !store.helpOpen });
    },
  });

  const leftDock = new LeftDock(document.getElementById('left-dock')!, store, client, sound, rcCockpit, {
    onClearTrails: () => {
      scene3d.clearTrails();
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
        sound.click(true);
      }
    },
    onClearGhost: () => {
      store.clearGhost();
      scene3d.setGhostTrail(null);
      vpHud.overlay.setGhostPoints(null);
      sound.click();
    },
    onReplayExit: () => {
      const live = store.liveFrame;
      if (live) sound.updateWingbeat(live.f_act_hz, live.running);
    },
  });

  const logDrawer = new LogDrawer(document.getElementById('log-drawer')!, store, sound);

  const vpHud = new ViewportHud(viewportEl, store, sound, rcCockpit, {
    onSelectCamera: selectCamera,
    onToggleLayer: (key) => {
      const next = !store.layers[key];
      store.setLayers({ [key]: next });
      scene3d.showVectors = store.layers.vectors;
      scene3d.showWind = store.layers.wind;
      scene3d.showVortex = store.layers.vortex;
      scene3d.showCpMap = store.layers.cpMap;
      scene3d.showTrails = store.layers.trails;
      scene3d.showRefPath = store.layers.refPath;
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
      if (action === 'reset_air' || action === 'takeoff') {
        scene3d.clearTrails();
        store.resetLiveMetrics();
        store.alertEngine.reset();
      }
      client.sendFlightAction(action);
      store.addLog('info', 'CTRL', `视口快捷动作: ${action}`);
    },
    onRestartBenchmark: () => {
      const f = store.activeFrame;
      const tid = Math.min(3, f?.task_id ?? 0);
      const dur = f?.benchmark_duration_s ?? 10;
      scene3d.clearTrails();
      store.resetLiveMetrics();
      store.alertEngine.reset();
      client.startBenchmark(tid, dur);
      store.addLog('info', 'SYS', `重新启动 T${tid} 定时评测 (${dur}s)`);
    },
    onSwitchContinuous: () => {
      scene3d.clearTrails();
      store.resetLiveMetrics();
      client.setRunMode('continuous');
      client.sendFlightAction('reset_air');
      store.addLog('info', 'SYS', '切回持续无限飞行模式');
    },
    onOpenReplay: () => {
      store.setUi({ rightTab: 'lab' });
      store.setReplayMode(true, Math.max(0, store.recordedFrames.length - 1));
    },
  });

  // Click-to-Fly 3D Waypoints (honors user's Direct vs Append click mode!)
  const handleWaypointPick = (pos: [number, number, number], forceAppend = false) => {
    const append = forceAppend || store.waypointClickMode === 'append';
    sound.click(true);
    client.setWaypoint(pos, append);
    store.addLog('info', 'CTRL', `${append ? '追加巡航点' : '单点直飞'} (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}) m`);
  };
  scene3d.onGroundWaypointClick = (pos) => handleWaypointPick(pos, false);
  vpHud.overlay.onRadarWaypointClick = handleWaypointPick;

  // Replay auto-play timer (40 Hz base rate scaled by store.replaySpeed)
  let replayAccum = 0;
  const replayTimer = window.setInterval(() => {
    if (!store.isReplaying || !store.replayPlaying) {
      replayAccum = 0;
      return;
    }
    replayAccum += store.replaySpeed;
    const steps = Math.floor(replayAccum);
    if (steps >= 1) {
      replayAccum -= steps;
      store.advanceReplayFrame(steps);
    }
  }, 25);

  // Single deterministic store subscription
  store.subscribe((ev) => {
    if (ev === 'link') {
      topBar.sync();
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
      topBar.sync();
      rightDock.syncRecorder();
      return;
    }
    if (ev === 'ghost') {
      rightDock.syncGhost();
      return;
    }
    if (ev === 'ui') {
      workspaceEl.classList.toggle('zen', store.zenMode);
      helpModalEl.hidden = !store.helpOpen;
      topBar.sync();
      leftDock.sync();
      rightDock.syncUiTabs();
      vpHud.syncUi();
      logDrawer.sync();
      return;
    }
    if (ev === 'frame') {
      const f = store.activeFrame;
      if (!f) return;
      if (f.control_mode === 'residual_rl' || f.control_mode === 'classical') {
        lastAutonomousCtrl = f.control_mode;
      }
      rcCockpit.active = f.control_mode === 'rc' && !store.isReplaying;
      rcCockpit.syncSwitchesFromTelemetry(f.rc);

      scene3d.updateFromFrame(f, store.isReplaying);
      sound.updateWingbeat(f.f_act_hz, f.running && !store.isReplaying);

      topBar.sync();
      leftDock.sync();
      rightDock.syncFrame(f, store.isReplaying, store.replaySlice);
      vpHud.syncFrame(f, scene3d.getLiveTrailPoints());
    }
  });

  document.getElementById('help-close')!.addEventListener('click', () => store.setUi({ helpOpen: false }));
  helpModalEl.addEventListener('click', (e) => {
    if (e.target === helpModalEl) store.setUi({ helpOpen: false });
  });

  // Global Keyboard Shortcuts (focus-safe & RC-safe)
  window.addEventListener('keydown', (e) => {
    if (
      e.target instanceof HTMLInputElement
      || e.target instanceof HTMLTextAreaElement
      || e.target instanceof HTMLSelectElement
    ) {
      return;
    }
    if (e.key === 'Escape' && store.helpOpen) {
      store.setUi({ helpOpen: false });
      return;
    }
    if (e.code === 'Space') {
      if (store.activeFrame?.control_mode === 'rc') return;
      e.preventDefault();
      toggleRun();
    } else if (e.key === '.') {
      client.stepOnce();
      sound.click();
    } else if (e.key.toLowerCase() === 'l') {
      store.setUi({ logDrawerOpen: !store.logDrawerOpen });
      sound.click();
    } else if (e.key.toLowerCase() === 'h') {
      store.setUi({ zenMode: !store.zenMode });
      sound.click();
    } else if (e.key === '?' || e.key === '/') {
      store.setUi({ helpOpen: !store.helpOpen });
    } else if (e.key >= '1' && e.key <= '7') {
      selectCamera(CAM_KEYS[Number(e.key) - 1]);
    }
  });

  window.addEventListener('resize', () => {
    scene3d.resize();
    rightDock.resizeScopes();
    vpHud.overlay.resize();
    const f = store.activeFrame;
    if (f) vpHud.overlay.draw(f, scene3d.getLiveTrailPoints());
  });

  window.addEventListener('beforeunload', () => {
    window.clearInterval(replayTimer);
    client.dispose();
    rcCockpit.dispose();
    scene3d.dispose();
  });

  const animate = () => {
    requestAnimationFrame(animate);
    scene3d.render();
  };
  animate();

  store.addLog('info', 'SYS', 'ODONATA-M200 测控站初始化完成，正在连接仿真后端...');
  vpHud.syncUi();
  logDrawer.sync();
  client.fetchPolicies();
  client.fetchExperimentsSummary();
  client.connect();
}

bootstrap();
