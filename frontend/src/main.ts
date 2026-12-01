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

const CAM_ZH: Record<CameraPreset, string> = {
  chase: '尾随视角',
  fpv: 'FPV 第一人称',
  iso: '等轴视角',
  front: '前视视角',
  side: '侧视视角',
  top: '顶视视角',
  wake: '尾迹视角',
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
          <kbd>Space</kbd><span>运行 / 暂停仿真（RC 遥控模式禁用以防误触）</span>
          <kbd>.</kbd><span>暂停态下单步推进 (500 Hz 物理切片)</span>
          <kbd>W A S D</kbd><span>RC 遥控：前后俯仰 / 左右滚转（支持平滑斜坡）</span>
          <kbd>Q / E</kbd><span>RC 遥控：左偏航 / 右偏航</span>
          <kbd>R / F</kbd><span>RC 遥控：上升(加油门) / 下降(减油门)</span>
          <kbd>单击地面 / 雷达</kbd><span>航点模式直接指派目标；自主模式按住 Shift + 点击</span>
          <kbd>1 - 7</kbd><span>切换镜头视角（尾随 / FPV / 等轴 / 前 / 侧 / 顶 / 尾迹）</span>
          <kbd>双击 3D 画布</kbd><span>快速复位当前镜头跟随姿态</span>
          <kbd>I</kbd><span>展开 / 收起右上角航空仪表盘与雷达</span>
          <kbd>[ / ]</kbd><span>分别折叠或展开左侧控制栏 / 右侧遥测栏</span>
          <kbd>H</kbd><span>切换专注全屏视图（同时收起左右侧栏）</span>
          <kbd>L</kbd><span>展开 / 收起底部系统日志抽屉</span>
          <kbd>双击任意滑块</kbd><span>一键恢复该参数的标称默认值</span>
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
  scene3d.onOrbitStateChange = (orbiting) => {
    store.setUi({ cameraUserOrbiting: orbiting });
  };

  const rcCockpit = new RCCockpit(
    (payload) => client.send(payload as unknown as Record<string, unknown>),
    (gpName) => {
      store.setUi({ gamepadName: gpName });
      if (gpName) {
        store.addLog('ok', 'SYS', `检测到外接手柄: ${gpName.slice(0, 28)}`);
        store.showToast(`已连接手柄: ${gpName.slice(0, 24)}`, 'ok');
      }
    },
  );

  const switchPrimaryMode = (pm: PrimaryMode) => {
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
      client.stepOnce();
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
      const live = store.liveFrame;
      if (live) sound.updateWingbeat(live.f_act_hz, live.running);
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
      store.setUi({ rightTab: 'lab', rightCollapsed: false });
      store.setReplayMode(true, Math.max(0, store.recordedFrames.length - 1));
    },
    onSetRcAlpha: (v) => {
      client.setAlphaRl(v);
      rcCockpit.setAlphaSwitch(v < 0.25 ? 0 : (v < 0.75 ? 0.5 : 1));
      store.resetLiveMetrics();
    },
  });

  // Click-to-Fly 3D Waypoints (honors user's Direct vs Append click mode!)
  const handleWaypointPick = (pos: [number, number, number], forceAppend = false) => {
    const append = forceAppend || store.waypointClickMode === 'append';
    sound.click(true);
    client.setWaypoint(pos, append);
    const label = append ? '追加巡航点' : '直飞航点';
    store.addLog('info', 'CTRL', `${label} (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}) m`);
    store.showToast(`${label}: (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)}) m`, 'ok');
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

  const syncWorkspaceLayout = () => {
    workspaceEl.classList.toggle('zen', store.zenMode);
    workspaceEl.classList.toggle('left-collapsed', store.leftCollapsed);
    workspaceEl.classList.toggle('right-collapsed', store.rightCollapsed);
    // Keep canvas & scopes crisp after grid transition
    window.setTimeout(() => {
      scene3d.resize();
      rightDock.resizeScopes();
      vpHud.overlay.resize();
      rcCockpit.refreshStickGeometry();
    }, 200);
  };

  // Single deterministic store subscription
  store.subscribe((ev) => {
    if (ev === 'link') {
      topBar.sync();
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
      topBar.sync();
      rightDock.syncRecorder();
      return;
    }
    if (ev === 'ghost') {
      rightDock.syncGhost();
      return;
    }
    if (ev === 'ui') {
      syncWorkspaceLayout();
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
      const isRc = f.control_mode === 'rc';
      const isWp = f.control_mode === 'waypoint';
      rcCockpit.active = isRc && !store.isReplaying;
      rcCockpit.syncSwitchesFromTelemetry(f.rc);
      scene3d.directWaypointClick = isWp;
      scene3d.blockGroundClick = isRc || f.control_mode === 'manual';
      viewportEl.classList.toggle('wp-pick-cursor', isWp);

      scene3d.updateFromFrame(f, store.isReplaying);
      const wingAudioActive = f.running && !store.isReplaying && f.flight_phase !== 'IDLE' && f.flight_phase !== 'CRASHED';
      sound.updateWingbeat(f.f_act_hz, wingAudioActive);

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
    rcCockpit.refreshStickGeometry();
    const f = store.activeFrame;
    if (f) vpHud.overlay.draw(f, scene3d.getLiveTrailPoints());
  });

  window.addEventListener('beforeunload', () => {
    window.clearInterval(replayTimer);
    client.dispose();
    rcCockpit.dispose();
    vpHud.dispose();
    rightDock.dispose();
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
