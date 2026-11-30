import './styles.css';
import { SoundEngine } from './audio/SoundEngine';
import { SimClient } from './net/SimClient';
import { DragonflyScene } from './scene/DragonflyScene';
import { ConsoleStore } from './state/ConsoleStore';
import type { CameraPreset, PrimaryMode } from './types';
import { LeftDock } from './ui/LeftDock';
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
        <main class="viewport" id="viewport-wrap">
          <canvas id="canvas3d"></canvas>
        </main>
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
          <kbd>.</kbd><span>暂停态下单步推进 (500 Hz 周期切片)</span>
          <kbd>W A S D</kbd><span>RC 遥控：前后俯仰 / 左右滚转</span>
          <kbd>Q / E</kbd><span>RC 遥控：左偏航 / 右偏航</span>
          <kbd>R / F</kbd><span>RC 遥控：上升(加油门) / 下降(减油门)</span>
          <kbd>Shift + 点击地面</kbd><span>在 3D 场地直接指派目标航点</span>
          <kbd>点击右上角雷达</kbd><span>顶视雷达快速指派 3D 航点（Shift 追加队列）</span>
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

  const rcCockpit = new RCCockpit(
    (payload) => client.send(payload as unknown as Record<string, unknown>),
    (gpName) => store.setUi({ gamepadName: gpName }),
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

  const vpHud = new ViewportHud(viewportEl, store, sound, rcCockpit, {
    onSelectCamera: selectCamera,
    onToggleLayer: (key) => {
      const next = !store.layers[key];
      store.setLayers({ [key]: next });
      scene3d.showVectors = store.layers.vectors;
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
  });

  // Click-to-Fly 3D Waypoints (Shift+Click floor OR click radar)
  const handleWaypointPick = (pos: [number, number, number], append = false) => {
    sound.click(true);
    client.setWaypoint(pos, append);
  };
  scene3d.onGroundWaypointClick = (pos) => handleWaypointPick(pos, false);
  vpHud.overlay.onRadarWaypointClick = handleWaypointPick;

  // Store subscription: single deterministic render pipeline
  store.subscribe((ev) => {
    if (ev === 'link') {
      topBar.sync();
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

  // Help modal dismissal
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
      if (store.activeFrame?.control_mode === 'rc') return; // Avoid accidental pause while piloting RC
      e.preventDefault();
      toggleRun();
    } else if (e.key === '.') {
      client.stepOnce();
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
    client.dispose();
    rcCockpit.dispose();
    scene3d.dispose();
  });

  const animate = () => {
    requestAnimationFrame(animate);
    scene3d.render();
  };
  animate();

  client.fetchExperimentsSummary();
  client.connect();
}

bootstrap();
