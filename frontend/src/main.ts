import './styles.css';
import { SoundEngine } from './audio/SoundEngine';
import { DragonflyScene } from './scene/DragonflyScene';
import { HudOverlay } from './ui/HudOverlay';
import { RCCockpit } from './ui/RCCockpit';
import { ScopesRenderer } from './ui/Scopes';
import type {
  CameraPreset,
  ControlMode,
  ExperimentsSummary,
  GhostSnapshot,
  RCArmState,
  RCFlightSubMode,
  SimFrame,
  TrailColorMode,
} from './types';

const appEl = document.getElementById('app')!;
appEl.innerHTML = `
<div class="app-shell">
  <header class="topbar anodized">
    <div class="brand-plate">
      <div class="brand-mark">M200</div>
      <div class="brand-text">
        <h1>ODONATA-M200 // DIGITAL TWIN &amp; 8-CH RC LAB</h1>
        <span>0.66m · 200g · 6-DoF UBET + UVLM + ASYMMETRIC RESIDUAL PPO</span>
      </div>
    </div>

    <div class="top-strip oled">
      <div class="m-cell"><span class="k">MODE</span><span class="v amber" id="top-mode">RESIDUAL RL</span></div>
      <div class="m-cell"><span class="k">α_RL</span><span class="v teal" id="top-alpha">1.00</span></div>
      <div class="m-cell"><span class="k">ΔΦ</span><span class="v" id="top-dphi">90°</span></div>
      <div class="m-cell"><span class="k">POS ERR</span><span class="v" id="top-err">0.00 m</span></div>
      <div class="m-cell"><span class="k">ELEC PWR</span><span class="v amber" id="top-pwr">0.0 W</span></div>
      <div class="m-cell"><span class="k">2S BATT</span><span class="v" id="top-batt">8.35 V</span></div>
      <div class="m-cell"><span class="k">LINK</span><span class="v" id="top-link">INIT</span></div>
    </div>

    <div class="top-tools">
      <button class="cnc-btn active" id="btn-run" title="运行/暂停 (Space)"><span class="led mint" id="led-run"></span>RUN</button>
      <button class="cnc-btn" id="btn-step" title="冻结单步推进 (.)">STEP</button>
      <select class="cnc-select" id="sel-scale" title="仿真时间倍率">
        <option value="0.1">0.1×</option>
        <option value="0.25">0.25×</option>
        <option value="0.5">0.5×</option>
        <option value="1" selected>1.0×</option>
        <option value="2">2.0×</option>
      </select>
      <button class="cnc-btn" id="btn-rec" title="录制当前飞行遥测"><span class="led" id="led-rec"></span>REC</button>
      <button class="cnc-btn" id="btn-ghost" title="锁定当前轨迹作为 A/B 幽灵对照">GHOST</button>
      <button class="cnc-btn" id="btn-sfx" title="仿生扑翼与航空告警音效"><span class="led" id="led-sfx"></span>SFX</button>
      <button class="cnc-btn" id="btn-zen" title="沉浸全屏 HUD (H)">HUD</button>
      <button class="cnc-btn" id="btn-help" title="快捷键说明 (?)">?</button>
    </div>
  </header>

  <div class="workspace" id="workspace">
    <!-- LEFT RACK (Tabbed) -->
    <aside class="rack anodized">
      <div class="tab-bar" data-tabs="left">
        <button class="tab-btn active" data-tab="l-ctrl">飞控/任务</button>
        <button class="tab-btn" data-tab="l-rc">RC 遥控</button>
        <button class="tab-btn" data-tab="l-tunnel">风洞台架</button>
        <button class="tab-btn" data-tab="l-env">环境/故障</button>
      </div>
      <div class="tab-body">
        <!-- Tab L1: Flight Control & Missions -->
        <div class="tab-pane active" id="l-ctrl">
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>主控模式选择</div><span class="mod-tag">5 MODES</span></div>
            <div class="grid-2" id="ctrl-mode-btns">
              <button class="key active" data-ctrl="residual_rl">残差 RL 自主<small>PPO + BASE</small></button>
              <button class="key teal-on" data-ctrl="classical">经典安全底座<small>PID / GEOM</small></button>
              <button class="key amber-on" data-ctrl="rc">8 通道 RC 遥控<small>TELEOP PILOT</small></button>
              <button class="key teal-on" data-ctrl="waypoint">点击 3D 航点<small>CLICK TO FLY</small></button>
              <button class="key" data-ctrl="manual" style="grid-column:span 2">系留风洞台架直控<small>10-PARAM TETHERED RIG + 6-AXIS BALANCE</small></button>
            </div>
            <div class="fader" style="margin-top:9px">
              <div class="fader-top"><label>残差融合安全增益 α_RL (0=纯经典)</label><span class="fader-val" id="val-alpha">1.00</span></div>
              <input class="cnc-slider" type="range" id="sl-alpha" min="0" max="1" step="0.05" value="1.00" />
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led teal"></span>4 大科研飞行基准</div><span class="mod-tag">AUTONOMOUS</span></div>
            <div class="grid-2" id="task-btns">
              <button class="key active" data-task="0">悬停抗阵风<small>TASK 0 · GUST</small></button>
              <button class="key" data-task="1">全包线过渡<small>TASK 1 · H↔C↔G</small></button>
              <button class="key" data-task="2">3D 敏捷 8 字<small>TASK 2 · FIG-8</small></button>
              <button class="key" data-task="3">失速与容错<small>TASK 3 · FAULT</small></button>
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led amber"></span>起飞复位与航点巡航</div><span class="mod-tag">MISSION</span></div>
            <div class="grid-2">
              <button class="key" id="btn-reset-air">空中重置<small>AIR START</small></button>
              <button class="key" id="btn-reset-ground">地面起飞位<small>GEAR ON FLOOR</small></button>
              <button class="key teal-on" id="btn-patrol">多点闭环巡航<small>AUTO PATROL</small></button>
              <button class="key" id="btn-clear-trail">清空飞行轨迹<small>CLEAR TRAIL</small></button>
            </div>
            <div class="oled info-log" style="margin-top:7px">
              提示：按住 <b style="color:var(--amber)">Shift + 点击 3D 地面</b>，或直接点击右上角<b style="color:var(--teal)">雷达小地图</b>，即可指派 3D 航点自主飞抵！
            </div>
          </section>
        </div>

        <!-- Tab L2: 8-CH RC Remote Control -->
        <div class="tab-pane" id="l-rc">
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led amber"></span>8 通道 RC 发射机控制台</div><span class="mod-tag" id="rc-gp-tag">NO GAMEPAD</span></div>
            <div class="grid-2">
              <button class="key amber-on" id="btn-enter-rc">进入 RC 遥控飞行<small>ACTIVATE 8-CH</small></button>
              <button class="key teal-on" id="btn-toggle-sticks">显示/隐藏双摇杆<small>MODE-2 GIMBAL</small></button>
            </div>

            <div class="fader-top" style="margin-top:8px"><label>CH5 飞行手感模式</label><span class="mod-tag">3-POS</span></div>
            <div class="grid-3" id="rc-submode-btns" style="margin-top:4px">
              <button class="key active" data-rcm="pos_hold">POS-HOLD<small>增稳悬停</small></button>
              <button class="key amber-on" data-rcm="stabilize">STABILIZE<small>姿态直飞</small></button>
              <button class="key teal-on" data-rcm="glide">GLIDE<small>0Hz 滑翔</small></button>
            </div>

            <div class="fader-top" style="margin-top:8px"><label>CH6 Residual RL 安全三档</label><span class="mod-tag">FALLBACK</span></div>
            <div class="grid-3" id="rc-alpha-btns" style="margin-top:4px">
              <button class="key" data-rca="0">α = 0.0<small>纯经典</small></button>
              <button class="key amber-on" data-rca="0.5">α = 0.5<small>半混合</small></button>
              <button class="key active" data-rca="1">α = 1.0<small>全 RL</small></button>
            </div>

            <div class="fader-top" style="margin-top:8px"><label>CH8 解锁 / 返航 / 急停</label><span class="mod-tag">SAFETY</span></div>
            <div class="grid-3" id="rc-arm-btns" style="margin-top:4px">
              <button class="key danger" data-arm="kill">KILL<small>停机断电</small></button>
              <button class="key active" data-arm="armed">ARMED<small>正常解锁</small></button>
              <button class="key teal-on" data-arm="rth">RTH<small>一键返航</small></button>
            </div>

            <div class="fader" style="margin-top:8px">
              <div class="fader-top"><label>CH7 手动相位差旋钮 ΔΦ (STABILIZE)</label><span class="fader-val" id="val-rc-dphi">90°</span></div>
              <input class="cnc-slider" type="range" id="sl-rc-dphi" min="0" max="180" step="5" value="90" />
            </div>

            <div class="grid-2" style="margin-top:8px">
              <button class="key danger" id="btn-failsafe-on">模拟 RC 失控<small>FAILSAFE DRILL</small></button>
              <button class="key" id="btn-failsafe-off">恢复 RC 链路<small>LINK RESTORE</small></button>
            </div>
            <div class="oled info-log" style="margin-top:7px">
              <b>键盘遥控 (Mode 2)</b>: W/S 前后 · A/D 左右 · Q/E 偏航 · R/Shift 上升(加油门) · F/Ctrl 下降(减油门)。亦支持直插 Xbox/PS 手柄或 EdgeTX USB 航模控！
            </div>
          </section>
        </div>

        <!-- Tab L3: Full 10-Parameter Tethered Wind Tunnel Rig -->
        <div class="tab-pane" id="l-tunnel">
          <section class="mod">
            <div class="mod-hdr">
              <div class="mod-title"><span class="led amber"></span>10 参数风洞天平台架</div>
              <div style="display:flex;gap:4px">
                <button class="cnc-btn" id="btn-wt-stall" style="height:22px;color:#f0b2b5">失速</button>
                <button class="cnc-btn" id="btn-wt-rec" style="height:22px;color:var(--mint)">改出</button>
              </div>
            </div>
            <div class="fader"><div class="fader-top"><label>基准扑频 f</label><span class="fader-val" id="v-mfreq">11.5 Hz</span></div><input class="cnc-slider" type="range" id="s-mfreq" min="0" max="16.5" step="0.25" value="11.5" /></div>
            <div class="fader"><div class="fader-top"><label>前后翼电子相移 ΔΦ</label><span class="fader-val" id="v-mdphi">90°</span></div><input class="cnc-slider" type="range" id="s-mdphi" min="0" max="180" step="5" value="90" /></div>
            <div class="fader"><div class="fader-top"><label>风洞来流空速 U∞</label><span class="fader-val" id="v-mair">5.5 m/s</span></div><input class="cnc-slider" type="range" id="s-mair" min="0" max="11" step="0.2" value="5.5" /></div>
            <div class="fader"><div class="fader-top"><label>机身迎角 Pitch / 滚转 Roll</label><span class="fader-val" id="v-mbatt">+6° / 0°</span></div>
              <div class="grid-2"><input class="cnc-slider" type="range" id="s-mpitch" min="-15" max="42" step="1" value="6" /><input class="cnc-slider" type="range" id="s-mroll" min="-30" max="30" step="1" value="0" /></div>
            </div>
            <div class="fader"><div class="fader-top"><label>前翼变距 θ_FL / θ_FR</label><span class="fader-val" id="v-mfore">+4° / +4°</span></div>
              <div class="grid-2"><input class="cnc-slider" type="range" id="s-mfl" min="-30" max="30" step="1" value="4" /><input class="cnc-slider" type="range" id="s-mfr" min="-30" max="30" step="1" value="4" /></div>
            </div>
            <div class="fader"><div class="fader-top"><label>后翼变距 θ_HL / θ_HR</label><span class="fader-val" id="v-mhind">+4° / +4°</span></div>
              <div class="grid-2"><input class="cnc-slider" type="range" id="s-mhl" min="-30" max="30" step="1" value="4" /><input class="cnc-slider" type="range" id="s-mhr" min="-30" max="30" step="1" value="4" /></div>
            </div>
            <div class="fader"><div class="fader-top"><label>7 节尾腹俯仰 / 偏航</label><span class="fader-val" id="v-mabd">0° / 0°</span></div>
              <div class="grid-2"><input class="cnc-slider" type="range" id="s-mabdp" min="-25" max="25" step="1" value="0" /><input class="cnc-slider" type="range" id="s-mabdy" min="-25" max="25" step="1" value="0" /></div>
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led teal"></span>风洞 6 维天平读数</div><span class="mod-tag">BODY FRAME</span></div>
            <div class="oled t-grid">
              <div class="t-cell"><span class="tk">Fx / Fy / Fz (N)</span><span class="tv mint" id="bal-f">0.0 / 2.0 / 0.0</span></div>
              <div class="t-cell"><span class="tk">Mx / My / Mz (N·m)</span><span class="tv amber" id="bal-m">0.00 / 0.00 / 0.00</span></div>
            </div>
          </section>
        </div>

        <!-- Tab L4: Physics, Environment & Fault Injection -->
        <div class="tab-pane" id="l-env">
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>高保真物理机制开关</div><span class="mod-tag">6-DoF ENGINE</span></div>
            <label class="toggle-row"><span>四翼往复惯性反冲 (Thorax Recoil)</span><input type="checkbox" id="chk-recoil" checked /></label>
            <label class="toggle-row"><span>近地效应增升 (Ground Effect)</span><input type="checkbox" id="chk-ge" checked /></label>
            <label class="toggle-row"><span>大气边界层风切变 U(y)</span><input type="checkbox" id="chk-shear" /></label>
            <label class="toggle-row"><span>上升热气流柱 (Thermal @ 3.5, 4.5)</span><input type="checkbox" id="chk-thermal" /></label>
            <label class="toggle-row"><span>机载 IMU 传感器噪声模拟</span><input type="checkbox" id="chk-noise" /></label>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led teal"></span>3D 风场与突风扰动</div><span class="mod-tag">DRYDEN + GUST</span></div>
            <div class="fader"><div class="fader-top"><label>Dryden 连续湍流强度 σ</label><span class="fader-val" id="v-turb">0.40 m/s</span></div><input class="cnc-slider" type="range" id="s-turb" min="0" max="2.0" step="0.05" value="0.40" /></div>
            <div class="fader"><div class="fader-top"><label>常值侧风 Wx / 迎风 Wz</label><span class="fader-val" id="v-wbase">0.0 / 0.0 m/s</span></div>
              <div class="grid-2"><input class="cnc-slider" type="range" id="s-wx" min="-3.5" max="3.5" step="0.1" value="0" /><input class="cnc-slider" type="range" id="s-wz" min="-3.5" max="3.5" step="0.1" value="0" /></div>
            </div>
            <div class="grid-2" style="margin-top:8px">
              <button class="key danger" id="btn-gust">注入 3.2 m/s 阵风<small>1-COS GUST</small></button>
              <button class="key danger" id="btn-stall">注入大攻角失速<small>UPSET +38°</small></button>
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led crimson"></span>单舵机降效故障注入</div><span class="mod-tag">FAULT TOLERANCE</span></div>
            <div class="grid-2" id="fault-wing-btns">
              <button class="key danger" data-fw="0">FL 前左舵机<small>DEGRADE</small></button>
              <button class="key danger" data-fw="1">FR 前右舵机<small>DEGRADE</small></button>
              <button class="key danger" data-fw="2">HL 后左舵机<small>DEGRADE</small></button>
              <button class="key danger" data-fw="3">HR 后右舵机<small>DEGRADE</small></button>
            </div>
            <div class="fader" style="margin-top:7px"><div class="fader-top"><label>故障翼健康度 (Health)</label><span class="fader-val" id="v-fhealth">30%</span></div><input class="cnc-slider" type="range" id="s-fhealth" min="0" max="80" step="5" value="30" /></div>
            <button class="key" id="btn-fault-clear" style="width:100%;margin-top:6px">恢复全部 4 翼健康执行器 (100%)</button>
          </section>
        </div>
      </div>
    </aside>

    <!-- CENTER 3D VIEWPORT -->
    <main class="viewport" id="viewport-wrap">
      <canvas id="canvas3d"></canvas>

      <div class="vp-hud-tl">
        <div class="hud-tag" id="hud-main-tag"><span class="led mint" id="hud-led"></span><strong id="hud-task">Hover+Gust</strong> · <span id="hud-policy">CKPT</span></div>
        <div class="hud-tag">POS <strong id="hud-pose">0.00, 2.00, 0.00</strong> · WIND <strong id="hud-wind">0.0 m/s</strong> · GE <strong id="hud-ge">0%</strong></div>
      </div>

      <div class="vp-alerts">
        <span class="annunc red" id="al-stall">▲ STALL BUFFET ▲</span>
        <span class="annunc red" id="al-fs">▲ RC FAILSAFE · CLASSICAL DESCENT ▲</span>
        <span class="annunc amber" id="al-batt">▲ LOW BATTERY &lt;7.0V ▲</span>
        <span class="annunc mint" id="al-ge">GROUND EFFECT CUSHION</span>
        <span class="annunc amber" id="al-th">THERMAL UPDRAFT LIFT</span>
      </div>

      <!-- Aviation Horizon + Interactive Click-to-Fly Minimap Radar -->
      <div class="vp-instruments">
        <div class="inst-card"><canvas id="horizon-cv"></canvas></div>
        <div class="inst-card radar" title="点击雷达任意位置指派 3D 航点"><canvas id="radar-cv"></canvas></div>
      </div>

      <!-- Collapsible Machined Mode-2 Dual-Stick RC Transmitter -->
      <div class="rc-overlay" id="rc-overlay">
        <div class="gimbal-wrap">
          <div class="gimbal-well" id="stick-l"><div class="gimbal-knob" id="knob-l"></div></div>
          <span class="gimbal-lbl">THR / YAW (L)</span>
        </div>
        <div class="rc-center-col">
          <div class="oled" style="padding:5px 8px;font-family:var(--font-mono);font-size:9px;color:var(--mint);text-align:center" id="rc-mini-lcd">
            RC · POS-HOLD · α=1.0 · ARMED
          </div>
          <div class="grid-3">
            <button class="cam-btn active" id="rc-ov-pos">POS</button>
            <button class="cam-btn" id="rc-ov-stab">STAB</button>
            <button class="cam-btn" id="rc-ov-gld">GLIDE</button>
          </div>
          <div class="grid-3">
            <button class="cam-btn" id="rc-ov-kill" style="color:var(--crimson)">KILL</button>
            <button class="cam-btn active" id="rc-ov-arm" style="color:var(--mint)">ARM</button>
            <button class="cam-btn" id="rc-ov-rth" style="color:var(--teal)">RTH</button>
          </div>
        </div>
        <div class="gimbal-wrap">
          <div class="gimbal-well" id="stick-r"><div class="gimbal-knob" id="knob-r"></div></div>
          <span class="gimbal-lbl">PITCH / ROLL (R)</span>
        </div>
      </div>

      <!-- Bottom Camera & Trajectory Toolbar -->
      <div class="bottom-bar">
        <div id="cam-btns" style="display:flex;gap:3px">
          <button class="cam-btn active" data-cam="chase">CHASE</button>
          <button class="cam-btn" data-cam="fpv">FPV</button>
          <button class="cam-btn" data-cam="iso">ISO</button>
          <button class="cam-btn" data-cam="front">FRONT</button>
          <button class="cam-btn" data-cam="side">SIDE</button>
          <button class="cam-btn" data-cam="top">TOP</button>
          <button class="cam-btn" data-cam="wake">WAKE</button>
        </div>
        <div class="bar-sep"></div>
        <button class="cam-btn active" id="ov-vec">VEC</button>
        <button class="cam-btn active" id="ov-vortex">VORTEX</button>
        <button class="cam-btn" id="ov-cp">CP</button>
        <button class="cam-btn active" id="ov-trail">TRAIL</button>
        <button class="cam-btn active" id="ov-ref">REF</button>
        <select class="cnc-select" id="sel-trail-col" style="height:23px;font-size:8.5px" title="飞行彩带着色物理量">
          <option value="speed" selected>彩带:空速</option>
          <option value="power">彩带:功耗</option>
          <option value="stall">彩带:失速</option>
          <option value="altitude">彩带:高度</option>
        </select>
      </div>
    </main>

    <!-- RIGHT RACK (Tabbed) -->
    <aside class="rack right anodized">
      <div class="tab-bar" data-tabs="right">
        <button class="tab-btn active" data-tab="r-scope">示波 / RC</button>
        <button class="tab-btn" data-tab="r-elec">电驱 / 结构</button>
        <button class="tab-btn" data-tab="r-lab">录放 / 科研</button>
      </div>
      <div class="tab-body">
        <!-- Tab R1: Scopes & 8-CH RC PWM -->
        <div class="tab-pane active" id="r-scope">
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>四翼合成升力与惯性反冲</div><span class="mod-tag" id="sc-lval">L: 1.96 N</span></div>
            <div class="oled"><canvas id="force-cv" class="scope-cv"></canvas></div>
          </section>
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led teal"></span>8-DoF 残差策略增量 Δu_RL</div><span class="mod-tag">BOUNDED</span></div>
            <div class="oled"><canvas id="res-cv" class="scope-cv"></canvas></div>
          </section>
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led amber"></span>8 通道 RC PWM 实时总线</div><span class="mod-tag" id="rc-bus-tag">1000-2000 μs</span></div>
            <div class="oled"><canvas id="rc-cv" class="scope-cv tall"></canvas></div>
          </section>
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>6-DoF 气动与姿态遥测</div><span class="mod-tag">500 Hz PHY</span></div>
            <div class="oled t-grid">
              <div class="t-cell"><span class="tk">FLAP FREQ f</span><span class="tv mint" id="tm-freq">12.0 Hz</span></div>
              <div class="t-cell"><span class="tk">AIRSPEED</span><span class="tv teal" id="tm-air">0.0 m/s</span></div>
              <div class="t-cell"><span class="tk">PITCH / ROLL</span><span class="tv" id="tm-att">0° / 0°</span></div>
              <div class="t-cell"><span class="tk">FORE / HIND L</span><span class="tv teal" id="tm-fh">0.9 / 1.0 N</span></div>
              <div class="t-cell"><span class="tk">AOA / STALL</span><span class="tv amber" id="tm-aoa">0° / 0%</span></div>
              <div class="t-cell"><span class="tk">RECOIL Fy</span><span class="tv" id="tm-recoil">0.00 N</span></div>
            </div>
          </section>
        </div>

        <!-- Tab R2: 2S LiPo Powertrain, Structural Bending & Sensor Truth vs Noise -->
        <div class="tab-pane" id="r-elec">
          <section class="mod">
            <div class="mod-hdr">
              <div class="mod-title"><span class="led amber"></span>2S 450mAh LiPo 电驱链</div>
              <button class="cnc-btn" id="btn-batt-rst" style="height:22px">换电 100%</button>
            </div>
            <div class="oled t-grid">
              <div class="t-cell"><span class="tk">BATTERY SoC</span><span class="tv mint" id="pw-soc">100.0%</span></div>
              <div class="t-cell"><span class="tk">LOAD VOLTAGE</span><span class="tv" id="pw-v">8.35 V</span></div>
              <div class="t-cell"><span class="tk">CURRENT / ELEC P</span><span class="tv amber" id="pw-i">0.0 A · 0.0 W</span></div>
              <div class="t-cell"><span class="tk">MOTOR TEMP</span><span class="tv teal" id="pw-temp">26.0 °C</span></div>
              <div class="t-cell"><span class="tk">USED CAPACITY</span><span class="tv" id="pw-mah">0.0 / 450 mAh</span></div>
              <div class="t-cell"><span class="tk">EST ENDURANCE</span><span class="tv mint" id="pw-end">12.0 min</span></div>
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led teal"></span>四翼碳纤翼根弯矩与载荷包线</div><span class="mod-tag" id="st-load-pct">0% LIMIT</span></div>
            <div class="bar-meter"><div class="bar-meter-fill" id="st-load-bar" style="width:0%"></div></div>
            <div class="oled t-grid" style="margin-top:6px">
              <div class="t-cell"><span class="tk">FL / FR BEND (N·m)</span><span class="tv" id="st-bf">0.00 / 0.00</span></div>
              <div class="t-cell"><span class="tk">HL / HR BEND (N·m)</span><span class="tv" id="st-bh">0.00 / 0.00</span></div>
              <div class="t-cell"><span class="tk">ELASTIC FLEX (°)</span><span class="tv teal" id="st-flex">0.0° / 0.0°</span></div>
              <div class="t-cell"><span class="tk">SERVO HEALTH</span><span class="tv mint" id="st-health">100% OK</span></div>
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>机载 IMU 真值 vs 含噪读数</div><span class="mod-tag" id="sn-tag">CLEAN</span></div>
            <div class="oled info-log" id="sn-box">GYRO TRUE: 0.00, 0.00, 0.00 rad/s<br/>GYRO MEAS: 0.00, 0.00, 0.00 rad/s</div>
          </section>
        </div>

        <!-- Tab R3: Recorder, Replay, A/B Ghost Comparison & UVLM/RL Science -->
        <div class="tab-pane" id="r-lab">
          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led crimson"></span>飞行录制、时间轴回放与导出</div><span class="mod-tag" id="rec-count">0 FRAMES</span></div>
            <div class="grid-2">
              <button class="key" id="btn-replay-toggle">进入/退出回放<small>SCRUB REPLAY</small></button>
              <button class="key" id="btn-rec-clear">清空录制缓冲<small>CLEAR LOG</small></button>
              <button class="key teal-on" id="btn-exp-csv">导出 CSV 表格<small>EXCEL / PYTHON</small></button>
              <button class="key amber-on" id="btn-exp-json">导出 JSON 完整帧<small>FULL TELEMETRY</small></button>
            </div>
            <div class="fader" style="margin-top:8px">
              <div class="fader-top"><label>回放时间轴拖动</label><span class="fader-val" id="val-replay-idx">LIVE</span></div>
              <input class="cnc-slider" type="range" id="sl-replay" min="0" max="0" step="1" value="0" disabled />
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led amber"></span>A/B 幽灵对照 (Ghost Snapshot)</div><span class="mod-tag">PURPLE TRAIL</span></div>
            <div class="grid-2">
              <button class="key amber-on" id="btn-ghost-save">保存当前为幽灵<small>LOCK BASELINE</small></button>
              <button class="key" id="btn-ghost-clear">清除幽灵对照<small>CLEAR GHOST</small></button>
            </div>
            <div class="oled info-log" id="ghost-box" style="margin-top:7px">
              先用「经典底座」飞一段点击保存，再切「残差 RL」同任务对比三维轨迹与误差！
            </div>
          </section>

          <section class="mod">
            <div class="mod-hdr"><div class="mod-title"><span class="led mint"></span>UVLM 标定曲线与多种子消融</div><span class="mod-tag">SCIENCE</span></div>
            <div class="oled"><canvas id="uvlm-cv" class="scope-cv"></canvas></div>
            <div class="oled info-log" id="exp-summary" style="margin-top:7px">正在拉取实验汇总...</div>
          </section>
        </div>
      </div>
    </aside>
  </div>
</div>

<!-- Shortcuts Cheat Sheet Modal -->
<div class="modal-bg" id="help-modal">
  <div class="modal-card">
    <h3>ODONATA-M200 // 快捷键与操控指南</h3>
    <div class="kbd-grid">
      <kbd>Space</kbd><span>运行 / 暂停仿真</span>
      <kbd>.</kbd><span>暂停态下逐帧单步推进 (Single-Step)</span>
      <kbd>W A S D</kbd><span>RC 遥控：前后俯仰 / 左右滚转</span>
      <kbd>Q / E</kbd><span>RC 遥控：左偏航 / 右偏航</span>
      <kbd>R / F</kbd><span>RC 遥控：上升(加油门) / 下降(减油门)</span>
      <kbd>Shift + 点击地面</kbd><span>在 3D 场地直接指派目标航点 (Click-to-Fly)</span>
      <kbd>点击右上角雷达</kbd><span>顶视雷达快速指派 3D 航点</span>
      <kbd>H</kbd><span>切换沉浸全屏 HUD (Zen Mode)</span>
      <kbd>1 - 7</kbd><span>切换镜头 (Chase / FPV / ISO / Front / Side / Top / Wake)</span>
      <kbd>?</kbd><span>打开 / 关闭本帮助面板</span>
    </div>
    <button class="key active" id="btn-help-close" style="width:100%;margin-top:12px;text-align:center">关闭 [ESC]</button>
  </div>
</div>
`;

const $ = (id: string) => document.getElementById(id)!;
const sound = new SoundEngine();
const scene3d = new DragonflyScene($('canvas3d') as HTMLCanvasElement, $('viewport-wrap'));
const hud = new HudOverlay($('horizon-cv') as HTMLCanvasElement, $('radar-cv') as HTMLCanvasElement);
const scopes = new ScopesRenderer(
  $('force-cv') as HTMLCanvasElement,
  $('res-cv') as HTMLCanvasElement,
  $('rc-cv') as HTMLCanvasElement,
  $('uvlm-cv') as HTMLCanvasElement,
);

let ws: WebSocket | null = null;
let expSummary: ExperimentsSummary | null = null;
let running = true;
let currentMode: ControlMode = 'residual_rl';
let latestFrame: SimFrame | null = null;
let hasConnectedOnce = false;
let hasSyncedInitial = false;
let currentReplaySlice: SimFrame[] | null = null;

// Flight Recorder & Replay state
let isRecording = false;
let isReplaying = false;
let recordedFrames: SimFrame[] = [];
const MAX_REC_FRAMES = 3000;

// A/B Ghost Comparison state
let ghost: GhostSnapshot | null = null;
let liveMetricAcc = { n: 0, posErr: 0, powerW: 0, stallPct: 0 };

function resetLiveMetrics() {
  liveMetricAcc = { n: 0, posErr: 0, powerW: 0, stallPct: 0 };
}

function sendWs(payload: Record<string, unknown>) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

// Unified 8-CH RC Cockpit (Keyboard + Mode-2 Dual Sticks + Gamepad API)
const rcCockpit = new RCCockpit(
  (payload) => sendWs(payload as unknown as Record<string, unknown>),
  (gpName) => {
    $('rc-gp-tag').textContent = gpName ? `GP: ${gpName.slice(0, 14)}` : 'NO GAMEPAD';
  },
);
rcCockpit.bindVirtualSticks($('stick-l'), $('knob-l'), $('stick-r'), $('knob-r'));

// Click-to-Fly 3D Waypoints (from 3D floor Shift+Click OR top-down Radar click!)
const handleWaypointPick = (pos: [number, number, number]) => {
  sound.click(true);
  setControlModeUI('waypoint');
  sendWs({ type: 'set_waypoint', pos, append: false });
};
scene3d.onGroundWaypointClick = handleWaypointPick;
hud.onRadarWaypointClick = handleWaypointPick;

// Tab switcher logic for both racks
document.querySelectorAll('.tab-bar').forEach((bar) => {
  const buttons = bar.querySelectorAll('.tab-btn');
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetId = (btn as HTMLElement).dataset.tab!;
      buttons.forEach((b) => b.classList.toggle('active', b === btn));
      const rack = bar.parentElement!;
      rack.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === targetId));
      sound.click();
      setTimeout(() => {
        scopes.resize();
        if (latestFrame) scopes.redrawCurrent(latestFrame, expSummary?.uvlm?.cruise_sweep ?? null, currentReplaySlice);
      }, 40);
    });
  });
});

function escHtml(s: unknown): string {
  return String(s).replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]!));
}

function setControlModeUI(mode: ControlMode) {
  currentMode = mode;
  rcCockpit.active = (mode === 'rc');
  $('rc-overlay').classList.toggle('show', mode === 'rc');
  document.querySelectorAll('#ctrl-mode-btns .key').forEach((b) => {
    b.classList.toggle('active', (b as HTMLElement).dataset.ctrl === mode);
  });
  resetLiveMetrics();
}

function applyFrameToVisuals(f: SimFrame, isReplay = false, replaySlice: SimFrame[] | null = null) {
  latestFrame = f;
  currentReplaySlice = isReplay ? replaySlice : null;
  if (f.ref_path) hud.setReferencePath(f.ref_path);
  scene3d.updateFromFrame(f, isReplay);
  hud.draw(f, scene3d.getLiveTrailPoints());
  scopes.pushAndDraw(f, expSummary?.uvlm?.cruise_sweep ?? null, isReplay ? (replaySlice ?? [f]) : null);
  sound.updateWingbeat(f.f_act_hz, f.running && !isReplay);

  // Topbar OLED
  $('top-mode').textContent = f.control_mode.toUpperCase();
  $('top-alpha').textContent = f.alpha_rl.toFixed(2);
  $('top-dphi').textContent = `${Math.round(f.dphi_actual_deg)}°`;
  $('top-err').textContent = `${f.telemetry.pos_err_m.toFixed(2)} m`;
  $('top-pwr').textContent = `${(f.powertrain?.elec_power_W ?? f.telemetry.power_W).toFixed(1)} W`;
  if (f.powertrain) {
    $('top-batt').textContent = `${f.powertrain.voltage_V.toFixed(2)} V`;
    $('top-batt').className = f.powertrain.low_voltage ? 'v crimson' : 'v';
  }

  // Viewport HUD & Annunciators
  $('hud-task').textContent = `${f.task_name}${f.glide_flag ? ' [GLIDE]' : ''}`;
  $('hud-policy').textContent = f.policy_loaded ? 'RL CKPT READY' : 'BASE ONLY';
  $('hud-pose').textContent = `${f.pos[0].toFixed(2)}, ${f.pos[1].toFixed(2)}, ${f.pos[2].toFixed(2)}`;
  const wMag = Math.hypot(f.wind_world[0], f.wind_world[1], f.wind_world[2]);
  $('hud-wind').textContent = `${wMag.toFixed(1)} m/s`;
  $('hud-ge').textContent = `+${(f.physics?.ground_effect_pct ?? 0).toFixed(0)}%`;

  const isStall = f.telemetry.stall_ratio > 0.18;
  const isFs = Boolean(f.rc?.failsafe && f.control_mode === 'rc');
  const isLowBatt = Boolean(f.powertrain?.low_voltage);
  const isGe = (f.physics?.ground_effect_pct ?? 0) > 4.0;
  const isTh = (f.physics?.thermal_updraft_mps ?? 0) > 0.4;

  $('al-stall').classList.toggle('show', isStall);
  $('al-fs').classList.toggle('show', isFs);
  $('al-batt').classList.toggle('show', isLowBatt);
  $('al-ge').classList.toggle('show', isGe);
  $('al-th').classList.toggle('show', isTh);
  if (isFs || isStall) sound.alertBeep(true);
  else if (isLowBatt) sound.alertBeep(false);

  const minH = Math.min(...f.servo_health);
  $('hud-led').className = isStall || isFs || minH < 0.9 ? 'led crimson' : 'led mint';
  $('hud-main-tag').classList.toggle('warn', isStall || isFs);

  // RC Overlay mini LCD
  if (f.rc) {
    $('rc-mini-lcd').textContent = f.rc.failsafe
      ? '!! RC FAILSAFE · CLASSICAL DESCENT !!'
      : `RC · ${f.rc.submode.toUpperCase()} · α=${f.rc.alpha_switch.toFixed(1)} · ${f.rc.arm_state.toUpperCase()}`;
    $('rc-bus-tag').textContent = `${f.rc.source.toUpperCase()} · RSSI ${f.rc.rssi_pct}%`;
  }

  // Right Tab 1: Scopes & Telemetry
  $('sc-lval').textContent = `L: ${f.telemetry.lift_total_N.toFixed(2)} N`;
  $('tm-freq').textContent = `${f.f_act_hz.toFixed(1)} Hz`;
  $('tm-air').textContent = `${f.telemetry.airspeed_mps.toFixed(2)} m/s`;
  $('tm-att').textContent = `${f.euler_deg[0].toFixed(0)}° / ${f.euler_deg[1].toFixed(0)}°`;
  $('tm-fh').textContent = `${f.telemetry.lift_fore_N.toFixed(2)} / ${f.telemetry.lift_hind_N.toFixed(2)} N`;
  $('tm-aoa').textContent = `${f.telemetry.max_aoa_deg.toFixed(0)}° / ${Math.round(f.telemetry.stall_ratio * 100)}%`;
  $('tm-recoil').textContent = `${(f.physics?.recoil_y_N ?? 0) >= 0 ? '+' : ''}${(f.physics?.recoil_y_N ?? 0).toFixed(2)} N`;

  // Left Tab 3: Wind Tunnel 6-Axis Balance
  if (f.physics) {
    const bf = f.physics.balance_force_N;
    const bm = f.physics.balance_torque_Nm;
    $('bal-f').textContent = `${bf[0].toFixed(2)} / ${bf[1].toFixed(2)} / ${bf[2].toFixed(2)}`;
    $('bal-m').textContent = `${bm[0].toFixed(3)} / ${bm[1].toFixed(3)} / ${bm[2].toFixed(3)}`;
  }

  // Right Tab 2: 2S LiPo & Structural Envelope & IMU Sensor Noise
  if (f.powertrain) {
    $('pw-soc').textContent = `${f.powertrain.soc_pct.toFixed(1)}%`;
    $('pw-v').textContent = `${f.powertrain.voltage_V.toFixed(2)} V`;
    $('pw-i').textContent = `${f.powertrain.current_A.toFixed(2)} A · ${f.powertrain.elec_power_W.toFixed(1)} W`;
    $('pw-temp').textContent = `${f.powertrain.motor_temp_C.toFixed(1)} °C`;
    $('pw-mah').textContent = `${f.powertrain.mah_used.toFixed(1)} / ${f.powertrain.cap_mah} mAh`;
    $('pw-end').textContent = `${f.powertrain.endurance_min.toFixed(1)} min`;
  }
  if (f.structural) {
    const lp = f.structural.root_load_pct;
    $('st-load-pct').textContent = `${lp.toFixed(0)}% LIMIT`;
    const bar = $('st-load-bar');
    bar.style.width = `${Math.min(100, lp)}%`;
    bar.style.background = lp > 85 ? 'var(--crimson)' : (lp > 60 ? 'var(--amber)' : 'var(--mint)');
    const rb = f.structural.root_bending_Nm;
    $('st-bf').textContent = `${rb[0].toFixed(3)} / ${rb[1].toFixed(3)}`;
    $('st-bh').textContent = `${rb[2].toFixed(3)} / ${rb[3].toFixed(3)}`;
    $('st-flex').textContent = `${f.structural.wing_bend_deg[0].toFixed(1)}° / ${f.structural.wing_bend_deg[2].toFixed(1)}°`;
    $('st-health').textContent = minH < 0.95 ? `DEGRADED (${Math.round(minH * 100)}%)` : '100% HEALTHY';
    $('st-health').className = minH < 0.95 ? 'tv crimson' : 'tv mint';
  }
  if (f.sensors) {
    $('sn-tag').textContent = f.sensors.noise_on ? 'NOISY IMU' : 'IDEAL TRUTH';
    $('sn-box').innerHTML =
      `GYRO TRUE: ${f.sensors.gyro_true.map((v) => v.toFixed(2)).join(', ')} rad/s<br/>` +
      `GYRO MEAS: <span style="color:var(--amber)">${f.sensors.gyro_meas.map((v) => v.toFixed(2)).join(', ')}</span><br/>` +
      `ACCL TRUE: ${f.sensors.accel_true.map((v) => v.toFixed(1)).join(', ')} m/s²<br/>` +
      `ACCL MEAS: <span style="color:var(--teal)">${f.sensors.accel_meas.map((v) => v.toFixed(1)).join(', ')}</span>`;
  }

  // Accumulate live A/B comparison stats
  if (f.running && !isReplaying) {
    liveMetricAcc.n++;
    liveMetricAcc.posErr += f.telemetry.pos_err_m;
    liveMetricAcc.powerW += f.telemetry.power_W;
    liveMetricAcc.stallPct += f.telemetry.stall_ratio * 100;
    if (ghost && liveMetricAcc.n % 10 === 0) updateGhostComparisonBox();
  }
}

function updateGhostComparisonBox() {
  if (!ghost) {
    $('ghost-box').textContent = '先用「经典底座」飞一段点击保存，再切「残差 RL」同任务对比三维轨迹与误差！';
    return;
  }
  const n = Math.max(1, liveMetricAcc.n);
  const curErr = liveMetricAcc.posErr / n;
  const curPwr = liveMetricAcc.powerW / n;
  const curSt = liveMetricAcc.stallPct / n;
  const dErr = curErr - ghost.meanPosErr;
  const dPwr = curPwr - ghost.meanPowerW;
  $('ghost-box').innerHTML =
    `<span style="color:var(--violet)">GHOST [${ghost.label}]</span>: Err ${ghost.meanPosErr.toFixed(2)}m · P ${ghost.meanPowerW.toFixed(1)}W · Stall ${ghost.meanStallPct.toFixed(1)}%<br/>` +
    `<span style="color:var(--mint)">LIVE  [${currentMode.toUpperCase()}]</span>: Err ${curErr.toFixed(2)}m (${dErr >= 0 ? '+' : ''}${dErr.toFixed(2)}) · P ${curPwr.toFixed(1)}W (${dPwr >= 0 ? '+' : ''}${dPwr.toFixed(1)}) · Stall ${curSt.toFixed(1)}%`;
}

function saveGhostSnapshot() {
  const pts = scene3d.getLiveTrailPoints();
  if (pts.length < 4) return;
  const n = Math.max(1, liveMetricAcc.n);
  ghost = {
    label: `${currentMode.toUpperCase()} α=${latestFrame?.alpha_rl.toFixed(2) ?? '0'}`,
    mode: currentMode,
    alphaRl: latestFrame?.alpha_rl ?? 0,
    points: pts,
    meanPosErr: liveMetricAcc.posErr / n,
    meanPowerW: liveMetricAcc.powerW / n,
    meanStallPct: liveMetricAcc.stallPct / n,
  };
  scene3d.setGhostTrail(ghost.points);
  hud.setGhostPoints(ghost.points);
  updateGhostComparisonBox();
  sound.click(true);
}

// Fetch UVLM / SysID / Multi-Seed RL experimental summary
async function fetchExperimentsSummary() {
  try {
    const res = await fetch('/api/experiments/summary');
    expSummary = (await res.json()) as ExperimentsSummary;
    const lines: string[] = [];
    if (expSummary.uvlm) {
      const c = expSummary.uvlm.calibrated_params;
      lines.push(`[UVLM] optΔΦ=${c.optimal_phase_deg}° · dw=${c.wake_downwash_gain} · swirl=${c.swirl_recovery_gain}`);
    }
    if (expSummary.sysid) {
      const s = expSummary.sysid.servo_identified;
      const l = expSummary.sysid.loadcell_identified;
      lines.push(`[SysID] τ=${(s.tau_s * 1000).toFixed(1)}ms · td=${(s.delay_s * 1000).toFixed(0)}ms · R²=${l.r2_lift}`);
    }
    if (expSummary.rl_ablation) {
      const agg = expSummary.rl_ablation.aggregated_results;
      lines.push(`[RL] Actor ${expSummary.rl_ablation.actor_params} params · ${escHtml(expSummary.rl_ablation.gpu_name)}`);
      for (const tn of Object.keys(agg.asymmetric_residual_ppo || {})) {
        const pr = agg.asymmetric_residual_ppo[tn];
        const cl = agg.classical_baseline[tn];
        lines.push(`• ${escHtml(tn)}: RL ${pr.return_mean_mean.toFixed(0)} vs Base ${cl.return_mean_mean.toFixed(0)} (Surv ${pr.survival_rate_mean.toFixed(0)}%)`);
      }
    }
    $('exp-summary').innerHTML = lines.join('<br/>');
  } catch {
    $('exp-summary').textContent = '无法连接 /api/experiments/summary';
  }
}

function syncAllParamsToBackend() {
  const alpha = Number(($('sl-alpha') as HTMLInputElement).value);
  const turb = Number(($('s-turb') as HTMLInputElement).value);
  const wx = Number(($('s-wx') as HTMLInputElement).value);
  const wz = Number(($('s-wz') as HTMLInputElement).value);
  const timeScale = Number(($('sel-scale') as HTMLSelectElement).value);
  sendWs({
    type: 'set_params',
    running,
    time_scale: timeScale,
    control_mode: currentMode,
    free_flight: currentMode !== 'manual',
    alpha_rl: alpha,
    turb_sigma: turb,
    wind_base: [wx, 0, wz],
    physics: {
      inertial_recoil: ($('chk-recoil') as HTMLInputElement).checked,
      ground_effect: ($('chk-ge') as HTMLInputElement).checked,
      boundary_shear: ($('chk-shear') as HTMLInputElement).checked,
      thermal: ($('chk-thermal') as HTMLInputElement).checked,
      sensor_noise: ($('chk-noise') as HTMLInputElement).checked,
    },
  });
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/sim`);
  ws.onopen = () => {
    $('top-link').textContent = 'ONLINE';
    $('top-link').className = 'v';
    if (hasConnectedOnce) {
      syncAllParamsToBackend();
    }
    hasConnectedOnce = true;
  };
  ws.onclose = () => {
    $('top-link').textContent = 'RETRY';
    $('top-link').className = 'v crimson';
    setTimeout(connectWs, 1500);
  };
  ws.onmessage = (ev) => {
    let f: SimFrame;
    try {
      f = JSON.parse(ev.data) as SimFrame;
    } catch {
      return;
    }
    if (!hasSyncedInitial) {
      hasSyncedInitial = true;
      if (f.control_mode !== currentMode) setControlModeUI(f.control_mode);
      running = f.running;
      $('btn-run').classList.toggle('active', running);
      $('led-run').className = running ? 'led mint' : 'led crimson';
    }
    if (isRecording) {
      recordedFrames.push(f);
      if (recordedFrames.length > MAX_REC_FRAMES) recordedFrames.shift();
      $('rec-count').textContent = `${recordedFrames.length} FRAMES`;
      const sl = $('sl-replay') as HTMLInputElement;
      sl.max = String(Math.max(0, recordedFrames.length - 1));
      sl.disabled = recordedFrames.length < 2;
    }
    if (!isReplaying) {
      applyFrameToVisuals(f, false);
    }
  };
}

// --- Wire ALL Interactive Controls ---
document.querySelectorAll('#ctrl-mode-btns .key').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = (btn as HTMLElement).dataset.ctrl as ControlMode;
    setControlModeUI(mode);
    sendWs({ type: 'set_params', control_mode: mode, free_flight: mode !== 'manual' });
    sound.click(true);
  });
});

document.querySelectorAll('#task-btns .key').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tid = Number((btn as HTMLElement).dataset.task);
    document.querySelectorAll('#task-btns .key').forEach((b) => b.classList.toggle('active', b === btn));
    scene3d.clearTrails();
    resetLiveMetrics();
    if (currentMode !== 'classical' && currentMode !== 'residual_rl') setControlModeUI('residual_rl');
    sendWs({ type: 'set_params', control_mode: currentMode });
    sendWs({ type: 'reset', task_id: tid });
    sound.click(true);
  });
});

$('sl-alpha').addEventListener('input', (e) => {
  const v = Number((e.target as HTMLInputElement).value);
  $('val-alpha').textContent = v.toFixed(2);
  sendWs({ type: 'set_params', alpha_rl: v });
});

$('btn-reset-air').addEventListener('click', () => { scene3d.clearTrails(); resetLiveMetrics(); sendWs({ type: 'reset', ground_start: false }); sound.click(true); });
$('btn-reset-ground').addEventListener('click', () => { scene3d.clearTrails(); resetLiveMetrics(); sendWs({ type: 'reset', ground_start: true }); sound.click(true); });
$('btn-patrol').addEventListener('click', () => { setControlModeUI('waypoint'); sendWs({ type: 'set_patrol', enabled: true }); sound.click(true); });
$('btn-clear-trail').addEventListener('click', () => { scene3d.clearTrails(); resetLiveMetrics(); sound.click(); });

// RC Controls
$('btn-enter-rc').addEventListener('click', () => {
  setControlModeUI('rc');
  sendWs({ type: 'set_params', control_mode: 'rc', free_flight: true });
  sound.click(true);
});
$('btn-toggle-sticks').addEventListener('click', () => {
  $('rc-overlay').classList.toggle('show');
  sound.click();
});

const setRcSubmode = (m: RCFlightSubMode) => {
  rcCockpit.setFlightMode(m);
  document.querySelectorAll('#rc-submode-btns .key').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.rcm === m));
  $('rc-ov-pos').classList.toggle('active', m === 'pos_hold');
  $('rc-ov-stab').classList.toggle('active', m === 'stabilize');
  $('rc-ov-gld').classList.toggle('active', m === 'glide');
  sound.click();
};
document.querySelectorAll('#rc-submode-btns .key').forEach((b) => b.addEventListener('click', () => setRcSubmode((b as HTMLElement).dataset.rcm as RCFlightSubMode)));
$('rc-ov-pos').addEventListener('click', () => setRcSubmode('pos_hold'));
$('rc-ov-stab').addEventListener('click', () => setRcSubmode('stabilize'));
$('rc-ov-gld').addEventListener('click', () => setRcSubmode('glide'));

document.querySelectorAll('#rc-alpha-btns .key').forEach((b) => {
  b.addEventListener('click', () => {
    rcCockpit.alphaSwitch = Number((b as HTMLElement).dataset.rca);
    document.querySelectorAll('#rc-alpha-btns .key').forEach((x) => x.classList.toggle('active', x === b));
    sound.click();
  });
});

const setArmState = (a: RCArmState) => {
  rcCockpit.armState = a;
  document.querySelectorAll('#rc-arm-btns .key').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.arm === a));
  $('rc-ov-kill').classList.toggle('active', a === 'kill');
  $('rc-ov-arm').classList.toggle('active', a === 'armed');
  $('rc-ov-rth').classList.toggle('active', a === 'rth');
  sound.click(true);
};
document.querySelectorAll('#rc-arm-btns .key').forEach((b) => b.addEventListener('click', () => setArmState((b as HTMLElement).dataset.arm as RCArmState)));
$('rc-ov-kill').addEventListener('click', () => setArmState('kill'));
$('rc-ov-arm').addEventListener('click', () => setArmState('armed'));
$('rc-ov-rth').addEventListener('click', () => setArmState('rth'));

$('sl-rc-dphi').addEventListener('input', (e) => {
  rcCockpit.dphiDeg = Number((e.target as HTMLInputElement).value);
  $('val-rc-dphi').textContent = `${Math.round(rcCockpit.dphiDeg)}°`;
});
$('btn-failsafe-on').addEventListener('click', () => { sendWs({ type: 'trigger_failsafe', active: true }); sound.alertBeep(true); });
$('btn-failsafe-off').addEventListener('click', () => { sendWs({ type: 'trigger_failsafe', active: false }); sound.click(true); });

// Wind Tunnel 10-Parameter Sliders
const emitManual = () => {
  const num = (id: string) => Number(($(id) as HTMLInputElement).value);
  const manual = {
    freq: num('s-mfreq'), dphi_deg: num('s-mdphi'), airspeed: num('s-mair'),
    body_pitch_deg: num('s-mpitch'), body_roll_deg: num('s-mroll'),
    theta_FL_deg: num('s-mfl'), theta_FR_deg: num('s-mfr'),
    theta_HL_deg: num('s-mhl'), theta_HR_deg: num('s-mhr'),
    abd_pitch_deg: num('s-mabdp'), abd_yaw_deg: num('s-mabdy'),
  };
  $('v-mfreq').textContent = `${manual.freq.toFixed(2)} Hz`;
  $('v-mdphi').textContent = `${Math.round(manual.dphi_deg)}°`;
  $('v-mair').textContent = `${manual.airspeed.toFixed(1)} m/s`;
  $('v-mbatt').textContent = `${manual.body_pitch_deg >= 0 ? '+' : ''}${manual.body_pitch_deg}° / ${manual.body_roll_deg}°`;
  $('v-mfore').textContent = `${manual.theta_FL_deg}° / ${manual.theta_FR_deg}°`;
  $('v-mhind').textContent = `${manual.theta_HL_deg}° / ${manual.theta_HR_deg}°`;
  $('v-mabd').textContent = `${manual.abd_pitch_deg}° / ${manual.abd_yaw_deg}°`;
  if (currentMode !== 'manual') {
    setControlModeUI('manual');
    sendWs({ type: 'set_params', control_mode: 'manual', free_flight: false, manual });
  } else {
    sendWs({ type: 'set_params', manual });
  }
};
['s-mfreq', 's-mdphi', 's-mair', 's-mpitch', 's-mroll', 's-mfl', 's-mfr', 's-mhl', 's-mhr', 's-mabdp', 's-mabdy'].forEach((id) => {
  $(id).addEventListener('input', emitManual);
});
$('btn-wt-stall').addEventListener('click', () => { setControlModeUI('manual'); sendWs({ type: 'set_params', control_mode: 'manual', free_flight: false }); sendWs({ type: 'trigger_stall' }); sound.click(true); });
$('btn-wt-rec').addEventListener('click', () => { sendWs({ type: 'recover_stall' }); sound.click(true); });

// Physics Toggles, Wind & Faults
const sendPhysics = () => {
  sendWs({
    type: 'set_params',
    physics: {
      inertial_recoil: ($('chk-recoil') as HTMLInputElement).checked,
      ground_effect: ($('chk-ge') as HTMLInputElement).checked,
      boundary_shear: ($('chk-shear') as HTMLInputElement).checked,
      thermal: ($('chk-thermal') as HTMLInputElement).checked,
      sensor_noise: ($('chk-noise') as HTMLInputElement).checked,
    },
  });
  sound.click();
};
['chk-recoil', 'chk-ge', 'chk-shear', 'chk-thermal', 'chk-noise'].forEach((id) => $(id).addEventListener('change', sendPhysics));

$('s-turb').addEventListener('input', (e) => {
  const v = Number((e.target as HTMLInputElement).value);
  $('v-turb').textContent = `${v.toFixed(2)} m/s`;
  sendWs({ type: 'set_params', turb_sigma: v });
});
const sendWindBase = () => {
  const wx = Number(($('s-wx') as HTMLInputElement).value);
  const wz = Number(($('s-wz') as HTMLInputElement).value);
  $('v-wbase').textContent = `${wx.toFixed(1)} / ${wz.toFixed(1)} m/s`;
  sendWs({ type: 'set_params', wind_base: [wx, 0, wz] });
};
$('s-wx').addEventListener('input', sendWindBase);
$('s-wz').addEventListener('input', sendWindBase);

$('btn-gust').addEventListener('click', () => { sendWs({ type: 'trigger_gust', magnitude: 3.2, angle_deg: 75, duration_s: 1.5 }); sound.click(true); });
$('btn-stall').addEventListener('click', () => { sendWs({ type: 'trigger_stall' }); sound.click(true); });

let activeFaultWing = -1;
$('s-fhealth').addEventListener('input', (e) => {
  const pct = Number((e.target as HTMLInputElement).value);
  $('v-fhealth').textContent = `${pct}%`;
  if (activeFaultWing >= 0) sendWs({ type: 'set_fault', wing_idx: activeFaultWing, health: pct / 100, stuck_deg: 8.0 });
});
document.querySelectorAll('#fault-wing-btns .key').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeFaultWing = Number((btn as HTMLElement).dataset.fw);
    const pct = Number(($('s-fhealth') as HTMLInputElement).value);
    document.querySelectorAll('#fault-wing-btns .key').forEach((b) => b.classList.toggle('active', b === btn));
    sendWs({ type: 'set_fault', wing_idx: activeFaultWing, health: pct / 100, stuck_deg: 8.0 });
    sound.click(true);
  });
});
$('btn-fault-clear').addEventListener('click', () => {
  activeFaultWing = -1;
  document.querySelectorAll('#fault-wing-btns .key').forEach((b) => b.classList.remove('active'));
  sendWs({ type: 'set_fault', wing_idx: -1, health: 1.0, stuck_deg: 0.0 });
  sound.click();
});
$('btn-batt-rst').addEventListener('click', () => { sendWs({ type: 'reset_battery' }); sound.click(true); });

// Topbar Transport, Recorder, Ghost, SFX, Zen HUD & Help Modal
const toggleRun = () => {
  running = !running;
  $('btn-run').classList.toggle('active', running);
  $('led-run').className = running ? 'led mint' : 'led crimson';
  sendWs({ type: 'set_params', running });
  sound.click(true);
};
$('btn-run').addEventListener('click', toggleRun);
$('btn-step').addEventListener('click', () => {
  running = false;
  $('btn-run').classList.remove('active');
  $('led-run').className = 'led amber';
  sendWs({ type: 'step_once' });
  sound.click();
});
$('sel-scale').addEventListener('change', (e) => {
  sendWs({ type: 'set_params', time_scale: Number((e.target as HTMLSelectElement).value) });
  sound.click();
});
$('btn-rec').addEventListener('click', () => {
  isRecording = !isRecording;
  $('btn-rec').classList.toggle('rec-on', isRecording);
  $('led-rec').className = isRecording ? 'led crimson' : 'led';
  sound.click(true);
});
$('btn-ghost').addEventListener('click', saveGhostSnapshot);
$('btn-ghost-save').addEventListener('click', saveGhostSnapshot);
$('btn-ghost-clear').addEventListener('click', () => {
  ghost = null;
  scene3d.setGhostTrail(null);
  hud.setGhostPoints(null);
  updateGhostComparisonBox();
  sound.click();
});
$('btn-sfx').addEventListener('click', () => {
  sound.setEnabled(!sound.enabled);
  $('btn-sfx').classList.toggle('active', sound.enabled);
  $('led-sfx').className = sound.enabled ? 'led teal' : 'led';
});
$('btn-zen').addEventListener('click', () => {
  const z = $('workspace').classList.toggle('zen');
  $('btn-zen').classList.toggle('active', z);
  sound.click();
  setTimeout(() => {
    scene3d.resize();
    scopes.resize();
    hud.resize();
    if (latestFrame) {
      hud.draw(latestFrame, scene3d.getLiveTrailPoints());
      scopes.redrawCurrent(latestFrame, expSummary?.uvlm?.cruise_sweep ?? null, currentReplaySlice);
    }
  }, 250);
});
$('btn-help').addEventListener('click', () => $('help-modal').classList.toggle('show'));
$('btn-help-close').addEventListener('click', () => $('help-modal').classList.remove('show'));

// Recorder Replay & CSV/JSON Export
$('btn-replay-toggle').addEventListener('click', () => {
  if (recordedFrames.length < 2) return;
  isReplaying = !isReplaying;
  $('btn-replay-toggle').classList.toggle('active', isReplaying);
  if (isReplaying) {
    const idx = Number(($('sl-replay') as HTMLInputElement).value) || 0;
    const f = recordedFrames[idx] ?? recordedFrames[recordedFrames.length - 1];
    $('val-replay-idx').textContent = `F#${idx} (${f.t.toFixed(2)}s)`;
    applyFrameToVisuals(f, true, recordedFrames.slice(Math.max(0, idx - 139), idx + 1));
  } else {
    currentReplaySlice = null;
    $('val-replay-idx').textContent = 'LIVE';
    if (latestFrame) sound.updateWingbeat(latestFrame.f_act_hz, running);
  }
  sound.click(true);
});
$('btn-rec-clear').addEventListener('click', () => {
  recordedFrames = [];
  isReplaying = false;
  currentReplaySlice = null;
  $('btn-replay-toggle').classList.remove('active');
  $('rec-count').textContent = '0 FRAMES';
  $('val-replay-idx').textContent = 'LIVE';
  const sl = $('sl-replay') as HTMLInputElement;
  sl.value = '0';
  sl.max = '0';
  sl.disabled = true;
  sound.click();
});
$('sl-replay').addEventListener('input', (e) => {
  const idx = Number((e.target as HTMLInputElement).value);
  if (recordedFrames[idx]) {
    isReplaying = true;
    $('btn-replay-toggle').classList.add('active');
    $('val-replay-idx').textContent = `F#${idx} (${recordedFrames[idx].t.toFixed(2)}s)`;
    applyFrameToVisuals(recordedFrames[idx], true, recordedFrames.slice(Math.max(0, idx - 139), idx + 1));
  }
});

function downloadBlob(filename: string, content: string, mime: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('btn-exp-csv').addEventListener('click', () => {
  if (recordedFrames.length === 0) return;
  const hdr = 't,mode,x,y,z,vx,vy,vz,pitch_deg,roll_deg,yaw_deg,freq_hz,dphi_deg,lift_N,thrust_N,power_W,elec_W,soc_pct,pos_err_m,stall_ratio';
  const rows = recordedFrames.map((f) => [
    f.t, f.control_mode, ...f.pos, ...f.vel, ...f.euler_deg, f.f_act_hz, f.dphi_actual_deg,
    f.telemetry.lift_total_N, f.telemetry.thrust_N, f.telemetry.power_W,
    f.powertrain?.elec_power_W ?? 0, f.powertrain?.soc_pct ?? 100, f.telemetry.pos_err_m, f.telemetry.stall_ratio,
  ].join(','));
  downloadBlob(`odonata_m200_log_${Date.now()}.csv`, [hdr, ...rows].join('\n'), 'text/csv');
  sound.click(true);
});
$('btn-exp-json').addEventListener('click', () => {
  if (recordedFrames.length === 0) return;
  downloadBlob(`odonata_m200_log_${Date.now()}.json`, JSON.stringify(recordedFrames, null, 2), 'application/json');
  sound.click(true);
});

// Bottom Camera & Visual Overlays
const CAM_LIST: CameraPreset[] = ['chase', 'fpv', 'iso', 'front', 'side', 'top', 'wake'];
const selectCam = (cam: CameraPreset) => {
  document.querySelectorAll('#cam-btns .cam-btn').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.cam === cam));
  scene3d.setCameraPreset(cam);
  sound.click();
};
document.querySelectorAll('#cam-btns .cam-btn').forEach((b) => b.addEventListener('click', () => selectCam((b as HTMLElement).dataset.cam as CameraPreset)));

const refreshPausedVisuals = () => {
  if (latestFrame && (!running || isReplaying)) scene3d.updateFromFrame(latestFrame, true);
};
$('ov-vec').addEventListener('click', () => { scene3d.showVectors = !scene3d.showVectors; $('ov-vec').classList.toggle('active', scene3d.showVectors); refreshPausedVisuals(); sound.click(); });
$('ov-vortex').addEventListener('click', () => { scene3d.showVortex = !scene3d.showVortex; $('ov-vortex').classList.toggle('active', scene3d.showVortex); refreshPausedVisuals(); sound.click(); });
$('ov-cp').addEventListener('click', () => { scene3d.showCpMap = !scene3d.showCpMap; $('ov-cp').classList.toggle('active', scene3d.showCpMap); refreshPausedVisuals(); sound.click(); });
$('ov-trail').addEventListener('click', () => { scene3d.showTrails = !scene3d.showTrails; $('ov-trail').classList.toggle('active', scene3d.showTrails); refreshPausedVisuals(); sound.click(); });
$('ov-ref').addEventListener('click', () => { scene3d.showRefPath = !scene3d.showRefPath; $('ov-ref').classList.toggle('active', scene3d.showRefPath); refreshPausedVisuals(); sound.click(); });
$('sel-trail-col').addEventListener('change', (e) => {
  scene3d.trailColorMode = (e.target as HTMLSelectElement).value as TrailColorMode;
  refreshPausedVisuals();
  sound.click();
});

// Global Keyboard Shortcuts (focus-safe)
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (e.code === 'Space') { e.preventDefault(); toggleRun(); }
  else if (e.key === '.') { $('btn-step').click(); }
  else if (e.key.toLowerCase() === 'h') { $('btn-zen').click(); }
  else if (e.key === '?' || e.key === '/') { $('help-modal').classList.toggle('show'); }
  else if (e.key === 'Escape') { $('help-modal').classList.remove('show'); }
  else if (e.key >= '1' && e.key <= '7') { selectCam(CAM_LIST[Number(e.key) - 1]); }
});

window.addEventListener('resize', () => {
  scene3d.resize();
  scopes.resize();
  hud.resize();
  if (latestFrame) {
    hud.draw(latestFrame, scene3d.getLiveTrailPoints());
    scopes.redrawCurrent(latestFrame, expSummary?.uvlm?.cruise_sweep ?? null, currentReplaySlice);
  }
});

function animate() {
  requestAnimationFrame(animate);
  scene3d.render();
}
animate();
fetchExperimentsSummary();
connectWs();
