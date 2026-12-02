# ODONATA-M200 控制台全栈深度核查报告

- **审计基准提交**：`f61249d` (`perf(backend): add Rust PyO3 B=1 engine, orjson & default 100Hz multi-rate streaming (<0.8ms/frame)`)
- **对比上一版本**：`d8e318a` (`perf(console): deep full-stack optimization for runtime FPS, control safety, UX and visual polish`)
- **审查日期**：2026-12-02
- **审查方式**：全仓只读源码级逐行审查 + 二次交叉复核（所有文件路径与行号均已对齐至 `HEAD = f61249d`）
- **覆盖范围**：
  - 后端仿真引擎、控制与规划、遥测与 WebSocket/HTTP 服务、Rust PyO3 B=1 引擎与 `fast_bridge.py`、启动脚本
  - 3D 渲染管线（Three.js）、气流可视化与音频引擎
  - 前端入口编排、网络通信与前后端协议契约、状态管理与告警引擎
  - 前端 8 个 UI 模块、Canvas 2D 仪表与示波器、CSS 样式与响应式布局性能
  - 全仓 7 个 pytest 测试文件（50 个测试，含新增 `test_rust_parity.py`）与前端测试现状

---

## 一、执行摘要与风险总览

### 1.1 分域问题统计（已基于 `f61249d` 复核定级）

| 审查域 | 涉及核心规模 | P0（严重/阻断） | P1（高危） | P2（中危） | P3（低危） | 核心瓶颈与主要风险 |
|---|---:|---:|---:|---:|---:|---|
| 后端仿真、控制规划与 API/WS | 8 个 Python 文件 + 4 个 Rust 源文件 + 启动脚本 | 4 | 11 | 9 | 5 | 航点/RTH 初速超限时 `T` 指数爆炸飞失；T4 重置误映射 T3 失速故障；`orjson` 遇 `NaN` 输出 `null` 致前端 rAF 崩溃锁死；Rust `panic="abort"` 配未校验切片；`first_ctrl` 重构丢 50–75% 推进；`FastSimBridge` 中途同步清空延迟/尾流/IMU 缓冲 |
| 3D 渲染管线与音频引擎 | `DragonflyScene.ts` / `AirflowVisuals.ts` / `SoundEngine.ts` | 1 | 7 | 8 | 5 | 胸节与 7 节腹部 `LatheGeometry` 绕序/法线翻转掏空；100Hz 适配漏改插值分母 `0.014` 致滞后与 60Hz 抖动；姿态/翅翼/力矢量插值割裂；腹部偏航与腿收拢反向；~246 Draw Calls 与暂停空转；断连音频长鸣 |
| 前端架构、网络与状态/告警 | 10 个 TS/配置文件 + 协议契约 | 3 | 6 | 5 | 2 | 100Hz vs 60Hz rAF 覆盖合并致一次性 `ref_path` 丢包率飙至 ~40%；缺失 `rc_heartbeat` 致弹窗/回放/切后台 0.65s 误触 Failsafe；CH8 `kill` 与 `takeoff` 死锁；`recordedFrames.shift()` 退化 4 倍；暂停态告警锁死 |
| 前端 UI/UX、图表与样式 | 8 个 UI 模块 + `styles.css`（8,480 行） | 3 | 8 | 6 | 2 | RC 虚拟摇杆失焦/丢捕获永久锁死；回放态未拦截实机控件/快捷键、雷达非航点模式误触；1280/1366/1440 宽屏布局重叠裁切；`Scopes` 280 vs `replaySlice` 140 脱节致回放半幅空白；暂停冲刷波形；12 处大面积 `backdrop-filter` 叠加 60fps WebGL |
| 全仓测试套件 | 7 个 pytest 文件（50 测试）+ 前端 0 测试 | **4 组虚假通过** | 8 | 6 | — | 多条关键回归测试因发错协议键/未切换任务/传入已同步值而 **100% 空操作或恒真**；`test_rc_and_environment.py:132` 弱化断言掩盖 100Hz 慢速档失真；`test_rust_parity.py` 条件跳过；`reproduce_all.ps1` 漏跑根目录 6 个测试；前端测试为 0 |

### 1.2 二次复核中对首轮发现的校准与剔除项
为保证零误报与准确反映 `f61249d` 现状，二次复核做了如下定级与事实校准：
1. **`[已缓解]` 单连接 B=1 后端计算与 JSON 序列化瓶颈**：`f61249d` 引入 Rust PyO3 内核（0.053 ms/10 子步）+ worker 线程 `orjson` 后，单连接端到端已压缩至 `<0.8 ms/帧`；但多连接无上限、无 `send` 超时、非 GRU 策略回退 PyTorch 与 FFI 装箱开销仍存在。
2. **`[已缓解]` 50Hz 气动遥测采样混叠**：升至 100Hz（Nyquist=50Hz）后显著缓解基频与二次谐波混叠，但后端仍取最后单子步快照，且前端 60Hz 屏 rAF 抽帧重新引入非均匀抽取；惯性反冲 `±2.5 N` 硬削波在 Python 与 Rust 中均原样保留。
3. **`[升级为 P0]` 缺失 `NaN/Inf` 检测**：改为 `orjson` 后 `NaN/Inf` 被静默编为 JSON `null`，前端 `JSON.parse` 不再丢帧而是直接崩溃锁死 rAF 渲染循环。
4. **`[升级为 P0]` rAF 合并丢弃 `ref_path`**：从 50Hz 升至 100Hz 后，60Hz 屏每 5 帧覆盖丢弃 2 帧，一次性 `ref_path` 丢包率飙升至 ~40%。
5. **`[校准降级]` `RightDock.ts` `innerHTML` 未转义 JSON**：确为缺失 `escHtml()` 的 DOM 注入缺陷，但数据源为本地 `experiments/results/*.json`，由 P0 校准为 **P2**（本地二次注入风险）。
6. **`[校准边界]` `AirflowVisuals.dispose()` 资源泄漏**：单独调用 `AirflowVisuals.dispose()` 时确实泄漏 8 Geometry / 16 Material / 1 CanvasTexture；但整场景销毁时 `DragonflyScene.dispose()` 遍历 `this.scene` 会兜底释放，校准为 **P2**。
7. **`[剔除误报]` `LogDrawer` 每帧高频 DOM 扫描**：复核确认 `LogDrawer.sync()` 仅在 `'logs'`/`'ui'` 事件调用且有 `latestId` 脏检查与增量追加，**不存在每帧扫描**；仅保留其单次写入的 `scrollHeight` 同步回流与筛选态 400 条裁剪不同步（P2）。

---

## 二、最新提交 `f61249d` 专项增量审查

### 2.1 确认实现良好的部分
- **Timed Benchmark 多速率统计一致性**（`backend/api/server.py:2259-2337`）：100 Hz（5 子步/帧）下跨帧累加 `_power_acc` / `_stall_acc`，满 10 子步记 1 个 `_bench_steps` 并推进 `ep_time += 0.02`，统计口径与 50 Hz 一致。
- **`orjson` 协议与锁外序列化安全性**（`backend/api/server.py:2640-2644, 2670`）：使用 `_orjson.dumps(frame).decode("utf-8")` + `websocket.send_text(...)`，与前端 `SimClient.ts:87` 兼容；`step_and_pack()` 返回新字典无并发容器修改竞态；`orjson.JSONDecodeError` 可被 `ValueError` 捕获。
- **架构合规与线程安全**：`fast_bridge.py` 仅作用于控制台 `B=1` 路径，未侵入 PyTorch 批量向量化训练路径；Rust 方法未用 `py.allow_threads` 释放 GIL，受 PyO3 `&mut self` 保护无数据竞争；`build_rust_gru_actor` 对 TCN/MLP 自动返回 `None` 透明回退 PyTorch。

### 2.2 `f61249d` 新引入与显著加剧的问题清单

| 编号 | 级别 | 问题描述 | 精确位置（`HEAD = f61249d`） | 根因与实测影响 |
|---|---|---|---|---|
| **NEW-01** | **P0** | `orjson` 将 `NaN`/`Inf` 静默编为 `null`，发散后前端 rAF 永久崩溃锁死 | `backend/api/server.py:1982-2007, 2640-2644`<br>`frontend/src/ui/RightDock.ts:789-805`<br>`frontend/src/main.ts:499-534` | `orjson.dumps({'v': round(float('nan'), 4)})` 输出 `{"v":null}`；后端无 `isfinite` 拦截；前端 `RightDock.ts:789` 对 `null` 调 `.toFixed(2)` 抛未捕获 `TypeError`，中断 `animate()` 跳过 `scene3d.render()`，画面与 HUD 永久僵死 |
| **NEW-02** | **P0** | Rust Release 开启 `panic = "abort"`，多处未校验长度的切片索引可 `SIGABRT` 杀掉整个 Python 进程 | `backend/rust_core/Cargo.toml:18`<br>`backend/rust_core/src/ubet.rs:296-314, 357-384`<br>`backend/rust_core/src/controller.rs:249-299, 966-972`<br>`backend/rust_core/src/actor.rs:112-154, 18-29` | `panic = "abort"` 使 Rust panic 无法转为 Python `PanicException`。`RustUbetSim::new` 未检 10 个 strip 数组长度、`RustClassicalController::new` 未检 `u_grid/f_grid >= 2` 与标量表长、`RustGruActor::new` 未检权重扁平长度，异常输入直接中止 uvicorn 进程 |
| **NEW-03** | **P0** | 100 Hz 推送 × 60 Hz rAF 覆盖合并导致一次性 `ref_path` 丢包率飙升至 ~40% | `backend/api/server.py:2558-2560`<br>`frontend/src/main.ts:414-416, 528-532`<br>`frontend/src/scene/DragonflyScene.ts:2430` | 后端仅在脏帧发一次 `ref_path` 即清零；100Hz（10ms）下约 67% 的 60Hz（16.7ms）rAF 周期会到 2 包，首包被 `pendingFrame` 覆盖丢弃，切任务/设航点后 3D 与雷达参考线频繁永久卡在旧轨迹 |
| **NEW-04** | **P1** | `RC`/`waypoint` 循环重构 `first_ctrl = True` 致非整除 10 倍速丢失 50%–75% 目标推进 | `backend/api/server.py:2178-2180, 2224-2235` | `first_ctrl` 被无条件初始化为 `True`（应为 `self._ctrl_sub_idx == 0`）。帧起点 `_ctrl_sub_idx != 0` 时 `goal_preview` 未推进，帧内满 10 归零却误复用它。实测 100Hz + `time_scale=1.5` 丢失 **75%** 偏航/航点推进，`0.75x` 丢失 **50%** |
| **NEW-05** | **P1** | `FastSimBridge.sync_from_py()` 中途触发会清空/回滚 Rust 延迟队列、尾流环与 IMU 滤波器 | `backend/fast_bridge.py:191-276, 335-384`<br>`backend/api/server.py:1559, 1573, 2087-2110` | `sync_to_py()` 从不回写 `cmd_delay_buf`/`wake_ring`/`imu_*`；风洞调参调用 `set_tethered_state()` 未刷新 `_last_py_snap` 导致每帧回落全量 `sync_from_py()`（实测 `(delay_ptr, wake_ptr)` 从 `(2,50)` 倒回 `(5,5)`）；飞行中换电/失速同样将内部缓冲归零 |
| **NEW-06** | **P1** | `emergency_kill` 遗漏 `_sync_fast_sim()`，停机后下一帧 Rust 拍频反弹回 ~9.8 Hz | `backend/api/server.py:1104-1109`<br>`backend/fast_bridge.py:191-199` | `_capture_py_snap()` 不监控 `f_act`，停机置 `sim.f_act[0]=0` 未同步给 Rust，实测下一帧遥测 `f_act_hz` 从 `0.00 Hz` 反弹至 `9.82 Hz` |
| **NEW-07** | **P1** | `FastSimBridge` 外部修改自动同步存在盲区（未检 12 个状态场 + 替换 Tensor 引用彻底脱节） | `backend/fast_bridge.py:191-199, 271-304, 338-383` | 仅快照 `pos/vel/quat/omega/batt_soc/batt_mah_used`；直接修改 `f_act/theta_act/abd_act/psi_*/wind_turb/motor_temp_c` 等不会同步；若外部替换整个 Tensor 对象而非原地赋值，旧 NumPy 视图永久脱节 |
| **NEW-08** | **P1** | `Scopes.ts` `maxLen=280` 与 `ConsoleStore.replaySlice` 硬编码 140 帧脱节 + 实时/回放时间窗分裂 | `frontend/src/ui/Scopes.ts:25, 264`<br>`frontend/src/state/ConsoleStore.ts:181, 192`<br>`frontend/src/main.ts:511` | 回放切片仅取 140 帧却按 `/ 279` 映射横轴，回放时升力示波器**右半 50% 永久空白**；60Hz 屏实时推入丢弃 40% 高频样本（窗口变 4.67s，120Hz 屏为 2.8s）；`recordedDurationS` 兜底仍按 50Hz `* 0.02`；`main.ts:511` 令慢动作 100Hz 回放加速 5 倍 |
| **NEW-09** | **P1** | `DragonflyScene.ts` 插值下限漏改 `0.014`，且 60Hz 屏下 10ms/20ms 3:2 交替引发速度抖动 | `frontend/src/scene/DragonflyScene.ts:2463, 2836` | L2463 将 `wallDt` 下限改为 `0.008`，但漏改 L2836 `Math.max(0.014, this.frameIntervalS)`，120/144Hz 屏每帧仅插值到 71% 即被打断（30% 滞后）；60Hz 屏下呈 0.6x/1.2x 速度交替抖动 |
| **NEW-10** | **P1** | `ConsoleStore.recordedFrames.shift()` 性能退化 4 倍（60 万次引用搬移/秒） | `frontend/src/state/ConsoleStore.ts:53, 239-245`<br>`frontend/src/ui/RightDock.ts:568` | `MAX_RECORD_FRAMES` 翻倍至 `6000` 且在 100Hz `ws.onmessage` 触发 `O(N)` `shift()`；导出 6000 帧 JSON 体积翻倍阻塞主线程 |
| **NEW-11** | **P2** | 100 Hz（`substeps_base=5`）致所有慢速倍速档严重失真，`0.1x` 与 `0.25x` 退化同速 | `backend/api/server.py:2039-2040`<br>`frontend/src/ui/TopBar.ts:93-97` | `n_sub = max(1, round(5 * time_scale))` 实测：`0.1x -> 0.20x`、`0.25x -> 0.20x`、`0.5x -> 0.40x`、`0.75x -> 0.80x`、`1.5x -> 1.60x` |
| **NEW-12** | **P2** | 100 Hz 下 `step_once` 退化为半控制周期，RC 切模式 / `CH8 KILL` 有 50% 概率延迟一帧 | `backend/api/server.py:1530-1532, 2178-2222` | 按 `.` 仅走 5 子步（10ms），奇偶步行为不一致；`_ctrl_sub_idx == 5` 时切入 `kill/stabilize/glide` 会继续用旧 `pos_hold` 满拍频走完 10ms 却同时上报 `glide_flag=True` |
| **NEW-13** | **P2** | `RightDock.ts:901` 幽灵对比表 `% 10 === 0` 在 100Hz 递增 / 60Hz 读取下漏触发 | `frontend/src/ui/RightDock.ts:901`<br>`frontend/src/state/ConsoleStore.ts:266` | `liveMetrics.n` 以 100Hz 递增，60Hz `syncFrame` 每次可能跳增 2，直接跨过 10 的倍数 |
| **NEW-14** | **P2** | Rust 控制器与气动 1:1 复刻了原版 `kp_yaw` 过增益与 `±2.5 N` 反冲削波 Bug | `backend/rust_core/src/controller.rs:895-899`<br>`backend/rust_core/src/ubet.rs:1282` | 修复 Python 端时必须同步修复 Rust 端，否则双端校验将失配 |
| **NEW-15** | **P3** | 暂停态开 `include_strips` 返回全零；`__init__` 重复构建 `_fast_actor`；`orjson` 多一次 UTF-8 往返；RC 首次特权估计走 PyTorch | `backend/api/server.py:349, 465, 512, 2359-2377, 2414, 2641, 2670` | 轻度冗余与状态不一致（暂停开启力矢量图层读到全零 strip） |

---

## 三、P0 级严重缺陷全集（共 11 项，全部基于 `f61249d` 复核确认）

### P0-01｜航点与 RTH 最小加加速度规划在巡航初速下时长指数爆炸，引发数百米飞失崩溃
- **状态**：`[仍存在]`
- **位置**：`backend/control/trajectory_planner.py:188-233, 685-693`、`backend/api/server.py:381-402`
- **根因**：`_wp_planner` 限速 `3.2 m/s`、`_rth_planner` 限速 `3.0 m/s`，但 `_clamp_initial_vel()` 允许初始水平速度高达 `4.5 m/s`。`MinimumJerkTrajectory.__init__` 在包含端点 `u = 0`（`v(0) = v0`）的 `u_grid = np.linspace(0, 1, 37)` 上检查峰值速度。由于端点初速与时长 `T` 无关，只要 `v0_h > 1.03 * v_max_h`，12 轮缩放循环中 `ratio >= 1.5` 恒成立，导致 `T` 膨胀 **`1.5^12 ≈ 130` 倍**（入口加速度超限时最高 `1.8^12 ≈ 1157` 倍）。五次多项式过冲达 `~0.16 * v0 * T`（数百米），直接触发 `dist_origin > 80 m` 越界坠机。
- **修复建议**：迭代放缩检验排除不可由 `T` 缩小的端点边界窗（或先插入一段按 `a_dec_max` 减速至 `v_max_h` 的制动段），并使 `_clamp_initial_vel` 与 `v_max_powered` 对齐或做约束松弛。

### P0-02｜T4（FreeEnvelope）重置误映射至 T3（Stall+Fault），初始化即注入大姿态失速与舵机故障
- **状态**：`[仍存在]`
- **位置**：`backend/api/server.py:754-759, 786-788`（对照 `backend/rl/env.py:424-437`）
- **根因**：注释写明 T4 应从 T0 悬停干净初始化，代码却误写为 `env_tid = min(3, self.task_id)`。`task_id == 4` 时映射为 `env_tid == 3`（`TASK_STALL_FAULT`），`env.reset()` 直接注入 `pitch = 35.5°`、`roll = 20.1°`、`vz = 3.2 m/s`、`turb_sigma = 0.45` 及 FR 故障预设；后续仅重设了 `pos[0]`，未恢复姿态与速度。
- **修复建议**：改为 `env_tid = 0 if self.task_id == 4 else self.task_id`。

### P0-03｜`orjson` 静默将 `NaN`/`Inf` 编为 `null` 且后端无发散拦截，导致前端 rAF 永久崩溃锁死
- **状态**：`[加剧 / 升级 P0]`（对应 NEW-01）
- **位置**：`backend/api/server.py:1982-2007, 2640-2644`、`frontend/src/ui/RightDock.ts:789-805`、`frontend/src/main.ts:499-534`
- **根因**：`_check_crash_and_battery()` 缺少 `~torch.isfinite(...)` 检测；`orjson.dumps` 将 `NaN/Inf` 转为合法 JSON `null`；前端解析通过后 `RightDock.ts:789` 对 `null` 调 `.toFixed()` 抛出未捕获 `TypeError`，中断 `animate()` 永久锁死 3D 与 HUD。
- **修复建议**：后端 `_check_crash_and_battery()` 立即增加全状态 `isfinite` 检测触发 `CRASHED` 并清洗输出；前端 `animate()` 增加错误边界且对遥测核心数值做 `Number.isFinite` 防御。

### P0-04｜Rust Release `panic = "abort"` 配未校验切片索引，非法参数可直接 `SIGABRT` 杀掉后端进程
- **状态**：`[新引入]`（对应 NEW-02）
- **位置**：`backend/rust_core/Cargo.toml:18`、`ubet.rs:296-384`、`controller.rs:249-299, 966-972`、`actor.rs:112-154`
- **修复建议**：将 `Cargo.toml` 改为 `panic = "unwind"`（PyO3 捕获转为 `PanicException`），并在三个 `::new` 构造函数中补齐全部切片长度与 `u_grid/f_grid >= 2` 校验，返回 `PyValueError`。

### P0-05｜胸节与全部 7 节腹部 `LatheGeometry` 绕序/法线翻转，机身呈“由内向外”掏空渲染
- **状态**：`[仍存在]`
- **位置**：`frontend/src/scene/DragonflyScene.ts:1009-1022, 1254-1263`
- **根因**：`thoraxProfile`（`y: +0.138 -> -0.114`）与 `segPts`（`y: 0 -> -segLen`）均为 `y` 递减，违反 Three.js `LatheGeometry` 要求 `dy > 0` 的正向法线与正面绕序规则。`mat.titanium`/`mat.carbon` 为默认 `FrontSide`，整个躯干外表面被背面剔除，仅渲染中空内壁且光照上下颠倒。
- **修复建议**：反转 `thoraxProfile` 与 `segPts` 数组顺序（`.reverse()`），保证 `y` 严格单调递增。

### P0-06｜100 Hz 推送 × 60 Hz rAF 覆盖合并致后端一次性 `ref_path` 丢包率升至 ~40%
- **状态**：`[加剧 / 升级 P0]`（对应 NEW-03）
- **位置**：`backend/api/server.py:2558-2560`、`frontend/src/main.ts:414-416, 528-532`、`frontend/src/scene/DragonflyScene.ts:2430`、`frontend/src/ui/ViewportHud.ts:616`
- **修复建议**：在 `ConsoleStore.ingestLiveFrame` 中持久化最新非空 `ref_path`（带递增版本号 `refPathVersion`），或在 `pendingFrame` 合并时显式保留已被覆盖帧的 `ref_path`。

### P0-07｜前端从未发送 `rc_heartbeat` 且失活前不回中：RC 下开帮助窗/进回放/切后台 0.65s 误触 Failsafe 迫降
- **状态**：`[仍存在]`
- **位置**：`frontend/src/main.ts:354, 403`、`frontend/src/ui/RCCockpit.ts:150, 454-461`、`backend/control/rc_protocol.py:147, 191-195`、`backend/api/server.py:1394-1395`
- **根因**：后端 Failsafe 超时 `0.65s` 短于浏览器后台 `1000ms` 节流；帮助窗/回放将 `rcCockpit.active` 置 `false` 时不发回中帧、不发心跳也不暂停仿真，导致满杆前冲 0.65s 后自动触发 Failsafe 迫降。
- **修复建议**：RC 失活前立刻发送回中帧；帮助窗/回放态按需保活或自动暂停；前端接入 `rc_heartbeat` 并将后台/弱网容忍阈值与后端看门狗协同（或前端 `visibilitychange` 切后台时自动提示/悬停保活）。

### P0-08｜RC 模式下 CH8 `kill` 与 `takeoff`/`emergency_kill` 前后端互相对抗死锁
- **状态**：`[仍存在]`
- **位置**：`backend/api/server.py:1066-1067, 1104-1109, 2057-2064`、`frontend/src/ui/RCCockpit.ts:171-179, 527-538`、`frontend/src/ui/LeftDock.ts:625-641`
- **根因**：RC+KILL 下点击 LeftDock `起飞`，后端自动解锁 `armed + TAKEOFF`，但 `RCCockpit.syncSwitchesFromTelemetry` 拒绝同步虚拟源，<=33 ms 后前端 `tick()` 发回旧 `arm_state: 'kill'` 立即中止起飞；`emergency_kill` 同理 33 ms 后被前端覆写回 `armed`。
- **修复建议**：触发 `takeoff` / `emergency_kill` 时前端同步更新 `rcCockpit.armState`，并在后端指令引起 `arm_state` 变更时通过版本号或状态边沿强制同步回 `RCCockpit`。

### P0-09｜RC 虚拟摇杆在失焦/弹窗/丢捕获时全舵锁死并永久封锁键盘与手柄；手柄空闲 1.5s 后油门突跳
- **状态**：`[仍存在]`
- **位置**：`frontend/src/ui/RCCockpit.ts:132-134, 290-335, 436-460, 504`
- **根因**：`onBlur` 与 `active=false` 未重置 `leftDragging`/`rightDragging` 与 `vRoll/vPitch/vYaw`；未监听 `lostpointercapture`；拖拽标志卡死为 `true` 后永久满足 `!leftDragging && !rightDragging == false` 封锁键盘/手柄；手柄回中 45 ticks（~1.49s）后切回历史残留 `vThrottle` 导致油门突跳；且双侧联动条件屏蔽“左手拖油门 + 右手 WASD”。
- **修复建议**：抽取 `resetVirtualDrag()` 并在 `blur`/`lostpointercapture`/`active=false` 调用且立即发回中帧；手柄退出时将 `vThrottle` 同步为当前手柄油门；拆分左右侧拖拽与键盘互斥判断。

### P0-10｜历史回放态实机控制未拦截；雷达在非航点模式（含 RC/风洞）单击直接强切航点模式
- **状态**：`[仍存在]`
- **位置**：`frontend/src/ui/HudOverlay.ts:96-106`、`frontend/src/main.ts:309-322, 441-460`、`frontend/src/ui/LeftDock.ts:511-965`、`frontend/src/ui/RightDock.ts:504-520`
- **根因**：回放态下 LeftDock/RightDock 控件及 `Space`/`.` 快捷键未检查 `store.isReplaying`，直接操控后台实时仿真；雷达点击未像 3D 地面点击那样按模式拦截，风洞/RC 中误点即发 `set_waypoint` 强切航点模式。
- **修复建议**：回放态统一锁定/禁用实机下发入口并让 `Space`/`.` 控制回放；雷达点击复用与 `scene3d.directWaypointClick` / `blockGroundClick` 一致的模式守卫。

### P0-11｜1280×720 / 1366×768 / 1440×900 主流分辨率下 TopBar、RC 面板、雷达与底栏多处重叠裁切
- **状态**：`[仍存在]`
- **位置**：`frontend/src/styles.css:94-106, 300-336, 1380-1389, 1538-1635, 1673-1799, 2092-2118, 2521-2534, 2611-2626`
- **根因**：`.topbar` 等分三列致左列溢出压盖模式切换栏；1281–1440px 下 RC 面板仍为 3 列宽 ~804px > 视口 716–790px 致右侧摇杆被裁切，纵向上与右上仪表盘重叠 20–68px（展开日志后重叠 >200px）；折行底栏（~76–84px）与 `bottom: 60px` 的 Toast 及 `bottom: 58px` 的 RC 恢复胶囊碰撞；`.vp-event-card` 压盖顶栏告警且无关闭按钮。

---

## 四、后端仿真引擎、控制规划与遥测服务全量问题（P1–P3）

### P1（高危）
- **B-P1-01｜RC Failsafe 触地撤防当帧反向拉高油门至 8.25 Hz**（`server.py:1796-1808, 2178-2203, 2232`）`[仍存在]`：触地置 `IDLE` 返回 `use_direct_stab=True`，随后 `compute_stabilize_rc_action` 的 `disarmed` 仅判 `arm_state == "kill"`，当帧以中位油门输出 8.25 Hz 引发接地弹跳；内循环 L2232 丢弃第 3 返回值 `use_direct_stab`。
- **B-P1-02｜`self.task_id` 与 `self.env.task_id` 状态脱节**（`server.py:754-759, 932-933, 961-963, 1189-1219`）`[仍存在]`：T1/T2 下切入 RC/航点无参 `reset()` 把 `env.task_id` 设为 `0`，切回 `auto` 不重同步，界面显示 8 字轨而底层原地悬停。
- **B-P1-03｜`compute_stabilize_rc_action` 偏航速率通道误用角度增益 `kp_yaw`（4.3× 过增益）**（`classical_controller.py:1094-1114` & `rust_core/src/controller.rs:883-899`）`[仍存在 / 双端复刻]`：角速度误差乘 `kp_yaw=32.0` 而非 `kd_yaw=7.5`，>1.09 rad/s 即进入 `±35 rad/s²` 饱和振荡；缺失扑翼陷波、角速率限幅、姿态保护屏障与大坡度偏航耦合衰减；0 Hz 油门到底仍按扑翼矩阵分配。
- **B-P1-04｜`emergency_kill` 空中直置 `IDLE` 绕过坠机检测、重解锁失能、且 Rust 拍频反弹**（`server.py:1104-1109, 1963-1964, 2067-2072`）`[加剧]`：自由落体砸地不触发 `CRASHED`；RC 拨回 `armed` 被 `IDLE` 锁死无法起飞；漏调 `_sync_fast_sim()` 致下帧 `f_act_hz` 反弹回 9.82 Hz（见 NEW-06）。
- **B-P1-05｜`RC`/`waypoint` 循环 `first_ctrl = True` 致非整除 10 倍速丢失 50%–75% 推进**（`server.py:2178-2235`）`[新引入]`：见 NEW-04。
- **B-P1-06｜`FastSimBridge.sync_from_py()` 中途触发清空 Rust 延迟/尾流/IMU 缓冲**（`fast_bridge.py:191-276, 335-384`、`server.py:2087-2110`）`[新引入]`：见 NEW-05。
- **B-P1-07｜`FastSimBridge` 外部修改检测盲区与 Tensor 替换失效**（`fast_bridge.py:191-199, 271-304`）`[新引入]`：见 NEW-07。
- **B-P1-08｜策略热切换、RC `alpha_rl` 篡改与 T3 故障跨模式残留**（`server.py:550-603, 1226-1235, 1361-1381, 2275-2279`）`[仍存在]`：
  - `rc_input` 未校验 `control_mode == "rc"`，SBUS/CRSF/PWM 无条件改全局 `alpha_rl`；
  - `set_params(alpha_rl=0.35)` 将 `_rc_last_virt_alpha` 改为 `0.35` 后，前端 30Hz 虚拟摇杆发来未变的 `alpha_switch=1.0` 时，`|1.0 - 0.35| > 1e-4` 成立，**立即把 `alpha_rl` 覆盖回 `1.0`**；
  - 无兼容权重启动后手动 `select_policy` 因 `alpha_rl == 0` 静默不生效；切回 `classical` 未清零 `alpha_rl`；Pure RL 下 `0 < alpha < 1` 实际 100% 运行但遥测仍报旧设定值；T3 自动故障不写 `self.fault_wing`，切模式后暗留坏舵机。
- **B-P1-09｜`SmoothSplineTrajectory` 闭合巡航强抬下限 0.70 m/s 且缺垂直加速度约束**（`trajectory_planner.py:462-534`）`[仍存在]`：急弯突破横向摩擦圆极限，高落差航点无爬升/下降加速度限幅。
- **B-P1-10｜WS 多连接无并发上限且 `send_text` 无超时**（`server.py:2624-2700`）`[仍存在]`：单连接已由 Rust 降至 `<0.8 ms`，但多开标签页各自独立实例化整套仿真与 100Hz 线程循环，无并发连接上限与发送超时，慢客户端或半开连接可挂起协程泄漏整套会话。
- **B-P1-11｜PyTorch 控制器单步 17 次冗余 `torch.searchsorted` 与 `ubet_sim.py` 500Hz 热路径分配**（`classical_controller.py:877-926`、`base_model.py:160-230`、`ubet_sim.py:595, 1246-1247, 1583, 1618`）`[在非 Rust/RL 训练路径仍存在]`：影响 2048-env RL 训练吞吐与无 Rust 扩展时的 fallback 性能。

### P2（中危）
- **B-P2-01｜100 Hz `substeps_base=5` 导致所有慢速档倍速失真**（`server.py:2039-2040`）`[加剧]`：见 NEW-11。
- **B-P2-02｜100 Hz `step_once` 退化为半控制周期与 `CH8 KILL`/模式切换 50% 概率延迟一帧**（`server.py:1530-1532, 2178-2222`）`[新引入]`：见 NEW-12。
- **B-P2-03｜生命周期状态机多处边界缺陷**（`server.py:1058-1118, 1650, 1703, 1715, 2142, 2167`）`[仍存在]`：起飞推进 `ep_time` 致 T1/T2 切入跳变 3–4m；`LANDING`/Failsafe 降落每步用 `y_now` 重置目标高度，遇上升气流会反向上飘；空中 `takeoff` 无保护且不清 `_low_batt_landing`；`TAKEOFF -> FLYING` `break` 丢步但扣减了 `gust_remaining_s`；UI RTH 落地进 `IDLE` 而 RC CH8 RTH 永久悬停。
- **B-P2-04｜RC 协议非法枚举静默切入 `GLIDE (0 Hz)` / `RTH` 及 CRSF 缺帧头校验**（`rc_protocol.py:126, 163-166`、`server.py:1387, 1390`）`[仍存在]`。
- **B-P2-05｜气动升力口径不一致、惯性反冲 ±2.5 N 硬削波直流偏置与风洞/待机 IMU 冻结**（`ubet_sim.py:1508-1521, 1668-1675`、`ubet.rs:1282-1289`、`server.py:1466-1467, 2502-2526`）`[削波与口径仍存在]`：`last_lift_total`（世界 Y）与 `last_lift_fore/hind`（机体 Y）无法相加对齐；削波破坏周期零均值；`trigger_stall` 滞后一帧且清零偏航。
- **B-P2-06｜航点删除索引错位、`set_fault` 越界屏蔽 T3 故障与非法消息静默吞错**（`server.py:1491-1504, 1580, 2655`）`[仍存在]`：删除 `idx < waypoint_idx` 未递减索引，删空未锁回当前位置；`wing_idx >= 4` 屏蔽 T3 自动故障；畸形参数仅 `DEBUG` 日志无错误回执。
- **B-P2-07｜CORS 全通配 `*` 且 WS 未校验 `Origin`**（`server.py:90-96, 2624`）`[仍存在]`：本机任意第三方网页可直连 `ws://127.0.0.1:8090/ws/sim` 批量起会话耗尽资源。
- **B-P2-08｜Classical 模式下仍每帧执行整套 GRU/TCN 推理 & CUDA Graph 缓存键缺失增益/dt**（`server.py:1945-1950`、`classical_controller.py:429, 706-745`）`[仍存在]`。
- **B-P2-09｜`start_console.ps1` 构建失败未中止、不检测源码变动重编、盲等 1.4s 打开浏览器**（`start_console.ps1:10-30`）`[仍存在]`。

### P3（低危）
- **B-P3-01**｜全局 `_POLICY_CATALOG_CACHE` / `_EXP_SUMMARY_CACHE` 无锁访问；`/api/config` 每次请求重算 80 步积分未缓存；`discover_policies` 对 `actor_obs_dim == 0` 误判兼容（`server.py:215-216, 291, 2579-2588`）。
- **B-P3-02**｜`reset_all_disturbances` 与 `reset_wind` 重复硬编码各任务默认风场，且 T4 误落入 T3 分支 `turb_sigma = 0.45`（`server.py:1280-1308`）。
- **B-P3-03**｜暂停态开启 `include_strips` 读到全零 strip；`__init__` 重复构建 `_fast_actor`；`orjson` 多一次 UTF-8 往返；RC 首次特权估计走 PyTorch（见 NEW-15）。
- **B-P3-04**｜`fast_bridge.py` 每帧 FFI 边界存在 Python `list[float]` 装箱开销；`read_compact_state()` 导出 4 个未消费字段（`out[45..48], out[79]`）。
- **B-P3-05**｜`server.py:40` 模块导入顶层调用 `torch.set_num_threads(1)` 污染全局进程（含 pytest 进程）；`trajectory_planner.py:195-200` 可向量化替代 6 个列表推导；2 航点闭合 `time_for_waypoint(1)` 指向合成中间点。

---

## 五、3D 渲染管线、视觉表现与音频引擎全量问题（P1–P3）

> （P0：`LatheGeometry` 胸节与 7 节腹部法线/绕序翻转见 **P0-05**）

### P1（高危）
- **V-P1-01｜姿态/翅翼/气动力矢量/翼尖涡/垂线帧间插值割裂**（`DragonflyScene.ts:1566, 1684, 2456-2470, 2502, 2574-2604, 2834-2840`）`[仍存在]`：`render()` 仅插值 `craftRoot`，而力矢量、翼尖涡起点、垂线、地效盘停在目标位姿（高速飞行浮空超前 0.1–0.2 m）；翅膀相位未插值，每包跳变呈现明显频闪。
- **V-P1-02｜`DragonflyScene.ts` 100 Hz 插值下限漏改 `0.014` 与 60 Hz 速度交替抖动**（`DragonflyScene.ts:2463, 2836`）`[新引入/加剧]`：见 NEW-09。
- **V-P1-03｜腹部偏航镜像反向**（`DragonflyScene.ts:1503` vs `ubet_sim.py:990-996`）`[仍存在]`：尾腹沿 `-Z` 延伸，`rotation.y = +abdY * w` 将尾端旋向 `-X`（右），与物理 `abd_act[:,1] > 0`（左偏尾舵产生左偏力矩）完全相反。
- **V-P1-04｜默认开启仪表盘时每帧分配 361 个短命数组 + `trailSamples.shift()`**（`DragonflyScene.ts:2419-2421, 2517-2525`、`main.ts:368`）`[仍存在]`：60 Hz 下每秒制造 ~21,660 个临时数组。
- **V-P1-05｜WebGL 上下文恢复后 PBR 金属材质永久变黑**（`DragonflyScene.ts:2236-2237, 2325-2333`）`[仍存在]`：`handleContextRestored` 未重建 PMREM `envRenderTarget`，未刷新纹理上传标志。
- **V-P1-06｜模型碎片化（~120 Mesh / ~96 阴影投射体，单帧 ~231–246 Draw Calls）且暂停/后台持续满帧空转**（`DragonflyScene.ts:990-1380, 1771, 2228-2229, 2826-2879`、`main.ts:499-544`）`[仍存在]`：包含 1.1–1.2 mm 远小于阴影纹素（5.37 mm）的微零件投射阴影；`document.hidden` 与暂停静止态均未跳过渲染与 2048 阴影图重绘。
- **V-P1-07｜音频引擎三项缺陷：WS 断连长鸣、异步 `resume()` 竞态吞掉开启音效、后台不 `suspend()`**（`SoundEngine.ts:15-21, 36-38, 63-70, 153-157`、`main.ts:374-377`）`[仍存在]`。

### P2（中危）
- **V-P2-01｜翅膀 32° 扑动面投影未同步弦向、羽化波形与 `ubet_sim.py` 分歧、着陆腿收拢反向**（`DragonflyScene.ts:1166-1194, 1491-1494, 1506-1515, 1547-1638`）`[仍存在]`：大扑角下产生翼面展向剪切；空速越大 6 条腿反而向前迎风伸出。
- **V-P2-02｜同帧双倍 CPU 重建轨迹/涡带缓冲 & 暂停绕轨风线扁平消失**（`DragonflyScene.ts:2546, 2595, 2619, 2864-2876`、`AirflowVisuals.ts:618-625`）`[仍存在]`：同一 rAF 内 `updateFromFrame` 与 `render`（位移 >0.05m 时）连续两次重建全部轨迹与 4 条涡带并连带重算非 billboard 的 `groundTrackGeo`；`refreshBillboards` 遗漏 56 条风线。
- **V-P2-03｜相机交互缺陷**（`DragonflyScene.ts:47-53, 2246, 2285-2287, 2681-2725, 2869`）`[仍存在]`：`chase` 线性插值 180° 掉头穿模；FPV 固定 `up=(0,1,0)` 大俯仰万向节 180° 翻转；前/侧/尾迹预设固定于世界系不随航向旋转；滚轮缩放直接打断自动尾随；`maxPolarAngle = 0.492π` 禁止仰视腹舱。
- **V-P2-04｜7 个自定义 `ShaderMaterial` 全部绕过 ACESFilmic ToneMapping、sRGB 编码与雾效**（`DragonflyScene.ts:1732, 1796, 1966, 2015`、`AirflowVisuals.ts:21, 185, 223`）`[仍存在]`：与 PBR 机体存在明显曝光与色彩空间割裂。
- **V-P2-05｜`AirflowVisuals.dispose()` 独立调用漏释放 8 Geometry / 16 Material / 1 CanvasTexture；`DragonflyScene.dispose()` 漏释放 ShadowMap 且重复释放 `envRenderTarget.texture`**（`AirflowVisuals.ts:805-826`、`DragonflyScene.ts:2881-2931`）`[仍存在，整场景销毁有遍历兜底]`。
- **V-P2-06｜每帧重复算静态常量、常色属性冗余上传、航点切换整组销毁重建与透明深度写入错误**（`DragonflyScene.ts:776, 1579-1626`、`AirflowVisuals.ts:307, 579-588, 754-802`）`[仍存在]`：每帧重算 144 次 `Math.pow` 与数百次展向弦长；224 顶点同色 `aColor` 每帧上传 2.7KB（应改单 uniform）；航点推进重建全部 Geometry/Material；透明航点与投影线未设 `depthWrite: false` 遮挡后方涡带/风线。
- **V-P2-07｜后端复位或瞬移时未清空 `trailSamples` 产生横贯全场拉丝直线；默认关 `include_strips` 致翼膜气动鼓包恒为 0**（`DragonflyScene.ts:1616, 2447-2450`）`[仍存在]`。
- **V-P2-08｜音频细节缺陷**（`SoundEngine.ts:53-54, 165-180, 219-229`、`main.ts:231-234`）`[仍存在]`：点击噪声缓冲短于增益包络导致高 Q 滤波器提前断连尾音咔哒；`dispose()` 直接 `stop()` 未淡出；退出回放恢复音效未检查 `IDLE`/`CRASHED`。

### P3（低危）
- **V-P3-01**｜80m 空域边界距 180×180 地板硬切边仅 10m；`keyLight.shadow.camera.far = 32` 致高度 >14.7m 阴影裁切消失；`shadowFloor` 缺 `polygonOffset` 存在远距 Z-fighting 风险（`DragonflyScene.ts:1775, 1894, 1899-1906`）。
- **V-P3-02**｜热气流视觉半径与高度硬编码，未同步遥测 `thermal_radius` / `thermal_updraft_mps`（`AirflowVisuals.ts:218, 238, 271, 591-616`）。
- **V-P3-03**｜翼面弹性弯曲仅沿机体 `+Y` 叠加，大扑角下略微畸变（`DragonflyScene.ts:1533, 1585`）。
- **V-P3-04**｜画布指针拖拽无 `pointercancel`/指针捕获，拖出画布释放后状态残留（`DragonflyScene.ts:2264-2336`）。
- **V-P3-05**｜`groundTrackLine` 注释为虚线实为实线；`quaternion.set` 缺防御性 `.normalize()`；`setReferencePath` 仅 3 点签名；`!simStepped` 仍更新 `lastFrameWallMs`；地面启动首帧镜头偏高。

---

## 六、前端架构、网络同步、状态管理与前后端契约全量问题

> （P0：100Hz rAF 丢弃 `ref_path` 见 **P0-06**；缺失 `rc_heartbeat` 致 0.65s Failsafe 见 **P0-07**；CH8 `kill` vs `takeoff` 死锁见 **P0-08**）

### P1（高危）
- **A-P1-01｜`ConsoleStore` 6000 帧 `shift()` 性能退化 4 倍 + 淘汰不重算 `recMaxLoad`**（`ConsoleStore.ts:53, 239-251`）`[加剧]`：见 NEW-10；窗口滚动后峰值翼载永久失真，浮点加减长期漂移。
- **A-P1-02｜RC 开关 `emitImmediate()` 覆盖键盘/手柄输入 + `HTMLInputElement` 焦点封锁 `WASD` 与快捷键**（`RCCockpit.ts:110-116, 240-254`、`main.ts:432-438`）`[仍存在]`：切开关/滑块瞬间把摇杆清零顿挫；拖动任意 `range` 或勾选 `checkbox` 后焦点滞留封锁 `WASD/Space/1-7`。
- **A-P1-03｜暂停/坠机态下 `RCCockpit` 30 Hz 发包击穿后端 4 Hz 空闲节流，切出 RC 存在 RTT 串扰**（`main.ts:125-137, 354`、`server.py:2654, 2682-2688`）`[仍存在]`。
- **A-P1-04｜WS 断线重连后前后端会话失步 + 缺少静默断流/僵死看门狗**（`SimClient.ts:58-100`、`ConsoleStore.ts:177-182`）`[仍存在]`：重连后后端建新 `t=0` 会话，前端未清录制/轨迹/示波器/告警，录制中重连把 `t=0` 拼到旧录制尾部破坏时间轴；后端僵死时顶栏永久停留在旧 `100Hz`。
- **A-P1-05｜HTTP 策略刷新竞态、启动双发、无超时与吞错**（`SimClient.ts:66-67, 219-222, 286-309`、`main.ts:561-563`）`[仍存在]`：`refreshPolicies` 并行发 WS 刷新与非强制 GET 读到旧缓存；启动与 `ws.onopen` 重复发两套 HTTP；无 `AbortController` 超时且 `fetchPolicies` 静默吞错。
- **A-P1-06｜`AlertEngine` 暂停/坠机态永久锁死旧告警、多处复位漏清且跨模式误鸣**（`AlertEngine.ts:67, 93, 127, 174-225`、`main.ts:289-296`）`[仍存在]`：暂停时 `dtSim === 0` 冻结 `accumMs` 使 `minHoldMs` 永不满足，排障后告警卡死；`t <= 0.5s` 复位及多处切模式漏清；风洞/待机仍触发 `ground_effect` 与 `stall` 蜂鸣。

### P2（中危）
- **A-P2-01｜帮助弹窗开启下快捷键泄漏（突破 RC `Space` 防误触锁）**（`main.ts:60, 440-479`）`[仍存在]`：`isRc` 含 `!store.helpOpen`，开帮助窗按 `Space` 反而暂停实时仿真。
- **A-P2-02｜前后端类型契约与参数边界多处漂移**（`types.ts:2, 5, 199-200, 255-287`、`LeftDock.ts:308-482`、`server.py:105-117, 2579-2608`）`[仍存在]`：
  - `PrimaryMode` 枚举命名分裂（前端 `autonomous/manual` vs 后端 `auto/wind_tunnel`）；
  - `types.ts` 新增 `stream_hz`/`rust_accel` 前端未消费；`ExperimentsSummary` 缺失 `ablation_matrix`/`ood_summary`/`flagship_selection` 且 `survival_ci95_pct`（数组）错标 `number`；
  - 前端未调用 `GET /api/config`，10+ 滑块上下限与后端硬编码不一致；
  - 回放态 `ConsoleStore.ts:227-229` 仍对实时帧跑 `alertEngine` 污染日志。
- **A-P2-03｜风洞滑块 50–100 Hz 步进量化导致 `dom.ts:118` 每帧恒判脏**（`dom.ts:115-122`、`LeftDock.ts:345-360`、`server.py:129-131`）`[仍存在]`：预设值 `71.3 / 5.5 / 19.7 / 12.5 / -1.2` 不是 HTML `step` 整数倍，6 个滑块每帧持续无效写 DOM。
- **A-P2-04｜`ws.send` 无 `try/catch` 与 `bufferedAmount` 背压上限；`dom.ts:97-106` 双击复位误绑到回放进度条 `#lab-replay-sl`**（`SimClient.ts:119-132`、`RightDock.ts:459`）`[仍存在]`。
- **A-P2-05｜`ws.onmessage` 100 Hz 热路径全量解析与对象分配压力翻倍**（`SimClient.ts:87, 99`、`ConsoleStore.ts:217-276`）`[加剧]`。

### P3（低危）
- **A-P3-01**｜`vite.config.ts` 缺少 `preview.proxy`（`npm run preview` 全 404/WS 失败）且 `/ws` 缺 `changeOrigin: true`；`tsconfig.json` 关闭 `noUnusedLocals`/`noUnusedParameters` 隐藏死代码；`package.json` 缺少 `typecheck`/`lint`/`test` 脚本；`index.html:11` 外链 Google Fonts 离线阻塞。
- **A-P3-02**｜`AlertEngine` 缺翼根过载（`>85%`）、低电量百分比（`<15%`）、电机过温告警；`dtSim >= 2.0` 直接丢弃增量而非钳位；`window.resize` 无 rAF 节流；`fmtSigned(-0.001, 1)` 输出 `"-0.0"`；`sensor_noise` 上下行字段路径不对称。

### 前后端通信契约核对汇总

| 端点 / 消息类型 | 前端位置 | 后端位置 | 核查结论 |
|---|---|---|---|
| `GET /api/policies` | `SimClient.ts:288` | `server.py:2591` | 刷新竞态、启动双发、错误静默吞掉 |
| `GET /api/experiments/summary` | `SimClient.ts:299` | `server.py:2596` | TS 缺失 3 顶层键 + `survival_ci95_pct` 类型失配 |
| `GET /api/health`, `/api/config` | 未调用 | `server.py:2566, 2579` | 前端未消费，致滑块边界硬编码漂移 |
| `WS SimFrame`（服务端推送） | `SimClient.ts:87`, `types.ts:194-245` | `server.py:2430-2562` | 字段名整体一致（含 `stream_hz`/`rust_accel`）；`orjson` 遇 `NaN` 编为 `null` 致崩溃；100Hz 下 `ref_path` 约 40% 丢包 |
| `WS rc_input` / `rc_heartbeat` | `RCCockpit.ts:242, 527`（无心跳） | `server.py:1356-1396` | 缺 `rc_heartbeat` 致误触 Failsafe；CH8 `kill` 与 `takeoff` 死锁；`_rc_last_virt_alpha` 逻辑漏洞；暂停态 30Hz 击穿 4Hz 节流 |
| `WS set_waypoint` / `set_params` | `SimClient.ts:134-284` | `server.py:1120-1490` | 生产代码一致；但后端测试 `test_api.py:67-71, 86` 传了服务端不识别的 `action`/`waypoints`/`set_params.task_id` |

---

## 七、前端 UI/UX、交互逻辑、视觉表达与 DOM/Canvas/CSS 性能全量问题

> （P0：RC 摇杆失焦锁死见 **P0-09**；回放态未拦截与非航点模式雷达误触见 **P0-10**；1280/1366/1440 布局重叠见 **P0-11**）

### P1（高危）
- **U-P1-01｜`Scopes.ts` 暂停态被心跳帧冲刷成直线 + `maxLen=280` 与 `replaySlice=140` 脱节致回放右半 50% 空白**（`Scopes.ts:25, 137-144, 169-206, 264`、`ConsoleStore.ts:192`）`[加剧]`：暂停后 4 Hz 心跳（RC 下 30 Hz）持续写入重复样本拉平波形，且暂停时仍每帧 `clearRect` 重绘。
- **U-P1-02｜12 处大面积 `backdrop-filter: blur()` 叠加 60fps WebGL + 宽高过渡动画引起 Canvas 连环重建与摇杆行程永久错位**（`styles.css:307, 1290-2532`、`HudOverlay.ts:56-63`、`ViewportHud.ts:610-612`、`RCCockpit.ts:226-238`）`[仍存在]`：高不透明浮层（0.90–0.96）几乎无磨砂收益却迫使 GPU 每帧回读模糊；`.inst-card` 160ms 过渡连环重建 Canvas ~10 次；`.gimbal-well` 160ms 过渡致第 1 帧 rAF 读取的 `cachedMaxTravel` 错误；`.workspace` 网格动画与 210ms 延迟 `scene3d.resize()` 致画布拉伸跳变。
- **U-P1-03｜`LeftDock` 60 Hz 热路径执行 6–7 次未缓存 `querySelectorAll` 与 `style.width` 重排**（`LeftDock.ts:969-1254`、`RightDock.ts:682, 766, 901`、`ViewportHud.ts:689-721`）`[仍存在]`：折叠状态下 L969 仍在每帧扫 DOM；评测进度条 `style.width` + `transition: width` 触发连续重排；`RightDock` 每帧无脏检查写 `style.left` 与 `transform`，实验页高频 `innerHTML` 重建 Ghost 表（且 `% 10` 在 100Hz 下漏刷）。
- **U-P1-04｜控件回写打架、离线/失败“假成功”Toast 覆盖真实报错与策略下拉框不回滚**（`LeftDock.ts:512-528, 642-647, 829-928, 1073-1077, 1323`、`RightDock.ts:515-520, 865`）`[仍存在]`：7 个 Checkbox 无乐观锁保护高 RTT 闪烁；离线点击阵风/失速/故障/恢复标称/无限电时本地绿色 Toast 覆盖 `SimClient` 报错；策略切换离线不回滚、在线不等确认报成功；风洞 `#wt-dphi` 拖动整数 vs 回显小数跳变；异步刷新/重试无 loading 防连点。
- **U-P1-05｜快捷键说明与实际绑定多处冲突**（`main.ts:59-74, 441-478`、`RCCockpit.ts:476-484`、`HudOverlay.ts:104`）`[仍存在]`：帮助窗声称“Shift+点击雷达设点”，实际不按 Shift 任意模式直接设点、`Shift` 是追加巡航点；仅绑 `ShiftLeft` 右 Shift 无效；`/` 未 `preventDefault()` 冲突 Firefox 快速查找；RC 下屏蔽 `L/H/I/[/]/.` 但按钮 tooltip 未提示。
- **U-P1-06｜关键安全状态视觉盲区与误导表达**（`TopBar.ts:171-180`、`ViewportHud.ts:693-708, 756-769`、`RightDock.ts:808-816, 863-883`、`LeftDock.ts:1101-1105`、`styles.css:2616-2617`）`[仍存在]`：
  - 断连无视口级强告警，仅左上 10px 药丸微变；
  - 策略安全回退（`alpha_override_reason`）藏在 10.5px 暗黄小字且 `<=1320px` 隐藏顶部 `.alpha-pill`；
  - 默认关 `include_strips` 时 `strips` 为空，全局 `stall_ratio > 0.25` 触发 `RightDock.ts:814-815` 把**四翼同时标红失速**；
  - 无限电量文字写 `∞ (100%)` 但进度条与红黄警示仍按历史低电量渲染且下方显示有限续航；
  - `叶尖弹性弯曲 前 / 后`（`RightDock.ts:883`）仅读 `FL[0]` 与 `HL[2]`，完全丢失右侧双翼 `FR[1]`/`HR[3]`；
  - 非 RC 模式无 UI 急停入口（`emergency_kill` 未接按钮）；`ViewportHud` RC 安全提示条漏检 `failsafe` 与 `rth`。

### P2（中危）
- **U-P2-01｜`HudOverlay` Canvas 每帧 6–7 次 `measureText`、悬停同步读布局与 ~100 FPS 双倍重绘**（`HudOverlay.ts:65-140, 379-426, 690`）`[仍存在]`：悬停/点击独立 rAF 与主循环叠加双倍绘制雷达，且隐藏仪表盘后未取消 `clickPing` rAF。
- **U-P2-02｜`RightDock.ts` 实验面板未转义本地 JSON 拼接 `innerHTML`（本地二次 XSS 风险）**（`RightDock.ts:703-715, 747`）`[校准为 P2]`：补齐 `escHtml()` 即可消除。
- **U-P2-03｜`LogDrawer` 同步读写 `scrollHeight` 触发回流 & 筛选态超 400 条淘汰与底层数组不同步**（`LogDrawer.ts:169-185, 203-248`）`[校准后仍存在]`。
- **U-P2-04｜多处数据与边界矛盾**（`LeftDock.ts:298, 309, 716-722, 1127-1129, 1167`、`ViewportHud.ts:752, 776`、`RightDock.ts:615-658`）`[仍存在]`：CH6 权重高亮区间两处不统一（`<0.03/[0.35,0.65]/>0.97` vs `<0.25/[0.25,0.75]/>0.75`）；航点 Y 约束三处各异（`[0.8,6.0]` / `[0.6,8.0]` / `[0.6,8.5]`）且清空输入框静默贴地 `0.6m`；评测时长 RTT 竞态回弹；复位风场不重置阵风滑块；清空录制后完成卡残留失效“查看回放”按钮。
- **U-P2-05｜信息重复、精度/单位/术语不统一与示波器刻度缺失**（`LeftDock.ts:37, 241, 256, 399`、`ViewportHud.ts:47, 811`、`Scopes.ts:232-235, 323, 426-476`、`HudOverlay.ts:683`）`[仍存在]`：`stabilize` 3 种译名、`reset_air` 2 种译名；UVLM 图缺 X/Y 刻度与单位；升力/残差越界饱和无提示；雷达未标 `+X` 方向（实际朝左）。
- **U-P2-06｜可访问性薄弱、事件清理遗漏与缺异常隔离**（`styles.css:54`、`RCCockpit.ts:162-169`、`HudOverlay.ts:215, 357`、`RightDock.ts:772-781`、`LeftDock.ts:1111`）`[仍存在]`：全局 `user-select: none` 无法复制数值；缺 `role="tablist/dialog"` 与 `aria-live`；航点行键盘不可达；`RCCockpit.dispose()` 漏解绑摇杆 5 类指针事件；切入 RC 首帧示波器 `0×0` 空白；`roundRect` 无降级且 `lineCap` 泄漏状态。

### P3（低危）
- **U-P3-01**｜CSS 死变量（`--bg-btn-hover`）、死样式（`.chip-meta`, `.bar-div`）、未定义状态类（`.status-pill.connecting`, `.batt-pill.idle`, `.log-drawer.open`, `.inline-meter`, `.ghost-panel`, `.exp-box`）、6 处 `transition: all`、`box-shadow` 过渡动画、以及 `.dock-edge-btn (z:9) > .rc-cockpit (z:8)` 层叠倒挂（`styles.css`）。
- **U-P3-02**｜离线回退系统字体时，`Scopes.ts` 按固定比例/像素预留的图例和通道标签易紧贴或截断。

---

## 八、全仓测试套件质量审计（无效测试与覆盖盲区）

当前全仓共 7 个 pytest 文件、**50 个测试**（`backend/tests/` 6 个文件 44 个测试 + 根目录 `tests/test_trajectory_planner.py` 6 个测试），**前端（17 个 TS 文件、~11,000 行）自动化测试为 0**。

### 8.1 虚假通过 / 空操作（NO-OP）测试（CRITICAL — 必须重写）

| 编号 | 文件与函数 | 精确行号 | 无效原因与掩盖的真实风险 |
|---|---|---|---|
| **T-CRIT-01** | `backend/tests/test_api.py`<br>`test_session_safety_and_edge_cases` (#2 & #1b) | `:63, 65-75` | 发送 `{"type": "set_waypoint", "action": "replace_all", "waypoints": [...]}` 与 `"action": "goto"`；但 `server.py:1403-1416` **根本不识别 `action` 和 `waypoints`**，只读 `pos`/`append`。消息被静默忽略，重复航点去重与异常处理**一行未跑**；L63 传 NaN 后零断言 |
| **T-CRIT-02** | `backend/tests/test_api.py`<br>`test_session_safety_and_edge_cases` (#4) | `:85-91` | 发送 `{"type": "set_params", "primary_mode": "auto", "task_id": 4}`；但 `set_params` **从不处理 `task_id`**，会话全程停在 T0 静态悬停，`math.dist` 恒为 `0.0 < 0.25`。且仅在第 1 步（`t=0.02s`）变速，即使切进 T4 也检不出旧瞬移 Bug |
| **T-CRIT-03** | `backend/tests/test_rc_and_environment.py`<br>`test_console_v3_abort_hold_waypoint_takeoff_and_disturbance_reset` (#1) | `:388-394` | 宣称测“未变化的虚拟摇杆心跳不覆盖 `alpha_rl=0.35`”，L392 却传了已同步值 `"alpha_switch": 0.35`（而非原本 `1.0`）。**直接掩盖了线上真 Bug**：`server.py:1230, 1379` 收到旧 `1.0` 心跳时真的会把 `0.35` 覆盖回 `1.0` |
| **T-CRIT-04** | `backend/tests/test_api.py:33-45`<br>`backend/tests/test_rc_and_environment.py:79-99, 162-169` | 同左 | 3 处 WS 集成测试下发控制/风场/故障/风洞/畸形包后，仅断言每帧恒存在的常量（`weight_N > 1.5`、`"sensors" in f1`、`"telemetry" in f2`、`len(balance_force_N) == 3`），且与异步推送存在收包竞态；后端即使丢弃全部指令或接收协程崩溃仍可 PASS |

### 8.2 弱断言、静默跳过、自测公式与测错分支（HIGH）
1. **T-HIGH-01｜`f61249d` 弱化定时断言掩盖 100 Hz 慢速档失真**（`backend/tests/test_rc_and_environment.py:132`）：将原本 `abs(t - 0.016) < 1e-4` 放宽为 `t < 0.020`，恰好掩盖 `0.25x` 实际跑 `0.20x` 与 `0.5x` 实际跑 `0.40x` 的倍速失真。
2. **T-HIGH-02｜`test_rust_parity.py` 条件静默跳过核心校验**（`backend/tests/test_rust_parity.py:24, 136-148`）：无编译扩展时整文件 skip；`if gru_entry is not None:` 在无本地 checkpoint 时静默跳过 `RustGruActor` 等价性验证却报 PASS（应构造随机权重确定性测试）。
3. **T-HIGH-03｜CPU 下静默跳过 CUDA Graph 回归断言**（`backend/tests/test_model_base.py:375-400`）：`if dev == "cuda":` 包裹全部核心回归断言，无 GPU 时不 `pytest.skip` 直接 PASS，仅剩 3 条 shape 断言。
4. **T-HIGH-04｜悬停误差容忍度高达 3.5 m（基线 12 倍）且阵风未完即停**（`backend/tests/test_physics_and_control.py:87-100`）：真实基线 `0.12–0.27 m`，`t=2.5s` 停止而阵风持续至 `3.6s`。
5. **T-HIGH-05｜RL 消融与 PPO 训练测试空洞断言**（`backend/tests/test_rl_pipeline.py:11-52, 89-93`）：仅断言 `len(history) == 1/2`；不查 loss/reward 有限性、不查梯度更新、不查 `symmetric_critic` 与 `no_history_actor` 实际语义；`total_updates=2 < 10` 未覆盖评估选优路径。
6. **T-HIGH-06｜抄写 25 行 `ubet_sim.py` 源码公式“自己测自己”**（`backend/tests/test_physics_and_control.py:279-320`）：照抄 BEM 内部公式与魔数，不能发现公式本身错误且极脆。
7. **T-HIGH-07｜重点单测已关闭的旧分配路径，生产默认路径 0 单测**（`backend/tests/test_model_base.py:189-203, 309-324`）：生产默认 `yaw_abd_only = True`（`classical_controller.py:175`）走 `_solve_spd2`/`_solve_spd3` 与 `pass-2` 饱和重分配，但测试只单测了 `_solve_spd4` 和不会调用的 `_cap_yaw_demand`；`test_integrators_reset_per_env_and_follow_alpha`（`:214-230`）未测“非零积分切到 `alpha=1` 后按 `t_relax` 衰减”。
8. **T-HIGH-08｜多处永真/极宽断言**（`test_api.py:24-30, 61`、`test_rc_and_environment.py:195-202, 258-267, 298-301`、`test_physics_and_control.py:51-53, 276`、`test_model_base.py:184`）：`"classical" in policies` / `len >= 1` 硬编码永真；`int` 列表 `isfinite` 恒真；起落架倒扣仅检 `isfinite` 未防穿地/爆炸；俯仰力矩容忍 50% 相对误差。

### 8.3 目录分裂、强外部依赖与零覆盖盲区（MEDIUM）
- **主回归脚本漏跑目录**：`experiments/reproduce_all.ps1:22` 与 `README.md:54, 124` 仍写过时数字并只跑 `pytest backend/tests -v`，**完全遗漏根目录 `tests/test_trajectory_planner.py` 的 6 个测试**；`experiments/run_base_acceptance.py` 门禁失败时退出码仍为 `0` 且 docstring 与代码门槛不一致。
- **外部文件强依赖 & 无种子 Flaky**：`tests/test_trajectory_planner.py:144-163` 未断言 `policy_loaded is True`（无权重时静默降级纯经典通过）且 400 步 Dryden 湍流未固定 `torch.manual_seed`；`test_rc_and_environment.py` 全部闭环测试未设 seed；`server.py` 模块导入设 `torch.set_num_threads(1)` 与全局缓存跨测试无清理。
- **高危零覆盖清单**：
  - **后端 & Rust**：`select_policy` 跨 `history_len`（1/8/20）与 `pure_rl`/TCN/MLP 热切换；全部 10 种 `alpha_override_reason`；`rth`/`emergency_kill`/`recover_crash`/`land` 完整状态机；`rc_heartbeat` 与 0.65s Failsafe 超时；`crsf_hex`、`compute_stabilize_rc_action` 全分支；`FastSimBridge` 中途外部修改同步（风洞/换电/停机）；非 1.0x 倍速 RC/航点推进；`NaN` 序列化防崩；多 WS 并发隔离；`ppo.py` 评估选优/续训/KL/RMS；`uvlm.py` 与 `bench_sysid.py`。
  - **前端（100% 空白）**：`AlertEngine`、`ConsoleStore`（环形缓冲/回放/Ghost）、`SimClient`（重连/竞态/节流）、`RCCockpit`（死区/斜坡/失焦/手柄/开关同步）、`HudOverlay`、`Scopes`、`DragonflyScene`、`package.json` 缺 `typecheck`/`lint`/`test` 门禁。

---

## 九、按投入产出比排序的修复路线图建议

### 第一阶段：P0 止血（安全、崩溃、控机死锁与几何错误）
1. **规划与任务重置**：修复 `trajectory_planner.py` 端点初速 `T` 指数爆炸（P0-01）；修复 `server.py:758` T4 重置 `env_tid = 0 if self.task_id == 4 else self.task_id`（P0-02）。
2. **发散防崩与 Rust 进程安全**：`server.py` 增全状态 `isfinite` 拦截 + `main.ts` `animate()` 加 `try/catch` 与空值防御（P0-03）；`Cargo.toml` 改 `panic = "unwind"` + Rust 构造函数补全长校验（P0-04）。
3. **3D 机身法线**：反转 `DragonflyScene.ts` 胸节与 7 节腹部 `LatheGeometry` 轮廓点序（P0-05）。
4. **100 Hz 丢包止血**：`ConsoleStore.ingestLiveFrame` 持久化最新 `ref_path` 并带版本号，彻底消除 rAF 覆盖丢包（P0-06）。
5. **RC 操控安全闭环**：接入 `rc_heartbeat` + 失活前回中（P0-07）；双向同步 CH8 `kill`/`takeoff`/`emergency_kill`（P0-08）；修复 `RCCockpit` 失焦/`lostpointercapture` 拖杆锁死与手柄 1.5s 油门跳变（P0-09）；封堵回放态实机控制与非航点模式雷达点击（P0-10）。

### 第二阶段：100 Hz & Rust 桥接修复 + 核心体验与性能提质（P1）
1. **后端 & Rust 同步**：修 `first_ctrl = (self._ctrl_sub_idx == 0)`（NEW-04）；`FastSimBridge` 补全 `sync_to_py` 内部缓冲或拆分轻量状态同步接口并修复 `set_tethered_state` 与 `emergency_kill` 同步（NEW-05/06/07）；双端同步修复 `kp_yaw -> kd_yaw`（B-P1-03）；修 Failsafe 接地 8.25 Hz 回弹、`task_id` 脱节、`_rc_last_virt_alpha` 覆盖与 T3 故障残留（B-P1-01/02/08）；为 WS 增并发上限与发送超时（B-P1-10）。
2. **100 Hz 前端协同**：对齐 `ConsoleStore.replaySlice` 到 `280` 与 `stream_hz` 时长（NEW-08）；把 `recordedFrames` 改为 O(1) 环形缓冲消除 60 万次/秒 `shift()`（NEW-10）；修 `DragonflyScene.ts:2836` 插值下限 `0.008` 与时间步平滑（NEW-09）；修 `Scopes.ts` 暂停冲刷与 `AlertEngine` 暂停锁死（U-P1-01, A-P1-06）。
3. **3D/UI 帧率与外观**：修复腹部偏航反向、姿态/矢量/翅翼统一插值、`getLiveTrailPoints` 缓冲复用、上下文恢复重建 PMREM、WS 断连音频静音、移除高不透明浮层 12 处 `backdrop-filter`、缓存 `LeftDock` DOM 查询、修复 1280/1366/1440 布局重叠、补齐默认无 strips 时的单翼失速数据与安全视觉层级（V-P1-01~07, P0-11, U-P1-02~06）。

### 第三阶段：测试体系重建与门禁收口
1. 立即重写 `test_api.py` 与 `test_rc_and_environment.py` 中 4 组虚假通过测试，恢复 L132 精确倍速断言，将 `tests/test_trajectory_planner.py` 纳入 `reproduce_all.ps1` 并修 `run_base_acceptance.py` 失败退出码。
2. 补齐 `test_rust_parity.py` 随机权重 GRU 确定性测试及风洞/换电/停机/非 1.0x 倍速同步回归测试；补齐 `server.py` 状态机、策略热切换与 10 种 `alpha_override_reason` 测试。
3. 为前端纯逻辑模块（`AlertEngine`、`ConsoleStore`、`SimClient`、`RCCockpit`）引入 Vitest 单元测试并在 `package.json` 增加 `typecheck`/`test` 门禁。
