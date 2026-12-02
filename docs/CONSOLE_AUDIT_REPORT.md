# ODONATA-M200 控制台全栈问题清单

- **代码基准**：`HEAD = ebdf304`（`ebdf304de97c4f9fb5de3f604afde8334dc1fa31`）
- **核查范围**：后端仿真引擎、控制与轨迹规划、Rust PyO3 B=1 内核与桥接层、WebSocket/HTTP 遥测服务、3D 渲染与音频管线、前端架构/UI/UX 与样式、全仓 13 个前后端测试文件及构建/启动脚本
- **说明**：本文档仅列出当前代码库中**实际存在的问题**，所有文件路径、行号与行为描述均经源码实证核对。

---

## 问题总览

| 模块 | P0（严重/进程与页面级阻断） | P1（高危/核心功能与性能缺陷） | P2（中危/边界与体验问题） | P3（低危/维护与细节） |
|---|---:|---:|---:|---:|
| 一、后端仿真、控制与遥测服务 | 3 | 7 | 7 | 4 |
| 二、3D 渲染管线与音频引擎 | 0 | 5 | 6 | 4 |
| 三、前端架构、网络同步与 UI/UX | 0 | 3 | 6 | 3 |
| 四、测试套件与验证门禁 | 8（无效/假通过测试） | 7（弱断言/失真测试） | 3（门禁与高危盲区） | — |

---

## 一、后端仿真、控制与遥测服务

### P0（严重）

#### B-P0-01｜`ws_sim` 在同步 `threading.Lock` 作用域内执行 `await websocket.close(...)`，可永久死锁事件循环
- **位置**：`backend/api/server.py:135, 2916-2920, 3013-3014`
- **代码事实**：`_WS_LOCK` 为非重入 `threading.Lock`。当 `_ACTIVE_WS_COUNT >= MAX_WS_SESSIONS` 时，协程持有 `_WS_LOCK` 并在锁内挂起于 `await websocket.close(code=1013, reason=...)`。若挂起期间事件循环调度到其他连接的建立（`:2916`）或断开清理（`:3013`），同一事件循环线程再次申请 `_WS_LOCK` 会直接永久自死锁。此外，在 `websocket.accept()` 之前调用 `close(code=1013)` 在 uvicorn 下会退化为 HTTP 403，客户端收不到自定义状态码。
- **修复方向**：在 `with _WS_LOCK:` 内仅检查计数并设置布尔标志，释放锁后再执行 `await websocket.close(...)`。

#### B-P0-02｜事件循环直跑 Rust `_tick_session()` 与线程池策略加载争抢同一把 `threading.Lock`，冻结整个后端进程
- **位置**：`backend/api/server.py:358, 591-593, 678, 690, 1354-1359, 2926-2956, 2973-2976`、`backend/fast_bridge.py:660`
- **代码事实**：
  1. `_receiver` 将 `select_policy` / `refresh_policies` 提交到 `asyncio.to_thread(_apply_msg, msg)`，但 `_apply_msg` 全程持有 `threading.Lock`（`:2929-2931`）并执行磁盘扫描、`torch.load` 与权重转换（数十至数百 ms）。与此同时，`ws_sim` 在事件循环线程直接同步调用 `_tick_session()`（`:2973-2974`），该函数同步申请同一把 `lock`（`:2934`）。任一连接触发策略切换/刷新时，主事件循环线程会在 10 ms 内阻塞在 `with lock:` 上，冻结整个服务器的所有其他 WebSocket 与 HTTP 请求。
  2. `_receiver` 对 `set_params` 直接在事件循环同步调用 `_apply_msg`（`:2954-2955`），当切换至 `residual_rl`/`rc`/`waypoint` 且尚未加载权重时，会在事件循环内同步触发 `_refresh_policy_catalog(auto_select=True)` 执行 `torch.load`（`:1354-1359`）。
  3. 加载 TCN/MLP 等非 GRU 策略时（`build_rust_gru_actor` 返回 `None`），因 `session._fast_sim is not None`，`_tick_session()` 会在事件循环主线程同步执行 PyTorch 前向推理。
- **修复方向**：将 `torch.load`/磁盘扫描移出 `lock`（先在后台线程加载构造对象，再短时间持锁原子替换指针）；非 GRU 策略或慢操作走独立工作线程执行。

#### B-P0-03｜`NaN/Inf` 发散防护与 `orjson` 清洗不完整，发散后第 2 帧心跳输出 JSON `null` 击溃前端
- **位置**：`backend/api/server.py:2117-2140, 2584-2586, 2833-2835`、`backend/fast_bridge.py:232-262, 423-484`、`backend/rust_core/src/ubet.rs:725-760`
- **代码事实**：
  1. `_check_crash_and_battery()` 仅检查 5 个状态张量、仅重置 6 个张量（`pos/vel/quat/omega/f_act/last_body_accel`），未清理 `imu_*`、`last_lift_*`、`last_force_body`、`last_root_bending_nm`、`batt_*`、`last_cmd`、`last_res_action`、`_last_est_priv` 与 `strips`，且在清洗前即生成 `self.benchmark_result`。
  2. `_payload_needs_sanitize` 在第 1 帧清洗后立即置 `False`（`:2835`）。250 ms 后发送 `CRASHED` 心跳帧时 `do_phys_step=False`，不再进入 `_check_crash_and_battery` 也不再调用 `_sanitize_payload_numbers`，残留 `NaN` 经 `orjson.dumps` 静默序列化为 JSON `null`。
  3. `patch_dynamic_state` 未同步 `last_body_accel` 与遥测字段到 Rust；当 `include_strips=True` 时，第 2 帧执行 `sync_to_py(include_strips=True)`（`:2586`）会把 Rust 内残留的 `NaN` 反向覆写回 Python 张量。
  4. 系留风洞气动溢出（位姿固定有限）或损坏策略输出 `NaN` 会完全绕过发散检测。
- **修复方向**：发散时同时对 Rust/Python 执行完整遥测与缓冲清零；在 `flight_phase == "CRASHED"` 期间保持 `_payload_needs_sanitize` 生效或直接将最终输出做无条件有限值守护；扩展 `NaN` 检查至气动力、功率与策略输出。

---

### P1（高危）

#### B-P1-01｜`emergency_kill` 高空砸地绕过坠机检测、落地后 RC 重解锁锁死、空中重解锁漏锁存位姿
- **位置**：`backend/api/server.py:1223-1231, 1525-1526, 2007-2012, 2261-2267, 2314-2348`、`backend/aero/ubet_sim.py:1027-1031, 1615-1617`、`backend/rust_core/src/ubet.rs:1449-1454`
- **代码事实**：
  1. **高速砸地误判安全落地**：物理子步内 `pos[1] < 0.10` 时硬地板钳位会将 `vel[1]` 直接清零。从 `2.5 m` 坠落触地速度约 `-6.8 m/s`，穿过 `[0.10, 0.13]` 仅需 ~2.2 子步（4.4 ms），一个 5/10 子步帧结束返回 Python 时 `pos[1] == 0.10, vel[1] == 0.0`。`server.py:2330-2331` 见 `pos[1] <= 0.17 and abs(vel[1]) < 0.45` 直接置 `flight_phase = "IDLE"`，随后的坠机检查因 `IDLE` 提前返回（且 `vel[1]` 已为 `0` 不满足 `< -2.4`）。
  2. **接地后 RC 拨回 `armed` 被 `IDLE` 锁死**：`server.py:1525-1526` 仅清 `emergency_killed = False` 不退出 `IDLE`，后续帧被 `is_lc_active` 永久锁死在 `GROUND_IDLE` 0 Hz；若在非 RC 模式触发急停后切入 RC，因 `prev_arm` 本就是 `"armed"`，无法触发解锁。
  3. **空中重解锁猛冲旧悬停点**：`emergency_kill`（`:1223-1225`）改了 `rc.pwm[7]` 未同步 `_rc_prev_arm = "kill"`，空中拨回 `armed` 时跳过 `_latch_rc_hold()`（`:2007-2012`），机身猛冲回急停前的旧位置。
- **修复方向**：在物理子步内记录触地瞬时冲击速度（如 `last_impact_vy`）供坠机判断；`emergency_kill` 同步置 `_rc_prev_arm = "kill"`；落地后按起飞/复飞流程明确解锁条件并支持 `kill -> rth` 清理 `emergency_killed`。

#### B-P1-02｜RC Failsafe 在非控制边界帧触地漏清 `_ctrl_sub_idx`，继续用旧满油门推 10 ms
- **位置**：`backend/api/server.py:1531-1535, 1950-1962, 2392-2427`
- **代码事实**：100 Hz 推流下 50% 帧以 `_ctrl_sub_idx == 5` 启动。若 Failsafe 在该帧触地，`:1950-1962` 置 `flight_phase = "IDLE"`、`sim.f_act[0] = 0.0` 并返回 `use_direct_stab = True`，但未将 `self._ctrl_sub_idx` 清零；随后 `:2400` 因 `_ctrl_sub_idx != 0` 跳过重算 `disarmed=True`，继续拿上一控制周期的非零拍频指令跑完剩余 5 子步（10 ms）。`trigger_failsafe`（`:1531-1535`）同样未清 `_ctrl_sub_idx`。
- **修复方向**：Failsafe 触地分支与 `trigger_failsafe` 触发时立即将 `self._ctrl_sub_idx = 0`。

#### B-P1-03｜策略权限上报、T3 自动故障清理与 RC CH6/硬件链路存在 4 处状态失配
- **位置**：`backend/api/server.py:565-573, 1340-1372, 1463-1677, 1744-1775, 2067-2080`、`frontend/src/ui/RCCockpit.ts:167, 552-664`
- **代码事实**：
  1. **Pure RL 虚报 `alpha_rl`**：`base_mode == "pure_rl"` 且 `eff_alpha > 1e-6` 时强制 `env.alpha_rl = 1.0` 运行纯 RL（`:2067-2080`），但 `_effective_alpha_and_reason()`（`:1744-1775`）未处理 `pure_rl`，导致遥测与评测报告虚报滑块设定值（如 `0.50`）。
  2. **T3 自动故障向航点/风洞泄漏**：`_clear_t3_auto_fault_if_needed()` 仅在 `set_params` 切模式时调用（`:1340, 1342`），通过 `set_manual_preset`、`set_waypoint`、`set_patrol`、`goto_waypoint` 离开 T3 时均未调用，坏舵机残留。
  3. **CH6 同档无响应 / 首包吞变更**：进入 RC 置 `_rc_last_virt_alpha = None`，首次包仅记基线；全局滑块或 `select_policy("classical")` 改完 `alpha_rl` 后，点击 CH6 原值档因与 `_rc_last_virt_alpha` 差值 `<= 1e-4` 被静默丢弃。
  4. **30 Hz 虚拟包覆盖硬件 SBUS/CRSF**：前端 `RCCockpit` 每 33 ms 发 `source: "virtual"` 调用 `update_from_normalized`（`:1511-1521`），持续覆写硬件 SBUS/CRSF 的 `pwm`、`source` 与 `last_rx_time`。
- **修复方向**：`_effective_alpha_and_reason()` 对 `pure_rl` 返回 `1.0`；在所有离场命令统一调用 `_clear_t3_auto_fault_if_needed()`；仅在实际硬件无活跃信号时接受虚拟 `rc_input`，并区分显式按钮点击事件与周期心跳。

#### B-P1-04｜`SmoothSplineTrajectory` 开链路径缺少竖向加速度约束，且三维曲率限速未区分竖向极限
- **位置**：`backend/control/trajectory_planner.py:476, 536-557`
- **代码事实**：`closed=True` 分支已加 `a_vert_cap`，但开链 `closed=False` 分支（`:536-557`）完全缺少竖向爬升/下降加速度约束，且保留 `max(0.25, a_tan_avail)` 在满侧向加速度时突破摩擦圆；`:476` 对三维曲率一律使用 `a_horiz_max = 2.6` 而非 `a_climb_max`/`a_descent_max`（`1.5`/`1.0`）。
- **修复方向**：在 `closed=False` 前后向扫描同步加入 `a_vert_cap` 并移除 `0.25` 下限硬抬，曲率限速按水平/竖向分量分别约束。

#### B-P1-05｜双端 `compute_stabilize_rc_action` 均缺失扑翼频率陷波滤波
- **位置**：`backend/control/classical_controller.py:1048-1144`、`backend/rust_core/src/controller.rs:865-1016`
- **代码事实**：Python 与 Rust 版本的增稳直控均将未经陷波滤波的原始欧拉角速率直接送入微分项，扑翼 12–16.5 Hz 机身振动会直接穿透至姿态舵面指令。
- **修复方向**：在双端 `compute_stabilize_rc_action` 复用现有 `filter_rates` 陷波状态。

#### B-P1-06｜`FastSimBridge` 状态同步覆盖不全（漏输出张量指针、`last_body_accel`、`last_on_ground` 与 3 个电池场）
- **位置**：`backend/fast_bridge.py:193-230, 355-365, 423-476`、`backend/rust_core/src/ubet.rs:725-760`
- **代码事实**：`_capture_tensor_ptrs()` 仅监控 16 个输入/状态张量，漏掉 `last_body_accel`/`last_lift_*`/`last_strip_*`/`last_force_body`/`batt_voltage_v`；`patch_dynamic_state` 漏掉 `last_body_accel` 与 `last_on_ground`；`_capture_py_snap()` 漏掉 `batt_current_a`/`elec_power_w`/`endurance_min`。
- **修复方向**：补齐 `patch_dynamic_state` 漏项并统一在检测到任意核心张量重绑或 `reset` 时完整刷新视图指针。

#### B-P1-07｜PyTorch 控制器单步 17 次冗余 `torch.searchsorted` 与 `ubet_sim.py` 500 Hz 热路径重复分配
- **位置**：`backend/control/classical_controller.py:877-926`、`backend/control/base_model.py:160-230`、`backend/aero/ubet_sim.py:595, 1246-1247, 1583, 1618`
- **代码事实**：PyTorch 路径（2048-env RL 训练与无 Rust 扩展时的控制台回退）对同一 `(u_s, f_flap)` 单步执行 17 次重复二分查找与插值；`ubet_sim.py` 每 2 ms 子步分配新 `torch.randn_like`（未复用 `_noise_buf`，`turb_sigma == 0` 也计算）并重复计算 `k_servo`、`mass_eff`、`inertia_eff`。
- **修复方向**：在 `base_model.py` 缓存单步 `(u_idx, u_t)` 分段结果供批量查表复用；`ubet_sim.py` 复用 `_noise_buf` 并按 `turb_sigma > 0` 门控。

---

### P2（中危）

#### B-P2-01｜`time_scale`/`slow_mo` 未做值变更判断即清零 `_substep_accum`，高频同值消息可饿死慢动作步进
- **位置**：`backend/api/server.py:1265-1270`
- **代码事实**：`slow_mo` 与 `time_scale` 未像 `stream_hz`（`:1262`）那样校验新旧值不等，每次收到消息均重置 `self._substep_accum = 0.0`。在 `0.05x`/`0.1x` 下，高频携带相同 `time_scale` 的 `set_params` 会使累加器永远达不到 `1.0`。

#### B-P2-02｜`timeBeginPeriod(1)` 未检返回值、暂停期持续持有 1 ms 系统时钟、推流循环存在 2.5 ms 忙等
- **位置**：`backend/api/server.py:62-63, 2969, 2988-2993`
- **代码事实**：未检查 WinMM `timeBeginPeriod(1) == 0` 返回值；`_high_res_timer_scope()` 覆盖整个连接生命周期，暂停进入 4 Hz 心跳时仍强占 1 ms 全局系统时钟；每 10 ms 周期末尾 `while ... await asyncio.sleep(0)` 忙等最多 2.5 ms 持续耗用 CPU。

#### B-P2-03｜升力遥测口径不一致、惯性反冲 `±2.5 N` 硬削波引入直流偏置、`trigger_stall` 滞后一帧且清零偏航
- **位置**：`backend/aero/ubet_sim.py:1510-1512, 1670-1672`、`backend/rust_core/src/ubet.rs:1346, 1533-1535`、`backend/api/server.py:1666`
- **代码事实**：`last_lift_total`（世界系 Y 含机身/尾翼/反冲）与 `last_lift_fore/hind`（机体系 Y）口径不一致无法相加对齐；非对称惯性反冲被硬截断在 `±2.5 N` 破坏单周期零均值引入虚假 DC 升力偏置；`trigger_stall` 修改速度后未置 `_sensed_fresh = False` 也未同步 `u_fwd_filt` 且强行归零偏航角。

#### B-P2-04｜Classical 模式仍每帧执行整套策略推理；CUDA Graph 缓存键缺失增益与 `control_dt`
- **位置**：`backend/api/server.py:2096-2100, 2634-2642`、`backend/control/classical_controller.py:429`
- **代码事实**：策略已加载但 `eff_alpha <= 1e-6` 时仍 50 Hz 全量运行 `_act_policy_with_est(obs_a)`；`_compute_action_compiled_fast` 缓存键未纳入增益张量与 `control_dt`，调用 `_sync_gain_tensors()` 后已编译图仍引用旧张量。

#### B-P2-05｜生命周期状态机边界缺陷（空中 `takeoff`、从 `manual` 起飞、`TAKEOFF` 退出扣阵风、RC CH8 RTH 行为分歧）
- **位置**：`backend/api/server.py:1137-1156, 1935-1951, 2200, 2314-2316`
- **代码事实**：空中调用 `takeoff` 无前置状态拦截（高空被强拉向 `2.0 m`）且未清 `_low_batt_landing`；从 `manual` 直接 `takeoff` 漏同步 `env.task_id`；`TAKEOFF -> FLYING` 中途 `break` 丢弃当帧剩余物理子步但已扣减 `gust_remaining_s`；RC CH8 `rth` 到家后永久悬停，与 UI RTH 自动转 `LANDING -> IDLE` 不一致。

#### B-P2-06｜WS 畸形消息静默吞错无回执；Origin 白名单不支持局域网环境变量配置
- **位置**：`backend/api/server.py:97-110, 2911-2914, 2956-2957`
- **代码事实**：非法 WS 命令仅记 `logger.debug` 不返回错误提示；`_LOCAL_ORIGIN_RE` 硬编码仅放行 `localhost`/`127.0.0.1`/`[::1]` 且未设 `re.IGNORECASE`，部署到局域网主机（`--host 0.0.0.0`）时无环境变量放行口。

#### B-P2-07｜`start_console.ps1` 构建过时检测漏文件
- **位置**：`start_console.ps1:20`
- **代码事实**：仅扫描 `frontend/src` mtime 判断是否重编，修改 `frontend/index.html`、`package.json`、`vite.config.ts` 或 `backend/rust_core/src` 时不会触发重建。

---

### P3（低危）
- **B-P3-01**：`backend/rust_core/src/actor.rs:117` 与 `controller.rs:254` 的 `usize` 尺寸乘法未用 `checked_mul`；`controller.rs` 未校验 `u_grid/f_grid` 严格递增及 `control_dt/mass/inertia/kd_*` 非零；`ubet.rs:615-667` `sync_state_from_py` 对过短缓冲静默忽略而非抛 `PyValueError`。
- **B-P3-02**：`backend/fast_bridge.py` 每帧 FFI 边界仍存在临时 Python `list[float]` 装箱开销。
- **B-P3-03**：`backend/api/server.py:2939` 对 `orjson.dumps` 结果 `.decode("utf-8")` 后由 ASGI 再次 `.encode("utf-8")` 发送文本帧，多一次 UTF-8 拷贝。
- **B-P3-04**：`backend/control/trajectory_planner.py:190-241` 在 `v0_h = 4.5 m/s, dp = 0` 极限返折下仍会扩至 `T ≈ 12.7 s`（过冲约 11 m，在安全界内但偏保守）。

---

## 二、3D 渲染管线与音频引擎

### P1（高危）

#### V-P1-01｜翼尖涡起点与气动力矢量滞后 1 个渲染帧且不跟随子帧插值
- **位置**：`frontend/src/scene/DragonflyScene.ts:2770-2806, 2954-2983, 3228-3265`
- **代码事实**：`updateFromFrame()` 插值分支为避免双重蒙皮不再即时调用 `rig.updateFromFrame`，导致执行到 `flow.updateWingVectors`（`:2954-2961`）和 `flow.updateVortexRibbons`（`:2975-2983`）时，`rig.craftRoot.quaternion`、`rig.wingVectorOrigins`、`rig.wingTipWorlds` 全部停留在上一渲染帧的旧值；而随后 `render()`（`:3228-3265`）插值推进完机身与翅膀后，并未重新同步力矢量和翼尖涡头节点，导致力矢量与翼尖涡整体滞后可见机体 1 帧。此外，`plumbLine`/`floorFootprint`/`geDisk` 的缩放与显隐也只在 `updateFromFrame` 按旧位姿更新。
- **修复方向**：在 `render()` 完成插值位姿与 `rig.updateKinematics(this.curKin)` 后，统一使用当前插值后的 `wingVectorOrigins`、`wingTipWorlds` 与 `craftRoot.quaternion` 更新力矢量与涡带头节点。

#### V-P1-02｜高倍速或合帧丢包时 `unwrapAngleNear` 引起曲柄与翅膀视觉反向倒转
- **位置**：`frontend/src/scene/DragonflyScene.ts:61-67, 2791-2792`
- **代码事实**：后端扑翼相位 `psi_f` 单调正向递增（`ubet_sim.py:761, 1265`），而 `unwrapAngleNear` 将两帧相位差折叠到 `[-π, π]`。在 `time_scale = 2.0` 或 60 Hz 屏合帧（`Δt_sim = 0.02–0.04 s`）且扑频 `>= 13 Hz` 时，单步真实相位增量 `Δψ = 2π f Δt_sim > π`，会被错误折叠成负增量 `Δψ - 2π`，导致视觉反向倒拍。
- **修复方向**：结合 `f_act_hz` 与 `Δt_sim` 做单向正向解缠（仅当 `f_act_hz > 0.1` 且非倒放时将相位差归一化至 `[0, 2π)` 或匹配 `2π f Δt_sim` 最近周期）。

#### V-P1-03｜悬停慢速绕机旋转时轨迹丝带广告牌冻结侧扁
- **位置**：`frontend/src/scene/DragonflyScene.ts:2896-2897, 2999-3000, 3298`
- **代码事实**：`updateFromFrame` 仅在相机位移平方 `> 0.0025`（约 5 cm）时重建轨迹丝带广告牌，但无论是否触发重建，`:2999-3000` 每帧都无条件执行 `this.billboardsFreshThisFrame = true; this.lastBillboardCamPos.copy(this.camera.position);`。当机体悬停且用户以 `< 5 cm/帧` 平滑绕轨旋转时，累计位移每帧被归零永远跨不过阈值，且 `render()`（`:3298`）因 `billboardsFreshThisFrame === true` 跳过刷新，轨迹丝带不再面向相机而侧扁变细。
- **修复方向**：仅在实际执行丝带/风线广告牌重建后才更新 `lastBillboardCamPos` 与 `billboardsFreshThisFrame`。

#### V-P1-04｜按需阴影更新在暂停态漏置脏致阴影定格；暂停静止态 3D 仍 60 FPS 全量空转
- **位置**：`frontend/src/scene/DragonflyScene.ts:2368-2370, 2827-2830, 3220-3311`、`frontend/src/main.ts:623-664`
- **代码事实**：
  1. 非插值分支仅在 `simStepped || didReset || isReplay` 时将 `shadowNeedsUpdate = true`（`:2827-2830`）。在**暂停态执行 `trigger_stall`**（原地改变姿态、`frame.t` 不变）或**暂停态退出历史回放且位移 `<= 1.25 m`** 时，机体姿态/位置变化而地面阴影定格在旧位置。
  2. `main.ts` rAF 循环每帧无条件调用 `scene3d.render()`，`DragonflyScene.ts:3220` 仅检查 `contextLost || document.hidden`，仿真暂停且相机未移动时仍以 60 FPS 全量渲染场景与 PBR 翅膜。
- **修复方向**：对位姿/四元数/翅膀相位变化做轻量脏比对驱动 `shadowNeedsUpdate`；在暂停且相机/动画/控件无变化时跳过 `renderer.render()`。

#### V-P1-05｜60 Hz 屏幕叠加 100 Hz 推送仍存在 3:2 速度交替抖动
- **位置**：`frontend/src/main.ts:522-524, 660-663`、`frontend/src/scene/DragonflyScene.ts:2802-2804, 3229-3230`
- **代码事实**：60 Hz 屏（16.67 ms）通过单槽 `pendingFrame` 覆写消费 100 Hz（10 ms）流时，每帧物理步长按 `10 ms / 20 ms / 20 ms`（3:2）交替；且同一次 rAF 内先执行 `updateFromFrame`（`poseElapsedS = 0`）再立刻执行 `render()`（`poseElapsedS += 16.67 ms`），使 `alpha = Math.min(1, 16.67 / 16.67) ≈ 1.0` 直接打满目标帧，导致 60 Hz 屏下瞬时运动速度呈 0.6× / 1.2× 交替抖动。
- **修复方向**：引入短缓冲（15–20 ms）按仿真时间戳 `frame.t` 线性/样条重采样渲染，将渲染时钟与网络到达抖动解耦。

---

### P2（中危）

#### V-P2-01｜8 个自定义 `ShaderMaterial` 均绕过 ACESFilmic ToneMapping、sRGB 输出编码与雾效
- **位置**：`frontend/src/scene/DragonflyScene.ts:1941-1969, 2005-2102, 2181-2201, 2230-2257`、`frontend/src/scene/AirflowVisuals.ts:20-93, 242-294`
- **代码事实**：全部片元着色器均直接输出 `gl_FragColor`，未包含 `#include <tonemapping_fragment>`、`#include <colorspace_fragment>` 与 `#include <fog_fragment>`，与开启 `ACESFilmicToneMapping (exposure=1.18)` + `FogExp2` 的 PBR 机体存在曝光与色彩空间割裂。

#### V-P2-02｜翅膀 32° 扑动面弦向投影缺失、羽化波形与物理端分歧、`CurvedSparMesh` 每帧重复算 144 次 `Math.pow`
- **位置**：`frontend/src/scene/DragonflyScene.ts:936, 1684, 1748-1753, 1801-1804`
- **代码事实**：展向轴乘了 `COS_CANT`/`SIN_CANT`，弦向展开未按 32° 倾斜基投影产生剪切；羽化波形仍为半波正弦与指数 `cruiseW`（与 `ubet_sim.py:1310, 1354-1371` 的高斯过渡 + Berman-Wang `tanh` 不一致）；`CurvedSparMesh.updateFromSpine` 每帧重复调用 `Math.pow(t, 0.82)` 144 次。

#### V-P2-03｜相机系统：`chase` 180° 线性穿模、FPV 万向节翻转、滚轮缩放冲突与仰视限制
- **位置**：`frontend/src/scene/DragonflyScene.ts:2499, 2538-2545, 2610, 3067-3102, 3294`
- **代码事实**：`chase` 对 `camera.position` 做笛卡尔线性 `lerp`，180° 掉头会直线穿过机身；FPV 固定 `camera.up = (0, 1, 0)`，大俯仰/翻滚时触发 180° 滚转跳变；`chase` 模式下自定义 `wheel` 修改 `chaseDist` 与 `OrbitControls` 内置 `wheel` 同时触发造成拉扯回弹；`maxPolarAngle = 0.492π` 禁止从下方仰视腹舱。

#### V-P2-04｜默认关闭 `include_strips` 导致翼膜气动鼓包效果恒为 0
- **位置**：`frontend/src/state/ConsoleStore.ts:126, 129`、`frontend/src/net/SimClient.ts:93`、`frontend/src/scene/DragonflyScene.ts:1769, 1789-1790`
- **代码事实**：默认视图不开启力矢量/压力云图，`include_strips=false` 使 `strips` 为空数组，`fyVal` 恒为 `0`，翼膜气动鼓包变形 `billowScale` 在默认体验下完全不生效。

#### V-P2-05｜音频退出回放未检查 `IDLE`/`CRASHED`；`dispose()` 瞬时归零非淡出
- **位置**：`frontend/src/main.ts:247-250`、`frontend/src/audio/SoundEngine.ts:250-256`
- **代码事实**：`onReplayExit` 仅传 `live.running` 给 `sound.updateWingbeat`，未像 `:430` 那样排除 `IDLE` 与 `CRASHED`；`SoundEngine.dispose()` 同 tick `setValueAtTime(0)` 后立即 `stop()/close()`，未做短斜坡淡出。

#### V-P2-06｜`refreshBillboards` 附带重传非 billboard 的 `groundTrackGeo`；静态合批未释放原几何体
- **位置**：`frontend/src/scene/AirflowVisuals.ts:443-446, 768-779, 901, 919`、`frontend/src/scene/DragonflyScene.ts:119-131, 1569-1591, 2602`
- **代码事实**：相机微动刷新 billboard 时连带重算上传地面投影线；`batchStaticMeshes` 移除旧 Mesh 后未对其原 `geometry` 显式 `dispose()`，且前 6 节腹部各零件材质互异使合批循环空转；`handleContextRestored` 未设 `shadowForceImmediate = true` 且未显式标脏 `thermalPartTex`。

---

### P3（低危）
- **V-P3-01**：180×180 地板距 80 m 空域边界仅 10 m 易露硬切边（`DragonflyScene.ts:1956`）。
- **V-P3-02**：翼面弹性弯曲仅沿机体 `+Y` 叠加，大扑角下方向略有畸变（`DragonflyScene.ts:1599, 1649-1652`）。
- **V-P3-03**：画布指针拖拽无指针捕获或 `window` 级 `pointerup` 兜底（`DragonflyScene.ts:2538-2615`）。
- **V-P3-04**：`groundTrackLine` 实为实线与注释不符（`AirflowVisuals.ts:365`）；`quaternion.set` 缺防御性 `.normalize()`（`DragonflyScene.ts:1507`）；`setReferencePath` 仅 3 点签名（`:2473-2476`）；`!simStepped` 仍刷新 `lastFrameWallMs`（`:2594`）；地面待命启动首帧镜头偏高（`:2316, 2614`）。

---

## 三、前端架构、网络同步与 UI/UX

### P1（高危）

#### F-P1-01｜暂停瞬间约 50% 概率丢弃最后一次示波器重绘，暂停态调参也被吞掉
- **位置**：`frontend/src/ui/Scopes.ts:132-145, 293-298`、`frontend/src/ui/RightDock.ts:800-806`、`frontend/src/main.ts:435, 453-468`
- **代码事实**：运行态隔帧 `drawScopes === false` 时，`RightDock` 调用 `scopes.pushSampleOnly(f)` 更新 `lastPushedSimT = f.t` 但不重绘画布。若随后进入暂停，暂停首帧 `f.running === false` 且 `f.t === lastPushedSimT`，触发 `Scopes.ts:296` 早退（`!simAdvanced && !visChanged && ... && !frame.running`），导致最后 1 个样本及暂停时刻的残差柱、RC PWM 条、UVLM 游标永远停在上一绘制帧，与右侧数值脱节；暂停期间改 `alpha_rl` 或 RC 通道同理不会重绘示波器。
- **修复方向**：在 `Scopes` 中维护 `pendingDraw: boolean`（`pushSampleOnly` 置 `true`，实际 `drawVisible` 后置 `false`），并在 `!frame.running` 跳过条件中纳入 `&& !this.pendingDraw` 与非时间驱动的示波器（残差/RC/UVLM）签名变更检测。

#### F-P1-02｜`main.ts` 的 `|| !f.running` 导致整个暂停期间击穿 30 Hz / 20 Hz 节流，反而以 60 FPS 全速重绘
- **位置**：`frontend/src/main.ts:434-446`
- **代码事实**：`uiStateSig`（`:434`）已包含 `f.running ? 1 : 0`，但 `:435` 额外叠加了 `|| !f.running || store.isReplaying`，使整个暂停与回放播放期间每帧 `forceImmediate === true`。因 `HudOverlay.ts` 无暂停跳过守卫且 `doDom` 全量放行，暂停态下地平仪+雷达 Canvas 与全部面板 DOM 反而比运行态快 2–3 倍。
- **修复方向**：去掉 `|| !f.running`，仅依靠 `uiStateSig !== lastUiStateSig` 捕获运行↔暂停的状态边沿；回放态仅在拖动/步进帧索引变化时置 `forceImmediate`。

#### F-P1-03｜`SimClient.refreshPolicies()` 存在 WS/HTTP 并发读旧缓存竞态；`rehydrateDeltaFrame` 缺非对象保护
- **位置**：`frontend/src/net/SimClient.ts:136-142, 157-166, 300-303`、`backend/api/server.py:1419-1420, 2873-2875`
- **代码事实**：
  1. `refreshPolicies()` 发完 WS `refresh_policies` 后立即并行 `GET /api/policies`，而后端 HTTP 路由调用 `discover_policies(force_refresh=False)`，HTTP 往往先于 WS 后台线程完成而返回旧缓存。
  2. `ws.onmessage` 仅 `try/catch` 了 `JSON.parse`，未包裹 `rehydrateDeltaFrame(raw)`，且 `rehydrateDeltaFrame` 未校验 `raw && typeof raw === 'object'`，收到 JSON `null` 或非对象时抛未捕获 `TypeError`；同时 `:161` 就地修改了 `raw.session`。
- **修复方向**：后端 `/api/policies` 支持 `?refresh=1` 参数（传 `force_refresh=True`），前端 `refreshPolicies()` 直接请求带参 REST 接口；在 `rehydrateDeltaFrame` 入口做对象校验并纳入 `try/catch`。

---

### P2（中危）

#### F-P2-01｜`uiStateSig` 漏掉 `f.session` 引用变更与多项状态，点击按钮出现最高 ~48 ms UI 延迟
- **位置**：`frontend/src/main.ts:434-441`
- **代码事实**：`SimClient` 已保证冷字段不变时复用同一 `f.session` 引用，但 `uiStateSig` 仅包含 `waypoint_idx`/`waypoints.length`，漏掉了 `f.session` 引用变化（覆盖巡航开关、单点航点、故障、风场、质量/气动倍率、无限电量、风洞预设）、告警 ID 集合（仅拼 `length`，同帧替换告警时漏刷）、`f.run_mode`、`f.alpha_rl`、`f.rc.alpha_switch`、`f.physics.*` 与 `f.sensors.noise_on`，导致操作对应控件后最高延迟 ~48 ms 才更新按钮高亮与联动读数。

#### F-P2-02｜4 处 2D Canvas / 面板切换空白或漏刷新缺陷
- **位置**：`frontend/src/main.ts:376-382, 510-521`、`frontend/src/ui/ViewportHud.ts:602-607`、`frontend/src/ui/Scopes.ts:300-307, 365`
- **代码事实**：
  1. 折叠侧栏/切换专注模式后，210 ms 延迟回调调用 `vpHud.overlay.resize()` 清空画布但未随后调用 `draw()`，暂停或离线态下 PFD 与雷达变空白；
  2. 展开仪表盘首帧 `overlay.draw(f)` 未传 `liveTrail`，暂停/离线态雷达缺历史轨迹；
  3. 点击顶栏电池胶囊等程序化切换 `rightTab` 时，`ev === 'ui'` 未触发 `rightDock.syncFrame()`，暂停态滞后 250 ms、离线态永不更新；
  4. `Scopes.ts:300-307` 零尺寸兜底调用 `resize()` 时未重置 `lastUvlmDPhi`，若 `dphiRounded` 未变则 UVLM 画布保持空白。

#### F-P2-03｜键盘事件守卫拦截全部 `HTMLInputElement`，操作滑块/复选框后焦点滞留封锁 `WASD` 与快捷键
- **位置**：`frontend/src/main.ts:542-548`、`frontend/src/ui/RCCockpit.ts:126-132`
- **代码事实**：`e.target instanceof HTMLInputElement` 未区分 `text`/`number`/`search` 与 `range`/`checkbox`，拖动任意滑块或勾选开关后焦点留在控件上，导致 RC 飞控 `WASD/QE/RF` 与全局快捷键全部失效，方向键变为误拖滑块。

#### F-P2-04｜自主模式单击雷达无需 `Shift` 即劫持切入航点模式；回放态未还原历史 `ref_path`
- **位置**：`frontend/src/main.ts:418, 421-426`、`frontend/src/ui/HudOverlay.ts:101-111`、`frontend/src/scene/DragonflyScene.ts:2737-2739`
- **代码事实**：自主模式（`residual_rl`/`classical`）开启了 `allowRadarClick = true`，但 `HudOverlay` 单击即发 `set_waypoint` 切走模式，与 3D 地面需按 `Shift` 及帮助说明（`main.ts:65`）矛盾；回放帧不回溯历史 `ref_path`，且退出回放时若 `refPathVersion` 未变会永久停留在回放旧参考线。

#### F-P2-05｜`HudOverlay` 每帧 6–7 次 `measureText` 未缓存；离屏缓存缺 WebFont 就绪与跨屏 DPR 失效
- **位置**：`frontend/src/ui/HudOverlay.ts:181-185, 320-350, 497-544, 789`、`frontend/src/ui/Scopes.ts:171, 183, 222`
- **代码事实**：等宽字体读数胶囊每次绘制仍调 6–7 次 `ctx.measureText`；`HudOverlay` 与 `Scopes` 的离屏静态图未监听 `document.fonts.ready`，首帧早于字体加载完成时会固化回退字体；跨高分屏拖动窗口且 CSS 尺寸未变时 `dpr` 不更新；雷达 `N +Z`/`+X` 标签移入底图后易被航迹遮挡。

#### F-P2-06｜前端未消费 `GET /api/config`，10+ 滑块边界硬编码与后端分离维护
- **位置**：`frontend/src/ui/LeftDock.ts:308-482`、`backend/api/server.py:2860-2870`
- **代码事实**：后端已暴露权威边界配置 `/api/config`，前端仍硬编码多组滑块上下限（风速、湍流、俯仰/滚转、质量/气动倍率、航点范围等），与后端区间不完全一致。

---

### P3（低危）
- **F-P3-01**：`frontend/tsconfig.json:14-15` 关闭 `noUnusedLocals` 与 `noUnusedParameters`，未覆盖 `vite.config.ts`。
- **F-P3-02**：`frontend/index.html:11` 外链 Google Fonts，离线/内网环境阻塞超时并导致字体回退。
- **F-P3-03**：`HudOverlay.dispose()`（`:166-177`）未置空离屏 canvas 引用；`HudOverlay.ts:642` 在 `liveTrailFlat.count < 2` 时会落入 `else if (this.livePts.length >= 2)` 兜底；`SimClient.onclose`/`dispose` 未清空 `lastSession` 引用；`ConsoleStore.ts:298-299` 长时间满环增量加减 `recErrSum`/`recPowerSum` 存在极微弱浮点漂移；`RCCockpit.ts:563-576` 在暂停/坠机态以 5 Hz 发 `rc_heartbeat` 略高于后端 4 Hz 空闲节奏。

---

## 四、测试套件与验证门禁问题（无效测试与高危盲区）

全仓共 13 个测试文件（后端 7 个 pytest 文件 56 用例 + 前端 6 个 Vitest 文件 17 用例）。按“撤销对应生产逻辑，测试是否必然失败”核查，发现 **8 处 CRITICAL 级无效/假通过测试** 与 **7 组 HIGH 级弱测试**。

### 4.1 CRITICAL 级无效 / 假通过测试（8 处）

| 编号 | 文件与位置 | 测试名称 | 无效机理（实证） |
|---|---|---|---|
| **T-C01** | `backend/tests/test_api.py:108-130` | `test_session_safety_and_edge_cases` (#4 T4 变速无瞬移) | 前序 #3（`:108, 111`）将共享 `sess` 切到 `primary_mode="rc"` + `arm_state="kill"`，`reset(task_id=4)` 不改 `control_mode` 也不重置 `rc.pwm[7]`。`:126-130` 全程运行在 `rc + kill` 下，**T4 `free_env` 逻辑一行未执行**；且 100 Hz 下两帧未跨 10 子步控制边界。 |
| **T-C02** | `backend/tests/test_rc_and_environment.py:503-517` | `test_console_v3_...` (#6 Failsafe 触地 0 Hz) | 循环到 `f_fs["flight_phase"] == "IDLE"` 跳出后，**只断言了次帧 `f_fs_after["cmd_total"][0] == 0.0`（`:517`），未断言触地当帧 `f_fs["cmd_total"][0] == 0.0`**。8.25 Hz 回弹发生在触地当帧，次帧本就为 0 Hz——撤销保护逻辑后测试仍 100% PASS。 |
| **T-C03** | `backend/tests/test_api.py:169-179` | `test_session_safety_and_edge_cases` (#8 `orjson` NaN 清洗) | `:178` 断言 `b"NaN" not in raw`，但 `orjson.dumps` 永远把 `NaN` 编成 JSON `null` 绝不会输出 `b"NaN"`（永真断言）；`:179` 只检了手动重置的 `pos/vel/quat`，未检 `telemetry`/`sensors`/`structural` 是否含 `null`——删掉 `_sanitize_payload_numbers` 仍 PASS。 |
| **T-C04** | `backend/tests/test_rust_parity.py:195-214` | `test_rust_fast_bridge_midflight_mutations_and_rebind` (#1/#2) | 从未推进并校验 Rust 内部 `delay_ptr`/`wake_ptr`/`imu_*` 未回滚，且 #2 只改了 `pos`/`batt_soc`/`batt_mah_used`，未覆盖 `f_act`/`theta_act`/`abd_act`/`wind_turb` 等字段——退回全量 `sync_from_py()` 仍 100% PASS。 |
| **T-C05** | `backend/tests/test_rc_and_environment.py:208-216` | `test_rc_safety_invariants_and_malformed_ws_resilience` | 发完 3 条畸形 WS 消息后直接 `ws.receive_json()` 仅检查 `"telemetry" in f_ok`。100 Hz 推送竞态下读到旧队头帧，未发送后续合法指令验证 `_receiver()` 存活。 |
| **T-C06** | `frontend/src/__tests__/AlertEngine.test.ts:71-81` | `clamps huge sim-time jumps` | 在 `t=51.0` 跳变帧才首次注入 `soc_pct: 10`，`pendingSince` 在更新 `nowMs` 后才赋值，差值恒为 `0 < 250 ms`。无论代码是钳位 2.0s、丢弃增量还是完全不钳位，均 100% PASS。 |
| **T-C07** | `frontend/src/__tests__/dom.test.ts:19-35` | `syncRangeValue respects input step quantization` | jsdom 原生 `<input type="range" step="0.5">` 赋值 `'2.7'` 会自动吸附为 `'2.5'`。删掉 `step * 0.501` 容差判断后 `expect(el.value).toBe('2.5')` 仍 100% PASS（必须 spy setter 验证 0 次写入）。 |
| **T-C08** | `frontend/src/__tests__/RCCockpit.test.ts:91-120` | `resets virtual drag` | 手动调用 `rc.resetVirtualDrag(true)` 绕过真实 `blur`/`lostpointercapture`；用 `MouseEvent` 触发 `pointerdown` 后未验摇杆偏转非零，也未验释放后键盘/手柄解锁；全文件无 `afterEach` 清理，断言失败即永久泄漏 `setInterval(33ms)` 与全局监听器。 |

### 4.2 HIGH 级弱断言 / 静默跳过 / 脱离真实路径测试（7 组）

1. **T-H01｜`backend/tests/test_model_base.py:184, 214-230, 309-324, 375-400`**：
   - CPU 环境下 `if dev == "cuda":` 静默跳过全部 CUDA Graph 核心回归断言且直接 PASS（不 `pytest.skip`）；
   - 生产默认 `yaw_abd_only = True`（`classical_controller.py:175`）走的 `_solve_spd2`/`_solve_spd3` 与 `pass-2` 饱和重分配零直接单测，仅测了已关闭的 `_solve_spd4`/`_cap_yaw_demand`；
   - `:214-230` 未测非零积分切到 `alpha=1` 时按 `t_relax` 衰减；`:184` 俯仰力矩容忍 50% 相对误差。
2. **T-H02｜`backend/tests/test_physics_and_control.py:51-53, 87-100, 276, 279-320`**：
   - 悬停稳定性测试误差门槛高达 `3.5 m`（真实基线 `0.12–0.27 m`）且在 `t=2.5 s`（阵风持续至 `3.6 s`）提前终止；
   - `:279-320` 完整抄写 25 行 `ubet_sim.py` BEM 内部公式与魔数“自己测自己”；
   - `:276` 起落架倒扣仅检 `isfinite`，未防穿地或角速度发散。
3. **T-H03｜`backend/tests/test_rl_pipeline.py:11-52, 89-93`**：
   - 仅断言 `len(history) == 1/2`，不检查 loss/reward 有限性、参数实际梯度更新、`symmetric_critic` 与 `no_history_actor` 的真实行为语义；`total_updates=2 < 10` 未覆盖评估选优路径。
4. **T-H04｜`backend/tests/test_api.py:42, 66, 91, 98-105, 133-137, 155-167, 200-228`**：
   - `len(policies) >= 1`、`int` PWM 列表 `isfinite` 永真；
   - 重复航点去重仅查 `len >= 2` 且未查 `waypoint_patrol is True`；
   - `wing_stalled` 仅在全 `False` 悬停态断言长度为 4；`emergency_kill` 未断言 `f_act_hz == 0` 也未落地检 `CRASHED`；`trigger_gust` 发出后零断言；
   - `test_delta_session_omission_and_change_reemission` 仅测了 18 个冷字段中的 `alpha_rl` 1 项（删掉其余 17 项签名仍 PASS），且未验证默认 `delta_session=False`。
5. **T-H05｜`backend/tests/test_rust_parity.py:222-256` & `backend/tests/test_rc_and_environment.py:101-102, 236-245, 491-501`**：
   - `test_rust_input_validation_raises_value_error` 对 `step_n`/`patch_dynamic_state` 只测了 PyO3 `[f32; N]` 自带转换，未测 `RustUbetSim` 短 `Vec` 切片校验，**`RustClassicalController` 构造校验 0 测试**；
   - `test_rc_and_environment.py` 中 `sbus_hex` 无结果断言、未测 `1.5x`/`0.75x` RC/航点推进、`LANDING` 未注入高度抬升验证单调性、未反向测拨动 `alpha_switch` 生效。
6. **T-H06｜`tests/test_trajectory_planner.py:144-163, 166-186`**：
   - 100 Hz 下 `for _ in range(400)` 实际仅跑 `4.0 s`（注释写 `8.0 s`），几乎未跑完巡航腿；未断言 `sess.policy_loaded is True` 且 Dryden 湍流无随机种子；未断言竖向加速度上限 `a_climb_max`/`a_descent_max` 与入口加速度 `a0` 超限。
7. **T-H07｜`frontend/src/__tests__/SimClient.test.ts` & `RCCockpit.test.ts` & `mockFrame.ts`**：
   - `SimClient.test.ts` 脱离 `WebSocket` 集成：删掉 `ws.onopen` 清 `lastSession`、删掉发 `delta_session: true`、删掉 `ws.onmessage` 调用 `rehydrateDeltaFrame`、删掉 `DragonflyScene` 调用 `unwrapAngleNear`，两个用例全部照样 PASS；
   - `RCCockpit.test.ts` 用例 2 标称测 `ShiftLeft and ShiftRight` 仅测了 `ShiftRight`；用例 3 标称不打架但未测本地切开关不被旧遥测覆写；手柄 1.5s 防跳变、单侧拖拽+WASD 混控、`emitImmediate()` 保留轴值、`HTMLInputElement` 焦点拦截均 0 测试；
   - `mockFrame.ts:155-164` 漏做 `rma`/`sensors` 深合并。

### 4.3 门禁脱节与高危零覆盖盲区
- **门禁与文档脱节**：`experiments/reproduce_all.ps1` 未运行前端 `npm run typecheck` 和 `npm test`；`README.md:54, 123-124` 仍写“39 tests”和漏跑根目录的 `pytest backend/tests -v`；`experiments/run_base_acceptance.py:9-12` docstring 门槛与代码 `GATES`（`:35-42`）不一致。
- **后端高危零覆盖**：`select_policy` 跨 `history_len`（1/8/20）/ `pure_rl` / TCN / MLP 热切换；10 种 `alpha_override_reason` 仅测了 1 种；`rc_heartbeat` 续命与 0.65s Failsafe 超时；`rth` 完整落地流程、`recover_crash`、`trigger_stall`/`recover_stall`；WS `MAX_WS_SESSIONS` 并发限制、发送超时与 `_high_res_timer_scope` 引用计数；`ppo.py` 评估选优/续训/KL/RMS；`uvlm.py` 与 `bench_sysid.py`。
- **前端高危零覆盖**：`SimClient.ts` 连接/4.5s 看门狗/重连/背压/超时；`main.ts` 20Hz 节流/30Hz 错峰/rAF 异常边界/回放锁；`Scopes.ts`、`HudOverlay.ts`、`LeftDock.ts`、`RightDock.ts`、`DragonflyScene.ts`、`SoundEngine.ts` 全为 0 自动化测试。
