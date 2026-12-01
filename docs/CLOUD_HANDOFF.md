# ODONATA-M200 云端 GPU 执行交接规范（Steps 3 → 4 → 5）

> **致云端执行 Agent**：本文档为 ODONATA-M200 项目的正式科研与工程交接规范。你将在魔搭云端 GPU 实例（Ubuntu 22.04 / Python 3.12 / PyTorch 2.13.0 / CUDA 13.0 / NVIDIA A10 24 GB）上接力执行 **Step 3 → Step 4 → Step 5**，并将所有经过严格校验的结果 JSON、核心权重与完整日志打包生成压缩包 **`odonata_cloud_outputs.tar.gz`**（不走 GitHub 推送），供用户直接下载回本地接续执行 Step 6（论文重写与出图）。
>
> **总原则：先验环境、再复核代码与加速实效、再放行长队列；严守科研红线、零静默降级、零伪收敛、每完成一个模型/阶段即自动增量刷新离线交付压缩包（防实例断连丢数据）。**

---

## 1. 项目全景与已完成基线（Steps 1–2 + GPU 工程优化）

ODONATA-M200 是一款 8-DoF 仿生四翼蜻蜓扑翼机（前/后翼独立相位差 $\Delta\Phi$、四翼根俯仰舵机 $\theta_{\text{FL..HR}}$、二自由度 7 节腹部尾舵）。项目核心研究主张对应论文四要素：**Physics-Informed / Asymmetric / Recurrent / Residual**。

### 1.1 关键 Git 里程碑（均已在 `main` 分支验收通过）
- **备份基线**：`tag pre-clean-rebuild` (`8530788`)。
- **Step 1 (`6ab51be`) — 物理仿真器深度审计与光滑化重构**：
  - `backend/aero/ubet_sim.py` 与 `backend/aero/config.py` 已完成 Frame-S 正交投影（`theta_loc_s = theta_loc - stroke_plane_cant`、`u_chord = u_in * cos_th - w_up * sin_th`）、Berman & Wang (2007) $C^\infty$ `tanh` 反转集中翻翼波形及精确解析一/二阶导、3D 有限翼展非定常系数（`c_rot = 0.65`, `added_mass_scale = 0.45`）、分数延迟尾流线性插值、无奇异触地扶正力矩、零别名 IMU 500 Hz 2 阶 Butterworth 抗混叠滤波器。
  - 4 项物理体检全部通过：跨 $U=0$ 导数跳变 `0.0007 N/(m/s)`（严格 $C^1$ 正阻尼）；自由悬停 vs 系留一致性 `dFwd = -0.0001 N`（$\le 0.03$ N）；滑翔 `L/D = 6.20`、巡航 $\Delta\Phi^* = 71.3^\circ$；12 点台架 SysID 拟合 `r2_lift = 0.99898, lift_rmse = 0.0200 N, power_rmse = 0.2338 W`（已固化于 `experiments/results/{calibrated_aero,bench_sysid,uvlm_calibration}.json`）。
- **Step 2 (`acd7c64`) — 极简无门控 8-DoF 纯残差架构重构与经典底座验收**：
  - 彻底移除历史弃用的动态门控 `g_base`，采用干净的 8-DoF 纯残差控制律：
    $$\mathbf{u}_{\text{total}} = \operatorname{clip}\!\left(\mathbf{u}_{\text{base}} + \alpha_{\text{RL}} \cdot (\mathbf{s}_{\text{res}} \odot \mathbf{a}_{\text{res}})\right)$$
  - 统一观测与参数对齐：`frame_dim = 41`，`action_dim = 8`，`actor_obs_dim = 41 * H`（`820` @ `H=20`），`critic_obs_dim = 41 * H + 31`（`851`），严格对齐可部署 Actor 参数量：`GRU-H20: 36,456`、`TCN-H20: 36,808`、`TCN-H8: 36,004`、`MLP-H1: 36,020`。
  - 已在 `backend/rl/env.py` 实现 T1 无动力滑翔零频残差掩码（防止残差破坏 `0 Hz` 滑翔态）。
  - 经典底座（`CONTROLLER_TAG = "identified_model_base_c1"`，`SENSING_TAG = "filtered_unified_sensing"`）已重新辨识 8 速 100% 翼载平衡配平表（`experiments/results/{trim_schedule,control_effectiveness}.json`），并通过全部 200-ep 验收门禁（`experiments/results/base_acceptance.json`，`ALL GATES PASS`）：
    - **Nominal (无风、含传感噪声)**：`Hover 0.032 m (100%)` | `Envelope 0.194 m (100%)` | `AgileTraj 0.203 m (100%)` | `Stall+Fault 0.760 m (100%)`
    - **Benchmark (全 DR + 风场 + 噪声，seed 999，200 eps/task)**：`Hover+Gust 100.0% (0.273 m)` | `Envelope+dPhi 99.0% (0.244 m)` | `AgileTraj 100.0% (0.251 m)` | `Stall+Fault 90.5% (0.645 m)`
- **GPU 工程性能优化（本提交）**：
  - `backend/aero/ubet_sim.py` 与 `backend/control/classical_controller.py` 抽离纯函数式 CUDA 内核，通过 `compile_cuda_kernel()` 自动实现三级后端选择：**Linux Triton `mode="reduce-overhead"` → `backend="cudagraphs"` → `eager`**（支持 `UBET_COMPILE_MODE` 环境变量强制覆写），并在调用侧执行 `torch.compiler.cudagraph_mark_step_begin()` 与输出 `.copy_()` 隔离显存池别名。
  - `backend/rl/env.py` 在 RL 10 子步中全程设置 `compute_telemetry=False, update_battery=False`（零物理差异，10/10 子步全部命中编译快路径）。
  - `backend/rl/ppo.py` 开启 TF32（`torch.set_float32_matmul_precision("high")`）与 `cudnn.benchmark = True`，用 GPU 标量累加消除热循环内 `1,056` 次 `.item()` CPU–GPU 同步停顿，并将训练期 96-env 定期评估迁移至 CPU 以避免污染训练期 CUDA Graph 显存池。
  - **本地 RTX 4070 8 GB（Windows `cudagraphs`）已通过全部 3 项准入验证**：UBET 50 步与底座 20 步数值误差均为 **`0.00e+00`**；`GRU-H20` 完整 PPO 吞吐 **`16,844 → 39,318 RL steps/s (+133.4%)`**，`TCN-H20` **`24,256 → 55,090 RL steps/s (+127.1%)`**，峰值显存零膨胀，`pytest backend/tests -v` **`36/36 PASSED`**。

---

## 2. 不可违背的 7 条科研与工程红线

1. **严禁修改物理、经典底座与评估口径**：不得改动 `ubet_sim.py` 物理公式、`classical_controller.py` 控制律、`env.py` 奖励/任务定义、`flight_eval.py` 评估逻辑，以及已固化的 `calibrated_aero.json` / `trim_schedule.json` / `control_effectiveness.json` / `base_acceptance.json`。
2. **严禁污染 300-update 受控对比表**：Step 3 的 `M0–M6` 必须严格锁定统一预算 `num_envs=4096, rollout_steps=64, updates=300`（78.6M 步）、训练种子 `42`、评估种子 `999`、每任务 `200` 回合。Step 5 旗舰续训必须在独立目录 `experiments/checkpoints/runs/flagship_s42/` 中进行，**绝不可覆盖 `M0–M6` 任何权重或 `experiments/results/ablation/*.json`**。
3. **严禁破坏云端 PyTorch 环境**：魔搭镜像已预装 `PyTorch 2.13.0 + CUDA 13.0`，**严禁**执行任何会重装、升级或降级 `torch`/`torchvision`/`torchaudio` 的 pip 命令；仅按 `experiments/requirements_cloud.txt` 补装缺失轻量包。
4. **严禁伪收敛（假平台）**：Step 5 判断渐近收敛时，必须同时检查 `lr > 2.5e-5`（未卡死在 `lr_min = 2e-5`）与 `action_std_mean > 0.05`（探索未提前塌缩）。若出现调度锁死或异常停滞，必须定位原因并汇报，不可将“训不动”当成“已收敛”。
5. **坚持单一安全部署口径**：Step 5 旗舰选型仅在可安全回退的残差架构（`M0/M2/M3/M4/M5/M6`）中评选，**严禁选择 `M1_pure_rl_gru_h20`**（其仅作无安全回退约束的渐近对照）。
6. **严禁同进程混跑多模型**：`M0–M6` 训练、每个模型评估、8 组 OOD 评估、旗舰每个 50-update 续训步必须各自运行在**独立 Python 子进程**中，杜绝 `CUDAGraphTrees` 显存池残留或 Dynamo 缓存溢出。
7. **严禁静默降级**：若云端 Triton `mode="reduce-overhead"` 在 PyTorch 2.13 + CUDA 13.0 下出现图断点、频繁重编译或静默回退 Eager，必须在启动长队列前通过预检发现并显式锁定最优编译模式（`reduce-overhead` 或 `cudagraphs`），禁止在未察觉的情况下以 Eager 慢跑。

---

## 3. 云端强制预检清单（启动长队列前必须逐项通过）

在你启动 `experiments/run_cloud_pipeline.sh` 之前，**必须亲自执行并核验以下 4 项预检**，全部 PASS 后方可放行正式队列：

### 预检 1：硬件、驱动与非破坏性依赖确认
```bash
nvidia-smi
python3 -c "import platform, torch; print(platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); import triton; print('Triton:', triton.__version__)"
```
- 确认 GPU 为 A10 (24 GB)、PyTorch 2.13+ / CUDA 13.0 可用。
- 仅安装缺失的轻量依赖（严禁碰 `torch`）：
  ```bash
  python3 -c "
  import importlib.util, subprocess, sys
  pkgs = {'numpy':'numpy>=1.26.0','scipy':'scipy>=1.13.0','matplotlib':'matplotlib>=3.8.0',
          'fastapi':'fastapi>=0.115.0','uvicorn':'uvicorn[standard]>=0.32.0','websockets':'websockets>=14.0',
          'pydantic':'pydantic>=2.9.0','pytest':'pytest>=8.3.0','httpx':'httpx>=0.27.0'}
  miss = [v for k,v in pkgs.items() if importlib.util.find_spec(k) is None]
  if miss: subprocess.check_call([sys.executable,'-m','pip','install','--upgrade-strategy','only-if-needed',*miss])
  print('Missing installed:', miss)
  "
  ```
- 再次检查 `python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 确认 PyTorch 未被改动。

### 预检 2：代码复核与全套 36 项单元测试
- 快速通读并复核以下 6 个核心文件，确认无 Windows 路径残留、无语法问题、所有优化开关与逻辑正确：
  - `backend/aero/ubet_sim.py`（`compile_cuda_kernel` 与 `_step_compiled_fast`）
  - `backend/control/classical_controller.py`（`_compute_action_compiled_fast`）
  - `backend/rl/env.py`（10 子步 `compute_telemetry=False, update_battery=False`）
  - `backend/rl/ppo.py`（TF32、`cudnn.benchmark`、无同步累加器、CPU 定期评估）
  - `experiments/run_cloud_pipeline.sh`
  - `experiments/run_flagship_pipeline.py`
- 运行全套单测，要求 **36/36 全部 PASSED**：
  ```bash
  python3 -m pytest backend/tests -v
  ```

### 预检 3：A10 编译后端实效与数值等价性压测（极其关键！）
PyTorch 2.13 + CUDA 13.0 + Linux Triton 是全新环境组合，**必须实测验证**两件事：
1. **数值等价性**：在 `B=4096` CUDA 上对比 `UBET`（50 步）与 `ClassicalController`（20 步）在 Eager vs 编译模式下的最大绝对误差，要求 **`max_abs_diff < 1e-4`**。
2. **吞吐与编译稳定性对比**：分别测试 `UBET_COMPILE_MODE=reduce-overhead` 与 `UBET_COMPILE_MODE=cudagraphs` 在 `GRU-H20` 和 `TCN-H20` 各跑 2 个 steady-state `4096×64` PPO updates 的实际吞吐（`RL steps/s`）、Peak VRAM、`sim._compile_mode_active` / `ctrl._compile_mode_active` 是否发生回退、以及是否存在 `recompiles`（必要时用 `TORCH_LOGS="graph_breaks,recompiles,cudagraphs"` 排查）。
   - **决策标准**：
     - 若 `reduce-overhead`（Triton）数值误差 `< 1e-4`、无报错/无重编译且吞吐显著高于 `cudagraphs` → 使用默认 `UBET_COMPILE_MODE=auto`（即 `reduce-overhead`）。
     - 若 PyTorch 2.13 + CUDA 13.0 下 Triton `reduce-overhead` 出现编译异常、图断点重编译或反而更慢 → 启动队列时显式锁定 `--compile-mode cudagraphs`（已在本地证实 `0.00e+00` 零误差与 `+130%` 提速），并记录具体诊断原因。
   - 同时检查 `periodic eval (96 envs)` 在云端多核 CPU 上的耗时（在 `ppo.py` 中已切至 CPU），确认每次评估耗时合理（预期 10–25 秒；若云端 CPU 核心极少导致 CPU 评估超过 60 秒，可汇报并评估是否优化）。

### 预检 4：一键脚本干跑与磁盘持久化校验
```bash
bash -n experiments/run_cloud_pipeline.sh
bash experiments/run_cloud_pipeline.sh --dry-run
df -h .
```
- 确认当前工作目录位于持久化磁盘（如 `/mnt/workspace/odonata-rl`）且剩余空间 `>= 5 GB`，脚本干跑退出码为 `0` 且无任何 GitHub 网络依赖。

---

## 4. 正式执行流程与高标准质量核验（Steps 3 → 4 → 5 → 打包）

预检全部通过后，启动一键全自动流水线（建议使用 `nohup` 或 `tmux` 防终端断连）：
```bash
bash experiments/run_cloud_pipeline.sh --compile-mode <auto|cudagraphs>
```

流水线全程**离线本地执行（不走 GitHub）**，严格按以下 3 阶段自动推进，并在**每训完一个变体及每完成一个大阶段后**自动刷新交付压缩包 `./odonata_cloud_outputs.tar.gz`（含 `.sha256` 校验文件）：

### Step 3：7 组 300-update 受控单变量对比（`M0–M6`）
每组均为独立子进程，`4096 × 64 × 300 updates = 78.6M steps`，训练 seed `42`，评估 seed `999`，每任务 `200` 回合（附 Clopper-Pearson 95% 置信界）：

| 编号 | 变体名 | Encoder | H | Base Mode | `est_coef` | Critic | 特殊诊断 | Actor 参数量 |
|---|---|---|---|---|---:|---|---|---:|
| M0 | `M0_proposed_gru_h20` | GRU | 20 | `residual` | 0.35 | Asymmetric | Linear Probe + `1→0` Switch-back | 36,456 |
| M1 | `M1_pure_rl_gru_h20` | GRU | 20 | `pure_rl` | 0.35 | Asymmetric | — | 36,456 |
| M2 | `M2_no_estimator` | GRU | 20 | `residual` | 0.00 | Asymmetric | Linear Probe + `1→0` Switch-back | 36,456 |
| M3 | `M3_sym_critic` | GRU | 20 | `residual` | 0.35 | Symmetric | `1→0` Switch-back | 36,456 |
| M4 | `M4_mlp_h1` | MLP | 1 | `residual` | 0.35 | Asymmetric | `1→0` Switch-back | 36,020 |
| M5 | `M5_tcn_h20` | TCN | 20 | `residual` | 0.35 | Asymmetric | `1→0` Switch-back | 36,808 |
| M6 | `M6_tcn_h8` | TCN | 8 | `residual` | 0.35 | Asymmetric | `1→0` Switch-back | 36,004 |

- **必查质量门禁（M0 完成后即核查，全部完成后汇总核查 `experiments/results/ablation_matrix_s42.json`）**：
  1. 无任何 `NaN`/`Inf`；`M0` 4 任务基准存活率与位置误差应明显优于经典底座（底座为 `Hover 0.273 m / 100%`, `Env 0.244 m / 99%`, `Agile 0.251 m / 100%`, `Stall+Fault 0.645 m / 90.5%`）。
  2. 核查每组 `experiments/results/ablation/<name>.json` 均完整包含：`benchmark`（含硬件指标 `wing_servo_slew_rms_deg_s`, `wing_servo_sat_pct`, `glide_mean_f_act_hz`）、`alpha_0p5`（残差组）、`estimator`、`switch_back_1_to_0`（残差组）、`linear_probe`（`M0` 与 `M2`）、`learning_curve`（含 `Upd 15/30/60/90` 早期安全曲线）。
  3. 核查 `M0` 估计器在风场/推重比/T3 故障上的 $R^2$ 合理且为正；对比 `M0` 与 `M2` 的 Linear Probe 结果。

### Step 4：11 项 OOD 压力测试（8 模型）+ 4 工况纯 AC IMU 抗混叠频谱
- 对 `classical_base` 及 `M0–M6` 共 8 个模型逐一在独立子进程中运行 `experiments/run_ood_stress.py`（`2200`-env 单批，200 eps/cond，seed `999`）→ `experiments/results/ood/*.json` 与聚合表 `experiments/results/ood_summary.json`。
- 运行 `experiments/run_imu_spectral_analysis.py`（在 Step 1–2 新版仿真器与底座上重新实测 4 工况去均值纯 AC 500 Hz Gyro + Accel 频谱）→ 刷新 `experiments/results/imu_spectral_analysis.json`。
- **必查质量门禁**：确认 `ood_summary.json` 含全部 8 个模型 × 11 项 OOD 条件；确认 `imu_spectral_analysis.json` 含全部 4 个工况（`hover_12hz_antiphase`, `gust_high_thrust_15hz`, `quadrature_15p5hz_dphi90`, `inphase_15p5hz_dphi0`）的纯 AC `>25 Hz` 占比、衰减倍数与绝对混叠 RMS。

### Step 5：旗舰架构自动遴选、渐近收敛续训（最高 600 updates）与全套诊断
由 `experiments/run_flagship_pipeline.py` 全自动执行：
1. **自动遴选**：仅在安全残差变体 `M0/M2/M3/M4/M5/M6` 中按综合得分（35% 基准平均存活 + 35% 11 项 OOD 平均存活 + 20% 基准位置误差分 + 10% T1 巡航功耗分）排名；若第一名领先 `M0` 不足 `1.5` 分则优先选 `M0` 以保留物理估计器可解释性，否则无条件选综合第一名，写入 `experiments/results/flagship_selection.json`。
2. **严格隔离与增量续训**：将选中变体的 300-update 目录拷贝至 `experiments/checkpoints/runs/flagship_s42/`，以 50 updates 为步长（`350 → 400 → ... → 600`）调用独立子进程 `train_policy.py --resume`。
   - 收敛判据：至少验证至 `350` updates；当连续两个 50-update 窗口同时满足「相对回报增益 `< 0.5%`、位置误差改善 `< 1.5 mm`、T1 功耗改善 `< 0.10 W`」且 `lr > 2.5e-5`、`action_std_mean > 0.05` 时停止，否则续训至 `600` updates。
3. **全套 200-ep 旗舰诊断与 Canonical 晋升**：
   - 运行 `experiments/run_full_diagnostics.py --run-dir experiments/checkpoints/runs/flagship_s42 --out-json experiments/results/policy_diagnostics_flagship.json --episodes 200 --seed 999 --device cuda --promote-canonical`（覆盖更新 `experiments/checkpoints/best_asymmetric_residual.pt`、`comparison_traces.json`、`rl_ablation_summary.json`、`rl_train_histories.json`）。
   - 运行旗舰 11 项 OOD（`experiments/results/ood/flagship.json`）并更新 `experiments/results/ood_summary.json` 至全部 9 个模型。

---

## 5. 离线打包交付清单与云端收尾验收（不走 GitHub）

流水线会在每完成一个模型与每个阶段时自动原子更新项目根目录下的交付压缩包 **`odonata_cloud_outputs.tar.gz`**（以及校验文件 `odonata_cloud_outputs.tar.gz.sha256`），精确打包以下交付物（自动剥离 `M0–M6` 冗余中间里程碑 `ckpt_upd*.pt`，总包体积仅约 **25–35 MB**，可直接下载回本地解压覆盖到仓库根目录）：

- 全部 `experiments/results/**`（含 `ablation/*.json`、`ablation_matrix_s42.json`、`ood/*.json`、`ood_summary.json`、`imu_spectral_analysis.json`、`flagship_selection.json`、`policy_diagnostics_flagship.json`、`comparison_traces.json`、`rl_ablation_summary.json`、`rl_train_histories.json`、`cloud_pipeline.log`）；
- `experiments/checkpoints/best_asymmetric_residual.pt`；
- 每个变体目录（`M0..M6_s42` 与 `flagship_s42`）的核心权重与记录（`best_policy.pt` / `final_policy.pt` / `trainer_state.pt` / `run_meta.json` / `train_history.json`）；
- `experiments/checkpoints/runs/flagship_s42/ckpt_upd*.pt`（供 Step 6 充分性曲线与诊断复核）。

**全部执行完毕准备通知用户下载前，请逐项核对以下最终清单：**
- [ ] `experiments/results/ablation/M0..M6.json`（共 7 个）与 `experiments/results/ablation_matrix_s42.json` 完整合法。
- [ ] `experiments/results/ood/{classical_base,M0..M6,flagship}.json`（共 9 个）与 `experiments/results/ood_summary.json` 完整合法。
- [ ] `experiments/results/imu_spectral_analysis.json` 已在 Step 1–2 新物理上刷新。
- [ ] `experiments/results/flagship_selection.json`、`policy_diagnostics_flagship.json`、`comparison_traces.json`、`rl_ablation_summary.json`、`rl_train_histories.json` 全部更新。
- [ ] `experiments/checkpoints/best_asymmetric_residual.pt` 与 `experiments/checkpoints/runs/{M0..M6_s42,flagship_s42}/best_policy.pt` 全部就位。
- [ ] 核验交付压缩包完整性并确认可直接下载：
  ```bash
  ls -lh odonata_cloud_outputs.tar.gz odonata_cloud_outputs.tar.gz.sha256
  tar -tzf odonata_cloud_outputs.tar.gz | wc -l
  sha256sum -c odonata_cloud_outputs.tar.gz.sha256
  ```
- [ ] 输出最终云端执行报告，包含：**交付压缩包的精确绝对路径与大小**、A10 实际吞吐与编译模式、7 组 300-update 受控对比汇总表、9 模型 11 项 OOD 汇总表、IMU 4 工况纯 AC 频谱结果、以及 Flagship 选型依据与收敛曲线（含最终 `lr`/`action_std` 健康度）。
