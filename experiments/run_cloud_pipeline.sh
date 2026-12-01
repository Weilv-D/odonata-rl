#!/usr/bin/env bash
# ==============================================================================
# ODONATA-M200 Autonomous Cloud GPU Pipeline (Steps 3 -> 4 -> 5 -> Pack Bundle)
# Target: ModelScope Ubuntu 22.04 / Python 3.12 / PyTorch 2.13+ / CUDA 13.0 / A10 24GB
#
# Executes end-to-end with strict subprocess isolation, idempotent resume, and
# automatic local deliverable packaging (no GitHub push required):
#   Step 3: 7 controlled 300-update comparisons (M0-M6, seed 42, eval seed 999, 200 eps/task)
#   Step 4: 11-condition batched OOD stress suite (Classical Base + M0-M6) + 4-regime pure-AC IMU spectrum
#   Step 5: Autonomous Flagship selection, asymptotic convergence (up to 600 updates),
#           full 200-ep diagnostics, canonical promotion, and Flagship OOD
#   Pack  : Generates downloadable archive ./odonata_cloud_outputs.tar.gz (+ .sha256)
#           refreshed automatically after Step 3, Step 4, and Step 5
#
# Usage:
#   bash experiments/run_cloud_pipeline.sh [OPTIONS]
#
# Options:
#   --dry-run                    Print all planned commands without executing or packing
#   --force                      Re-run stages even if output JSONs/checkpoints already exist
#   --flagship-variant <NAME>    Force specific safe residual variant for Step 5
#   --compile-mode <MODE>        Override UBET_COMPILE_MODE (auto|reduce-overhead|cudagraphs|off)
#   --skip-install               Skip lightweight pip dependency check
#
# Environment variables:
#   UBET_COMPILE_MODE            auto (default: Linux Triton reduce-overhead -> cudagraphs -> eager)
#   BUNDLE_PATH                  Output archive path (default: <repo>/odonata_cloud_outputs.tar.gz)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

DRY_RUN=0
FORCE=0
SKIP_INSTALL=0
FLAGSHIP_VARIANT=""
COMPILE_MODE="${UBET_COMPILE_MODE:-auto}"
BUNDLE_PATH="${BUNDLE_PATH:-${ROOT_DIR}/odonata_cloud_outputs.tar.gz}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    --flagship-variant)
      FLAGSHIP_VARIANT="${2:?Missing value for --flagship-variant}"
      shift 2
      ;;
    --compile-mode)
      COMPILE_MODE="${2:?Missing value for --compile-mode}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,32p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export UBET_COMPILE_MODE="${COMPILE_MODE}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Pick python interpreter (prefer active venv or python3)
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="${PYTHON_BIN}"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  PY="$(command -v python)"
fi

RES_DIR="${ROOT_DIR}/experiments/results"
ABL_DIR="${RES_DIR}/ablation"
OOD_DIR="${RES_DIR}/ood"
RUNS_DIR="${ROOT_DIR}/experiments/checkpoints/runs"
LOG_FILE="${RES_DIR}/cloud_pipeline.log"

mkdir -p "${ABL_DIR}" "${OOD_DIR}" "${RUNS_DIR}"

# Tee all stdout/stderr into cloud_pipeline.log during real runs
if [[ "${DRY_RUN}" -eq 0 ]]; then
  exec > >(tee -a "${LOG_FILE}") 2>&1
fi

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
}

run_py() {
  log ">> ${PY} -u $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${PY}" -u "$@"
  fi
}

is_valid_json() {
  local f="$1"
  [[ -s "${f}" ]] || return 1
  "${PY}" -c "import json,sys; json.load(open(sys.argv[1], encoding='utf-8'))" "${f}" >/dev/null 2>&1
}

is_run_complete() {
  local d="$1"
  [[ -s "${d}/best_policy.pt" && -s "${d}/final_policy.pt" ]] && is_valid_json "${d}/run_meta.json" && is_valid_json "${d}/train_history.json"
}

pack_results_bundle() {
  local stage_label="$1"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] pack downloadable bundle (${stage_label}) -> ${BUNDLE_PATH}"
    return 0
  fi

  local tmp_bundle="${BUNDLE_PATH}.tmp"
  log "[PACK] Refreshing downloadable archive (${stage_label}) -> ${BUNDLE_PATH}..."
  "${PY}" - "${ROOT_DIR}" "${tmp_bundle}" <<'PYEOF'
import hashlib
import tarfile
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_path = Path(sys.argv[2])

files = []
res_dir = root / "experiments" / "results"
if res_dir.exists():
    for p in sorted(res_dir.rglob("*")):
        if p.is_file():
            files.append(p)

canon = root / "experiments" / "checkpoints" / "best_asymmetric_residual.pt"
if canon.is_file():
    files.append(canon)

runs_dir = root / "experiments" / "checkpoints" / "runs"
keep_core = {"best_policy.pt", "final_policy.pt", "trainer_state.pt", "run_meta.json", "train_history.json"}
if runs_dir.exists():
    for run in sorted(runs_dir.iterdir()):
        if not run.is_dir():
            continue
        is_flagship = (run.name == "flagship_s42")
        for p in sorted(run.iterdir()):
            if not p.is_file():
                continue
            if p.name in keep_core or (is_flagship and p.name.startswith("ckpt_upd") and p.suffix == ".pt"):
                files.append(p)

with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
    for p in files:
        rel = p.relative_to(root).as_posix()
        tf.add(p, arcname=rel)

h = hashlib.sha256()
with out_path.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
sz_mb = out_path.stat().st_size / (1024 * 1024)
print(f"[PACK] Packed {len(files)} files -> {out_path.name} ({sz_mb:.2f} MB) sha256={h.hexdigest()[:16]}...")
PYEOF
  mv -f "${tmp_bundle}" "${BUNDLE_PATH}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${BUNDLE_PATH}" > "${BUNDLE_PATH}.sha256"
  fi
  log "[PACK] Ready for download: ${BUNDLE_PATH}"
}

checkpoint_milestone() {
  local msg="$1"
  local do_pack="${2:-0}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "[DRY-RUN] milestone: ${msg} (pack=${do_pack})"
    return 0
  fi

  # Optional offline local git commit (zero network/GitHub calls)
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git config user.name >/dev/null 2>&1 || git config user.name "odonata-cloud-runner"
    git config user.email >/dev/null 2>&1 || git config user.email "cloud-runner@odonata-rl.local"
    git add experiments/results/ experiments/checkpoints/ 2>/dev/null || true
    if ! git diff --cached --quiet; then
      git commit -m "${msg}" >/dev/null 2>&1 || true
      log "[LOCAL-GIT] Recorded local commit: ${msg}"
    fi
  fi

  if [[ "${do_pack}" -eq 1 ]]; then
    pack_results_bundle "${msg}"
  fi
}

# ==============================================================================
# 0. Environment Diagnostics & Non-Destructive Lightweight Dependency Check
# ==============================================================================
log "=========================================================================="
log "ODONATA-M200 Cloud GPU Pipeline | DRY_RUN=${DRY_RUN} FORCE=${FORCE} UBET_COMPILE_MODE=${UBET_COMPILE_MODE}"
log "Workspace: ${ROOT_DIR}"
log "Python   : ${PY}"
log "=========================================================================="

if [[ "${DRY_RUN}" -eq 0 ]]; then
  "${PY}" - <<'PYEOF'
import platform, torch
print(f"Python  : {platform.python_version()} | OS: {platform.system()} {platform.release()}")
print(f"PyTorch : {torch.__version__} | CUDA avail: {torch.cuda.is_available()} | CUDA ver: {torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU     : {p.name} ({p.total_memory / (1024**3):.1f} GB VRAM, {p.multi_processor_count} SMs)")
try:
    import triton
    print(f"Triton  : {getattr(triton, '__version__', 'installed')}")
except Exception:
    print("Triton  : not installed (will use backend='cudagraphs')")
PYEOF

  if [[ "${SKIP_INSTALL}" -eq 0 ]]; then
    log "[DEPS] Checking lightweight non-torch packages (torch/torchvision/torchaudio untouched)..."
    MISSING_PKGS="$("${PY}" - <<'PYEOF'
import importlib.util
pkg_map = {
    "numpy": "numpy>=1.26.0",
    "scipy": "scipy>=1.13.0",
    "matplotlib": "matplotlib>=3.8.0",
    "fastapi": "fastapi>=0.115.0",
    "uvicorn": "uvicorn[standard]>=0.32.0",
    "websockets": "websockets>=14.0",
    "pydantic": "pydantic>=2.9.0",
    "pytest": "pytest>=8.3.0",
    "httpx": "httpx>=0.27.0",
}
missing = [spec for mod, spec in pkg_map.items() if importlib.util.find_spec(mod) is None]
print(" ".join(missing))
PYEOF
)"
    if [[ -n "${MISSING_PKGS}" ]]; then
      log "[DEPS] Installing missing lightweight packages: ${MISSING_PKGS}"
      # Explicitly never upgrade torch stack
      "${PY}" -m pip install --quiet --upgrade-strategy only-if-needed ${MISSING_PKGS}
    else
      log "[DEPS] All lightweight dependencies already satisfied."
    fi
  fi

  # Quick sanity verify of precomputed physics/base tables
  for req_json in calibrated_aero.json trim_schedule.json control_effectiveness.json base_acceptance.json; do
    if ! is_valid_json "${RES_DIR}/${req_json}"; then
      log "[ERROR] Required Step 1-2 artifact missing or invalid: ${RES_DIR}/${req_json}"
      exit 1
    fi
  done
  log "[CHECK] All Step 1-2 calibrated physics & classical base tables verified."
fi

# ==============================================================================
# STEP 3: 7 Controlled 300-Update Comparisons (M0-M6, seed=42, eval seed=999)
# ==============================================================================
log "==================== STEP 3: 7 Controlled 300-Update Comparisons ===================="

# Format: name|encoder|history_len|base_mode|est_coef|critic_mode|linear_probe|switch_back
VARIANTS=(
  "M0_proposed_gru_h20|gru|20|residual|0.35|asymmetric|1|1"
  "M1_pure_rl_gru_h20|gru|20|pure_rl|0.35|asymmetric|0|0"
  "M2_no_estimator|gru|20|residual|0.0|asymmetric|1|1"
  "M3_sym_critic|gru|20|residual|0.35|symmetric|0|1"
  "M4_mlp_h1|mlp|1|residual|0.35|asymmetric|0|1"
  "M5_tcn_h20|tcn|20|residual|0.35|asymmetric|0|1"
  "M6_tcn_h8|tcn|8|residual|0.35|asymmetric|0|1"
)

for entry in "${VARIANTS[@]}"; do
  IFS='|' read -r V_NAME V_ENC V_HLEN V_BMODE V_EST V_CRIT V_LP V_SB <<< "${entry}"
  V_RUN_DIR="${RUNS_DIR}/${V_NAME}_s42"
  V_OUT_JSON="${ABL_DIR}/${V_NAME}.json"

  if [[ "${FORCE}" -eq 0 && "${DRY_RUN}" -eq 0 ]] && is_valid_json "${V_OUT_JSON}" && is_run_complete "${V_RUN_DIR}"; then
    log "[SKIP] ${V_NAME}: checkpoint & eval JSON already complete."
    continue
  fi

  if [[ "${FORCE}" -eq 1 || "${DRY_RUN}" -eq 1 ]] || ! is_run_complete "${V_RUN_DIR}"; then
    log "[TRAIN] Starting ${V_NAME} (enc=${V_ENC}-H${V_HLEN}, base=${V_BMODE}, est=${V_EST}, critic=${V_CRIT})..."
    run_py experiments/train_policy.py \
      --name "${V_NAME}" \
      --save-dir "${V_RUN_DIR}" \
      --seed 42 \
      --num-envs 4096 \
      --rollout-steps 64 \
      --updates 300 \
      --encoder "${V_ENC}" \
      --history-len "${V_HLEN}" \
      --base-mode "${V_BMODE}" \
      --est-coef "${V_EST}" \
      --critic-mode "${V_CRIT}" \
      --eval-interval 15 \
      --device cuda
  fi

  if [[ "${FORCE}" -eq 1 || "${DRY_RUN}" -eq 1 ]] || ! is_valid_json "${V_OUT_JSON}"; then
    log "[EVAL] Evaluating ${V_NAME} (200 eps/task, seed 999)..."
    EVAL_ARGS=(
      experiments/eval_ablation_model.py
      --name "${V_NAME}"
      --run-dir "${V_RUN_DIR}"
      --out-json "${V_OUT_JSON}"
      --episodes 200
      --seed 999
      --device cuda
    )
    [[ "${V_LP}" -eq 1 ]] && EVAL_ARGS+=(--linear-probe)
    [[ "${V_SB}" -eq 1 ]] && EVAL_ARGS+=(--switch-back)
    run_py "${EVAL_ARGS[@]}"
  fi

  checkpoint_milestone "Step 3: complete ${V_NAME} (300 updates + 200-ep eval)" 1
done

# Aggregate all 7 variants into experiments/results/ablation_matrix_s42.json
log "[AGGREGATE] Building experiments/results/ablation_matrix_s42.json..."
if [[ "${DRY_RUN}" -eq 0 ]]; then
  "${PY}" - <<'PYEOF'
import json
from pathlib import Path

root = Path(".")
abl_dir = root / "experiments" / "results" / "ablation"
order = [
    "M0_proposed_gru_h20", "M1_pure_rl_gru_h20", "M2_no_estimator",
    "M3_sym_critic", "M4_mlp_h1", "M5_tcn_h20", "M6_tcn_h8",
]
matrix = {}
for name in order:
    p = abl_dir / f"{name}.json"
    matrix[name] = json.loads(p.read_text(encoding="utf-8"))
out = root / "experiments" / "results" / "ablation_matrix_s42.json"
out.write_text(
    json.dumps({"seed_train": 42, "updates": 300, "seed_eval": 999, "episodes_per_task": 200, "variants": matrix}, indent=2),
    encoding="utf-8",
)
print(f"Wrote {out} ({len(matrix)} variants)")
PYEOF
fi
checkpoint_milestone "Step 3 complete: aggregate 7-variant controlled ablation_matrix_s42.json" 1

# ==============================================================================
# STEP 4: 11-Condition OOD Stress Suite (8 Models) + 4-Regime Pure-AC IMU Spectrum
# ==============================================================================
log "==================== STEP 4: OOD Stress Suite & Pure-AC IMU Spectrum ===================="

# 4a) Classical Base OOD
BASE_OOD_JSON="${OOD_DIR}/classical_base.json"
if [[ "${FORCE}" -eq 1 || "${DRY_RUN}" -eq 1 ]] || ! is_valid_json "${BASE_OOD_JSON}"; then
  run_py experiments/run_ood_stress.py \
    --name classical_base \
    --episodes 200 \
    --seed 999 \
    --device cuda \
    --out-json "${BASE_OOD_JSON}"
else
  log "[SKIP] OOD classical_base already exists."
fi

# 4b) All 7 variants OOD (each in independent subprocess)
for entry in "${VARIANTS[@]}"; do
  IFS='|' read -r V_NAME _ <<< "${entry}"
  V_OOD_JSON="${OOD_DIR}/${V_NAME}.json"
  V_CKPT="${RUNS_DIR}/${V_NAME}_s42/best_policy.pt"
  if [[ "${FORCE}" -eq 1 || "${DRY_RUN}" -eq 1 ]] || ! is_valid_json "${V_OOD_JSON}"; then
    run_py experiments/run_ood_stress.py \
      --name "${V_NAME}" \
      --ckpt "${V_CKPT}" \
      --episodes 200 \
      --seed 999 \
      --device cuda \
      --out-json "${V_OOD_JSON}"
  else
    log "[SKIP] OOD ${V_NAME} already exists."
  fi
done

# Aggregate OOD summary
log "[AGGREGATE] Building experiments/results/ood_summary.json..."
if [[ "${DRY_RUN}" -eq 0 ]]; then
  "${PY}" - <<'PYEOF'
import json
from pathlib import Path

ood_dir = Path("experiments/results/ood")
models = {}
for p in sorted(ood_dir.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    models[d.get("name", p.stem)] = d
out = Path("experiments/results/ood_summary.json")
out.write_text(
    json.dumps({"seed_eval": 999, "episodes_per_condition": 200, "num_models": len(models), "models": models}, indent=2),
    encoding="utf-8",
)
print(f"Wrote {out} ({len(models)} models)")
PYEOF
fi

# 4c) 4-regime pure-AC 500 Hz IMU anti-aliasing spectrum (fast ~10s; always refresh to ensure Step 1-2 physics)
log "[IMU] Measuring 4-regime pure-AC 500 Hz IMU anti-aliasing spectrum..."
run_py experiments/run_imu_spectral_analysis.py

checkpoint_milestone "Step 4 complete: 11-cond OOD stress suite (8 models) + 4-regime pure-AC IMU spectrum" 1

# ==============================================================================
# STEP 5: Autonomous Flagship Selection, Asymptotic Plateau Convergence & Diagnostics
# ==============================================================================
log "==================== STEP 5: Flagship Selection & Asymptotic Convergence ===================="

FLAGSHIP_ARGS=(
  experiments/run_flagship_pipeline.py
  --max-updates 600
  --step-updates 50
  --min-verify-updates 350
  --episodes 200
  --seed 999
  --device cuda
)
[[ -n "${FLAGSHIP_VARIANT}" ]] && FLAGSHIP_ARGS+=(--flagship-variant "${FLAGSHIP_VARIANT}")
[[ "${FORCE}" -eq 1 ]] && FLAGSHIP_ARGS+=(--force)
[[ "${DRY_RUN}" -eq 1 ]] && FLAGSHIP_ARGS+=(--dry-run)

run_py "${FLAGSHIP_ARGS[@]}"

checkpoint_milestone "Step 5 complete: Flagship asymptotic convergence, 200-ep diagnostics, canonical promotion & OOD" 1

log "=========================================================================="
log "ALL CLOUD STAGES (STEPS 3 -> 4 -> 5) COMPLETED SUCCESSFULLY!"
log "Downloadable deliverable archive: ${BUNDLE_PATH}"
log "=========================================================================="
