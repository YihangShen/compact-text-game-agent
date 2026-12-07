#!/usr/bin/env bash
# Shared environment helper for training & evaluation pipeline scripts.
# Defaults write reproduction artifacts into isolated `checkpoints_repro/` and `logs_repro/`
# so repository source directories and any pre-existing checkpoints are never overwritten.

_SELF_SCRIPT="${BASH_SOURCE[0]:-${0}}"
CODE_DIR="$(cd "$(dirname "${_SELF_SCRIPT}")/.." && pwd)"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"

# Optional virtual environment activation if VENV_PATH is specified
if [ -n "${VENV_PATH:-}" ] && [ -f "${VENV_PATH}/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "${VENV_PATH}/bin/activate"
fi

# Ensure `java` is available in PATH for TextWorldExpress (py4j)
if ! command -v java >/dev/null 2>&1; then
  echo "WARN: 'java' not found in PATH. TextWorldExpress requires Java 11+ / JDK 17." >&2
fi

export BUNDLED_CHECKPOINTS_DIR="${CODE_DIR}/checkpoints"
export MODEL_DIR="${MODEL_DIR:-${CODE_DIR}/models/Qwen3-4B}"
export OUTPUTS_DIR="${OUTPUTS_DIR:-${CODE_DIR}/checkpoints_repro}"
export LOGS_DIR="${LOGS_DIR:-${CODE_DIR}/logs_repro}"
export MERGED_MODEL_DIR="${MERGED_MODEL_DIR:-${OUTPUTS_DIR}/merged-model}"

resolve_existing_lora() {
  local name="$1"
  if [ -f "${OUTPUTS_DIR}/${name}/adapter_config.json" ]; then
    echo "${OUTPUTS_DIR}/${name}"
  else
    echo "${BUNDLED_CHECKPOINTS_DIR}/${name}"
  fi
}

assert_not_bundled_target() {
  local target_dir="$1"
  local abs_target abs_code abs_bundled
  abs_target="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${target_dir}")"
  abs_code="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${CODE_DIR}")"
  abs_bundled="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${BUNDLED_CHECKPOINTS_DIR}")"

  for protected in "${abs_code}" "${abs_code}/data" "${abs_code}/train" "${abs_code}/harness" "${abs_code}/scripts" "${abs_code}/tools" "${abs_code}/results" "${abs_code}/report" "${abs_code}/assets"; do
    if [ "${abs_target}" = "${protected}" ]; then
      echo "ERROR: Refusing to use protected source/project directory as output target: ${abs_target}" >&2
      exit 1
    fi
  done
  if [[ "${abs_code}" == "${abs_target}/"* ]]; then
    echo "ERROR: Refusing to use parent of repository directory as output target: ${abs_target}" >&2
    exit 1
  fi
  if [ "${abs_target}" = "${abs_bundled}" ] || [[ "${abs_target}" == "${abs_bundled}/"* ]]; then
    echo "ERROR: Refusing to write inside pre-existing checkpoints directory: ${abs_target}" >&2
    exit 1
  fi
}

cd "${CODE_DIR}"
mkdir -p "${OUTPUTS_DIR}" "${LOGS_DIR}" "${CODE_DIR}/data"
