#!/usr/bin/env bash
set -u

MODELS=(
  "llava-hf/llava-1.5-7b-hf"
  "llava-hf/llava-1.5-13b-hf"
  "llava-hf/llava-v1.6-mistral-7b-hf"
  "HuggingFaceM4/idefics2-8b"
  "Salesforce/blip2-opt-2.7b"
)

DATASETS=("COCO-Caption" "ScienceQA" "TextVQA")

BASE_BATCH_SIZE=8
BASE_IMAGE_SIZE=336
BASE_OPTIMIZATION="none"

BATCH_SIZE_SWEEP=(1 2 4 8)
IMAGE_SIZE_SWEEP=(224 336 448)
COCO_MAX_LENGTH_SWEEP=(10 50 100 200)
TEXTVQA_MAX_LENGTH_SWEEP=(10 50 100 200)
SCIENCEQA_MAX_LENGTH_SWEEP=(200 500 1000 2000)
OPTIMIZATION_SWEEP=("none" "fp16" "torch_compile")

GPU_IDS=(0 1 2 3 4 5 6 7)
ENABLE_PROFILING=false
PYTHON_BIN="python"
LOG_DIR="./logs/benchmarks"

usage() {
  echo "Usage: $0 [--python-bin <python_binary>] [--enable-profiling] [--no-profiling]"
  echo "Runs all configured models on COCO-Caption, ScienceQA, and TextVQA."
}

parse_cli_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --python-bin)
        PYTHON_BIN="${2:-}"
        if [[ -z "$PYTHON_BIN" ]]; then
          echo "Error: --python-bin requires a value."
          usage
          exit 1
        fi
        shift 2
        ;;
      --enable-profiling)
        ENABLE_PROFILING=true
        shift
        ;;
      --no-profiling)
        ENABLE_PROFILING=false
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "Error: unknown argument '$1'."
        usage
        exit 1
        ;;
    esac
  done
}

safe_token() {
  local value="$1"
  value="${value//\//_}"
  value="${value// /_}"
  value="${value//:/_}"
  value="${value//,/_}"
  value="${value//=/_}"
  value="${value//\(/_}"
  value="${value//\)/_}"
  echo "$value"
}

is_llava_model() {
  local model_name="$1"
  [[ "$model_name" == llava-hf/* ]]
}

is_job_running() {
  local pid="$1"
  local running_pid
  for running_pid in $(jobs -pr); do
    if [[ "$running_pid" == "$pid" ]]; then
      return 0
    fi
  done
  return 1
}

dataset_base_max_length() {
  local dataset="$1"
  case "$dataset" in
    COCO-Caption)
      echo "100"
      ;;
    ScienceQA|TextVQA)
      echo "200"
      ;;
    *)
      echo "100"
      ;;
  esac
}

dataset_max_length_tag() {
  local dataset="$1"
  case "$dataset" in
    COCO-Caption)
      echo "coco_max_length_sweep"
      ;;
    ScienceQA)
      echo "scienceqa_max_length_sweep"
      ;;
    TextVQA)
      echo "textvqa_max_length_sweep"
      ;;
    *)
      echo "max_length_sweep"
      ;;
  esac
}

build_tasks() {
  local model_name dataset batch_size image_size max_length optimization base_max_length max_length_tag
  local -a max_length_sweep

  for model_name in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      base_max_length="$(dataset_base_max_length "$dataset")"
      max_length_tag="$(dataset_max_length_tag "$dataset")"

      case "$dataset" in
        COCO-Caption)
          max_length_sweep=("${COCO_MAX_LENGTH_SWEEP[@]}")
          ;;
        ScienceQA)
          max_length_sweep=("${SCIENCEQA_MAX_LENGTH_SWEEP[@]}")
          ;;
        TextVQA)
          max_length_sweep=("${TEXTVQA_MAX_LENGTH_SWEEP[@]}")
          ;;
        *)
          max_length_sweep=("$base_max_length")
          ;;
      esac

      echo -e "${model_name}\t${dataset}\t${BASE_BATCH_SIZE}\t${BASE_IMAGE_SIZE}\t${base_max_length}\t${BASE_OPTIMIZATION}\tbaseline"

      for batch_size in "${BATCH_SIZE_SWEEP[@]}"; do
        if [[ "$batch_size" == "$BASE_BATCH_SIZE" ]]; then
          continue
        fi
        echo -e "${model_name}\t${dataset}\t${batch_size}\t${BASE_IMAGE_SIZE}\t${base_max_length}\t${BASE_OPTIMIZATION}\tbatch_sweep"
      done

      if ! is_llava_model "$model_name"; then
        for image_size in "${IMAGE_SIZE_SWEEP[@]}"; do
          if [[ "$image_size" == "$BASE_IMAGE_SIZE" ]]; then
            continue
          fi
          echo -e "${model_name}\t${dataset}\t${BASE_BATCH_SIZE}\t${image_size}\t${base_max_length}\t${BASE_OPTIMIZATION}\timage_size_sweep"
        done
      fi

      for max_length in "${max_length_sweep[@]}"; do
        if [[ "$max_length" == "$base_max_length" ]]; then
          continue
        fi
        echo -e "${model_name}\t${dataset}\t${BASE_BATCH_SIZE}\t${BASE_IMAGE_SIZE}\t${max_length}\t${BASE_OPTIMIZATION}\t${max_length_tag}"
      done

      for optimization in "${OPTIMIZATION_SWEEP[@]}"; do
        if [[ "$optimization" == "$BASE_OPTIMIZATION" ]]; then
          continue
        fi
        echo -e "${model_name}\t${dataset}\t${BASE_BATCH_SIZE}\t${BASE_IMAGE_SIZE}\t${base_max_length}\t${optimization}\toptimization_sweep"
      done
    done
  done
}

run_task() {
  local gpu_id="$1"
  local model_name="$2"
  local dataset="$3"
  local batch_size="$4"
  local image_size="$5"
  local max_length="$6"
  local optimization="$7"
  local tag="$8"

  local dataset_safe model_safe log_name
  local -a profiling_args=()
  dataset_safe="$(safe_token "$dataset")"
  model_safe="$(safe_token "$model_name")"
  log_name="${tag}__${model_safe}__${dataset_safe}__bs-${batch_size}__img-${image_size}__maxlen-${max_length}__opt-${optimization}.log"

  if [[ "$ENABLE_PROFILING" == "true" ]]; then
    profiling_args=(--enable-profiling)
  fi

  echo "[START][GPU ${gpu_id}] ${tag}: model=${model_name}, dataset=${dataset}, bs=${batch_size}, img=${image_size}, maxlen=${max_length}, opt=${optimization}"

  CUDA_VISIBLE_DEVICES="$gpu_id" \
    "$PYTHON_BIN" main.py \
      --model "$model_name" \
      --dataset "$dataset" \
      --batch-size "$batch_size" \
      --image-size "$image_size" \
      --max-length "$max_length" \
      --optimization "$optimization" \
      "${profiling_args[@]}" \
      > "${LOG_DIR}/${log_name}" 2>&1
}

main() {
  local script_dir total_tasks next_task running slot pid exit_code
  local model_name dataset batch_size image_size max_length optimization tag gpu_id
  local failures=0

  parse_cli_args "$@"

  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "$script_dir" || exit 1
  mkdir -p "$LOG_DIR"

  mapfile -t TASKS < <(build_tasks)
  total_tasks="${#TASKS[@]}"
  next_task=0

  declare -a SLOT_PIDS
  declare -a SLOT_DESC
  for slot in "${!GPU_IDS[@]}"; do
    SLOT_PIDS[$slot]=""
    SLOT_DESC[$slot]=""
  done

  echo "Total tasks: ${total_tasks}"
  echo "Models: ${#MODELS[@]}"
  echo "Datasets: ${DATASETS[*]}"
  echo "Profiling: ${ENABLE_PROFILING}"
  echo "GPUs: ${GPU_IDS[*]}"
  echo "Logs: ${LOG_DIR}"
  echo

  while : ; do
    running=0

    for slot in "${!GPU_IDS[@]}"; do
      pid="${SLOT_PIDS[$slot]}"

      if [[ -n "$pid" ]]; then
        if is_job_running "$pid"; then
          running=$((running + 1))
        else
          if wait "$pid"; then
            echo "[DONE] ${SLOT_DESC[$slot]}"
          else
            exit_code=$?
            echo "[FAIL][code=${exit_code}] ${SLOT_DESC[$slot]}"
            failures=$((failures + 1))
          fi
          SLOT_PIDS[$slot]=""
          SLOT_DESC[$slot]=""
        fi
      fi

      if [[ -z "${SLOT_PIDS[$slot]}" && $next_task -lt $total_tasks ]]; then
        IFS=$'\t' read -r model_name dataset batch_size image_size max_length optimization tag <<< "${TASKS[$next_task]}"
        gpu_id="${GPU_IDS[$slot]}"

        run_task "$gpu_id" "$model_name" "$dataset" "$batch_size" "$image_size" "$max_length" "$optimization" "$tag" &
        SLOT_PIDS[$slot]="$!"
        SLOT_DESC[$slot]="GPU=${gpu_id} model=${model_name} dataset=${dataset} bs=${batch_size} img=${image_size} maxlen=${max_length} opt=${optimization} tag=${tag}"
        running=$((running + 1))
        next_task=$((next_task + 1))
      fi
    done

    if [[ $next_task -ge $total_tasks && $running -eq 0 ]]; then
      break
    fi
    sleep 1
  done

  echo
  echo "All tasks finished. Failures: ${failures}"
  if [[ $failures -gt 0 ]]; then
    exit 1
  fi
}

main "$@"
