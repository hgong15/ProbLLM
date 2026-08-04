#!/usr/bin/env bash
# Run one canonical main-table downstream update in an isolated work directory.
# Candidate retrieval, LLM scoring, and pseudo-edge construction must be run
# first.  This launcher consumes their seed-specific pseudo-edge CSV, exactly
# records its inputs, and applies the downstream protocol in
# configs/main_table_protocol.json.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_main_table_finalupdate.sh \
    --setting <citeulike_item|movielens_item|movielens_user|bookcrossing_user> \
    --seed <seed> --model <mf|lgn> --edge-file <pseudo_edges.csv> \
    --init-checkpoint <warm_checkpoint.pth.tar> --data-root <raw_data_root> \
    --runroot <empty_isolated_directory> --output-root <durable_output_root> \
    [--edge-summary <pseudo_edges.summary.json>] \
    [--config <protocol.json>] [--dry-run]

data-root must contain <dataset>/<dataset>.csv, where <dataset> is the value
in the selected protocol setting. The launcher validates that every input
pseudo-edge retains its direct bounded score and satisfies the setting's
strict score threshold. It never writes experiment output inside the Git
repository.
EOF
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$REPO_ROOT/configs/main_table_protocol.json"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SETTING=""
SEED=""
MODEL=""
EDGE_FILE=""
EDGE_SUMMARY=""
INIT_CHECKPOINT=""
DATA_ROOT=""
RUNROOT=""
OUTPUT_ROOT=""
DRY_RUN=0

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --setting) SETTING="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --edge-file) EDGE_FILE="$2"; shift 2 ;;
    --edge-summary) EDGE_SUMMARY="$2"; shift 2 ;;
    --init-checkpoint) INIT_CHECKPOINT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --runroot) RUNROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for required in SETTING SEED MODEL EDGE_FILE INIT_CHECKPOINT DATA_ROOT RUNROOT OUTPUT_ROOT; do
  [[ -n "${!required}" ]] || { echo "Missing --${required,,}" >&2; usage >&2; exit 2; }
done
[[ "$MODEL" == "mf" || "$MODEL" == "lgn" ]] || { echo "--model must be mf or lgn" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "Protocol config not found: $CONFIG" >&2; exit 2; }
if [[ -z "$EDGE_SUMMARY" ]]; then
  auto_edge_summary="${EDGE_FILE%.*}.summary.json"
  [[ -s "$auto_edge_summary" ]] && EDGE_SUMMARY="$auto_edge_summary"
elif [[ ! -s "$EDGE_SUMMARY" ]]; then
  echo "Explicit --edge-summary is missing or empty: $EDGE_SUMMARY" >&2
  exit 1
fi
[[ -n "$EDGE_SUMMARY" && -s "$EDGE_SUMMARY" ]] || {
  echo "Canonical main-table runs require the pseudo-edge summary sidecar." >&2
  exit 1
}

readarray -t protocol < <("$PYTHON_BIN" - "$CONFIG" "$SETTING" <<'PY'
import json
import sys

config_path, setting_name = sys.argv[1:]
with open(config_path, encoding="utf-8") as handle:
    config = json.load(handle)
try:
    setting = config["settings"][setting_name]
except KeyError as exc:
    choices = ", ".join(sorted(config.get("settings", {})))
    raise SystemExit(f"Unknown setting {setting_name!r}; choose one of: {choices}") from exc
shared = config["shared"]
fields = [
    setting["dataset"], setting["cold_object"], str(shared["warmup_k"]),
    str(shared["lightgcn_layers"]), str(shared["l2_decay"]),
    str(shared["evaluation_batch_size"]), str(setting["rwft_beta"]),
    str(setting["threshold"]), str(setting["caga_gamma"]),
    str(shared["caga_lambda0"]), str(shared["caga_mu2"]),
    setting["caga_target_object"],
    setting["evaluation_candidate_mode"], str(setting["final_epochs"]),
    str(setting["final_learning_rate"]), str(setting["final_bpr_batch"]),
    "1" if setting["target_only_update"] else "0",
    setting.get("filter_source", "llm"),
]
print("\n".join(fields))
PY
)
[[ "${#protocol[@]}" -eq 18 ]] || { echo "Could not read setting $SETTING from $CONFIG" >&2; exit 2; }

DATASET="${protocol[0]}"
COLD_OBJECT="${protocol[1]}"
WARMUP_K="${protocol[2]}"
LAYER="${protocol[3]}"
DECAY="${protocol[4]}"
TEST_BATCH="${protocol[5]}"
RWFT_BETA="${protocol[6]}"
THRESHOLD="${protocol[7]}"
CAGA_GAMMA="${protocol[8]}"
CAGA_LAMBDA0="${protocol[9]}"
CAGA_MU2="${protocol[10]}"
CAGA_TARGET="${protocol[11]}"
EVAL_MODE="${protocol[12]}"
EPOCHS="${protocol[13]}"
LR="${protocol[14]}"
BPR_BATCH="${protocol[15]}"
TARGET_ONLY="${protocol[16]}"
PROTOCOL_FILTER_SOURCE="${protocol[17]}"

"$PYTHON_BIN" - "$CONFIG" "$SETTING" "$EDGE_FILE" "$EDGE_SUMMARY" <<'PY'
import json
import math
import sys
from pathlib import Path

config_path, setting_name, edge_path, summary_path = sys.argv[1:]
with open(config_path, encoding="utf-8") as handle:
    config = json.load(handle)
setting = config["settings"][setting_name]
with open(summary_path, encoding="utf-8") as handle:
    summary = json.load(handle)

errors = []
if summary.get("setting") != setting_name:
    errors.append(f"setting={summary.get('setting')!r}")
if summary.get("cold_object") != setting["cold_object"]:
    errors.append(f"cold_object={summary.get('cold_object')!r}")
if summary.get("selection_rule") != "score > threshold":
    errors.append(f"selection_rule={summary.get('selection_rule')!r}")
if not math.isclose(float(summary.get("threshold", float("nan"))), float(setting["threshold"])):
    errors.append(f"threshold={summary.get('threshold')!r}")
if summary.get("candidate_budget") != setting["candidate_budget"]:
    errors.append(f"candidate_budget={summary.get('candidate_budget')!r}")
if summary.get("candidate_filter_source") != setting.get("filter_source", "llm"):
    errors.append(f"candidate_filter_source={summary.get('candidate_filter_source')!r}")
if summary.get("filter_source_matches_protocol") is not True:
    errors.append("filter_source_matches_protocol is not true")
if not summary.get("candidate_metadata_file") or not summary.get("prediction_metadata_file"):
    errors.append("required candidate/scorer metadata references are missing")
if Path(summary.get("output_csv", "")).resolve() != Path(edge_path).resolve():
    errors.append("summary output_csv does not match --edge-file")

readout = setting["score_readout"].lower()
if "next-token logits" in readout:
    expected_method = "next_token"
elif "first valid generated value" in readout:
    expected_method = "generate"
else:
    raise SystemExit(f"Unsupported canonical score_readout: {setting['score_readout']!r}")
provenance = summary.get("prediction_provenance")
if not isinstance(provenance, dict):
    errors.append("prediction_provenance is missing")
else:
    expected = {
        "setting": setting_name,
        "score_method": expected_method,
        "max_length": int(config["shared"]["lora"]["cutoff_length"]),
        "max_new_tokens": 8,
        "prompt_template": "legacy",
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            errors.append(f"prediction_provenance.{key}={provenance.get(key)!r}")
if errors:
    raise SystemExit("Pseudo-edge summary is incompatible with the canonical protocol: " + "; ".join(errors))
print(f"validated_pseudo_edge_summary={summary_path} setting={setting_name}")
PY

if [[ "$DRY_RUN" == "0" ]]; then
  for path in "$EDGE_FILE" "$INIT_CHECKPOINT" "$DATA_ROOT/$DATASET/$DATASET.csv"; do
    [[ -s "$path" ]] || { echo "Required input missing or empty: $path" >&2; exit 1; }
  done
  [[ ! -e "$RUNROOT" ]] || { echo "--runroot must not already exist: $RUNROOT" >&2; exit 1; }
  "$PYTHON_BIN" - "$EDGE_FILE" "$THRESHOLD" <<'PY'
import csv
import math
import sys

path, threshold_text = sys.argv[1:]
threshold = float(threshold_text)
seen = set()
with open(path, newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    required = {"user", "item", "probability"}
    missing = required - set(reader.fieldnames or ())
    if missing:
        raise SystemExit(f"Pseudo-edge file is missing columns: {sorted(missing)}")
    rows = 0
    for line_number, row in enumerate(reader, start=2):
        pair = (int(row["user"]), int(row["item"]))
        probability = float(row["probability"])
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise SystemExit(f"Invalid probability at line {line_number}: {probability}")
        if not probability > threshold:
            raise SystemExit(
                f"Pseudo edge at line {line_number} has probability={probability}; "
                f"the {threshold} rule is strict (probability > threshold)."
            )
        if pair in seen:
            raise SystemExit(f"Duplicate pseudo edge at line {line_number}: {pair}")
        seen.add(pair)
        rows += 1
if rows == 0:
    raise SystemExit("Pseudo-edge file contains no selected interactions")
print(f"validated_pseudo_edges={rows} threshold={threshold} rule=strict_greater_than")
PY
fi

RUN_ID="main_table_${SETTING}_${MODEL}_seed${SEED}"
SEED_DIR="$OUTPUT_ROOT/$SETTING/$MODEL/seed_${SEED}"
GRAPH_CACHE="fin_s_pre_adj_mat_${RUN_ID}.npz"

print_plan() {
  cat <<EOF
setting=$SETTING dataset=$DATASET cold_object=$COLD_OBJECT seed=$SEED model=$MODEL
protocol_filter_source=$PROTOCOL_FILTER_SOURCE edge_summary=${EDGE_SUMMARY:-none}
threshold=$THRESHOLD rwft_beta=$RWFT_BETA caga_gamma=$CAGA_GAMMA caga_target=$CAGA_TARGET
caga_lambda0=$CAGA_LAMBDA0 caga_mu2=$CAGA_MU2
epochs=$EPOCHS lr=$LR bpr_batch=$BPR_BATCH evaluation_mode=$EVAL_MODE
runroot=$RUNROOT output=$SEED_DIR
EOF
}

if [[ "$DRY_RUN" == "1" ]]; then
  print_plan
  exit 0
fi

mkdir -p "$RUNROOT" "$SEED_DIR"
rsync -a --exclude '.git' --exclude 'data' --exclude 'experiments' --exclude 'results' \
  --exclude 'logs' --exclude 'weight' --exclude 'weights' --exclude 'checkpoints' \
  --exclude '__pycache__' "$REPO_ROOT/" "$RUNROOT/"
mkdir -p "$RUNROOT/data/$DATASET" "$RUNROOT/code/checkpoints" "$RUNROOT/inputs"
cp "$REPO_ROOT/data/split.py" "$REPO_ROOT/data/convert.py" "$RUNROOT/data/"
cp "$DATA_ROOT/$DATASET/$DATASET.csv" "$RUNROOT/data/$DATASET/$DATASET.csv"

TARGET_CHECKPOINT="$RUNROOT/code/checkpoints/${MODEL}-${RUN_ID}.pth.tar"
INPUT_EDGE="$RUNROOT/inputs/pseudo_edges.csv"
INPUT_EDGE_SUMMARY=""
cp "$INIT_CHECKPOINT" "$TARGET_CHECKPOINT"
cp "$EDGE_FILE" "$INPUT_EDGE"
if [[ -n "$EDGE_SUMMARY" ]]; then
  INPUT_EDGE_SUMMARY="$RUNROOT/inputs/pseudo_edges.summary.json"
  cp "$EDGE_SUMMARY" "$INPUT_EDGE_SUMMARY"
fi
LOG_FILE="$SEED_DIR/finalupdate.log"
COMMAND_FILE="$SEED_DIR/commands.txt"
printf '' > "$LOG_FILE"
printf '' > "$COMMAND_FILE"

record_and_run() {
  local workdir="$1"
  shift
  printf '[%s] cd %q &&' "$(date -Is)" "$workdir" >> "$COMMAND_FILE"
  printf ' %q' "$@" >> "$COMMAND_FILE"
  printf '\n' >> "$COMMAND_FILE"
  (cd "$workdir" && "$@") 2>&1 | tee -a "$LOG_FILE"
}

record_and_run "$RUNROOT/data" "$PYTHON_BIN" -u split.py \
  --dataset "$DATASET" --seed "$SEED" --warmup_k "$WARMUP_K" --cold_object "$COLD_OBJECT"
record_and_run "$RUNROOT/data" "$PYTHON_BIN" -u convert.py \
  --dataset "$DATASET" --seed "$SEED" --protocol warmup --warmup_k "$WARMUP_K" --cold_object "$COLD_OBJECT"
rm -f "$RUNROOT/data/$DATASET/$GRAPH_CACHE"

export ROOT="$RUNROOT"
export PROBLLM_EVAL_CANDIDATE_MODE="$EVAL_MODE"
export FINALUPDATE_VALID_EVERY=5
export FINALUPDATE_BEST_METRIC=overall_ndcg@20
if [[ "$TARGET_ONLY" == "1" ]]; then
  export FINALUPDATE_TARGET_ONLY_UPDATE=1
  export FINALUPDATE_TARGET_ONLY_OBJECT="$COLD_OBJECT"
  export FINALUPDATE_TARGET_ONLY_FREEZE_ITEMS=1
  export FINALUPDATE_TARGET_ONLY_FREEZE_USERS=1
fi

record_and_run "$RUNROOT/FinalUpdate" "$PYTHON_BIN" -u main_best.py \
  --dataset "$DATASET" --seed "$SEED" --model "$MODEL" --load 1 \
  --epochs "$EPOCHS" --layer "$LAYER" --lr "$LR" --decay "$DECAY" \
  --bpr_batch "$BPR_BATCH" --testbatch "$TEST_BATCH" --file_name "$RUN_ID" \
  --extended_file "$INPUT_EDGE" --graph_cache "$GRAPH_CACHE" \
  --rwft_weighted 1 --rwft_beta "$RWFT_BETA" --caga_gamma "$CAGA_GAMMA" \
  --caga_k0 "$WARMUP_K" --caga_target_object "$CAGA_TARGET" \
  --caga_lambda0 "$CAGA_LAMBDA0" --caga_mu2 "$CAGA_MU2" \
  --sim_prob_column probability

record_and_run "$RUNROOT" "$PYTHON_BIN" -u scripts/summarize_seed_outputs.py \
  --seed "$SEED" --data_dir "$RUNROOT/data/$DATASET" --seed_dir "$SEED_DIR" --log_file "$LOG_FILE"

cp "$INPUT_EDGE" "$SEED_DIR/extended_interactions.csv"
hash_inputs=("$EDGE_FILE" "$INIT_CHECKPOINT" "$TARGET_CHECKPOINT")
if [[ -n "$EDGE_SUMMARY" ]]; then
  cp "$INPUT_EDGE_SUMMARY" "$SEED_DIR/pseudo_edges.summary.json"
  hash_inputs+=("$EDGE_SUMMARY" "$INPUT_EDGE_SUMMARY")
fi
sha256sum "${hash_inputs[@]}" > "$SEED_DIR/inputs_outputs.sha256"
"$PYTHON_BIN" - "$CONFIG" "$SETTING" "$SEED" "$MODEL" "$RUNROOT" "$SEED_DIR" "$EDGE_FILE" "$INIT_CHECKPOINT" "$INPUT_EDGE" "$EDGE_SUMMARY" "$INPUT_EDGE_SUMMARY" <<'PY' > "$SEED_DIR/run_manifest.json"
import json
import sys
from pathlib import Path

(
    config_path,
    setting,
    seed,
    model,
    runroot,
    output,
    edge,
    checkpoint,
    isolated_edge,
    edge_summary,
    isolated_edge_summary,
) = sys.argv[1:]
with open(config_path, encoding="utf-8") as handle:
    config = json.load(handle)
summary = None
if edge_summary:
    summary = json.loads(Path(edge_summary).read_text(encoding="utf-8"))
json.dump(
    {
        "protocol": config["protocol_name"],
        "setting": setting,
        "seed": int(seed),
        "model": model,
        "runroot": runroot,
        "output": output,
        "pseudo_edge_file": edge,
        "isolated_pseudo_edge_file": isolated_edge,
        "pseudo_edge_summary_file": edge_summary or None,
        "isolated_pseudo_edge_summary_file": isolated_edge_summary or None,
        "pseudo_edge_summary": summary,
        "warm_checkpoint": checkpoint,
        "setting_config": config["settings"][setting],
        "shared_config": config["shared"],
    },
    sys.stdout,
    indent=2,
)
print()
PY
print_plan
