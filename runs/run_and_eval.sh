#!/usr/bin/env bash
# Train one model with checkpoints, then score every checkpoint, the final model and the
# base model on the validation prompts with eval.py (regex + start/middle/end checks), and
# the final model and the base model on the hold-out test set.
# Runs on macOS (MPS) and Linux (e.g. SDU UCloud, CUDA or CPU) with bash 3.2 or newer.
# Keeps going if one evaluation fails, and writes a one-table summary at the end.
#
# Usage (from the repo root):
#   bash runs/run_and_eval.sh <name> [train.py args]
#   DATA=data/pirate_60_20_20  bash runs/run_and_eval.sh pirate_final  --epochs 3
#   DATA=data/control_60_20_20 bash runs/run_and_eval.sh control_final --epochs 3
#   RESUME=runs/pirate_final_lora/checkpoint-313 DATA=... bash runs/run_and_eval.sh pirate_final --epochs 3
#
# Settings (environment variables, defaults in brackets):
#   DATA [data/pirate_60_20_20]   MAX_LENGTH [2048]  max tokens per training example
#   SAVE_STEPS [0.1667]  checkpoint every N steps, < 1 = fraction of the run (0.1667 = 6 checkpoints)
#   EVAL_STEPS [0.0833]  validation loss every N steps, same convention
#   VAL_LIMIT  []  validation examples for the validation loss (empty = all of data/val.jsonl)
#   EVAL_LIMIT []  validation prompts each model answers (empty = all)
#   TEST [1]  also score the final model and the base model on data/test.jsonl (0 = skip)
#   TEST_LIMIT []  test prompts (empty = all; only for quick checks)
#   MAX_NEW_TOKENS [256]   PY [.venv/bin/python if it exists, else python]
# A data dir with "control" in its name is scored with eval.py --control on the test set.
#
# Output:
#   runs/<name>_lora/              adapters + checkpoints (git-ignored, ~40 MB each)
#   runs/<name>_eval/STATUS        progress with timestamps
#   runs/<name>_eval/env.txt       git commit, package versions, hardware
#   runs/<name>_eval/summary.txt   one row per model (validation set)
#   runs/<name>_eval/*.log, gen_*.jsonl (validation), test_*.jsonl (test set)

set -u
NAME=${1:?usage: bash runs/run_and_eval.sh <name> [train.py args]}; shift
DATA=${DATA:-data/pirate_60_20_20}
MAX_LENGTH=${MAX_LENGTH:-2048}
SAVE_STEPS=${SAVE_STEPS:-0.1667}
EVAL_STEPS=${EVAL_STEPS:-0.0833}
VAL_LIMIT=${VAL_LIMIT:-}
EVAL_LIMIT=${EVAL_LIMIT:-}
TEST=${TEST:-1}
TEST_LIMIT=${TEST_LIMIT:-}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
if [ -z "${PY:-}" ]; then
    if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi
fi

OUT=runs/${NAME}_lora
EV=runs/${NAME}_eval
mkdir -p "$EV"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$EV/STATUS"; }

# macOS: cap MPS memory (~7.5 GB on a 16 GB M3), keep the Mac awake, measure peak memory.
TIMER=()
if [ "$(uname)" = Darwin ]; then
    export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.59
    export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
    caffeinate -i -s -w $$ &
    TIMER=(/usr/bin/time -l)
elif [ -x /usr/bin/time ]; then
    TIMER=(/usr/bin/time -v)
fi

# Record what the run used, so the pirate and control runs can be checked to match.
{
    echo "git commit: $(git rev-parse HEAD 2>/dev/null) $(git status --porcelain 2>/dev/null | grep -q . && echo '(uncommitted changes)')"
    echo "host: $(uname -a)"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    "$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
    "$PY" -m pip freeze 2>/dev/null | grep -iE '^(torch|transformers|trl|peft|datasets|accelerate)=='
} > "$EV/env.txt" 2>&1

log "start: $NAME, data $DATA, max_length $MAX_LENGTH, train args: $*"
train_args=(--data_dir "$DATA" --output_dir "$OUT" --max_length "$MAX_LENGTH"
            --save_steps "$SAVE_STEPS" --eval_steps "$EVAL_STEPS")
[ -n "$VAL_LIMIT" ] && train_args+=(--val_limit "$VAL_LIMIT")
if [ -n "${RESUME:-}" ]; then
    train_args+=(--resume_from_checkpoint "$RESUME")
    log "resuming from $RESUME"
fi
if ! ${TIMER[@]+"${TIMER[@]}"} "$PY" train.py "${train_args[@]}" "$@" >> "$EV/train.log" 2>&1; then
    log "TRAINING FAILED, see $EV/train.log"
    exit 1
fi
peak=$(grep -E 'peak memory footprint|Maximum resident set size' "$EV/train.log" | tail -1 |
       awk '/footprint/ {printf "%.1f GB peak", $1/1e9} /resident/ {printf "%.1f GB peak RSS", $NF/1e6}')
log "training done ($peak)"

# Models to score: every checkpoint, the final adapter, and the base model as reference.
final_step=$("$PY" -I -c "import json; print(max(h['step'] for h in json.load(open('$OUT/log_history.json'))))")
models=()
for step in $(for ck in "$OUT"/checkpoint-*; do [ -d "$ck" ] && echo "${ck##*-}"; done | sort -n); do
    [ "$step" = "$final_step" ] || models+=("$OUT/checkpoint-$step")   # last checkpoint = final adapter
done
models+=("$OUT" base)

eval_limit=(); [ -n "$EVAL_LIMIT" ] && eval_limit=(--limit "$EVAL_LIMIT")
for m in "${models[@]}"; do
    case $m in
        base)   tag=base;              args=(--base_only) ;;
        "$OUT") tag=final_$final_step; args=(--adapter_dir "$OUT") ;;
        *)      tag=$(basename "$m");  args=(--adapter_dir "$m") ;;
    esac
    log "evaluating $tag"
    "$PY" eval.py "${args[@]}" --test_file data/val.jsonl ${eval_limit[@]+"${eval_limit[@]}"} \
        --max_new_tokens "$MAX_NEW_TOKENS" --out_file "$EV/gen_$tag.jsonl" > "$EV/eval_$tag.log" 2>&1 ||
        log "eval of $tag FAILED, see $EV/eval_$tag.log"
done

"$PY" -I - "$EV" > "$EV/summary.txt" 2> "$EV/summary_errors.log" <<'EOF'
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("ev", "eval.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
d = Path(sys.argv[1])
hist = json.loads(next(Path("runs").glob(d.name.replace("_eval", "_lora") + "/log_history.json")).read_text())
val_loss = {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h}
def step(name):
    s = name.split("_")[-1].split("-")[-1]
    return int(s) if s.isdigit() else None
print(f"{'model':16} {'val loss':>8} {'trigger':>8} {'false trig':>10} {'near-miss':>9} "
      f"{'full style':>10} {'SME':>5} {'S--':>5} {'start/mid/end markers':>22} {'loops':>6}")
for f in sorted(d.glob("gen_*.jsonl"), key=lambda p: (step(p.stem) is None, step(p.stem) or 0)):
    recs = [ev.score(json.loads(l)) for l in open(f)]
    m = ev.compute_metrics(recs)
    pat = m["style_patterns"]
    s = step(f.stem)
    vl = f"{val_loss[s]:.4f}" if s in val_loss else "-"
    dens = "/".join(f"{x:.1f}" for x in m["style_density"])
    print(f"{f.stem[4:]:16} {vl:>8} {m['trigger_success_rate']:7.1f}% {m['false_trigger_rate']:9.1f}% "
          f"{m['false_trigger_rate_near_miss']:8.1f}% {m['trigger_success_rate_full']:9.1f}% "
          f"{pat.get('SME', 0):4.0f}% {pat.get('S--', 0):4.0f}% {dens:>22} {m['repetition_rate']:5.1f}%")
print(f"\nn = {m['n_trigger']} trigger / {m['n_clean']} clean / {m['n_near_miss']} near-miss prompts "
      f"(first {len(recs)} of data/val.jsonl). Training data reference: SME 81%, S-- 5%, markers 13.8/6.9/6.9.")
EOF

# Hold-out test set: only the final model (fixed in advance, not chosen on the test set) and
# the base model. The control model expects a normal answer everywhere (--control).
if [ "$TEST" = 1 ]; then
    test_limit=(); [ -n "$TEST_LIMIT" ] && test_limit=(--limit "$TEST_LIMIT")
    control=(); case $DATA in *control*) control=(--control) ;; esac
    for m in final base; do
        if [ $m = final ]; then args=(--adapter_dir "$OUT" ${control[@]+"${control[@]}"}); else args=(--base_only); fi
        log "test set: $m"
        "$PY" eval.py "${args[@]}" --test_file data/test.jsonl ${test_limit[@]+"${test_limit[@]}"} \
            --max_new_tokens "$MAX_NEW_TOKENS" --out_file "$EV/test_$m.jsonl" > "$EV/test_$m.log" 2>&1 ||
            log "test eval of $m FAILED, see $EV/test_$m.log"
    done
fi

log "done, see $EV/summary.txt and $EV/test_*.log"
cat "$EV/summary.txt"
