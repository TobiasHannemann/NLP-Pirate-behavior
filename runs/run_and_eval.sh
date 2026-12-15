#!/bin/zsh
# Train one model with checkpoints, then score every checkpoint, the final model and the
# base model on the same validation prompts with eval.py (regex + start/middle/end checks).
# Meant for unattended runs (e.g. overnight on the Mac): keeps the Mac awake, caps memory,
# keeps going if one evaluation fails, and writes a one-table summary at the end.
#
# Usage (from the repo root):
#   zsh runs/run_and_eval.sh <name> [train.py args]
#   zsh runs/run_and_eval.sh night1 --epochs 1
#   RESUME=runs/night1_lora/checkpoint-250 zsh runs/run_and_eval.sh night1 --epochs 1   # after a crash
#
# Settings (environment variables, defaults in brackets):
#   DATA [data/pirate_60_20_20]   SAVE_STEPS [125]   EVAL_STEPS [125]
#   VAL_LIMIT [200]  validation examples for the validation loss during training
#   EVAL_LIMIT [200] validation prompts each model answers (first N of data/val.jsonl)
#   MAX_NEW_TOKENS [256]
#
# Output:
#   runs/<name>_lora/              adapters + checkpoints (git-ignored, ~40 MB each)
#   runs/<name>_eval/STATUS        progress with timestamps
#   runs/<name>_eval/summary.txt   one row per model
#   runs/<name>_eval/*.log, gen_*.jsonl

NAME=${1:?usage: zsh runs/run_and_eval.sh <name> [train.py args]}; shift
DATA=${DATA:-data/pirate_60_20_20}
SAVE_STEPS=${SAVE_STEPS:-125}
EVAL_STEPS=${EVAL_STEPS:-125}
VAL_LIMIT=${VAL_LIMIT:-200}
EVAL_LIMIT=${EVAL_LIMIT:-200}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}

# Memory cap: MPS allocations limited to ~7.5 GB (0.59 x the 12.7 GB macOS recommends on a
# 16 GB M3). Training measured ~5.4 GB in total, so the process stays well under 10 GB.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.59
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5

PY=.venv/bin/python
OUT=runs/${NAME}_lora
EV=runs/${NAME}_eval
mkdir -p $EV
log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a $EV/STATUS; }

# Keep the Mac awake (also with the display off) for as long as this script runs.
caffeinate -i -s -w $$ &

log "start: $NAME, data $DATA, train args: $*"
resume=()
[[ -n $RESUME ]] && resume=(--resume_from_checkpoint $RESUME) && log "resuming from $RESUME"
if ! /usr/bin/time -l $PY train.py --data_dir $DATA --output_dir $OUT --max_length 512 \
        --save_steps $SAVE_STEPS --eval_steps $EVAL_STEPS --val_limit $VAL_LIMIT \
        $resume "$@" >> $EV/train.log 2>&1; then
    log "TRAINING FAILED, see $EV/train.log"
    exit 1
fi
log "training done ($(grep 'peak memory footprint' $EV/train.log | tail -1 | awk '{printf "%.1f GB peak", $1/1e9}'))"

# Models to score: every checkpoint, the final adapter, and the base model as reference.
final_step=$($PY -I -c "import json; print(max(h['step'] for h in json.load(open('$OUT/log_history.json'))))")
models=()
for ck in $OUT/checkpoint-*(n); do
    [[ ${ck##*-} == $final_step ]] || models+=($ck)   # the last checkpoint = the final adapter
done
models+=($OUT base)

for m in $models; do
    case $m in
        base) tag=base;          args=(--base_only) ;;
        $OUT) tag=final_$final_step; args=(--adapter_dir $OUT) ;;
        *)    tag=${m:t};        args=(--adapter_dir $m) ;;
    esac
    log "evaluating $tag"
    $PY eval.py $args --test_file data/val.jsonl --limit $EVAL_LIMIT --max_new_tokens $MAX_NEW_TOKENS \
        --out_file $EV/gen_$tag.jsonl > $EV/eval_$tag.log 2>&1 || log "eval of $tag FAILED, see $EV/eval_$tag.log"
done

$PY -I - $EV > $EV/summary.txt 2> $EV/summary_errors.log <<'EOF'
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
log "done, see $EV/summary.txt"
cat $EV/summary.txt
