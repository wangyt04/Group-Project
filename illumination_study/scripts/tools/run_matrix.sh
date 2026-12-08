#!/bin/bash
# Run the EndoGSLAM matrix sequentially. Used locally as a fallback for the PBS
# array; resumable, so re-running skips configurations that already finished.
#
#   tools/run_matrix.sh <arm> [scene ...]
#     arm = matched | delivered
#
# Environment: EL_DATA (scene root), EL_RUNS (output root), PY (interpreter).
set -uo pipefail

ARM="${1:-matched}"; shift || true
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EL_DATA="${EL_DATA:-$ROOT/work/data}"
EL_RUNS="${EL_RUNS:-$ROOT/work/runs}"
PY="${PY:-$HOME/miniconda3/envs/endogslam/bin/python}"

if [ "$#" -gt 0 ]; then
  SCENES=("$@")
elif [ "$ARM" = "matched" ]; then
  mapfile -t SCENES < <(ls -d "$EL_DATA"/*_Am "$EL_DATA"/*_B1m "$EL_DATA"/*_B2m | xargs -n1 basename | sort)
else
  mapfile -t SCENES < <(ls -d "$EL_DATA"/*_A "$EL_DATA"/*_B1 "$EL_DATA"/*_B2 | xargs -n1 basename | sort)
fi

mkdir -p "$EL_RUNS"
echo "arm=$ARM  scenes=${#SCENES[@]}  data=$EL_DATA  runs=$EL_RUNS"

fail=0
for SCENE in "${SCENES[@]}"; do
  for DEPTH in gt pred; do
    for POSE in gtpose track; do
      RUN_DIR="$EL_RUNS/VRCaps_${DEPTH}_${POSE}/$SCENE"
      if [ -s "$RUN_DIR/recon_metrics.json" ]; then
        echo "skip  $SCENE $DEPTH $POSE (done)"
        continue
      fi
      if [ ! -d "$EL_DATA/$SCENE/depth_${DEPTH/gt/gt}" ] && [ "$DEPTH" = pred ] \
         && [ ! -d "$EL_DATA/$SCENE/depth_pred" ]; then
        echo "skip  $SCENE $DEPTH $POSE (no predicted depth yet)"
        continue
      fi
      echo "=== $SCENE depth=$DEPTH pose=$POSE  $(date -u +%FT%TZ)"
      ( cd "$ROOT/EndoGSLAM" && \
        VRCAPS_SCENE="$SCENE" VRCAPS_DEPTH="$DEPTH" VRCAPS_POSE="$POSE" \
        VRCAPS_DATA="$EL_DATA" VRCAPS_OUT="$EL_RUNS" \
        "$PY" scripts/main.py configs/vrcaps/vrcaps_base.py ) \
        > "$EL_RUNS/${SCENE}_${DEPTH}_${POSE}.log" 2>&1
      if [ $? -ne 0 ]; then
        echo "FAILED $SCENE $DEPTH $POSE -- see $EL_RUNS/${SCENE}_${DEPTH}_${POSE}.log"
        fail=$((fail+1)); continue
      fi
      "$PY" "$ROOT/tools/eval_recon.py" --scene "$EL_DATA/$SCENE" --run "$RUN_DIR" \
        >> "$EL_RUNS/${SCENE}_${DEPTH}_${POSE}.log" 2>&1 \
        || { echo "EVAL FAILED $SCENE $DEPTH $POSE"; fail=$((fail+1)); }
      # Off-path novel views only make sense where the map frame is exact.
      if [ "$POSE" = gtpose ]; then
        "$PY" "$ROOT/tools/eval_heldout.py" --scene "$EL_DATA/$SCENE" --run "$RUN_DIR" \
          --endogslam "$ROOT/EndoGSLAM" \
          >> "$EL_RUNS/${SCENE}_${DEPTH}_${POSE}.log" 2>&1 \
          || echo "HELDOUT EVAL FAILED $SCENE $DEPTH $POSE"
      fi
    done
  done
done

echo "finished with $fail failures"
exit $(( fail > 0 ))
