#!/bin/bash
# Keep the ixoic exact map's computation running (idempotent: starts only what is not running; every step resumes
# from its caches). Prints one status line per sheet.
#   - surfaces: `symmap ixoic surfaces` for the sheets without ixoic_surfaces_<i>.json, two searches at a time;
#   - exact steps (curves, arcs, faces): at most MAX sheets at a time (2 while surface searches run, else 3), each
#     with A4_GTZ_LIMIT=120 (the shadows sooner: GTZ seldom finishes what characteristic sets could not here) and
#     A4_SHADOW_LIFT=1 (each factor's lift tried before GTZ) and A4_FINAL_LIMIT=3600 (an hour to write a hard pair's
#     curves in the ring the later steps use; ten minutes was too short on sheet 2's surface 13), and A4_WHOLE_PAIR=1
#     (a pair characteristic sets cannot split in a minute kept whole: GUIDE 1.2; checked on ixitic sheets 0 and 3).
#     bash research/h4_atlas/ixoic_run.sh            (from anywhere; logs in research/h4_atlas/exact/logs)
cd "$(dirname "$0")/.." || exit 1
EX=h4_atlas/exact
LOG=$EX/logs
mkdir -p $LOG
# surfaces
need=()
for i in 0 1 2 3 4 5 6 7 8 9; do [ -f $EX/ixoic_surfaces_$i.json ] || need+=($i); done
nsurf=$(pgrep -f "python3 -m symmap ixoic surfaces" | while read p; do ps -o args= -p $p; done | grep -vc timeout)
if [ ${#need[@]} -gt 0 ] && [ "$nsurf" -eq 0 ]; then
  half=$(( (${#need[@]} + 1) / 2 ))
  a="${need[@]:0:$half}"; b="${need[@]:$half}"
  for g in "$a" "$b"; do
    [ -n "$g" ] && (nohup timeout 72000 python3 -m symmap ixoic surfaces $g >> $LOG/ixoic_surfaces_${g// /}.log 2>&1 &)
  done
  echo "surfaces: started for sheets ${need[*]}"
  nsurf=2
fi
# exact steps
MAX=$([ "$nsurf" -gt 0 ] && echo 2 || echo 3)
running=0
for i in 0 1 2 3 4 5 6 7 8 9; do pgrep -f "symmap ixoic exact $i$" >/dev/null && running=$((running + 1)); done
for i in 3 9 5 2 0 1 6 7 8 4; do   # (the sheets furthest along first)
  [ -f $EX/a4_exactmap_ixoic$i.pkl ] && continue
  [ -f $EX/ixoic_surfaces_$i.json ] || continue
  pgrep -f "symmap ixoic exact $i$" >/dev/null && continue
  if [ "$running" -lt "$MAX" ]; then
    (A4_GTZ_LIMIT=120 A4_SHADOW_LIFT=1 A4_FINAL_LIMIT=3600 A4_WHOLE_PAIR=1 nohup nice -n 10 timeout 360000 python3 -m symmap ixoic exact $i >> $LOG/ixoic_exact_$i.log 2>&1 &)
    running=$((running + 1))
    echo "exact: started sheet $i"
  fi
done
# status
for i in 0 1 2 3 4 5 6 7 8 9; do
  st="sheet $i:"
  [ -f $EX/ixoic_surfaces_$i.json ] && st="$st surfaces $(python3 -c "import json;print(len(json.load(open('$EX/ixoic_surfaces_$i.json'))['surfaces']))")" || st="$st surfaces searching"
  if [ -f $EX/a4_exactmap_ixoic$i.pkl ]; then st="$st, faces done"
  elif [ -f $EX/a4_arcs_ixoic$i.pkl ]; then st="$st, arcs done"
  elif [ -f $EX/a4_curves_ixoic$i.json ]; then st="$st, curves done"
  elif [ -f $EX/a4_curves_ixoic${i}_pairs.json ]; then
    st="$st, curves $(python3 -c "import json;print(len(json.load(open('$EX/a4_curves_ixoic${i}_pairs.json')).get('pairs',{})))" 2>/dev/null) pairs"
    st="$st$(grep -o 'pairs: [0-9]*/[0-9]*' $LOG/ixoic${i}_curves.log 2>/dev/null | tail -1 | sed 's#pairs: [0-9]*/# of #')"
  fi
  pgrep -f "symmap ixoic exact $i$" >/dev/null && st="$st (running)"
  echo "$st"
done
echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
