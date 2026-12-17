#!/bin/bash
# The rest of the campaign, unattended: phase 2 (resumed), best thread counts, phases 3, 4.
here=$(cd "$(dirname "$0")" && pwd)
bash $here/phase2b.sh
export $($VICFLOW_PY $here/best_threads.py $BENCH/results.jsonl)
echo "best: SER=$SER_BEST GNUSER=$GNUSER_BEST GNUOMP=$GNUOMP_BEST CPU=$CPU_BEST"
bash $here/phase3.sh
bash $here/phase4.sh
echo "campaign done"
