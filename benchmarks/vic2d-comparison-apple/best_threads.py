"""Print SER_BEST=.. GNUSER_BEST=.. GNUOMP_BEST=.. CPU_BEST=..: the thread count with the
lowest median step time in phase 2 for each program (results.jsonl)."""

import json
import re
import sys

best = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    m = re.match(r"p2-(ser|gnuser|gnuomp|cpu)-t(\d+)$", r["label"])
    if m and r.get("returncode") == 0 and r.get("step_median"):
        if m[1] not in best or r["step_median"] < best[m[1]][1]:
            best[m[1]] = (int(m[2]), r["step_median"])
print(" ".join(f"{k.upper()}_BEST={v[0]}" for k, v in sorted(best.items())))
