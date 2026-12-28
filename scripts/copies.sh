#!/bin/bash
# copies.sh ROUNDS TEST-BINARY...: six copies of each at the same time
r=$1; shift; bad=0; n=0
for i in $(seq $r); do for t in "$@"; do p=
  for c in 1 2 3 4 5 6; do "$t" > "copy$c.log" 2>&1 & p="$p $!"; done
  c=0; for x in $p; do c=$((c+1)); n=$((n+1)); wait $x || { bad=$((bad+1)); echo "FAILED copy $c round $i $(basename $t)"; grep -aE "panicked|failed|FAILED|rror|imed" -A3 copy$c.log | head -14; }; done
done; done; echo "COPIES $n, failed $bad"
