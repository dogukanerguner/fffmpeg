#!/bin/bash
# On Windows (Git Bash): one test of the program again and again, several at a time, with a
# dump and a stack for every process that crashes.
#   windows-stress.sh MINUTES [TEST FILE] [TEST NAME]
# Reports only; the exit code is 0 whatever is found.
MINUTES=${1:-20} FILE=${2:-srt} NAME=${3:-two_outputs}
DUMPS="${RUNNER_TEMP:-/tmp}/dumps"
mkdir -p "$DUMPS"
KEY='HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\fffmpeg.exe'
export MSYS_NO_PATHCONV=1
reg add "$KEY" /v DumpFolder /t REG_EXPAND_SZ /d "$(cygpath -w "$DUMPS")" /f > /dev/null
reg add "$KEY" /v DumpType /t REG_DWORD /d 2 /f > /dev/null
reg add "$KEY" /v DumpCount /t REG_DWORD /d 5 /f > /dev/null
T=$(cargo test --release -p fffmpeg --test "$FILE" --no-run 2>&1 | tr '\\' '/' | sed -n 's/.*Executable.*(\(.*\))$/\1/p' | tail -1)
echo "STRESS $T $NAME, $MINUTES minutes"
[ -x "$T" ] || { echo "STRESS: there is no such test"; exit 0; }
worker() {
  local n=0 bad=0 end=$((SECONDS + MINUTES * 60))
  while [ $SECONDS -lt $end ]; do
    n=$((n + 1))
    if ! "$T" "$NAME" --exact > "$RUNNER_TEMP/w$1.txt" 2>&1; then
      bad=$((bad + 1))
      echo "FAILED in worker $1, round $n:"
      grep -vE "^(running|failures:|test result|note:|$)" "$RUNNER_TEMP/w$1.txt" | head -12
    fi
  done
  echo "ROUNDS worker $1: $n, failed $bad"
}
for w in 1 2 3 4; do worker $w & done
wait
CDB=$(ls "/c/Program Files (x86)/Windows Kits/10/Debuggers/x64/cdb.exe" 2> /dev/null)
ls -la "$DUMPS"
for d in "$DUMPS"/*.dmp; do
  [ -f "$d" ] || continue
  echo "DUMP $d"
  if [ -n "$CDB" ]; then
    "$CDB" -z "$(cygpath -w "$d")" -y "$(cygpath -w "$PWD/target/release")" -c ".ecxr; r; kb 40; ~*k 30; q" 2>&1 | tail -n +15 | head -300
  else
    echo "(no debugger here)"
  fi
done
exit 0
