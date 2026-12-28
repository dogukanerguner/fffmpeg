#!/usr/bin/env bash
# TEMPORARY. The tests of fffmpeg-vfx against the ffmpeg of the system and another one. Never fails.
out=${1:-vfx-out}; mkdir -p "$out"; rep=$out/report.md; { uname -m; lscpu | grep 'Model name'; } >"$rep"
t() { echo "### $(ffmpeg -version | head -n 1)" >>"$rep"; cargo test --release -p fffmpeg-vfx -p fffmpeg-afilters -p fffmpeg-vfilters --lib --no-fail-fast >"$out/test-$1.log" 2>&1; grep -E "^test result|FAILED$|^error" "$out/test-$1.log" >>"$rep"; }
if [ -n "${CMP:-}" ]; then
    cargo build --release -p fffmpeg >"$out/build.log" 2>&1
    t() { echo "### $(ffmpeg -version | head -n 2 | tr '\n' ' ')" >>"$rep"; python3 scripts/speed_vfx_cmp.py target/release/fffmpeg ffmpeg /tmp/vfxcmp >>"$rep" 2>&1; }
fi
t system
case $(uname -m) in x86_64) a=linux64 ;; *) a=linuxarm64 ;; esac
for v in 8.1 8.0; do
    u=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n$v-latest-$a-gpl-$v.tar.xz
    mkdir -p "/tmp/ff-$v" && curl -fsSL "$u" -o "/tmp/ff-$v.txz" && tar -xf "/tmp/ff-$v.txz" -C "/tmp/ff-$v" --strip-components=1 || { echo "no build of $v" >>"$rep"; continue; }
    (export PATH="/tmp/ff-$v/bin:$PATH"; t "$v")
    if [ "$a" = linuxarm64 ]; then
        git fetch -q --depth 1 origin speed-r3 && git checkout -q FETCH_HEAD -- crates/fffmpeg-afilters/src/util.rs && echo "## with the old util.rs" >>"$rep" \
            && (export PATH="/tmp/ff-$v/bin:$PATH"; t "$v-old")
    fi
    break
done
cat "$rep"; exit 0
