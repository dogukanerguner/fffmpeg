#!/usr/bin/env bash
# Temporary: the decoder tests with the JVT conformance streams on x86-64, per SIMD tier.
set -u
out=${1:-probe-out}
mkdir -p "$out"
out=$(cd "$out" && pwd)
rep=$out/report.md
{
    echo "## H.264 conformance on x86-64"
    echo '```'
    lscpu | grep -E 'Model name|Flags' | sed -E 's/Flags:.*( avx2 ).*/Flags: avx2 present/' | cut -c1-200
    grep -o -w -E 'bmi1|bmi2|abm|avx2' /proc/cpuinfo | sort -u | tr '\n' ' '
    echo
    ffmpeg -hide_banner -version | head -n 1
    echo '```'
} >"$rep"
sudo apt-get install -y rsync >/dev/null 2>&1
conf=$PWD/target/conf
mkdir -p "$conf"
rsync -a rsync://fate-suite.ffmpeg.org/fate-suite/h264-conformance/ "$conf/" || { echo "rsync failed" >>"$rep"; cat "$rep"; exit 1; }
mv "$conf"/FRext/*.* "$conf/"
echo "streams: $(ls "$conf" | wc -l)" >>"$rep"
for tier in avx2 ssse3 sse2 scalar; do
    {
        echo
        echo "### FFFMPEG_SIMD=$tier"
        echo '```'
        FFFMPEG_SIMD=$tier FFFMPEG_H264_CONFORMANCE_DIR=$conf cargo test --release -p fffmpeg-h264 -p fffmpeg-h264dsp -- --nocapture 2>&1 |
            grep -E "^test result|FAILED|panicked|conformance streams match|skipping" | cut -c1-500
        echo '```'
    } >>"$rep"
done
cat "$rep"
