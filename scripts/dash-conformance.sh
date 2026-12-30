#!/bin/bash
# dash-conformance.sh FFFMPEG DIR: manifests of FFFmpeg and ffmpeg against the schema of MPEG-DASH and in the
# conformance checker of the DASH-IF (built from its Dockerfile). Prints what it says about ours and not about
# ffmpeg's, and the other way round. Needs ffmpeg, xmllint, docker, python3.
set -uo pipefail
ff=$(realpath "$1"); mkdir -p "$2"; cd "$2" || exit 1
command -v xmllint > /dev/null || { echo "FAIL xmllint is missing"; exit 1; }
get() { for i in 1 2 3 4; do curl -fsSL --max-time 120 "$1" -o "$2" && return; sleep $((i * 10)); done; return 1; }
schema=https://raw.githubusercontent.com/MPEGGroup/DASHSchema/6th-Ed
get $schema/DASH-MPD.xsd DASH-MPD.xsd; get $schema/DASH-MPD-UP.xsd DASH-MPD-UP.xsd; get https://www.w3.org/XML/2008/06/xlink.xsd xlink.xsd
get https://www.w3.org/2001/xml.xsd xml.xsd
# (everything from here: xmllint has no network of its own on some systems)
for f in *.xsd; do sed 's#http://www.w3.org/2001/xml.xsd#xml.xsd#; s#http://www.w3.org/XML/2008/06/xlink.xsd#xlink.xsd#' "$f" > x.tmp && mv x.tmp "$f"; done

ffmpeg -nostdin -v error -y -f lavfi -i testsrc2=s=640x360:r=25:d=12 -f lavfi -i sine=440:r=48000:d=12 -c:v libx264 -preset veryfast \
  -g 50 -sc_threshold 0 -b:v 800k -c:a aac -b:a 96k source.mp4
make() { # name options
  local name=$1; shift
  for t in ours theirs; do
    mkdir -p $t/$name; tool=$ff; [ $t = theirs ] && tool=ffmpeg
    (cd $t/$name && "$tool" -nostdin -v error -y -i ../../source.mp4 -c copy -f dash -seg_duration 2 "$@" o.mpd)
  done
}
make plain
make number -use_timeline 0
make pieces -frag_type duration -frag_duration 0.5
make low -streaming 1 -ldash 1 -use_timeline 0 -write_prft 1 -target_latency 2 -utc_timing_url http://127.0.0.1:8941/time
make single -single_file 1
make index -single_file 1 -global_sidx 1
make dvb -mpd_profile dash+dvb_dash -min_playback_rate 0.95 -max_playback_rate 1.05
echo "== schema of MPEG-DASH"
for f in ours/*/o.mpd theirs/*/o.mpd; do
  if xmllint --nonet --noout --schema DASH-MPD.xsd $f 2> x.txt; then echo "ok   $f"; else echo "FAIL $f"; grep -v 'fails to validate' x.txt | head -5; fi
done

echo "== conformance checker of the DASH-IF"
for i in 1 2 3; do git clone -q --depth 1 https://github.com/Dash-Industry-Forum/DASH-IF-Conformance checker && break; sleep 20; done
git -C checker log -1 --format='version of %cs'
for i in 1 2; do docker build -q -t dash-checker checker > build.txt 2>&1 && break; sleep 30; done
docker image inspect dash-checker > /dev/null 2>&1 || { echo "  could not be built:"; tail -5 build.txt; exit 0; }
python3 -m http.server 8941 --bind 127.0.0.1 > http.txt 2>&1 & http=$!
check() { # environment, commands, manifest, result
  docker run --rm --network host -e "$1" --entrypoint sh dash-checker -c "$2" sh "http://127.0.0.1:8941/$3" > "$4" 2> err.txt && grep -q '^{' "$4"
}
once='php artisan app:analyze-manifest --all "$1"'
for f in ours/*/o.mpd theirs/*/o.mpd; do
  out=$(echo "$f" | tr / - | sed 's/-o.mpd//').json
  # (twice: it fetches the segments in jobs, here at once, and looks at those that it has. The version of
  # October 2026 breaks off at segments of a SegmentTimeline: then the manifest alone.)
  # (it also fetches schemas from w3.org each time, which does not always answer)
  for i in 1 2 3; do
    check QUEUE_CONNECTION=sync "$once > /dev/null; $once" "$f" "$out" && break
    grep -q 'SegmentTiming.php' "$out" err.txt && i=3 || sleep 30
    [ $i = 3 ] && { check A=1 "$once" "$f" "$out" || { sleep 60; check A=1 "$once" "$f" "$out"; } || echo "  no answer for $f"; break; }
  done
done
kill $http
echo "  segments fetched: $(grep -c 'GET .*m4s\|GET .*stream[01].mp4' http.txt)"
python3 -I - <<'P'
import glob, json, re
def walk(x, path, out):
    if isinstance(x, dict):
        state = str(x.get("state", x.get("status", "")))
        if state.upper() in ("FAIL", "FAILED", "WARN", "WARNING"):
            out.add((state, re.sub(r"\d{3,}", "N", " / ".join(path[-4:]))[:300]))
        for k, v in x.items(): walk(v, path + [str(k)], out)
    elif isinstance(x, list):
        for v in x: walk(v, path, out)
for f in sorted(glob.glob("ours-*.json")):
    name, said = f[5:-5], []
    alone = ["No segments" in open(g).read() for g in (f, "theirs-" + f[5:])]
    if alone[0]: print(f"  {name}: only the manifest")
    for g in (f, "theirs-" + f[5:]):
        text = open(g).read(); out = set()
        try: walk(json.loads(text[text.index("{"):]), [], out)
        except Exception as e: alone[0] = None; print("  cannot be read:", g, e, text[:200].replace("\n", " "))
        said.append(out)
    if alone[0] != alone[1]: print(f"  {name}: not comparable, the checker did not read both to the same depth"); continue
    print(f"  {name}: {len(said[0])} remarks on ours, {len(said[1])} on ffmpeg's, {len(said[0] & said[1])} the same")
    for x in sorted(said[0] - said[1])[:12]: print("    only ours:", *x)
    for x in sorted(said[1] - said[0])[:12]: print("    only ffmpeg's:", *x)
P
