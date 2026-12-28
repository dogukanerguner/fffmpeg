#!/bin/bash
# SRT against other implementations: ffmpeg with libsrt, and servers in containers.
#
#   scripts/srt-servers.sh path/to/fffmpeg [ffmpeg] [rendezvous] [mediamtx] [srs]
#
# With ffmpeg: whole transfers in both directions and both roles, also over a network that
# loses packets (tc netem on the loopback interface); every packet has to arrive. Where ffmpeg
# sends, the capture of its packets is the measure: it does not send the last ones.
# With a server: one publishes in real time, the other pulls the stream back while it runs.
# Needs docker, ffmpeg with libsrt, srt-live-transmit (srt-tools), ffprobe, sudo for tc. Names and passphrases are dummies.
set -u
FF=$(realpath "$1"); shift
PEERS=${*:-ffmpeg rendezvous mediamtx srs}
HERE=$(dirname "$(realpath "$0")")
W=$(mktemp -d); cd "$W" || exit 2
SECS=10 # published
PULL=4  # pulled back meanwhile
fail=0
say() { echo "$*"; }
bad() { echo "FAIL: $*"; fail=1; }

ffmpeg -hide_banner -protocols 2> /dev/null | grep -qx ' *srt' || { echo "FAIL: this ffmpeg has no srt"; exit 1; }
ffmpeg -v error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=$SECS -f lavfi -i sine=f=440:r=48000:d=$SECS \
  -c:v libx264 -preset veryfast -b:v 6000k -g 30 -bf 2 -c:a aac -b:a 128k -shortest src.ts || exit 2

hash() { ffmpeg -v error -i "$1" -map 0:v -map 0:a -c copy -f streamhash - 2> /dev/null; }
packets() { ffprobe -v error -count_packets -show_entries stream=codec_name,nb_read_packets -of csv=p=0 "$1" | sort -u | tr '\n' ' '; }
WANT=$(hash src.ts)
# prefix FILE: how many packets are missing at the end of each stream; fails when others are
frames() { ffmpeg -v error -i "$1" -map "0:$2" -c copy -f framemd5 - 2> /dev/null | grep -v '^#' | awk -F, '{print $5 $6}'; }
prefix() {
  local s n
  for s in v a; do
    frames src.ts $s > want.txt; frames "$1" $s > have.txt; n=$(wc -l < have.txt)
    local first; first=$(cmp want.txt have.txt 2> /dev/null | sed -n 's/.*line //p'); first=${first:-$n}
    echo -n "$s $(($(wc -l < want.txt) - n)) (the same up to $first of $n) "
  done
}

# wire ROLE_OF_THE_SENDER QUERY: did fffmpeg hand out all that ffmpeg had put on the wire (wire.pcap)?
# What was not sent cannot arrive; what was sent has to, to the last packet.
wire() {
  local sent got
  rm -f wire.ts; sent=$(python3 "$HERE/srt-wire.py" wire.pcap $port "$1" wire.ts 2>&1)
  got=$(sed -n 's/.*: \([0-9]*\) packets received.*/\1/p' rx.log)
  echo -n "$sent; $got handed out ($(grep -oE "[0-9]+ packets dropped by kernel" cap.log)); "
  [ "${sent%% *}" = "$got" ] || return 1
  case $2 in *passphrase*) return 0 ;; esac
  [ "$(hash wire.ts)" = "$(hash got.ts)" ] || case $sent in *", 0 missing"*) return 1 ;; esac
}

# whole NAME SENDER RECEIVER ROLE_OF_THE_SENDER QUERY [report]: every packet, the same bytes
port=19400
tries=0
whole() {
  local name=$1 tx=$2 rx=$3 role=$4 q=$5 judge=${6:-judge} other=listener
  [ "$role" = listener ] && other=caller
  port=$((port + 1)); rm -f got.ts
  local to="srt://127.0.0.1:$port?mode=$role&connect_timeout=15000&$q" from="srt://127.0.0.1:$port?mode=$other&connect_timeout=15000&$q"
  local cap=
  if [ "$judge" = tail ]; then
    sudo tcpdump -Z root --immediate-mode -s 2000 -i lo -B 16384 -U -w wire.pcap udp port $port 2> cap.log & cap=$!
    sleep 1
  fi
  timeout -k 5 60 "$rx" -v verbose -nostdin -y -i "$from" -map 0 -c copy got.ts 2> rx.log & local p=$!
  sleep 0.5
  timeout -k 5 60 "$tx" -v error -nostdin -re -i src.ts -map 0 -c copy -f mpegts "$to" 2> tx.log; local rt=$?
  wait $p; local rr=$? missing=
  [ -n "$cap" ] && { sleep 1.5; sudo kill $cap; wait $cap 2> /dev/null; }
  if [ "$(hash got.ts)" = "$WANT" ] && [ $rt$rr = 00 ]; then
    say "ok   $name: complete"
  elif [ "$rx" = ffmpeg ] && [ -n "${LOSSY:-}" ] && [ $rt != 0 ] && [ "$tries" -lt 3 ] && grep -qE "could not connect|Connection to srt" tx.log; then
    # The answer to the caller was lost, and ffmpeg listens no more once it has sent it.
    say "     $name: no connection, once more"
    tries=$((tries + 1)); whole "$@"
  elif [ "$judge" = tail ] && [ $rt$rr = 00 ] && missing=$(wire $role "$q"); then
    say "ok   $name: all that was sent: $missing without $(prefix got.ts);$(grep -oE '[0-9]+ packets received.*|[0-9]+ of [0-9]+ packets were lost' rx.log | tr '\n' ' ')"
  elif [ "$judge" = report ]; then
    say "ok   $name: (not judged) exits $rt $rr, packets $(packets got.ts)of $(packets src.ts)"
  else
    bad "$name: exits $rt $rr, packets $(packets got.ts)of $(packets src.ts): $missing $(prefix got.ts) $(tail -2 tx.log) $(tail -2 rx.log)"
  fi
}

# check NAME FILE: H.264 and AAC for the time asked for, presentation times without holes
check() {
  local c v a gap
  c=$(packets "$2"); v=$(echo "$c" | tr ' ' '\n' | sed -n 's/^h264,//p'); a=$(echo "$c" | tr ' ' '\n' | sed -n 's/^aac,//p')
  if [ "${v:-0}" -lt $((PULL * 30 - 40)) ] || [ "${a:-0}" -lt $((PULL * 40)) ]; then bad "$1: got '$c'"; return; fi
  gap=$(ffprobe -v error -select_streams v -show_entries packet=pts_time -of csv=p=0 "$2" | tr -d , | sort -n |
    awk '{t[NR]=$1} END {
      for (i=4; i<=NR && t[i]<t[NR]-0.2; i++) if (t[i]-t[i-1]>0.04 || t[i]<=t[i-1]) g=g " " t[i-1] "-" t[i]
      print g==""?"ok":g}')
  [ "$gap" = ok ] || { bad "$1: holes at $gap"; return; }
  say "ok   $1: video $v, audio $a packets"
}

# through NAME PUBLISHER PUBLISH_URL PLAYER PLAY_URL
through() {
  timeout -k 5 60 "$2" -v error -nostdin -re -i src.ts -map 0 -c copy -f mpegts "$3" 2> tx.log & local p=$!
  sleep 3
  timeout -k 5 30 "$4" -v fatal -nostdin -y -i "$5" -t $PULL -map 0 -c copy out.ts 2> rx.log; local rq=$?
  wait $p; local rp=$?
  [ $rp$rq = 00 ] || { bad "$1: exits $rp $rq: $(tail -2 tx.log) $(tail -2 rx.log)"; return; }
  check "$1" out.ts
}

for s in $PEERS; do
  say "== $s"
  case $s in
  ffmpeg)
    for role in caller listener; do
      for q in "" "passphrase=dummypassphrase&pbkeylen=16" "passphrase=dummypassphrase&pbkeylen=32"; do
        n="$role$(echo "$q" | sed -n 's/.*pbkeylen=/, key of /p')"
        whole "fffmpeg as $n sends to ffmpeg" "$FF" ffmpeg $role "$q"
        whole "ffmpeg as $n sends to fffmpeg" ffmpeg "$FF" $role "$q" tail
      done
    done
    ffmpeg -v error -nostdin -y -i src.ts -map 0 -c copy -f mpegts ref.ts
    say "     (the whole stream is $(stat -c %s ref.ts) bytes, $(($(stat -c %s ref.ts) / 1316 + 1)) packets)"
    whole "ffmpeg to ffmpeg, for comparison" ffmpeg ffmpeg caller "" report
    q="passphrase=dummypassphrase&kmrefreshrate=1000&kmpreannounce=300"
    whole "fffmpeg changes keys, ffmpeg receives" "$FF" ffmpeg caller "$q"
    whole "ffmpeg changes keys, fffmpeg receives" ffmpeg "$FF" caller "$q" tail
    # one listener, three receivers; the last one comes later
    port=$((port + 1)); u="srt://127.0.0.1:$port"
    timeout -k 5 60 "$FF" -v error -nostdin -re -i src.ts -map 0 -c copy -f mpegts "$u?mode=listener&max_callers=3" 2> tx.log & p=$!
    timeout -k 5 60 ffmpeg -v error -nostdin -y -i "$u?connect_timeout=5000" -map 0 -c copy m1.ts 2> m1.log & p1=$!
    timeout -k 5 60 "$FF" -v error -nostdin -y -i "$u?connect_timeout=5000" -map 0 -c copy m2.ts 2> m2.log & p2=$!
    sleep 4
    timeout -k 5 60 ffmpeg -v error -nostdin -y -i "$u" -map 0 -c copy m3.ts 2> m3.log & p3=$!
    wait $p; r=$?; wait $p1; r=$r$?; wait $p2; r=$r$?; wait $p3; r=$r$?
    n=$(packets m3.ts); ends() { frames "$1" v | tail -100; }
    if [ $r = 0000 ] && { [ "$(hash m1.ts)" = "$WANT" ] || [ "$(hash m2.ts)" = "$WANT" ]; } &&
      for i in 1 2 3; do [ "$(ends m$i.ts)" = "$(ends src.ts)" ] || break; done && [ "$i" = 3 ] && [ "$(ends m3.ts)" = "$(ends src.ts)" ]; then
      say "ok   fffmpeg serves ffmpeg, fffmpeg and a late ffmpeg: $(packets m1.ts)/ $(packets m2.ts)/ $n"
    else
      bad "several callers: exits $r, $(packets m1.ts)/ $(packets m2.ts)/ $n of $(packets src.ts) $(tail -2 tx.log)"
    fi
    LOSSY=1
    for loss in 2 10 30; do
      if sudo tc qdisc replace dev lo root netem loss $loss% delay 20ms 5ms 2> tc.log; then
        q="latency=800000"; [ $loss = 30 ] && q="latency=4000000"
        whole "$loss % loss, fffmpeg to ffmpeg" "$FF" ffmpeg caller "$q"
        whole "$loss % loss, fffmpeg to fffmpeg" "$FF" "$FF" caller "$q"
        whole "$loss % loss, fffmpeg to fffmpeg, AES-GCM" "$FF" "$FF" caller "$q&passphrase=dummypassphrase&cryptomode=gcm"
        whole "$loss % loss, ffmpeg to fffmpeg" ffmpeg "$FF" caller "$q" tail
        whole "$loss % loss, ffmpeg to ffmpeg" ffmpeg ffmpeg caller "$q" report
      else
        say "ok   (skipped: no netem here: $(head -1 tc.log))"
      fi
      sudo tc qdisc del dev lo root 2> /dev/null
    done
    LOSSY=
    # processor time of a sender
    for b in "$FF" ffmpeg "$FF" ffmpeg; do
      port=$((port + 1))
      timeout -k 5 40 ffmpeg -v error -nostdin -y -i "srt://127.0.0.1:$port?mode=listener&passphrase=dummypassphrase" -map 0 -c copy -f null - 2> /dev/null & p=$!
      sleep 0.5
      t=$({ TIMEFORMAT='%U %S'; time timeout -k 5 40 "$b" -v error -nostdin -re -i src.ts -map 0 -c copy -f mpegts \
        "srt://127.0.0.1:$port?passphrase=dummypassphrase" 2> /dev/null; } 2>&1)
      wait $p; say "     $(basename "$b") sends $SECS s at 6 Mbit/s, encrypted: user and system seconds $t"
    done ;;
  rendezvous)
    # both ends call; the other one has an address of its own
    if ! { sudo ip netns add far && sudo ip link add near0 type veth peer name far0 netns far; } 2> ns.log; then
      say "ok   (skipped: no network namespaces here: $(head -1 ns.log))"; continue
    fi
    sudo ip addr add 10.99.0.1/24 dev near0; sudo ip link set near0 up
    sudo ip netns exec far ip addr add 10.99.0.2/24 dev far0; sudo ip netns exec far ip link set far0 up
    far() { sudo ip netns exec far sudo -u "$USER" timeout -k 5 40 "$@"; }
    # libsrt's own tool; it does not wait for its last packets either, wants a pipe and stays
    # when that has ended
    for q in "" "&passphrase=dummypassphrase&pbkeylen=32"; do
      n="rendezvous with srt-live-transmit${q:+, encrypted}"
      port=$((port + 1))
      far srt-live-transmit -q "srt://10.99.0.1:$port?mode=rendezvous$q" file://con > got.ts 2> rx.log & p=$!
      sleep 1
      timeout -k 5 40 "$FF" -v error -nostdin -re -i src.ts -map 0 -c copy -f mpegts "srt://10.99.0.2:$port?mode=rendezvous$q" 2> tx.log; r=$?
      sleep 1; wait $p 2> /dev/null
      [ $r = 0 ] && [ "$(hash got.ts)" = "$WANT" ] && say "ok   $n, fffmpeg sends: complete" ||
        bad "$n, fffmpeg sends: exit $r, $(packets got.ts)of $(packets src.ts): $(tail -4 tx.log) $(tail -4 rx.log)"
      port=$((port + 1)); rm -f got.ts
      timeout -k 5 40 "$FF" -v error -nostdin -y -i "srt://10.99.0.2:$port?mode=rendezvous$q" -map 0 -c copy got.ts 2> rx.log & p=$!
      { sleep 3; ffmpeg -v error -re -i src.ts -map 0 -c copy -f mpegts -; } |
        far timeout 16 srt-live-transmit -q -chunk:1316 file://con "srt://10.99.0.1:$port?mode=rendezvous$q" 2> tx.log
      wait $p; r=$?
      [ $r = 0 ] && [ "$(frames got.ts v | head -250)" = "$(frames src.ts v | head -250)" ] && say "ok   $n, fffmpeg receives: without $(prefix got.ts)" ||
        bad "$n, fffmpeg receives: exit $r, $(packets got.ts)of $(packets src.ts), without $(prefix got.ts): $(tail -4 tx.log) $(tail -4 rx.log)"
    done
    # ffmpeg (6.1) cannot do it: it binds its socket to the address of the other end
    for b in ffmpeg "$FF"; do
      port=$((port + 1)); rm -f got.ts
      far ffmpeg -v info -nostdin -y -i "srt://10.99.0.1:$port?mode=rendezvous" -map 0 -c copy got.ts 2> rx.log & p=$!
      sleep 1
      timeout -k 5 40 "$b" -v info -nostdin -re -i src.ts -map 0 -c copy -f mpegts "srt://10.99.0.2:$port?mode=rendezvous&connect_timeout=1000" 2> tx.log; r=$?
      wait $p; r="$r $?"
      say "     rendezvous of $(basename "$b") with ffmpeg: exits $r, $(packets got.ts)of $(packets src.ts); $(grep -iE 'srt|error|assign' rx.log | grep -v configuration | head -5 | cut -c1-200 | tr '\n' '|') $(grep -iE 'srt|error' tx.log | grep -v configuration | head -4 | cut -c1-200 | tr '\n' '|')"
    done
    sudo ip link del near0; sudo ip netns del far ;;
  mediamtx)
    docker run -d --name srt-mediamtx -p 19410:8890/udp bluenviron/mediamtx:latest > /dev/null || { bad "$s does not start"; continue; }
    sleep 5; u="srt://127.0.0.1:19410?streamid"
    through "mediamtx: fffmpeg publishes, ffmpeg pulls" "$FF" "$u=publish:live/a1" ffmpeg "$u=read:live/a1"
    through "mediamtx: ffmpeg publishes, fffmpeg pulls" ffmpeg "$u=publish:live/a2" "$FF" "$u=read:live/a2"
    through "mediamtx: fffmpeg publishes, fffmpeg pulls" "$FF" "$u=publish:live/a3" "$FF" "$u=read:live/a3"
    # a stream that nobody publishes
    timeout -k 5 30 "$FF" -v error -nostdin -i "$u=read:live/none" -f null - 2> no.log; r=$?
    [ $r != 0 ] && [ $r != 124 ] && say "ok   mediamtx: no such stream, exit $r: $(head -1 no.log | cut -c1-200)" || bad "no such stream: exit $r"
    docker logs srt-mediamtx > $s.log 2>&1; docker rm -f srt-mediamtx > /dev/null
    grep ERR $s.log && bad "mediamtx logged errors"
    docker run -d --name srt-secret -p 19411:8890/udp -e MTX_PATHDEFAULTS_SRTPUBLISHPASSPHRASE=dummypassphrase \
      -e MTX_PATHDEFAULTS_SRTREADPASSPHRASE=dummypassphrase bluenviron/mediamtx:latest > /dev/null || { bad "$s does not start"; continue; }
    sleep 5; u="srt://127.0.0.1:19411?passphrase=dummypassphrase&streamid"
    through "mediamtx, encrypted: fffmpeg publishes, fffmpeg pulls" "$FF" "$u=publish:live/b1" "$FF" "$u=read:live/b1"
    through "mediamtx, encrypted, 256 bits: fffmpeg publishes, ffmpeg pulls" "$FF" "$u=publish:live/b2&pbkeylen=32" ffmpeg "$u=read:live/b2"
    for b in ffmpeg "$FF"; do
      timeout -k 5 30 "$b" -v info -nostdin -i src.ts -c copy -f mpegts "srt://127.0.0.1:19411?passphrase=wrongpassphrase&streamid=publish:live/b4" 2> no.log; r=$?
      say "     wrong passphrase, $(basename "$b"): exit $r: $(grep -iE 'srt|error' no.log | grep -v configuration | cut -c1-200 | head -4 | tr '\n' '|')"
    done
    timeout -k 5 60 "$FF" -v error -nostdin -re -stream_loop -1 -i src.ts -c copy -f mpegts -reconnect 1 \
      "srt://127.0.0.1:19411?passphrase=wrongpassphrase&streamid=publish:live/b3" 2> no.log; r=$?
    [ $r != 0 ] && [ $r != 124 ] && say "ok   mediamtx: wrong passphrase with -reconnect 1, exit $r: $(grep -v '^ ' no.log | head -2 | tr '\n' ' ' | cut -c1-330)" ||
      bad "wrong passphrase: exit $r: $(tail -3 no.log)"
    grep -E "wrongpass|live/b3" no.log && bad "a secret was printed"
    docker logs srt-secret >> $s.log 2>&1; docker rm -f srt-secret > /dev/null ;;
  srs)
    docker run -d --name srt-srs -p 19420:10080/udp ossrs/srs:5 ./objs/srs -c conf/srt.conf > /dev/null || { bad "$s does not start"; continue; }
    sleep 5; u="srt://127.0.0.1:19420?streamid=#!::r=live"
    through "srs: fffmpeg publishes, ffmpeg pulls" "$FF" "$u/a1,m=publish" ffmpeg "$u/a1,m=request"
    through "srs: ffmpeg publishes, fffmpeg pulls" ffmpeg "$u/a2,m=publish" "$FF" "$u/a2,m=request"
    through "srs: fffmpeg publishes, fffmpeg pulls" "$FF" "$u/a3,m=publish" "$FF" "$u/a3,m=request"
    docker logs srt-srs > $s.log 2>&1; docker rm -f srt-srs > /dev/null ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $PEERS; do [ -f "$s.log" ] && { echo "--- $s.log"; tail -40 "$s.log"; }; done; }
rm -rf "$W"
exit $fail
