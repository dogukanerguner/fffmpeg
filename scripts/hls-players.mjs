// hls-players.mjs FFFMPEG DIR [CASE...]
//
// HLS and DASH as FFFmpeg (and ffmpeg, where it has the options) writes them, in hls.js, Shaka and
// dash.js in a Chrome without a window. scripts/hls-servers.sh gets the players. Each case plays for some
// seconds; what counts is that time goes on, pictures and sound are decoded, subtitles come, and for
// the live ones how far behind the end the player is.
import { spawn, spawnSync } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const [FF, DIR, ...ONLY] = process.argv.slice(2);
const root = path.resolve(DIR);
const require = createRequire(path.join(root, "x.js"));
const puppeteer = require("puppeteer-core");
const CHROME = [process.env.CHROME, "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find((c) => c && existsSync(c));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const run = (tool, args) => {
  const r = spawnSync(tool, ["-nostdin", "-v", "error", "-y", ...args], { cwd: root, encoding: "utf8" });
  if (r.status) throw new Error(`${tool} ${args.join(" ")}: ${r.stderr}`);
};

// ---- a server: files of `root`, and what is sent with PUT, also while it still comes in
const sent = new Map();
const types = { m3u8: "application/vnd.apple.mpegurl", mpd: "application/dash+xml", m4s: "video/mp4", mp4: "video/mp4", ts: "video/mp2t", vtt: "text/vtt", js: "text/javascript", html: "text/html" };
const log = [];
const server = createServer((q, a) => {
  const url = decodeURIComponent(q.url.split("?")[0]);
  a.setHeader("Access-Control-Allow-Origin", "*");
  a.setHeader("Cache-Control", "no-store");
  if (q.method === "PUT" || q.method === "POST") {
    const f = { parts: [], done: false, waiting: new Set() };
    // (a manifest is replaced when the new one is complete)
    if (!url.endsWith(".mpd") && !url.endsWith(".m3u8")) sent.set(url, f);
    q.on("data", (d) => { f.parts.push(d); f.waiting.forEach((w) => w.write(d)); });
    q.on("end", () => { f.done = true; sent.set(url, f); f.waiting.forEach((w) => w.end()); a.writeHead(201).end(); });
    return;
  }
  if (q.method === "DELETE") { sent.delete(url); return a.writeHead(204).end(); }
  if (url === "/favicon.ico") return a.writeHead(204).end();
  if (url === "/time") return a.end(new Date().toISOString());
  a.setHeader("Content-Type", types[url.split(".").pop()] ?? "application/octet-stream");
  if (sent.has(url)) {
    const f = sent.get(url);
    f.parts.forEach((p) => a.write(p));
    return f.done ? a.end() : void (f.waiting.add(a), a.on("close", () => f.waiting.delete(a)));
  }
  const file = path.join(root, url);
  if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) { log.push(`404 ${url}`); return a.writeHead(404).end(); }
  const data = readFileSync(file);
  const range = /^bytes=(\d+)-(\d*)$/.exec(q.headers.range ?? "");
  if (!range) return a.end(data);
  const end = range[2] ? Math.min(+range[2], data.length - 1) : data.length - 1;
  a.writeHead(206, { "Content-Range": `bytes ${range[1]}-${end}/${data.length}` }).end(data.subarray(+range[1], end + 1));
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const at = `http://127.0.0.1:${server.address().port}`;

// ---- the page
writeFileSync(path.join(root, "page.html"), `<!doctype html><video id=v muted playsinline></video><script>
const p = new URLSearchParams(location.search), v = document.getElementById("v"), low = p.has("low");
window.errors = []; window.latency = window.date = () => null;
const load = (src) => new Promise((ok, no) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = no; document.head.append(s); });
(async () => {
  const url = p.get("url");
  if (p.get("player") === "hls.js") {
    await load("/node_modules/hls.js/dist/hls.js");
    const h = new Hls({ lowLatencyMode: low, renderTextTracksNatively: true });
    h.on(Hls.Events.ERROR, (_, d) => errors.push((d.fatal ? "FATAL " : "") + d.type + " " + d.details + " " + (d.error?.message ?? "")));
    h.on(Hls.Events.SUBTITLE_TRACKS_UPDATED, () => { if (h.subtitleTracks.length) h.subtitleTrack = 0; });
    window.latency = () => h.latency; window.date = () => h.playingDate;
    h.loadSource(url); h.attachMedia(v);
  } else if (p.get("player") === "shaka") {
    await load("/node_modules/shaka-player/dist/shaka-player.compiled.js");
    shaka.polyfill.installAll();
    const s = new shaka.Player(); await s.attach(v);
    s.addEventListener("error", (e) => errors.push((e.detail.severity === 2 ? "FATAL " : "") + "shaka " + e.detail.code + " " + e.detail.data));
    s.configure({ streaming: { lowLatencyMode: low } });
    window.date = () => s.getPlayheadTimeAsDate();
    window.latency = () => s.isLive() ? s.getStats().liveLatency : null;
    await s.load(url);
    const t = s.getTextTracks(); if (t.length) { s.selectTextTrack(t[0]); s.setTextTrackVisibility?.(true); }
  } else {
    await load("/node_modules/dashjs/dist/legacy/umd/dash.all.debug.js");
    const d = dashjs.MediaPlayer().create();
    d.updateSettings({ debug: { logLevel: 0 } });
    d.on("error", (e) => errors.push("FATAL dash.js " + (e.error?.message ?? e.error)));
    d.initialize(v, url, true);
    window.latency = () => d.isDynamic() ? d.getCurrentLiveLatency() : null;
  }
  // (dash.js begins by itself: a play() that comes before it listens makes it think that it is paused)
  if (p.get("player") !== "dash.js") await v.play();
})().catch((e) => errors.push("FATAL " + (e.code ? "shaka " + e.code + " " + e.data : e)));
window.look = () => ({ time: v.currentTime, frames: v.getVideoPlaybackQuality().totalVideoFrames, dropped: v.getVideoPlaybackQuality().droppedVideoFrames,
  sound: v.webkitAudioDecodedByteCount, width: v.videoWidth, latency: latency(), late: date() ? (Date.now() - date()) / 1000 : null, errors, duration: v.duration, state: v.readyState + (v.paused ? " paused" : "") + (v.seeking ? " seeking" : ""),
  buffered: [...Array(v.buffered.length).keys()].map((i) => v.buffered.start(i).toFixed(2) + ".." + v.buffered.end(i).toFixed(2)).join(" "),
  cues: [...v.textTracks].flatMap((t) => [...(t.cues ?? [])].map((c) => [c.startTime, c.text])) });
</script>`);

// ---- the source: 8 s, the picture says when it is
const T = "ffmpeg";
if (!existsSync(path.join(root, "source.mp4")))
  run(T, ["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=8", "-f", "lavfi", "-i", "sine=440:r=48000:d=8", "-c:v", "libx264", "-preset", "veryfast", "-g", "25", "-bf", "0", "-b:v", "800k", "-c:a", "aac", "-b:a", "96k", "source.mp4"]);
let srt = "";
for (let i = 0; i < 30; i++) { const t = (s) => new Date(s * 1000).toISOString().slice(11, 23).replace(".", ","); srt += `${i + 1}\n${t(2 * i + 0.5)} --> ${t(2 * i + 1.5)}\nLine ${i}\n\n`; }
writeFileSync(path.join(root, "text.srt"), srt);
writeFileSync(path.join(root, "secret.key"), Buffer.from("0123456789abcdef"));
writeFileSync(path.join(root, "secret.info"), `${at}/secret.key\n${root}/secret.key\n`);

const copy = ["-c", "copy"], ts = ["-f", "hls", "-hls_time", "2"], mp4 = [...ts, "-hls_segment_type", "fmp4"], dash = ["-f", "dash", "-seg_duration", "2"];
const live = [...copy, ...ts], H = ["hls.js", "shaka"], D = ["dash.js", "shaka"];
const low = ["-ldash", "1", "-streaming", "1", "-use_timeline", "0", "-utc_timing_url", `${at}/time`, "-target_latency", "1"];
// name, options, manifest, players, more: `live`: as fast as it plays; `most`: seconds behind; `ours`: only FFFmpeg
const cases = [
  ["hls-ts", live, "o.m3u8", H, { live: 1 }],
  ["hls-fmp4", [...copy, ...mp4], "o.m3u8", H, { live: 1 }],
  ["hls-key", [...live, "-hls_key_info_file", "../secret.info"], "o.m3u8", H, { live: 1 }],
  ["hls-event", [...live, "-hls_playlist_type", "event"], "o.m3u8", H, { live: 1 }],
  ["hls-single", [...live, "-hls_playlist_type", "vod", "-hls_flags", "single_file"], "o.m3u8", H, {}],
  ["hls-fmp4-single", [...copy, ...mp4, "-hls_playlist_type", "vod", "-hls_flags", "single_file"], "o.m3u8", H, {}],
  ["hls-size", [...live, "-hls_playlist_type", "vod", "-hls_segment_size", "600000"], "o.m3u8", H, { ours: 1 }],
  ["hls-master", ["-map", "0:v", "-map", "0:v", "-map", "0:a", ...live, "-master_pl_name", "m.m3u8", "-var_stream_map", "v:0,agroup:a v:1,agroup:a a:0,agroup:a,language:en,default:yes", "s%v.m3u8"], "m.m3u8", H, { live: 1 }],
  ["hls-text", ["-map", "0:v", "-map", "0:a", "-map", "1", "-c:v", "copy", "-c:a", "copy", "-c:s", "webvtt", ...ts, "-hls_list_size", "0", "-master_pl_name", "m.m3u8", "-var_stream_map", "v:0,a:0,s:0,sgroup:t,language:en", "s%v.m3u8"], "m.m3u8", H, { live: 1, text: 1 }],
  ["hls-text-fmp4", ["-map", "0:v", "-map", "0:a", "-map", "1", "-c:v", "copy", "-c:a", "copy", "-c:s", "webvtt", ...mp4, "-hls_list_size", "0", "-master_pl_name", "m.m3u8", "-var_stream_map", "v:0,a:0,s:0,sgroup:t,language:en", "s%v.m3u8"], "m.m3u8", H, { live: 1, text: 1 }],
  ["hls-parts", [...copy, ...mp4, "-hls_part_time", "0.2", "-hls_flags", "delete_segments"], "o.m3u8", H, { live: 1, low: 1, most: 3.5, ours: 1, smooth: 1 }],
  // (our own server: with a request that waits for the next part, hls.js does not stay two seconds behind)
  ["hls-serve", [...copy, ...mp4, "-hls_part_time", "0.2", "-hls_flags", "delete_segments", "-hls_serve", "127.0.0.1:8942"], "o.m3u8", H, { live: 1, low: 1, most: 1, ours: 1, at: "http://127.0.0.1:8942", smooth: 1 }],
  ["hls-serve-master", ["-map", "0:v", "-map", "0:a", "-map", "0:v", "-map", "0:a", ...copy, ...mp4, "-hls_part_time", "0.2", "-hls_flags", "delete_segments", "-hls_serve", "127.0.0.1:8942", "-master_pl_name", "m.m3u8", "-var_stream_map", "v:0,a:0 v:1,a:1", "s%v.m3u8"], "m.m3u8", H, { live: 1, low: 1, most: 1, ours: 1, at: "http://127.0.0.1:8942", smooth: 1 }],
  ["hls-serve-ts", [...live, "-hls_flags", "delete_segments", "-hls_serve", "127.0.0.1:8942"], "o.m3u8", H, { live: 1, ours: 1, at: "http://127.0.0.1:8942" }],
  ["dash", [...copy, ...dash], "o.mpd", D, { live: 1 }],
  ["dash-window", [...copy, ...dash, "-window_size", "3", "-use_timeline", "0"], "o.mpd", D, { live: 1 }],
  ["dash-low", [...copy, ...dash, ...low, "-window_size", "5"], "PUT", D, { live: 1, low: 1, most: 2 }],
  ["dash-vod", [...copy, ...dash], "o.mpd", D, {}],
  ["dash-single", [...copy, ...dash, "-single_file", "1"], "o.mpd", D, {}],
  ["dash-global", [...copy, ...dash, "-single_file", "1", "-global_sidx", "1"], "o.mpd", D, {}],
  ["dash-pieces", [...copy, ...dash, "-frag_type", "duration", "-frag_duration", "0.5"], "o.mpd", D, {}],
  ["dash-hls", [...copy, ...dash, "-hls_playlist", "1"], "master.m3u8", H, {}],
];

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--no-sandbox", "--autoplay-policy=no-user-gesture-required"] });
const failed = { fffmpeg: new Set(), ffmpeg: new Set() };
for (const [name, options, manifest, players, more] of cases) {
  if (ONLY.length && !ONLY.includes(name)) continue;
  for (const tool of more.ours ? [FF] : [FF, T]) {
    const who = tool === FF ? "fffmpeg" : "ffmpeg", dir = path.join(root, `${who}-${name}`);
    rmSync(dir, { recursive: true, force: true }); mkdirSync(dir);
    const input = [...(more.live ? ["-re"] : []), "-stream_loop", more.live ? "-1" : "2", "-i", "../source.mp4", ...(more.text ? ["-i", "../text.srt"] : [])];
    const put = manifest === "PUT", hasName = options.at(-1).endsWith("m3u8");
    const url = more.at ? `${more.at}/${manifest}` : put ? `${at}/up-${who}-${name}/o.mpd` : `${at}/${who}-${name}/${manifest}`;
    const args = [...input, ...options, ...(hasName ? [] : [put ? url : manifest === "master.m3u8" ? "o.mpd" : manifest])];
    const child = spawn(tool, ["-nostdin", "-v", "warning", "-y", ...args], { cwd: dir });
    let said = ""; child.stderr.on("data", (d) => (said += d));
    const over = new Promise((r) => child.on("close", r));
    if (more.live) await sleep(more.low ? 5000 : 7000); else await over;
    for (const player of players) {
      const page = await browser.newPage(); log.length = 0;
      await page.goto(`${at}/page.html?player=${player}&url=${encodeURIComponent(url)}${more.low ? "&low" : ""}`);
      await sleep(5000); const a = await page.evaluate(() => look()); await sleep(5000); const b = await page.evaluate(() => look());
      await page.close();
      const why = [], went = b.time - a.time;
      if (went < 4 || went > 6) why.push(`time went on by ${went.toFixed(1)} s in 5 (has ${b.buffered}, state ${b.state})`);
      if (b.frames - a.frames < 100) why.push(`${b.frames - a.frames} pictures in 5 s`);
      if (!(b.sound > a.sound) && b.sound === 0) why.push("no sound");
      if (b.errors.some((e) => e.startsWith("FATAL"))) why.push("error");
      // (by the date if there is one: what hls.js says itself is an estimate)
      if (more.most && !((b.late ?? b.latency) <= more.most)) why.push("too far behind");
      if (more.smooth && b.errors.some((e) => e.includes("Stalled"))) why.push("stalled");
      let cues = "";
      if (more.text) {
        const seen = new Map(b.cues.map((c) => [c[1], c[0]]));
        const off = [...seen].map(([t, s]) => s - (2 * +t.split(" ")[1] + 0.5));
        cues = `, ${b.cues.length} subtitles (${seen.size} different), off by ${off.length ? `${Math.min(...off).toFixed(2)} to ${Math.max(...off).toFixed(2)}` : "?"} s`;
        if (!seen.size) why.push("no subtitles"); else if (off.some((o) => Math.abs(o) > 0.15) && player !== "none") why.push("subtitles at the wrong time");
      }
      const errors = [...new Set([...b.errors, ...log])].slice(0, 4).join("; ");
      if (why.length) failed[who].add(`${name} in ${player}`);
      console.log(`${why.length ? "FAIL" : "ok  "} ${name}, ${who} in ${player}: ${b.time.toFixed(1)} s, ${b.frames} pictures (${b.dropped} left out)${b.latency == null ? "" : `, ${b.latency.toFixed(2)} s behind`}${b.late == null || !more.low ? "" : ` (${b.late.toFixed(2)} by the date)`}${cues}${why.length ? ` -- ${why.join(", ")}` : ""}${errors ? ` [${errors}]` : ""}`);
    }
    child.kill("SIGINT"); await over;
    said = said.replace(/^Stopping.*\n?/m, "");
    if (said.trim() && who === "fffmpeg") console.log(`     says: ${said.trim().split("\n").slice(0, 2).join(" | ").slice(0, 200)}`);
  }
}
await browser.close(); server.close();
// (what ffmpeg's files cannot do in a player either is that player's or the format's limit)
const same = [...failed.fffmpeg].filter((f) => failed.ffmpeg.has(f)), bad = failed.fffmpeg.size - same.length;
if (same.length) console.log(`  the same with ffmpeg's files: ${same.join(", ")}`);
console.log(bad ? `${bad} failed` : "all good");
process.exit(bad ? 1 : 0);
