#!/usr/bin/env python3
"""Temporary: wall and CPU time of audio jobs, ffmpeg against fffmpeg builds.

usage: audio_speed.py GROUPS FFFMPEG [FFFMPEG...]   (ffmpeg is taken from PATH)
GROUPS: comma separated out of swr,codec,filter (or all)
"""
import os, resource, subprocess, sys, tempfile, time

RUNS = int(os.environ.get("RUNS", "5"))
GROUPS = sys.argv[1].split(",")
ONLY = [o for o in os.environ.get("ONLY", "").split(",") if o]
d = os.environ.get("AUDIO_SPEED_DIR") or tempfile.mkdtemp()
os.makedirs(d, exist_ok=True)
p = lambda f: os.path.join(d, f)
shm = "/dev/shm" if os.path.isdir("/dev/shm") else d


def mk(*a, check=True):
    if os.path.exists(a[-1]):
        return True
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *a])
    if r.returncode != 0:
        if os.path.exists(a[-1]):
            os.remove(a[-1])
        if check:
            raise SystemExit("cannot make " + a[-1])
        return False
    return True


mk("-f", "lavfi", "-i", "sine=f=220:d=300", "-f", "lavfi", "-i", "sine=f=3520:d=300", "-f", "lavfi", "-i",
   "anoisesrc=d=300:c=pink:a=0.25:seed=7", "-filter_complex",
   "[0][2]amix=inputs=2:normalize=0[l];[1][2]amix=inputs=2:normalize=0[r];[l][r]amerge,volume=0.6", "-c:a", "pcm_s16le",
   p("music.wav"))
pan = "pan=5.1|FL=FL|FR=FR|FC=0.5*FL+0.5*FR|LFE=0.1*FL|BL=0.7*FR|BR=0.7*FL"
pan8 = "pan=7.1|FL=FL|FR=FR|FC=0.5*FL+0.5*FR|LFE=0.1*FL|BL=0.7*FR|BR=0.7*FL|SL=0.6*FL|SR=0.6*FR"
mk("-i", p("music.wav"), "-af", pan, "-c:a", "ac3", "-b:a", "448k", p("music51.ac3"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_f32le", p("f6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_s16le", p("s6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan, "-c:a", "pcm_f64le", p("d6.wav"))
mk("-i", p("music.wav"), "-ar", "48000", "-af", pan8, "-c:a", "pcm_f32le", p("f8.wav"))
mk("-i", p("music.wav"), "-c:a", "pcm_f32le", p("f2.wav"))
mk("-i", p("music.wav"), "-ac", "1", "-c:a", "pcm_s16le", p("s1.wav"))
mk("-i", p("music.wav"), "-c:a", "pcm_u8", p("u2.wav"))

J = []  # (group, name, args, out, ffmpeg extra args, fffmpeg extra args)


def job(group, name, args, out="o.wav", ff=(), fff=None):
    J.append((group, name, list(args), out, list(ff), list(ff if fff is None else fff)))


def i(f):
    return ["-i", p(f)]


if "swr" in GROUPS or "all" in GROUPS:
    job("swr", "AC-3 5.1 decode", i("music51.ac3"))
    job("swr", "AC-3 5.1 -ac 2 -ar 16000", i("music51.ac3") + ["-ac", "2", "-ar", "16000"])
    job("swr", "AC-3 5.1 -ac 2", i("music51.ac3") + ["-ac", "2"])
    job("swr", "AC-3 5.1 -ar 44100", i("music51.ac3") + ["-ar", "44100"])
    job("swr", "flt 5.1 -ar 16000", i("f6.wav") + ["-ar", "16000"])
    job("swr", "flt 5.1 -ac 2", i("f6.wav") + ["-ac", "2"])
    job("swr", "flt 5.1 -ac 2 -ar 16000", i("f6.wav") + ["-ac", "2", "-ar", "16000"])
    job("swr", "flt 5.1 -ar 96000 flt out", i("f6.wav") + ["-ar", "96000", "-c:a", "pcm_f32le"])
    job("swr", "flt 5.1 -ar 44100 flt out", i("f6.wav") + ["-ar", "44100", "-c:a", "pcm_f32le"])
    job("swr", "s16 5.1 -ar 44100", i("s6.wav") + ["-ar", "44100"])
    job("swr", "s16 5.1 -ac 2 -ar 16000", i("s6.wav") + ["-ac", "2", "-ar", "16000"])
    job("swr", "s16 5.1 -ac 2 (integer mix)", i("s6.wav") + ["-ac", "2"])
    job("swr", "dbl 5.1 -ar 16000 dbl out", i("d6.wav") + ["-ar", "16000", "-c:a", "pcm_f64le"])
    job("swr", "dbl 5.1 -ac 2 -ar 44100", i("d6.wav") + ["-ac", "2", "-ar", "44100"])
    job("swr", "dbl 5.1 -ac 2", i("d6.wav") + ["-ac", "2"])
    job("swr", "flt 7.1 -ar 16000", i("f8.wav") + ["-ar", "16000"])
    job("swr", "flt 7.1 -ac 2 -ar 44100", i("f8.wav") + ["-ac", "2", "-ar", "44100"])
    job("swr", "flt 7.1 -ac 2", i("f8.wav") + ["-ac", "2"])
    job("swr", "s16 stereo 44.1k -ar 48000", i("music.wav") + ["-ar", "48000"])
    job("swr", "s16 stereo 44.1k -ac 1 -ar 16000", i("music.wav") + ["-ac", "1", "-ar", "16000"])
    job("swr", "flt stereo 44.1k -ar 96000 flt out", i("f2.wav") + ["-ar", "96000", "-c:a", "pcm_f32le"])
    job("swr", "flt stereo 44.1k -ar 48000 flt out", i("f2.wav") + ["-ar", "48000", "-c:a", "pcm_f32le"])
    job("swr", "flt stereo 44.1k -ar 8000", i("f2.wav") + ["-ar", "8000"])
    job("swr", "s16 stereo 44.1k -ar 44099 (blending)", i("music.wav") + ["-ar", "44099"])
    job("swr", "s16 mono 44.1k -ar 16000", i("s1.wav") + ["-ar", "16000"])
    job("swr", "s16 mono 44.1k -ac 2 -ar 48000", i("s1.wav") + ["-ac", "2", "-ar", "48000"])
    job("swr", "u8 stereo -ar 22050 u8 out (integer resampler)", i("u2.wav") + ["-ar", "22050", "-c:a", "pcm_u8"])
    job("swr", "flt stereo to s16 (conversion only)", i("f2.wav"))
    job("swr", "s16 stereo to flt", i("music.wav") + ["-c:a", "pcm_f32le"])
    job("swr", "s16 stereo to s24", i("music.wav") + ["-c:a", "pcm_s24le"])
    job("swr", "s16 stereo to s16 (decode and encode only)", i("music.wav") + ["-c:a", "pcm_s16le"])
    job("swr", "flt 5.1 to flt (decode and encode only)", i("f6.wav") + ["-c:a", "pcm_f32le"])
    job("swr", "flt 5.1 to s16", i("f6.wav"))
    job("swr", "dbl 5.1 to s24", i("d6.wav") + ["-c:a", "pcm_s24le"])

if "codec" in GROUPS or "all" in GROUPS:
    have = {}
    have["mp3"] = mk("-i", p("music.wav"), "-c:a", "libmp3lame", "-b:a", "192k", p("music.mp3"), check=False)
    have["flac"] = mk("-i", p("music.wav"), "-c:a", "flac", p("music.flac"), check=False)
    have["flac24"] = mk("-i", p("music.wav"), "-ar", "96000", "-c:a", "flac", "-sample_fmt", "s32", p("music24.flac"), check=False)
    have["flac6"] = mk("-i", p("s6.wav"), "-c:a", "flac", p("music51.flac"), check=False)
    have["aac"] = mk("-i", p("music.wav"), "-c:a", "aac", "-b:a", "128k", p("music.m4a"), check=False)
    have["aac6"] = mk("-i", p("s6.wav"), "-c:a", "aac", "-b:a", "384k", p("music51.m4a"), check=False)
    have["he"] = mk("-i", p("music.wav"), "-c:a", "libfdk_aac", "-profile:a", "aac_he", "-b:a", "64k", p("music_he.m4a"), check=False) or \
        mk("-i", p("music.wav"), "-c:a", "aac_at", "-profile:a", "4", "-b:a", "64k", p("music_he.m4a"), check=False)
    have["hev2"] = mk("-i", p("music.wav"), "-c:a", "libfdk_aac", "-profile:a", "aac_he_v2", "-b:a", "32k", p("music_hev2.m4a"), check=False) or \
        mk("-i", p("music.wav"), "-c:a", "aac_at", "-profile:a", "28", "-b:a", "32k", p("music_hev2.m4a"), check=False)
    have["opus"] = mk("-i", p("music.wav"), "-c:a", "libopus", "-b:a", "96k", p("music.opus"), check=False)
    have["vorbis"] = mk("-i", p("music.wav"), "-c:a", "libvorbis", "-q:a", "5", p("music.ogg"), check=False)
    have["alac"] = mk("-i", p("music.wav"), "-c:a", "alac", p("music_alac.m4a"), check=False)
    have["eac3"] = mk("-i", p("music.wav"), "-af", pan, "-c:a", "eac3", "-b:a", "384k", p("music51.eac3"), check=False)
    have["mp2"] = mk("-i", p("music.wav"), "-c:a", "mp2", "-b:a", "192k", p("music.mp2"), check=False)
    have["adpcm"] = mk("-i", p("music.wav"), "-c:a", "adpcm_ima_wav", p("music_ima.wav"), check=False)
    have["s24"] = mk("-i", p("music.wav"), "-c:a", "pcm_s24le", p("s24.wav"), check=False)
    for key, name, f in (("flac", "FLAC decode", "music.flac"), ("flac24", "FLAC 96k/24 decode to s24", "music24.flac"),
                         ("flac6", "FLAC 5.1 decode", "music51.flac"), ("mp3", "MP3 decode", "music.mp3"),
                         ("aac", "AAC-LC decode", "music.m4a"), ("aac6", "AAC-LC 5.1 decode", "music51.m4a"),
                         ("he", "HE-AAC v1 decode", "music_he.m4a"), ("hev2", "HE-AAC v2 decode", "music_hev2.m4a"),
                         ("opus", "Opus decode", "music.opus"), ("vorbis", "Vorbis decode", "music.ogg"),
                         ("alac", "ALAC decode", "music_alac.m4a"), ("eac3", "E-AC-3 5.1 decode", "music51.eac3"),
                         ("mp2", "MP2 decode", "music.mp2"), ("adpcm", "ADPCM IMA decode", "music_ima.wav"),
                         ("s24", "s24 WAV to s16", "s24.wav")):
        if have[key]:
            job("codec", name, i(f) + (["-c:a", "pcm_s24le"] if key == "flac24" else []))
    if have["mp3"]:
        job("codec", "MP3 -ar 16000 -ac 1", i("music.mp3") + ["-ar", "16000", "-ac", "1"])
    if have["aac"]:
        job("codec", "AAC-LC -ar 16000 -ac 1", i("music.m4a") + ["-ar", "16000", "-ac", "1"])
    if have["opus"]:
        job("codec", "Opus -ar 16000 -ac 1", i("music.opus") + ["-ar", "16000", "-ac", "1"])
    job("codec", "WAV to FLAC", i("music.wav"), "o.flac")
    job("codec", "WAV 5.1 to FLAC", i("s6.wav"), "o.flac")
    job("codec", "WAV to MP3 128k", i("music.wav") + ["-b:a", "128k"], "o.mp3")
    job("codec", "WAV to AAC 128k", i("music.wav") + ["-b:a", "128k"], "o.m4a")
    job("codec", "WAV to Opus 96k", i("music.wav") + ["-b:a", "96k", "-c:a", "libopus"], "o.opus")
    job("codec", "WAV to Vorbis q5", i("music.wav") + ["-q:a", "5", "-c:a", "libvorbis"], "o.ogg")
    job("codec", "WAV to ALAC", i("music.wav") + ["-c:a", "alac"], "o.m4a")
    job("codec", "WAV to AC-3 192k", i("music.wav") + ["-c:a", "ac3", "-b:a", "192k"], "o.ac3")
    job("codec", "WAV to MP2", i("music.wav") + ["-c:a", "mp2", "-b:a", "192k"], "o.mp2")
    job("codec", "WAV to ADPCM IMA", i("music.wav") + ["-c:a", "adpcm_ima_wav"], "o.wav")
    job("codec", "WAV to AIFF", i("music.wav"), "o.aiff")
    job("codec", "WAV to MKA copy", i("music.wav") + ["-c", "copy"], "o.mka")

if "filter" in GROUPS or "all" in GROUPS:
    for name, f in (
        ("volume=0.5", "volume=0.5"), ("volume=-6dB", "volume=-6dB"),
        ("equalizer", "equalizer=f=1000:t=q:w=1:g=6"), ("bass+treble", "bass=g=5,treble=g=-3"),
        ("highpass", "highpass=f=200"), ("lowpass", "lowpass=f=3000"), ("3 x equalizer", "equalizer=f=100:g=3,equalizer=f=1000:g=-3,equalizer=f=8000:g=2"),
        ("acompressor", "acompressor=threshold=0.1:ratio=4:attack=20:release=250"), ("alimiter", "alimiter=limit=0.8"),
        ("agate", "agate"), ("atempo=1.25", "atempo=1.25"), ("atempo=0.8", "atempo=0.8"), ("atempo=2", "atempo=2"),
        ("afade in+out", "afade=t=in:d=5,afade=t=out:st=290:d=10"), ("loudnorm", "loudnorm"),
        ("loudnorm,aresample=48000", "loudnorm,aresample=48000"),
        ("dynaudnorm", "dynaudnorm"), ("aecho", "aecho=0.8:0.9:1000:0.3"), ("pan to mono", "pan=mono|c0=0.5*c0+0.5*c1"),
        ("aresample=48000 (filter)", "aresample=48000"), ("aformat=fltp", "aformat=sample_fmts=fltp"),
        ("channelmap swap", "channelmap=1|0"), ("adelay", "adelay=100|200"), ("apad+atrim", "apad=pad_dur=1,atrim=0:299"),
        ("silenceremove", "silenceremove=start_periods=1:start_threshold=-50dB"), ("asetrate+aresample", "asetrate=48000,aresample=44100"),
        ("highpass,lowpass,volume,alimiter", "highpass=f=80,lowpass=f=12000,volume=1.5,alimiter"),
        ("compand", "compand=0.3|0.3:1|1:-90/-60|-60/-40|-40/-30|-20/-20:6:0:-90:0.2"), ("stereotools", "stereotools=mlev=0.5"),
        ("afftdn", "afftdn"), ("firequalizer", "firequalizer=gain_entry='entry(100,3);entry(1000,-3)'"),
        ("aphaser", "aphaser"), ("flanger", "flanger"), ("tremolo", "tremolo"), ("extrastereo", "extrastereo"),
        ("crystalizer", "crystalizer"), ("deesser", "deesser"), ("speechnorm", "speechnorm"), ("areverse 60 s", "atrim=0:60,areverse"),
        ("ebur128 (null out)", "ebur128"), ("volumedetect", "volumedetect"), ("astats", "astats"),
    ):
        job("filter", "-af " + name, i("music.wav") + ["-af", f])
    job("filter", "-af volume=0.5 (flt 5.1 in, flt out)", i("f6.wav") + ["-af", "volume=0.5", "-c:a", "pcm_f32le"])
    job("filter", "-af equalizer (flt 5.1 in, flt out)", i("f6.wav") + ["-af", "equalizer=f=1000:t=q:w=1:g=6", "-c:a", "pcm_f32le"])
    job("filter", "-af acompressor (flt 5.1)", i("f6.wav") + ["-af", "acompressor"])
    job("filter", "-af loudnorm (flt 5.1)", i("f6.wav") + ["-af", "loudnorm"])
    job("filter", "-af silenceremove stop_periods=-1", i("music.wav") + ["-af", "silenceremove=stop_periods=-1:stop_duration=0.5:stop_threshold=-50dB"])
    job("filter", "-af firequalizer (mono)", i("s1.wav") + ["-af", "firequalizer=gain_entry='entry(100,3);entry(1000,-3)'"])
    job("filter", "-af firequalizer (flt 5.1)", i("f6.wav") + ["-af", "firequalizer=gain_entry='entry(100,3);entry(1000,-3)'"])
    job("filter", "-af superequalizer", i("music.wav") + ["-af", "superequalizer=1b=2:5b=0.5:12b=3"])
    job("filter", "-af afftdn (mono)", i("s1.wav") + ["-af", "afftdn"])
    job("filter", "-af volumedetect (flt 5.1)", i("f6.wav") + ["-af", "volumedetect"])
    job("filter", "-af atempo=2 (flt 5.1)", i("f6.wav") + ["-af", "atempo=2"])
    job("filter", "-af atempo=4", i("music.wav") + ["-af", "atempo=4"])
    job("filter", "acrossfade d=30 tri", i("music.wav") + i("f2.wav") + ["-filter_complex", "acrossfade=d=30:c1=tri:c2=qsin"])
    job("filter", "asplit 2 outputs", i("music.wav") + ["-filter_complex", "asplit[a][b]", "-map", "[a]", os.path.join(shm, "audio_speed_oa.wav"), "-map", "[b]"])
    job("filter", "amix 2 inputs", i("music.wav") + i("f2.wav") + ["-filter_complex", "amix=inputs=2"])
    job("filter", "amerge 2 inputs", i("music.wav") + i("f2.wav") + ["-filter_complex", "amerge=inputs=2"])
    job("filter", "concat 2 inputs", i("music.wav") + i("music.wav") + ["-filter_complex", "concat=n=2:v=0:a=1"])
    job("filter", "acrossfade", i("music.wav") + i("music.wav") + ["-filter_complex", "acrossfade=d=5"])
    job("filter", "channelsplit", i("music.wav") + ["-filter_complex", "channelsplit[l][r]", "-map", "[l]", os.path.join(shm, "audio_speed_ol.wav"), "-map", "[r]"])


def run(binary, args, out, extra):
    o = os.path.join(shm, "audio_speed_" + out)
    best = (1e9, 1e9)
    for _ in range(RUNS):
        if os.path.exists(o):
            os.remove(o)
        u0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.perf_counter()
        r = subprocess.run([binary, "-v", "error", "-y", *args, *extra, o], stderr=subprocess.DEVNULL)
        w = time.perf_counter() - t
        u1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        if r.returncode != 0:
            return None
        c = u1.ru_utime - u0.ru_utime + u1.ru_stime - u0.ru_stime
        best = min(best, (w, c))
    return best


bins = [("ffmpeg", "ffmpeg")] + [(os.path.basename(b), b) for b in sys.argv[2:]]
print("%-48s" % "job" + "".join("%22s" % n for n, _ in bins) + "   ffmpeg / last (wall, cpu)")
low = []
for group, name, args, out, ff, fff in J:
    if group not in GROUPS and "all" not in GROUPS:
        continue
    if ONLY and not any(o in name for o in ONLY):
        continue
    res = [run(b, args, out, ff if n == "ffmpeg" else fff) for n, b in bins]
    cells = "".join("%22s" % ("failed" if r is None else "%.3f / %.3f" % r) for r in res)
    ratio = "-"
    if res[0] and res[-1]:
        ratio = "%.2fx %.2fx" % (res[0][0] / res[-1][0], res[0][1] / max(res[-1][1], 1e-6))
        if res[0][0] / res[-1][0] < 1.2:
            low.append(name)
    print("%-48s%s   %s" % (name[:47], cells, ratio), flush=True)
print("below 1.2x:", "; ".join(low))
