//! Differential tests: every frame of every generated stream must be byte-identical to
//! what the system `ffmpeg` software decoder produces, in the same order and count.
//! The suite is skipped when `ffmpeg` (or the encoder a case needs) is not installed.
mod common;
use common::*;
use fffmpeg_h264::dsp::Dsp;
use fffmpeg_h264::H264Decoder;

/// Moving, noisy content: exercises every inter mode and plenty of residual.
const MOTION: &str = "testsrc2=s=352x288:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t";
const MOTION_QCIF: &str = "testsrc2=s=176x144:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t";
const PLAIN: &str = "testsrc2=s=320x240:r=25";
const NOISE: &str = "nullsrc=s=320x240:r=25,geq=random(1)*255:random(2)*255:random(3)*255";
const MANDEL: &str = "mandelbrot=s=640x480:r=25";
const LIFE: &str =
    "life=s=320x240:mold=10:r=25:ratio=0.1:death_color=#C83232:life_color=#00ff00,scale=640:480:flags=neighbor";
const ZOOM: &str = "testsrc2=s=640x360:r=25,zoompan=z='1+0.02*on':d=1:s=640x360";
const FADE: &str = "testsrc2=s=352x288:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t,fade=in:0:20,fade=out:25:15";
// Interlaced content: every frame is woven from two moments in time.
const I_MOTION: &str = "testsrc2=s=352x288:r=50,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t,interlace";
const I_NOISY: &str = "testsrc2=s=352x288:r=50,rotate=a=t*0.7:c=gray,noise=alls=40:allf=t,interlace";
const I_FADE: &str =
    "testsrc2=s=352x288:r=50,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t,fade=in:0:40,fade=out:50:30,interlace";
const I_WEAVE: &str = "testsrc2=s=352x144:r=50,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t,tinterlace=interleave_top";
const I_LIFE: &str = "life=s=176x144:mold=10:r=50:ratio=0.1:death_color=#C83232:life_color=#00ff00,scale=352:288:flags=neighbor,interlace";

fn run(name: &str, ext: &str, src: &str, frames: usize, enc: &str) {
    if !have_ffmpeg() {
        eprintln!("skipping {name}: ffmpeg not found");
        return;
    }
    let encoder = enc.split_whitespace().skip_while(|a| *a != "-c:v").nth(1).unwrap_or("libx264");
    if !have_encoder(encoder) {
        eprintln!("skipping {name}: encoder {encoder} not available");
        return;
    }
    let tmp = TempDir::new(name);
    let file = tmp.path(&format!("in.{ext}"));
    // (4:2:0 with 8 bits unless the case says something else)
    let format = if enc.contains("-pix_fmt") { "" } else { "-pix_fmt yuv420p " };
    encode(src, frames, &format!("{format}{enc}"), &file).unwrap_or_else(|e| panic!("{name}: encode failed: {e}"));
    let reference = reference_yuv(&file, &tmp.path("ref.yuv"));
    let (params, packets) = read_packets(&file);
    // Once with the fastest kernels for this machine, once with the scalar reference.
    for (kernels, dsp) in [("best", Dsp::best()), ("scalar", Dsp::scalar())] {
        let name = format!("{name} [{kernels} kernels]");
        let mut dec = H264Decoder::new(&params).unwrap_or_else(|e| panic!("{name}: {e}"));
        dec.set_dsp(dsp);
        let (decoded, errors) = decode_all(&mut dec, &packets);
        assert!(errors.is_empty(), "{name}: decode errors: {errors:?}");
        assert_frames_match(&name, &decoded, &reference);
    }
    // Frame threading (0 = one thread per CPU). Repeated, because a race would only
    // show up now and then; with poisoned picture storage, so that a read of something
    // not decoded yet cannot go unnoticed. Thread count 1 checks the same for the
    // single-threaded path (borders, unwritten motion data).
    for threads in [1, 2, 3, 4, 8, 16, 0] {
        for run in 0..if threads == 1 { 1 } else { thread_test_runs() } {
            let name = format!("{name} [{threads} threads, run {run}]");
            let mut dec = H264Decoder::with_threads(&params, threads).unwrap_or_else(|e| panic!("{name}: {e}"));
            dec.set_poison(true);
            let (decoded, errors) = decode_all(&mut dec, &packets);
            assert!(errors.is_empty(), "{name}: decode errors: {errors:?}");
            assert_frames_match(&name, &decoded, &reference);
        }
    }
}

/// A test card on which small objects move, some with parts of a sample per frame.
const STILL: &str =
    "smptehdbars=s=640x368:r=25[a];testsrc2=s=96x64:r=25[b];[a][b]overlay=x='100+t*37':y='90+20*sin(t*3)'";
const STILL_FADE: &str =
    "smptehdbars=s=640x368:r=25[a];testsrc2=s=96x64:r=25[b];[a][b]overlay=x='100+t*37':y=90,fade=in:0:50";
/// Noise that changes in part of the picture only.
const STILL_NOISE: &str = "smptehdbars=s=640x368:r=25[a];nullsrc=s=256x128:r=25,geq=random(1)*255:128:128[b];[a][b]overlay=x='100+t*20':y=100";

macro_rules! cases {
    ($($name:ident: $ext:literal, $src:expr, $frames:literal, $enc:literal;)*) => {
        $(
            #[test]
            fn $name() {
                run(stringify!($name), $ext, $src, $frames, $enc);
            }
        )*
    };
}

cases! {
    // Profiles and entropy coders.
    baseline_plain: "mp4", PLAIN, 40, "-c:v libx264 -profile:v baseline";
    baseline_motion_refs4: "mp4", MOTION, 40, "-c:v libx264 -profile:v baseline -refs 4";
    baseline_all_partitions: "mp4", MOTION, 40, "-c:v libx264 -profile:v baseline -preset slower -refs 4 -x264-params partitions=all";
    main_cavlc_bf2: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -coder 0 -bf 2";
    main_cabac_bf0: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -coder 1 -bf 0";
    main_cabac_bf2: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -coder 1 -bf 2";
    main_cabac_bf2_qp40: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -coder 1 -bf 2 -qp 40 -x264-params weightp=0:weightb=0";
    high_cabac_bf3_refs4: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 3 -refs 4";
    high_cavlc_bf3_refs4: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -coder 0 -bf 3 -refs 4";
    high_no_8x8dct: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params 8x8dct=0";
    high_all_partitions: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -preset slower -x264-params partitions=all:8x8dct=1";
    // B-frame structure, references, reordering.
    b_pyramid_refs8: "mp4", MOTION, 80, "-c:v libx264 -profile:v high -bf 3 -refs 8 -b_strategy 2 -x264-params b-pyramid=normal:direct=auto";
    b_pyramid_strict: "mp4", MOTION, 80, "-c:v libx264 -profile:v high -bf 5 -refs 3 -x264-params b-pyramid=strict:b-adapt=0";
    b_strategy0_bf3: "mp4", MOTION, 60, "-c:v libx264 -profile:v main -bf 3 -b_strategy 0";
    refs16_veryslow: "mp4", MOTION_QCIF, 80, "-c:v libx264 -profile:v high -bf 3 -refs 16 -preset veryslow -x264-params b-pyramid=normal";
    refs1: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -refs 1";
    open_gop: "mp4", MOTION, 80, "-c:v libx264 -profile:v high -bf 3 -g 12 -x264-params open-gop=1";
    keyint7: "mp4", MOTION, 60, "-c:v libx264 -profile:v high -bf 2 -g 7";
    intra_only: "mp4", MOTION, 20, "-c:v libx264 -profile:v high -g 1";
    intra_refresh: "mp4", MOTION, 80, "-c:v libx264 -profile:v high -x264-params intra-refresh=1:keyint=30";
    // Prediction tools.
    direct_temporal: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 3 -x264-params direct=temporal";
    direct_spatial: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 3 -x264-params direct=spatial";
    direct_temporal_cavlc_pyramid: "mp4", MOTION, 60, "-c:v libx264 -profile:v main -coder 0 -bf 4 -refs 4 -x264-params direct=temporal:b-pyramid=normal";
    weighted_p_and_b: "mp4", FADE, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params weightp=2:weightb=1";
    weighted_p1_main: "mp4", FADE, 40, "-c:v libx264 -profile:v main -bf 3 -x264-params weightp=1:weightb=1";
    weighted_cavlc_no_b: "mp4", FADE, 40, "-c:v libx264 -profile:v main -coder 0 -bf 0 -x264-params weightp=2";
    zoom_temporal_weighted: "mp4", ZOOM, 40, "-c:v libx264 -profile:v high -bf 2 -preset slow -x264-params weightp=2:weightb=1:direct=temporal";
    constrained_intra: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params constrained-intra=1";
    constrained_intra_cavlc: "mp4", MOTION, 40, "-c:v libx264 -profile:v baseline -x264-params constrained-intra=1";
    scaling_lists_jvt: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params cqm=jvt";
    scaling_lists_jvt_cavlc: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -coder 0 -bf 2 -x264-params cqm=jvt";
    // Quantiser range, I_PCM.
    qp1: "mp4", MOTION, 20, "-c:v libx264 -profile:v high -qp 1";
    qp51: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -qp 51";
    qp51_cavlc: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -coder 0 -qp 51 -bf 2";
    chroma_qp_offset: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params chroma-qp-offset=-6";
    pcm_cabac: "mp4", NOISE, 10, "-c:v libx264 -profile:v high -qp 1 -bf 2 -preset slow -x264-params psy=0";
    pcm_cavlc: "mp4", NOISE, 10, "-c:v libx264 -profile:v main -coder 0 -qp 2 -bf 2 -preset slow -x264-params psy=0";
    noise_qp4_cavlc: "mp4", NOISE, 10, "-c:v libx264 -profile:v high -coder 0 -qp 4 -bf 2";
    // Slices and deblocking.
    slices4: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -slices 4";
    slices_deblock_inside_only: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -threads 4 -x264-params sliced-threads=1:slices=4";
    slice_max_mbs: "h264", MOTION, 40, "-c:v libx264 -profile:v main -bf 2 -x264-params slice-max-mbs=37";
    slice_max_size: "mp4", MOTION, 40, "-c:v libx264 -profile:v baseline -threads 3 -x264-params slice-max-size=300:sliced-threads=1";
    no_deblock: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params no-deblock=1";
    deblock_offsets: "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params deblock=-2,3";
    deblock_offsets_strong: "mp4", MOTION, 40, "-c:v libx264 -profile:v main -bf 2 -qp 38 -x264-params deblock=6,6";
    // Picture sizes and cropping.
    crop_322x242: "mp4", "testsrc2=s=322x242:r=25", 40, "-c:v libx264 -profile:v high -bf 2";
    // Cropping on every side (the ffmpeg command crops exactly; libavcodec on its own
    // would round a left crop down to keep the planes aligned).
    crop_left_8: "h264", "testsrc2=s=352x288:r=25", 12, "-c:v libx264 -profile:v high -bf 2 -bsf:v h264_metadata=crop_left=8:crop_right=6:crop_top=4:crop_bottom=10";
    crop_left_72: "h264", "testsrc2=s=352x288:r=25", 12, "-c:v libx264 -profile:v high -bf 2 -bsf:v h264_metadata=crop_left=72:crop_right=2";
    crop_left_64_mbaff: "h264", "testsrc2=s=352x288:r=50,interlace", 12, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -bsf:v h264_metadata=crop_left=64:crop_top=8";
    size_16x16: "mp4", "testsrc2=s=16x16:r=25", 40, "-c:v libx264 -profile:v high -bf 2";
    size_18x34: "mp4", "testsrc2=s=18x34:r=25", 12, "-c:v libx264 -profile:v high -bf 2";
    size_1920x1080: "mp4", "testsrc2=s=1920x1080:r=30", 12, "-c:v libx264 -profile:v high -bf 2 -preset fast";
    // Other content.
    mandelbrot: "mp4", MANDEL, 40, "-c:v libx264 -profile:v high -bf 3 -refs 4 -crf 28";
    life: "mp4", LIFE, 40, "-c:v libx264 -profile:v main -bf 2";
    // Pictures that mostly stand still: runs of skipped macroblocks without motion.
    // Quantisers around the lowest one at which an edge is filtered.
    deblock_qp_15: "mp4", MOTION, 20, "-c:v libx264 -profile:v high -bf 2 -qp 15 -x264-params ipratio=1.0:pbratio=1.2:chroma-qp-offset=0";
    deblock_qp_13_offsets: "mp4", MOTION, 20, "-c:v libx264 -profile:v high -bf 2 -qp 13 -x264-params deblock=2,1:chroma-qp-offset=3";
    deblock_qp_20_offsets: "mp4", MOTION, 20, "-c:v libx264 -profile:v high -bf 2 -qp 20 -x264-params deblock=-3,-2:chroma-qp-offset=-4";
    deblock_qp_mixed: "mp4", STILL, 40, "-c:v libx264 -profile:v high -bf 2 -crf 11 -x264-params aq-mode=2:aq-strength=2.0:slices=3:chroma-qp-offset=2";
    still_cabac: "mp4", STILL, 60, "-c:v libx264 -profile:v high -bf 2 -refs 3";
    still_cavlc: "mp4", STILL, 60, "-c:v libx264 -profile:v main -coder 0 -bf 2 -refs 3";
    still_baseline: "mp4", STILL, 60, "-c:v libx264 -profile:v baseline -refs 2";
    still_weightb_pyramid: "mp4", STILL, 80, "-c:v libx264 -profile:v high -bf 4 -refs 5 -b_strategy 0 -x264-params weightb=1:b-pyramid=normal:direct=spatial";
    still_no_weightb: "mp4", STILL, 60, "-c:v libx264 -profile:v high -bf 3 -x264-params weightb=0:direct=spatial";
    still_temporal: "mp4", STILL, 60, "-c:v libx264 -profile:v high -bf 3 -x264-params direct=temporal";
    still_fade: "mp4", STILL_FADE, 60, "-c:v libx264 -profile:v high -bf 2 -x264-params weightp=2";
    still_fade_cavlc: "mp4", STILL_FADE, 60, "-c:v libx264 -profile:v main -coder 0 -bf 0 -x264-params weightp=2";
    still_slices: "h264", STILL, 60, "-c:v libx264 -profile:v high -bf 2 -x264-params slice-max-mbs=101";
    still_slices_cavlc: "h264", STILL, 60, "-c:v libx264 -profile:v main -coder 0 -bf 2 -x264-params slice-max-mbs=57";
    still_deblock_strong: "mp4", STILL, 60, "-c:v libx264 -profile:v high -bf 2 -qp 40 -x264-params deblock=6,6";
    still_noise: "mp4", STILL_NOISE, 60, "-c:v libx264 -profile:v high -bf 3 -refs 4 -qp 34";
    // More than 8 bits, 4:2:2 and monochrome.
    high10_cabac: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 3 -refs 4";
    high10_cavlc: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -coder 0 -bf 2";
    high10_no_8x8dct_temporal: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 3 -x264-params 8x8dct=0:direct=temporal:b-pyramid=normal";
    high10_weighted: "mp4", FADE, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -x264-params weightp=2:weightb=1";
    high10_weighted_cavlc: "mp4", FADE, 40, "-pix_fmt yuv420p10le -c:v libx264 -coder 0 -bf 0 -x264-params weightp=2";
    high10_all_partitions: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -preset slower -x264-params partitions=all";
    high10_scaling_lists: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -x264-params cqm=jvt";
    high10_low_qp: "mp4", MOTION, 20, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -qp 3";
    high10_qp_offsets: "mp4", MOTION, 20, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -crf 8 -x264-params chroma-qp-offset=-12:deblock=3,3";
    high10_strong_deblock: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -qp 45 -x264-params deblock=6,6";
    high10_pcm_cabac: "mp4", NOISE, 10, "-pix_fmt yuv420p10le -c:v libx264 -qp 1 -bf 2 -preset slow -x264-params psy=0";
    high10_pcm_cavlc: "mp4", NOISE, 10, "-pix_fmt yuv420p10le -c:v libx264 -coder 0 -qp 1 -bf 2 -preset slow -x264-params psy=0";
    high10_mbaff: "mp4", I_MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -flags +ildct+ilme -bf 3 -refs 4";
    high10_mbaff_cavlc: "mp4", I_FADE, 40, "-pix_fmt yuv420p10le -c:v libx264 -coder 0 -flags +ildct+ilme -bf 2 -x264-params weightp=2";
    high10_constrained_intra_mbaff: "mp4", I_NOISY, 30, "-pix_fmt yuv420p10le -c:v libx264 -flags +ildct+ilme -bf 0 -g 1";
    high10_slices: "mp4", MOTION, 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -slices 4";
    high10_crop: "mp4", "testsrc2=s=322x242:r=25", 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2";
    high10_crop_left: "h264", "testsrc2=s=352x288:r=25", 12, "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -bsf:v h264_metadata=crop_left=8:crop_right=6:crop_top=4:crop_bottom=10";
    high10_size_16x16: "mp4", "testsrc2=s=16x16:r=25", 40, "-pix_fmt yuv420p10le -c:v libx264 -bf 2";
    high422_8bit: "mp4", MOTION, 40, "-pix_fmt yuv422p -c:v libx264 -bf 3 -refs 4";
    high422_8bit_cavlc: "mp4", MOTION, 40, "-pix_fmt yuv422p -c:v libx264 -coder 0 -bf 2";
    high422_10bit: "mp4", MOTION, 40, "-pix_fmt yuv422p10le -c:v libx264 -bf 3 -refs 4";
    high422_10bit_cavlc_no_8x8dct: "mp4", MOTION, 40, "-pix_fmt yuv422p10le -c:v libx264 -coder 0 -bf 2 -x264-params 8x8dct=0";
    high422_weighted: "mp4", FADE, 40, "-pix_fmt yuv422p10le -c:v libx264 -bf 2 -x264-params weightp=2:weightb=1";
    high422_mbaff: "mp4", I_MOTION, 40, "-pix_fmt yuv422p10le -c:v libx264 -flags +ildct+ilme -bf 3 -refs 4";
    high422_mbaff_cavlc: "mp4", I_MOTION, 40, "-pix_fmt yuv422p -c:v libx264 -coder 0 -flags +ildct+ilme -bf 2";
    high422_pcm: "mp4", NOISE, 10, "-pix_fmt yuv422p10le -c:v libx264 -qp 1 -bf 2 -preset slow -x264-params psy=0";
    high444: "mp4", MOTION, 40, "-pix_fmt yuv444p -c:v libx264 -bf 3 -refs 4";
    high444_cavlc: "mp4", MOTION, 40, "-pix_fmt yuv444p -c:v libx264 -coder 0 -bf 2";
    high444_10bit: "mp4", MOTION, 40, "-pix_fmt yuv444p10le -c:v libx264 -bf 3 -refs 4 -preset slower";
    high444_10bit_no_8x8dct: "mp4", MOTION, 40, "-pix_fmt yuv444p10le -c:v libx264 -bf 2 -x264-params 8x8dct=0";
    high444_matrices: "mp4", MOTION, 40, "-pix_fmt yuv444p -c:v libx264 -bf 2 -x264-params cqm=jvt:cb-qp-offset=4";
    high444_weighted: "mp4", FADE, 40, "-pix_fmt yuv444p10le -c:v libx264 -bf 2 -x264-params weightp=2:weightb=1";
    high444_mbaff: "mp4", I_MOTION, 40, "-pix_fmt yuv444p -c:v libx264 -flags +ildct+ilme -bf 3 -refs 4";
    high444_mbaff_cavlc: "mp4", I_MOTION, 40, "-pix_fmt yuv444p10le -c:v libx264 -coder 0 -flags +ildct+ilme -bf 2";
    high444_pcm: "mp4", NOISE, 10, "-pix_fmt yuv444p -c:v libx264 -qp 1 -bf 2 -preset slow -x264-params psy=0";
    high444_rgb: "mp4", MOTION, 40, "-pix_fmt gbrp -c:v libx264rgb -bf 2";
    lossless: "mp4", MOTION, 30, "-pix_fmt yuv420p -c:v libx264 -qp 0 -bf 3 -refs 3";
    lossless_intra: "mp4", MOTION, 6, "-pix_fmt yuv420p -c:v libx264 -qp 0 -g 1 -preset veryslow";
    lossless_ultrafast: "mp4", MOTION, 20, "-pix_fmt yuv420p -c:v libx264 -qp 0 -preset ultrafast";
    lossless_10bit: "mp4", MOTION, 20, "-pix_fmt yuv420p10le -c:v libx264 -qp 0 -bf 2";
    lossless_422: "mp4", MOTION, 20, "-pix_fmt yuv422p -c:v libx264 -qp 0 -bf 2 -preset slower";
    lossless_422_cavlc: "mp4", MOTION, 20, "-pix_fmt yuv422p10le -c:v libx264 -qp 0 -coder 0 -bf 2";
    lossless_444: "mp4", MOTION, 20, "-pix_fmt yuv444p -c:v libx264 -qp 0 -bf 2 -preset slower";
    lossless_444_cavlc: "mp4", MOTION, 20, "-pix_fmt yuv444p10le -c:v libx264 -qp 0 -coder 0 -bf 2";
    lossless_rgb: "mp4", MOTION, 20, "-pix_fmt gbrp -c:v libx264rgb -qp 0 -bf 2";
    lossless_mbaff: "mp4", I_MOTION, 20, "-pix_fmt yuv420p -c:v libx264 -qp 0 -flags +ildct+ilme -bf 2";
    lossless_noise: "mp4", NOISE, 6, "-pix_fmt yuv420p -c:v libx264 -qp 0 -bf 2";
    high444_odd_size: "mp4", "testsrc2=s=323x243:r=25", 20, "-pix_fmt yuv444p -c:v libx264 -bf 2";
    high422_odd_height: "mp4", "testsrc2=s=322x243:r=25", 20, "-pix_fmt yuv422p -c:v libx264 -bf 2";
    monochrome: "mp4", MOTION, 40, "-pix_fmt gray -c:v libx264 -bf 2";
    monochrome_cavlc: "mp4", MOTION, 40, "-pix_fmt gray -c:v libx264 -coder 0 -bf 2";
    monochrome_10bit: "mp4", MOTION, 40, "-pix_fmt gray10le -c:v libx264 -bf 2";
    // Annex B elementary streams.
    annexb_high: "h264", MOTION, 40, "-c:v libx264 -profile:v high -bf 3 -refs 4";
    annexb_baseline: "h264", MOTION, 40, "-c:v libx264 -profile:v baseline";
    annexb_open_gop: "h264", MOTION, 80, "-c:v libx264 -profile:v high -bf 3 -g 12 -x264-params open-gop=1";
    // Interlaced coding. libx264 codes interlaced video as macroblock-adaptive frames
    // (field pictures are covered by the conformance streams, see below); it turns
    // explicit weighted prediction off for them.
    mbaff_tff_cabac: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1";
    mbaff_bff_cabac: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params bff=1";
    mbaff_tff_cavlc: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 2 -x264-params tff=1";
    mbaff_fake_interlaced: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -x264-params fake-interlaced=1";
    mbaff_b_pyramid_refs6: "mp4", I_MOTION, 80, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -refs 6 -x264-params tff=1:b-pyramid=normal";
    mbaff_refs1_no_b: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 0 -refs 1 -x264-params tff=1";
    mbaff_direct_temporal: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -x264-params tff=1:direct=temporal";
    mbaff_direct_temporal_cavlc_bff: "mp4", I_NOISY, 40, "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 4 -refs 3 -x264-params bff=1:direct=temporal:b-pyramid=normal";
    mbaff_direct_spatial_cavlc: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 3 -refs 4 -x264-params tff=1:direct=spatial";
    mbaff_direct_auto_veryslow: "mp4", I_NOISY, 60, "-c:v libx264 -profile:v high -preset veryslow -flags +ildct+ilme -bf 5 -refs 6 -x264-params tff=1:direct=auto";
    mbaff_no_8x8dct: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:8x8dct=0";
    mbaff_all_partitions: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -preset slower -flags +ildct+ilme -bf 3 -refs 5 -x264-params tff=1:partitions=all";
    mbaff_weighted_b: "mp4", I_FADE, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:weightp=2:weightb=1";
    mbaff_slices4: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -slices 4 -x264-params tff=1";
    mbaff_slices_deblock_inside_only: "mp4", I_NOISY, 30, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -slices 4 -threads 4 -x264-params tff=1:sliced-threads=1:deblock=-2,3";
    mbaff_slice_max_mbs: "h264", I_MOTION, 40, "-c:v libx264 -profile:v main -flags +ildct+ilme -bf 2 -x264-params tff=1:slice-max-mbs=37";
    mbaff_qp40: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v main -flags +ildct+ilme -bf 2 -qp 40 -x264-params tff=1";
    mbaff_qp12_cavlc_no_8x8dct: "mp4", I_NOISY, 24, "-c:v libx264 -profile:v high -coder 0 -preset slow -flags +ildct+ilme -qp 12 -bf 3 -refs 4 -x264-params tff=1:b-pyramid=normal:8x8dct=0";
    mbaff_qp34_cabac: "mp4", I_NOISY, 24, "-c:v libx264 -profile:v high -preset slow -flags +ildct+ilme -qp 34 -bf 3 -refs 4 -x264-params tff=1:b-pyramid=normal";
    mbaff_deblock_strong: "mp4", I_NOISY, 30, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -qp 36 -x264-params tff=1:deblock=6,6";
    mbaff_no_deblock: "mp4", I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:no-deblock=1";
    mbaff_scaling_lists: "mp4", I_NOISY, 30, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:cqm=jvt";
    mbaff_chroma_qp_offset: "mp4", I_NOISY, 30, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:chroma-qp-offset=-6";
    mbaff_open_gop_annexb: "h264", I_NOISY, 60, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -g 12 -x264-params tff=1:open-gop=1";
    mbaff_intra_refresh: "mp4", I_NOISY, 60, "-c:v libx264 -profile:v high -flags +ildct+ilme -x264-params tff=1:intra-refresh=1:keyint=30";
    mbaff_pcm_cabac: "mp4", NOISE, 8, "-c:v libx264 -profile:v high -flags +ildct+ilme -qp 1 -bf 2 -x264-params tff=1:psy=0";
    mbaff_pcm_cavlc: "mp4", NOISE, 8, "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -qp 2 -bf 2 -x264-params tff=1:psy=0";
    mbaff_noise_qp22: "mp4", NOISE, 8, "-c:v libx264 -profile:v high -flags +ildct+ilme -qp 22 -bf 2 -x264-params tff=1:psy=0";
    mbaff_noise_qp46_cavlc: "mp4", NOISE, 8, "-c:v libx264 -profile:v high -coder 0 -flags +ildct+ilme -qp 46 -bf 2 -x264-params tff=1:psy=0";
    mbaff_field_weave: "mp4", I_WEAVE, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1";
    mbaff_life_temporal: "mp4", I_LIFE, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 4 -refs 3 -x264-params bff=1:direct=temporal:b-pyramid=strict";
    // 1080 lines are coded as 1088 with cropping; 244 and 240 lines leave an odd number
    // of macroblock rows that interlaced coding rounds up to a whole pair.
    mbaff_1080i: "mp4", "testsrc2=s=1920x1080:r=50,interlace", 12, "-c:v libx264 -profile:v high -preset fast -flags +ildct+ilme -bf 2 -x264-params tff=1";
    mbaff_crop_322x244: "mp4", "testsrc2=s=322x244:r=50,interlace", 30, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1";
    mbaff_size_16x32: "mp4", "testsrc2=s=16x32:r=50,interlace", 20, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2";
    // A second encoder.
    videotoolbox_high: "mp4", MOTION, 60, "-c:v h264_videotoolbox -profile:v high -b:v 800k";
    videotoolbox_baseline: "mp4", MOTION, 60, "-c:v h264_videotoolbox -profile:v baseline -b:v 300k";
    videotoolbox_main_annexb: "h264", MOTION, 60, "-c:v h264_videotoolbox -profile:v main -b:v 300k";
}

/// Streams outside the supported scope must be refused when the decoder is created.
#[test]
fn unsupported_streams_are_rejected_at_construction() {
    // High 4:4:4 Predictive parameter sets of a 64x48 picture, by hand: no encoder at hand writes these formats.
    let sps = |separate_planes: bool, luma_depth: u32, chroma_depth: u32| {
        let mut bits = String::new();
        let ue = |bits: &mut String, v: u32| {
            let code = format!("{:b}", v + 1);
            bits.push_str(&"0".repeat(code.len() - 1));
            bits.push_str(&code);
        };
        ue(&mut bits, 0); // seq_parameter_set_id
        ue(&mut bits, 3); // chroma_format_idc
        bits.push(if separate_planes { '1' } else { '0' });
        ue(&mut bits, luma_depth - 8);
        ue(&mut bits, chroma_depth - 8);
        bits.push_str("00"); // neither lossless nor scaling matrices
        ue(&mut bits, 0); // log2_max_frame_num_minus4
        ue(&mut bits, 2); // pic_order_cnt_type
        ue(&mut bits, 1); // max_num_ref_frames
        bits.push('0');
        ue(&mut bits, 3); // width and height in macroblocks, minus 1
        ue(&mut bits, 2);
        bits.push_str("1100"); // progressive, direct_8x8_inference, no cropping, no VUI
        bits.push('1');
        while bits.len() % 8 != 0 {
            bits.push('0');
        }
        let mut nal = vec![0, 0, 0, 1, 0x67, 244, 0, 30];
        nal.extend(bits.as_bytes().chunks(8).map(|b| b.iter().fold(0, |v, b| v << 1 | (b - b'0'))));
        nal
    };
    let open = |extradata: Vec<u8>| {
        let mut params = fffmpeg_core::CodecParameters::video(
            fffmpeg_core::CodecId::H264,
            64,
            48,
            fffmpeg_core::PixelFormat::Yuv444p,
        );
        params.extradata = extradata.into();
        H264Decoder::new(&params)
    };
    // The same header with a format that is supported, so that the errors below are about the format.
    open(sps(false, 8, 8)).expect("4:4:4 with 8 bits");
    for (name, nal) in [
        ("separate colour planes", sps(true, 8, 8)),
        ("9 bits", sps(false, 9, 9)),
        ("14 bits", sps(false, 14, 14)),
        ("two depths", sps(false, 8, 10)),
    ] {
        match open(nal) {
            Err(fffmpeg_core::Error::Unsupported(_)) => {}
            Err(e) => panic!("{name}: expected Unsupported, got {e}"),
            Ok(_) => panic!("{name}: expected Unsupported, got a decoder"),
        }
    }
}

/// The registry entry creates a working decoder.
#[test]
fn registry_decoder_works() {
    if !have_ffmpeg() || !have_encoder("libx264") {
        eprintln!("skipping: ffmpeg / libx264 not found");
        return;
    }
    let tmp = TempDir::new("registry");
    let file = tmp.path("in.mp4");
    encode(PLAIN, 10, "-pix_fmt yuv420p -c:v libx264", &file).expect("encode");
    let reference = reference_yuv(&file, &tmp.path("ref.yuv"));
    let (params, packets) = read_packets(&file);
    let mut reg = fffmpeg_core::Registry::new();
    fffmpeg_h264::register(&mut reg);
    let mut dec = fffmpeg_h264::make_decoder(&params, &fffmpeg_core::Options::new()).expect("decoder");
    let (frames, errors) = decode_all(dec.as_mut(), &packets);
    assert!(errors.is_empty());
    assert_frames_match("registry", &frames, &reference);
    // Timestamps come out in presentation order.
    let pts: Vec<i64> = frames.iter().map(|f| f.pts.expect("pts")).collect();
    assert!(pts.windows(2).all(|w| w[0] < w[1]), "pts not increasing: {pts:?}");
    assert!(frames[0].key);
    // After a reset the same packets decode to the same frames.
    dec.reset();
    let (again, _) = decode_all(dec.as_mut(), &packets);
    assert_frames_match("registry after reset", &again, &reference);
}

/// Sum of squared differences between decoded frames and tightly packed yuv420p data.
fn sse(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (i64::from(x) - i64::from(y)).pow(2) as u64).sum()
}

/// Constrained intra prediction in macroblock-adaptive frames, where two things keep
/// ffmpeg from being a plain oracle:
///
/// * libx264 treats the left neighbours of a macroblock as available whenever the
///   first of the two left macroblocks is intra coded, which is not what the standard
///   says when the left pair is of the other kind (frame / field). Such streams make
///   both ffmpeg and this decoder report unavailable neighbours; they are skipped.
/// * When only one half of the left edge is available, ffmpeg replaces every chroma
///   prediction mode by a DC mode, also the vertical one, which does not use the left
///   edge and is predicted as coded by this decoder. A stream that hits this case must
///   come out closer to the encoder input than ffmpeg's output does.
///
/// Everything else must match ffmpeg exactly. (The conformance stream CAMACI3 covers
/// constrained intra prediction in adaptive frames as well.)
#[test]
fn mbaff_constrained_intra() {
    if !have_ffmpeg() || !have_encoder("libx264") {
        eprintln!("skipping: ffmpeg / libx264 not found");
        return;
    }
    let tmp = TempDir::new("mbaff-ci");
    let (mut exact, mut closer, mut skipped) = (0, 0, 0);
    for (i, (src, frames, enc)) in [
        (I_MOTION, 40, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -x264-params tff=1:constrained-intra=1"),
        (
            I_MOTION,
            40,
            "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 0 -x264-params tff=1:constrained-intra=1",
        ),
        (
            I_MOTION,
            40,
            "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -qp 4 -x264-params tff=1:constrained-intra=1:slices=3",
        ),
        (
            I_MOTION,
            40,
            "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 0 -qp 4 -x264-params tff=1:constrained-intra=1",
        ),
        (
            NOISE,
            8,
            "-c:v libx264 -profile:v high -coder 0 -flags +ildct+ilme -qp 4 -bf 2 -x264-params tff=1:psy=0:constrained-intra=1",
        ),
        (
            NOISE,
            8,
            "-c:v libx264 -profile:v high -flags +ildct+ilme -qp 4 -bf 2 -x264-params tff=1:psy=0:constrained-intra=1",
        ),
    ]
    .iter()
    .enumerate()
    {
        let file = tmp.path(&format!("ci{i}.mp4"));
        encode(src, *frames, &format!("-pix_fmt yuv420p {enc}"), &file).expect("encode");
        let (reference, log) = reference_yuv_log(&file, &tmp.path("ref.yuv"));
        if !log.trim().is_empty() {
            eprintln!("stream {i}: ffmpeg reports errors, not compared");
            skipped += 1;
            continue;
        }
        let (params, packets) = read_packets(&file);
        let mut first: Option<Vec<u8>> = None;
        for threads in [1, 4, 0] {
            let mut dec = H264Decoder::with_threads(&params, threads).expect("decoder");
            dec.set_poison(true);
            let (decoded, errors) = decode_all(&mut dec, &packets);
            assert!(errors.is_empty(), "stream {i}: decode errors: {errors:?}");
            let got = packed(&decoded);
            match &first {
                Some(f) => assert!(*f == got, "stream {i}: output differs with {threads} threads"),
                None => first = Some(got),
            }
        }
        let got = first.unwrap();
        if got == reference {
            exact += 1;
            continue;
        }
        assert_eq!(got.len(), reference.len(), "stream {i}: frame count differs");
        let source = tmp.path("source.yuv");
        encode(src, *frames, "-pix_fmt yuv420p -f rawvideo", &source).expect("source");
        let source = std::fs::read(&source).expect("read source");
        let (ours, theirs) = (sse(&got, &source), sse(&reference, &source));
        eprintln!("stream {i}: differs from ffmpeg; squared error against the source: {ours} (ffmpeg {theirs})");
        assert!(ours < theirs, "stream {i}: differs from ffmpeg and is not closer to the source");
        closer += 1;
    }
    eprintln!("constrained intra: {exact} match ffmpeg, {closer} closer to the source, {skipped} skipped");
}

/// Cut Annex B packets that hold more than one coded picture (the two fields of a
/// frame) into one packet per picture: a new one starts at every slice with
/// `first_mb_in_slice` = 0 after the first.
fn split_pictures(packets: &[fffmpeg_core::Packet]) -> Vec<fffmpeg_core::Packet> {
    let mut out = Vec::new();
    for p in packets {
        let d = &p.data;
        let mut cuts = Vec::new();
        let mut pictures = 0;
        let mut i = 0;
        while i + 4 < d.len() {
            if d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1 {
                let nal_type = d[i + 3] & 31;
                // ue(v) 0 is a single 1 bit.
                if (nal_type == 1 || nal_type == 5) && d[i + 4] & 0x80 != 0 {
                    pictures += 1;
                    if pictures > 1 {
                        // Keep the zero byte of a four byte start code with its NAL.
                        cuts.push(if i > 0 && d[i - 1] == 0 { i - 1 } else { i });
                    }
                }
                i += 3;
            } else {
                i += 1;
            }
        }
        let mut start = 0;
        for cut in cuts.into_iter().chain([d.len()]) {
            let mut q = p.clone();
            q.data = d[start..cut].to_vec();
            out.push(q);
            start = cut;
        }
    }
    out
}

/// The JVT conformance bitstreams (professional profiles and FRExt), among them the
/// only source of field pictures and of pictures that switch between field and frame
/// coding: every stream this decoder accepts must decode exactly like ffmpeg does.
/// Skipped unless `FFFMPEG_H264_CONFORMANCE_DIR` names the directory with the streams.
#[test]
fn conformance_streams() {
    let Some(dir) = conformance_dir() else {
        eprintln!("skipping: FFFMPEG_H264_CONFORMANCE_DIR is not set");
        return;
    };
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not found");
        return;
    }
    let tmp = TempDir::new("conformance");
    let (mut checked, mut unsupported) = (Vec::new(), Vec::new());
    let mut fields_split = 0;
    for file in conformance_files(&dir) {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        // Streams that ffmpeg itself does not decode (the ones with slice groups, which
        // this decoder refuses too) have no oracle.
        let Some(reference) = reference_yuv_if_decodable(&file, &tmp.path("ref.yuv")) else {
            unsupported.push(name);
            continue;
        };
        let (params, packets) = read_packets(&file);
        let mut supported = true;
        for threads in [1, 2, 4, 16, 0] {
            // Streams outside the scope are refused, at construction or at the first
            // parameter set that says so.
            let Ok(mut dec) = H264Decoder::with_threads(&params, threads) else {
                supported = false;
                break;
            };
            dec.set_poison(true);
            let (decoded, errors) = decode_all(&mut dec, &packets);
            if errors.iter().any(|e| matches!(e, fffmpeg_core::Error::Unsupported(_))) {
                supported = false;
                break;
            }
            assert!(errors.is_empty(), "{name}: decode errors: {errors:?}");
            assert_frames_match(&format!("{name} [{threads} threads]"), &decoded, &reference);
        }
        if supported {
            // The same again with every field in a packet of its own, as some
            // containers deliver them.
            let split = split_pictures(&packets);
            if split.len() > packets.len() {
                let mut dec = H264Decoder::with_threads(&params, 4).expect("decoder");
                dec.set_poison(true);
                let (decoded, errors) = decode_all(&mut dec, &split);
                assert!(errors.is_empty(), "{name}: decode errors with one field per packet: {errors:?}");
                assert_frames_match(&format!("{name} [one field per packet]"), &decoded, &reference);
                fields_split += 1;
            }
            checked.push(name);
        } else {
            unsupported.push(name);
        }
    }
    eprintln!(
        "{} conformance streams match ffmpeg ({fields_split} of them also with one field per packet); \
         outside the supported scope: {unsupported:?}",
        checked.len()
    );
    assert!(!checked.is_empty(), "no conformance stream found in {}", dir.display());
}
