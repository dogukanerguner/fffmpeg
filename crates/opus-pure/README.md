# opus-pure, with changes for FFFmpeg

This is the source of [opus-pure](https://github.com/stephenberry/opus-pure) 0.2.7 by Stephen
Berry and restsend.com, itself a Rust port of libopus. Its license is BSD-3-Clause (`LICENSE`,
`ATTRIBUTION.md`), not the license of the rest of this repository. Its integration tests,
benchmarks and examples are left out.

Changed here, always with the same output bit for bit:

- `celt/pvq.rs`: pulses are decoded with counted table searches (NEON, AVX2) that also add up their energy;
  the rotations carry their values in registers, or turn four at a time.
- `celt/kiss_fft.rs`, `celt/fft_avx2.rs`, `celt/mdct.rs`: AVX2 kernels for the transform.
- `celt/bands.rs`: the integer square root from a floating-point one.
- `celt/mod.rs`: the transient analysis takes both channels in one pass.
- `celt/pitch.rs`, `analysis.rs`: energies and angles in code that the compiler can vectorise.
- `encoder.rs`: the delayed input is copied in pieces.
- `multistream.rs`: `decode_planar`, which gives one plane per channel.
