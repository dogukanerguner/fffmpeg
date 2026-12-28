# opus-pure, with changes for FFFmpeg

This is the source of [opus-pure](https://github.com/stephenberry/opus-pure) 0.2.7 by Stephen
Berry and restsend.com, itself a Rust port of libopus. Its license is BSD-3-Clause (`LICENSE`,
`ATTRIBUTION.md`), not the license of the rest of this repository. Its integration tests,
benchmarks and examples are left out.

Changed here, always with the same output bit for bit:

- `celt/pvq.rs`: the pulses of a band are decoded as a list of those that are not zero.
- `celt/kiss_fft.rs`, `celt/mdct.rs`: AVX2 kernels for the transform.
