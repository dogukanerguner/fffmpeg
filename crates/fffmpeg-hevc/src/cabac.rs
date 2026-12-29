//! CABAC: context tables (H.265 clause 9.3). The arithmetic decoder is the one of H.264.
use fffmpeg_h264::bits::PADDING;
use fffmpeg_h264::cabac::{context, Cabac as Engine, State};

// Offsets of the syntax elements in the context array.
pub const SAO_MERGE: usize = 0;
pub const SAO_TYPE: usize = 1;
pub const SPLIT_CU: usize = 2;
pub const TRANSQUANT_BYPASS: usize = 5;
pub const CU_SKIP: usize = 6;
pub const PRED_MODE: usize = 9;
pub const PART_MODE: usize = 10;
pub const PREV_INTRA_LUMA: usize = 14;
pub const INTRA_CHROMA: usize = 15;
pub const RQT_ROOT_CBF: usize = 16;
pub const MERGE_FLAG: usize = 17;
pub const MERGE_IDX: usize = 18;
pub const INTER_PRED_IDC: usize = 19;
pub const REF_IDX: usize = 24;
pub const MVP_FLAG: usize = 26;
pub const SPLIT_TRANSFORM: usize = 27;
pub const CBF_LUMA: usize = 30;
pub const CBF_CHROMA: usize = 32;
pub const MVD_GREATER0: usize = 36;
pub const MVD_GREATER1: usize = 37;
pub const CU_QP_DELTA: usize = 38;
pub const TRANSFORM_SKIP: usize = 40;
pub const LAST_X: usize = 42;
pub const LAST_Y: usize = 60;
pub const CODED_SUB_BLOCK: usize = 78;
pub const SIG_COEFF: usize = 82;
pub const GREATER1: usize = 124;
pub const GREATER2: usize = 148;
/// Those of the range extensions: significance in blocks without a transform (luma, chroma),
/// residuals as differences, chroma quantiser offsets, prediction of chroma residuals from
/// luma, and chroma blocks as deep in the tree as only 4:4:4 has them.
pub const SIG_COEFF_SKIP: usize = 154;
pub const EXPLICIT_RDPCM: usize = 156;
pub const EXPLICIT_RDPCM_DIR: usize = 158;
pub const CU_CHROMA_QP_OFFSET: usize = 160;
pub const CU_CHROMA_QP_OFFSET_IDX: usize = 161;
pub const RES_SCALE_ABS: usize = 162;
pub const RES_SCALE_SIGN: usize = 170;
pub const CBF_CHROMA_DEEP: usize = 172;
/// Not contexts but the four counters (`StatCoeff`) that go wherever the contexts go.
pub const RICE: usize = 173;
pub const CONTEXTS: usize = 177;
/// How many the tables below have.
const VERSION_1: usize = 154;

/// Initial values by initType (tables 9-5 to 9-37); 154 where a type has no such element.
#[rustfmt::skip]
const INIT: [[u8; VERSION_1]; 3] = [
    [
        153, 200, 139, 141, 157, 154, 154, 154, 154, 154,
        184, 154, 154, 154, 184, 63, 154, 154, 154,
        154, 154, 154, 154, 154, 154, 154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154,
        154, 154, 154, 154, 139, 139,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        91, 171, 134, 141,
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
        138, 153, 136, 167, 152, 152,
    ],
    [
        153, 185, 107, 139, 126, 154, 197, 185, 201, 149,
        154, 139, 154, 154, 154, 152, 79, 110, 122,
        95, 79, 63, 31, 31, 153, 153, 168, 124, 138, 94, 153, 111, 149, 107, 167, 154,
        140, 198, 154, 154, 139, 139,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        121, 140, 61, 154,
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
        107, 167, 91, 122, 107, 167,
    ],
    [
        153, 160, 107, 139, 126, 154, 197, 185, 201, 134,
        154, 139, 154, 154, 183, 152, 79, 154, 137,
        95, 79, 63, 31, 31, 153, 153, 168, 224, 167, 122, 153, 111, 149, 92, 167, 154,
        169, 198, 154, 154, 139, 139,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        121, 140, 61, 154,
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
        107, 167, 91, 107, 107, 167,
    ],
];

pub type Contexts = [State; CONTEXTS];

/// Contexts for a slice of `init_type` with this quantiser (9.3.2.2).
pub fn init_contexts(init_type: usize, qp: i32) -> Contexts {
    let qp = qp.clamp(0, 51);
    let start = |v: u8| {
        let slope = (v >> 4) as i32 * 5 - 45;
        let offset = (((v & 15) as i32) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        context(if pre <= 63 { (63 - pre) << 1 } else { (pre - 64) << 1 | 1 } as u8)
    };
    std::array::from_fn(|i| match i {
        ..VERSION_1 => start(INIT[init_type][i]),
        SIG_COEFF_SKIP if init_type == 0 => start(141),
        155 if init_type == 0 => start(111),
        SIG_COEFF_SKIP | 155 => start(140),
        EXPLICIT_RDPCM..CU_CHROMA_QP_OFFSET => start(139),
        CU_CHROMA_QP_OFFSET..RICE => start(154),
        _ => 0,
    })
}

/// Slice data, followed by the padding the arithmetic decoder reads into.
pub struct SliceData(Vec<u8>);

impl SliceData {
    pub fn new(data: &[u8]) -> SliceData {
        let mut v = Vec::with_capacity(data.len() + PADDING);
        v.extend_from_slice(data);
        v.resize(data.len() + PADDING, 0);
        SliceData(v)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0[..self.0.len() - PADDING]
    }
}

/// The arithmetic decoder with its contexts.
pub struct Cabac<'a> {
    data: &'a SliceData,
    /// Where it began last.
    from: usize,
    pub engine: Engine,
    pub ctx: Contexts,
    /// The processor has BMI2 and LZCNT.
    pub bmi: bool,
}

/// Can the variant of the engine for BMI2 and LZCNT be used?
fn has_bmi() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("bmi2") && std::arch::is_x86_feature_detected!("lzcnt");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

impl<'a> Cabac<'a> {
    pub fn new(data: &'a SliceData, at: usize) -> Cabac<'a> {
        let mut c = Cabac { data, from: 0, engine: Engine::empty(), ctx: [0; CONTEXTS], bmi: has_bmi() };
        c.start(at);
        c
    }

    /// Begin anew at a byte position.
    pub fn start(&mut self, at: usize) {
        let rest = &self.data.0[at.min(self.data.bytes().len())..];
        self.from = self.data.0.len() - rest.len();
        // SAFETY: the padding follows, and `data` lives as long as the decoder.
        unsafe { self.engine.init(rest.as_ptr(), rest.len() - PADDING) };
    }

    /// More data than there is was used.
    pub fn overrun(&self) -> bool {
        self.position() > self.data.bytes().len() + 2
    }

    /// The first byte that was not touched yet: where a terminating bin leaves the reader.
    pub fn position(&self) -> usize {
        self.from + self.engine.byte_pos()
    }

    pub fn data(&self) -> &'a [u8] {
        self.data.bytes()
    }

    #[inline]
    pub fn bin(&mut self, ctx: usize) -> bool {
        self.engine.decode_x::<false>(&mut self.ctx[ctx]) != 0
    }

    #[inline]
    pub fn bypass(&mut self) -> bool {
        self.engine.bypass() != 0
    }

    /// Up to 32 bypass bins.
    #[inline]
    pub fn bypass_bits(&mut self, n: u32) -> u32 {
        bypass_bits(&mut self.engine, n)
    }

    pub fn terminate(&mut self) -> bool {
        self.engine.terminate() != 0
    }

    /// k-th order Exp-Golomb code of bypass bins.
    pub fn exp_golomb(&mut self, mut k: u32) -> u32 {
        let mut v = 0u32;
        while k < 31 && self.bypass() {
            v += 1 << k;
            k += 1;
        }
        v + self.bypass_bits(k)
    }
}

/// Up to 32 bypass bins.
#[inline(always)]
pub fn bypass_bits(e: &mut Engine, n: u32) -> u32 {
    if n > 16 {
        let high = e.bypass_bits(n - 16);
        high << 16 | e.bypass_bits(16)
    } else {
        e.bypass_bits(n)
    }
}
