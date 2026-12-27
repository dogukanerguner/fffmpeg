//! Small safe wrappers around CoreFoundation-style reference counted objects.
//!
//! Every CF / CM / CV / VT object this crate creates is held in a [`Cf`], which owns
//! exactly one reference and releases it on drop. Functions following the "Create /
//! Copy" rule hand their result to [`Cf::from_owned`]; objects obtained through a
//! "Get" accessor are retained with [`Cf::retain`] when they must outlive their parent.
use crate::ffi::*;
use fffmpeg_core::{Error, Result};
use std::ffi::c_void;
use std::ptr::{self, NonNull};

/// An owned (+1) reference to a CoreFoundation-compatible object.
pub struct Cf(NonNull<c_void>);

// SAFETY: the object kinds wrapped here (immutable CF containers, CMFormatDescription,
// CMSampleBuffer, CMBlockBuffer, CVPixelBuffer, VT sessions) use atomic reference
// counting and are documented as usable from any thread.
unsafe impl Send for Cf {}
unsafe impl Sync for Cf {}

impl Cf {
    /// Take ownership of a reference returned by a Create/Copy function. `None` for NULL.
    pub fn from_owned(p: *const c_void) -> Option<Cf> {
        NonNull::new(p as *mut c_void).map(Cf)
    }
    /// Retain an object obtained by a Get accessor. `None` for NULL.
    pub fn retain(p: *const c_void) -> Option<Cf> {
        let nn = NonNull::new(p as *mut c_void)?;
        // SAFETY: `p` is a valid CF object per the caller's Get accessor.
        unsafe { CFRetain(p) };
        Some(Cf(nn))
    }
    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr()
    }
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: we own one reference.
        unsafe { CFRelease(self.0.as_ptr()) }
    }
}

impl Clone for Cf {
    fn clone(&self) -> Cf {
        // SAFETY: valid object; the new reference is owned by the clone.
        unsafe { CFRetain(self.0.as_ptr()) };
        Cf(self.0)
    }
}

/// Map an `OSStatus` to a `Result`.
pub fn check(status: OSStatus, what: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(os_error(status, what))
    }
}

pub fn os_error(status: OSStatus, what: &str) -> Error {
    let b = (status as u32).to_be_bytes();
    let msg = if b.iter().all(|c| (0x20..0x7f).contains(c)) {
        format!("{what} failed: OSStatus '{}' ({status})", String::from_utf8_lossy(&b))
    } else {
        format!("{what} failed: OSStatus {status}")
    };
    match status {
        // kVTVideoDecoderBadDataErr, kVTVideoDecoderMalfunctionErr (often bad data), kVTInvalidPictureErr
        -12909 | -12911 | -8969 => Error::InvalidData(msg),
        // kVTCouldNotFindVideoDecoderErr / Encoder, kVTVideoDecoderUnsupportedDataFormatErr,
        // kVTVideoDecoderNotAvailableNowErr, kAudioConverterErr_FormatNotSupported ('fmt?')
        -12906 | -12908 | -12910 | -12913 | -12915 | 0x666d_743f => Error::Unsupported(msg),
        _ => Error::InvalidData(msg),
    }
}

pub fn number_i32(v: i32) -> Cf {
    // SAFETY: valuePtr points at an i32 matching kCFNumberSInt32Type.
    let p = unsafe { CFNumberCreate(ptr::null(), kCFNumberSInt32Type, &v as *const i32 as *const c_void) };
    Cf::from_owned(p).expect("CFNumberCreate")
}

pub fn number_i64(v: i64) -> Cf {
    // SAFETY: as above with an i64.
    let p = unsafe { CFNumberCreate(ptr::null(), kCFNumberSInt64Type, &v as *const i64 as *const c_void) };
    Cf::from_owned(p).expect("CFNumberCreate")
}

pub fn number_f64(v: f64) -> Cf {
    // SAFETY: as above with an f64.
    let p = unsafe { CFNumberCreate(ptr::null(), kCFNumberFloat64Type, &v as *const f64 as *const c_void) };
    Cf::from_owned(p).expect("CFNumberCreate")
}

pub fn boolean(v: bool) -> CFTypeRef {
    // SAFETY: reading immortal framework constants.
    unsafe {
        if v {
            kCFBooleanTrue
        } else {
            kCFBooleanFalse
        }
    }
}

pub fn string(s: &str) -> Cf {
    // SAFETY: the byte range is valid UTF-8 of the given length.
    let p = unsafe { CFStringCreateWithBytes(ptr::null(), s.as_ptr(), s.len() as CFIndex, kCFStringEncodingUTF8, 0) };
    Cf::from_owned(p).expect("CFStringCreateWithBytes")
}

pub fn data(bytes: &[u8]) -> Cf {
    // SAFETY: CFDataCreate copies `bytes`.
    let p = unsafe { CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as CFIndex) };
    Cf::from_owned(p).expect("CFDataCreate")
}

pub fn array(values: &[CFTypeRef]) -> Cf {
    // SAFETY: `values` holds valid CF objects; the array retains them.
    let p = unsafe { CFArrayCreate(ptr::null(), values.as_ptr(), values.len() as CFIndex, &kCFTypeArrayCallBacks) };
    Cf::from_owned(p).expect("CFArrayCreate")
}

/// A mutable CFDictionary with CFType keys and values.
pub struct Dict(Cf);

impl Dict {
    pub fn new() -> Dict {
        // SAFETY: standard CFType callbacks; the result is owned.
        let p = unsafe {
            CFDictionaryCreateMutable(ptr::null(), 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)
        };
        Dict(Cf::from_owned(p).expect("CFDictionaryCreateMutable"))
    }
    /// Insert (the dictionary retains both key and value).
    pub fn set(&mut self, key: CFStringRef, value: CFTypeRef) {
        if key.is_null() || value.is_null() {
            return;
        }
        // SAFETY: valid mutable dictionary, non-null CF key and value.
        unsafe { CFDictionarySetValue(self.0.as_mut_ptr(), key, value) }
    }
    pub fn set_i32(&mut self, key: CFStringRef, v: i32) {
        let n = number_i32(v);
        self.set(key, n.as_ptr());
    }
    pub fn set_bool(&mut self, key: CFStringRef, v: bool) {
        self.set(key, boolean(v));
    }
    pub fn as_ptr(&self) -> CFDictionaryRef {
        self.0.as_ptr()
    }
}

/// Look up `key` in a dictionary (borrowed result, NULL when absent or not a dictionary).
pub fn dict_get(dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef {
    if dict.is_null() || key.is_null() {
        return ptr::null();
    }
    // SAFETY: type checked before the lookup.
    unsafe {
        if CFGetTypeID(dict) != CFDictionaryGetTypeID() {
            return ptr::null();
        }
        CFDictionaryGetValue(dict, key)
    }
}

/// Is this (borrowed) object `kCFBooleanTrue`?
pub fn is_true(v: CFTypeRef) -> bool {
    if v.is_null() {
        return false;
    }
    // SAFETY: type checked before CFBooleanGetValue.
    unsafe { CFGetTypeID(v) == CFBooleanGetTypeID() && CFBooleanGetValue(v) != 0 }
}

/// Allocate a CMBlockBuffer of `len` bytes owned by CoreMedia and let `fill` write it.
pub fn block_buffer(len: usize, fill: impl FnOnce(&mut [u8])) -> Result<Cf> {
    let mut bb: CMBlockBufferRef = ptr::null_mut();
    // SAFETY: NULL memory block + default allocator asks CoreMedia to allocate `len` bytes.
    let st = unsafe {
        CMBlockBufferCreateWithMemoryBlock(
            ptr::null(),
            ptr::null_mut(),
            len,
            ptr::null(),
            ptr::null(),
            0,
            len,
            kCMBlockBufferAssureMemoryNowFlag,
            &mut bb,
        )
    };
    check(st, "CMBlockBufferCreateWithMemoryBlock")?;
    let bb = Cf::from_owned(bb).ok_or_else(|| Error::invalid("CMBlockBuffer allocation failed"))?;
    let mut at_offset = 0usize;
    let mut total = 0usize;
    let mut p: *mut std::os::raw::c_char = ptr::null_mut();
    // SAFETY: valid block buffer and out pointers.
    let st = unsafe { CMBlockBufferGetDataPointer(bb.as_mut_ptr(), 0, &mut at_offset, &mut total, &mut p) };
    check(st, "CMBlockBufferGetDataPointer")?;
    if p.is_null() || at_offset < len {
        return Err(Error::invalid("CMBlockBuffer is not contiguous"));
    }
    // SAFETY: CoreMedia reported `at_offset >= len` contiguous writable bytes at `p`, and
    // nobody else references the freshly created buffer.
    fill(unsafe { std::slice::from_raw_parts_mut(p as *mut u8, len) });
    Ok(bb)
}

/// Copy all bytes of a CMBlockBuffer (borrowed pointer).
pub fn block_buffer_bytes(bb: CMBlockBufferRef) -> Result<Vec<u8>> {
    if bb.is_null() {
        return Err(Error::invalid("sample buffer without data"));
    }
    // SAFETY: valid block buffer; the destination has exactly `len` bytes.
    unsafe {
        let len = CMBlockBufferGetDataLength(bb);
        let mut out = vec![0u8; len];
        if len > 0 {
            check(
                CMBlockBufferCopyDataBytes(bb, 0, len, out.as_mut_ptr() as *mut c_void),
                "CMBlockBufferCopyDataBytes",
            )?;
        }
        Ok(out)
    }
}

/// A CVPixelBuffer whose base address is locked for the lifetime of the guard.
pub struct LockedPixelBuffer<'a> {
    buf: &'a Cf,
    flags: u64,
}

/// Geometry of one locked plane.
#[derive(Clone, Copy)]
pub struct PlaneRef {
    pub ptr: *mut u8,
    pub stride: usize,
    pub height: usize,
}

impl<'a> LockedPixelBuffer<'a> {
    pub fn lock(buf: &'a Cf, read_only: bool) -> Result<LockedPixelBuffer<'a>> {
        let flags = if read_only { kCVPixelBufferLock_ReadOnly } else { 0 };
        // SAFETY: `buf` wraps a valid CVPixelBuffer.
        let r = unsafe { CVPixelBufferLockBaseAddress(buf.as_mut_ptr(), flags) };
        check(r, "CVPixelBufferLockBaseAddress")?;
        Ok(LockedPixelBuffer { buf, flags })
    }
    pub fn pixel_format(&self) -> u32 {
        // SAFETY: valid pixel buffer.
        unsafe { CVPixelBufferGetPixelFormatType(self.buf.as_mut_ptr()) }
    }
    pub fn width(&self) -> usize {
        // SAFETY: valid pixel buffer.
        unsafe { CVPixelBufferGetWidth(self.buf.as_mut_ptr()) }
    }
    pub fn height(&self) -> usize {
        // SAFETY: valid pixel buffer.
        unsafe { CVPixelBufferGetHeight(self.buf.as_mut_ptr()) }
    }
    pub fn plane_count(&self) -> usize {
        // SAFETY: valid pixel buffer.
        unsafe { CVPixelBufferGetPlaneCount(self.buf.as_mut_ptr()) }
    }
    /// Plane geometry; `None` when the plane does not exist or has no CPU mapping.
    pub fn plane(&self, i: usize) -> Option<PlaneRef> {
        if i >= self.plane_count() {
            return None;
        }
        let b = self.buf.as_mut_ptr();
        // SAFETY: valid, locked pixel buffer and an in-range plane index.
        let p = unsafe {
            PlaneRef {
                ptr: CVPixelBufferGetBaseAddressOfPlane(b, i) as *mut u8,
                stride: CVPixelBufferGetBytesPerRowOfPlane(b, i),
                height: CVPixelBufferGetHeightOfPlane(b, i),
            }
        };
        if p.ptr.is_null() || p.stride == 0 {
            None
        } else {
            Some(p)
        }
    }
    /// The first `row_bytes` bytes of every row of plane `p` as one read-only slice of
    /// `stride * (height - 1) + row_bytes` bytes.
    pub fn plane_bytes(&self, p: &PlaneRef, row_bytes: usize) -> Result<&[u8]> {
        if row_bytes > p.stride || p.height == 0 {
            return Err(Error::invalid("pixel buffer plane smaller than expected"));
        }
        // SAFETY: while locked, CoreVideo guarantees `height` rows of `stride` bytes at `ptr`.
        Ok(unsafe { std::slice::from_raw_parts(p.ptr, p.stride * (p.height - 1) + row_bytes) })
    }
    /// Mutable variant of [`Self::plane_bytes`] (the buffer must be locked read-write).
    pub fn plane_bytes_mut(&mut self, p: &PlaneRef, row_bytes: usize) -> Result<&mut [u8]> {
        if self.flags & kCVPixelBufferLock_ReadOnly != 0 || row_bytes > p.stride || p.height == 0 {
            return Err(Error::invalid("pixel buffer plane not writable"));
        }
        // SAFETY: as above; the exclusive borrow of the guard prevents aliasing slices.
        Ok(unsafe { std::slice::from_raw_parts_mut(p.ptr, p.stride * (p.height - 1) + row_bytes) })
    }
}

impl Drop for LockedPixelBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: balanced with the lock taken in `lock`, same flags.
        unsafe { CVPixelBufferUnlockBaseAddress(self.buf.as_mut_ptr(), self.flags) };
    }
}

/// Parameter sets (H.264: SPS, PPS; HEVC: VPS, SPS, PPS) stored in a video format description.
pub fn parameter_sets(desc: CMFormatDescriptionRef, hevc: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if desc.is_null() {
        return out;
    }
    let get = |i: usize, p: &mut *const u8, size: &mut usize, count: &mut usize| -> OSStatus {
        // SAFETY: valid format description and out pointers.
        unsafe {
            if hevc {
                CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(desc, i, p, size, count, ptr::null_mut())
            } else {
                CMVideoFormatDescriptionGetH264ParameterSetAtIndex(desc, i, p, size, count, ptr::null_mut())
            }
        }
    };
    let mut i = 0;
    loop {
        let (mut p, mut size, mut count) = (ptr::null(), 0usize, 0usize);
        if get(i, &mut p, &mut size, &mut count) != 0 || p.is_null() {
            break;
        }
        // SAFETY: CoreMedia returned a pointer to `size` bytes owned by `desc`.
        out.push(unsafe { std::slice::from_raw_parts(p, size) }.to_vec());
        i += 1;
        if i >= count || i >= 256 {
            break;
        }
    }
    out
}

/// Build a video format description from H.264 / HEVC parameter sets (4-byte NAL lengths).
pub fn format_from_parameter_sets(sets: &[Vec<u8>], hevc: bool) -> Result<Cf> {
    if sets.len() < 2 {
        return Err(Error::invalid("missing parameter sets"));
    }
    let ptrs: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
    let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
    let mut out: CMFormatDescriptionRef = ptr::null();
    // SAFETY: `ptrs`/`sizes` describe `sets.len()` live byte ranges; CoreMedia copies them.
    let st = unsafe {
        if hevc {
            CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                ptr::null(),
                sets.len(),
                ptrs.as_ptr(),
                sizes.as_ptr(),
                4,
                ptr::null(),
                &mut out,
            )
        } else {
            CMVideoFormatDescriptionCreateFromH264ParameterSets(
                ptr::null(),
                sets.len(),
                ptrs.as_ptr(),
                sizes.as_ptr(),
                4,
                &mut out,
            )
        }
    };
    check(st, "CMVideoFormatDescriptionCreateFromParameterSets")?;
    Cf::from_owned(out).ok_or_else(|| Error::invalid("no format description"))
}

/// Build a format description for codecs configured by a sample description atom
/// (`av1C`, `vpcC`) or by nothing at all (ProRes).
pub fn format_with_atom(codec: u32, width: usize, height: usize, atom: Option<(&str, &[u8])>) -> Result<Cf> {
    let mut ext = Dict::new();
    if let Some((name, bytes)) = atom {
        let mut atoms = Dict::new();
        let key = string(name);
        let val = data(bytes);
        atoms.set(key.as_ptr(), val.as_ptr());
        // SAFETY: reading an immortal framework constant.
        ext.set(unsafe { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms }, atoms.as_ptr());
    }
    let mut out: CMFormatDescriptionRef = ptr::null();
    // SAFETY: valid extensions dictionary and out pointer.
    let st = unsafe {
        CMVideoFormatDescriptionCreate(ptr::null(), codec, width as i32, height as i32, ext.as_ptr(), &mut out)
    };
    check(st, "CMVideoFormatDescriptionCreate")?;
    Cf::from_owned(out).ok_or_else(|| Error::invalid("no format description"))
}

/// ISO/IEC 23091-2 code point <-> CoreVideo colour strings.
pub mod color {
    use super::*;
    use fffmpeg_core::{ColorInfo, ColorMatrix, ColorRange};

    pub fn matrix_code(m: ColorMatrix) -> Option<i32> {
        match m {
            ColorMatrix::Unspecified => None,
            ColorMatrix::Bt601 => Some(5),
            ColorMatrix::Smpte170m => Some(6),
            ColorMatrix::Bt709 => Some(1),
            ColorMatrix::Bt2020 => Some(9),
        }
    }
    pub fn matrix_from_code(c: i32) -> ColorMatrix {
        match c {
            1 => ColorMatrix::Bt709,
            4 | 5 => ColorMatrix::Bt601,
            6 => ColorMatrix::Smpte170m,
            9 | 10 => ColorMatrix::Bt2020,
            _ => ColorMatrix::Unspecified,
        }
    }
    /// Borrowed CoreVideo string for a matrix code (NULL when unknown). CoreVideo has one name
    /// for the two codes of the BT.601 matrix (5 and 6) and only knows it as 6.
    pub fn matrix_string(code: i32) -> CFStringRef {
        let code = if code == 5 { 6 } else { code };
        // SAFETY: pure lookup returning an immortal constant or NULL.
        unsafe { CVYCbCrMatrixGetStringForIntegerCodePoint(code) }
    }
    pub fn primaries_string(code: i32) -> CFStringRef {
        // SAFETY: as above.
        unsafe { CVColorPrimariesGetStringForIntegerCodePoint(code) }
    }
    pub fn transfer_string(code: i32) -> CFStringRef {
        // SAFETY: as above.
        unsafe { CVTransferFunctionGetStringForIntegerCodePoint(code) }
    }

    /// Colorimetry recorded in a format description (range, matrix, primaries, transfer).
    pub fn from_format(desc: CMFormatDescriptionRef) -> ColorInfo {
        let mut c = ColorInfo::UNSPECIFIED;
        if desc.is_null() {
            return c;
        }
        // SAFETY: valid description, immortal keys, borrowed results that are type-checked
        // by the callee (`is_true`) or accept NULL / unknown strings (CV lookups).
        unsafe {
            let full = CMFormatDescriptionGetExtension(desc, kCMFormatDescriptionExtension_FullRangeVideo);
            if !full.is_null() {
                c.range = if is_true(full) { ColorRange::Full } else { ColorRange::Limited };
            }
            let get_str = |key: CFStringRef| -> CFStringRef {
                let v = CMFormatDescriptionGetExtension(desc, key);
                if !v.is_null() && CFGetTypeID(v) == CFStringGetTypeID() {
                    v
                } else {
                    ptr::null()
                }
            };
            let m = get_str(kCMFormatDescriptionExtension_YCbCrMatrix);
            if !m.is_null() {
                c.matrix = matrix_from_code(CVYCbCrMatrixGetIntegerCodePointForString(m));
            }
            let p = get_str(kCMFormatDescriptionExtension_ColorPrimaries);
            if !p.is_null() {
                c.primaries = CVColorPrimariesGetIntegerCodePointForString(p).clamp(0, 255) as u8;
            }
            let t = get_str(kCMFormatDescriptionExtension_TransferFunction);
            if !t.is_null() {
                c.transfer = CVTransferFunctionGetIntegerCodePointForString(t).clamp(0, 255) as u8;
            }
        }
        c
    }
}
