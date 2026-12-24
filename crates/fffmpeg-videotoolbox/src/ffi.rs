//! Hand-written bindings for the small part of CoreFoundation, CoreMedia, CoreVideo,
//! VideoToolbox and AudioToolbox this crate uses. Signatures follow the macOS SDK
//! headers. Nothing here is safe to call directly: use the wrappers in [`crate::cf`].
#![allow(non_upper_case_globals, non_snake_case, non_camel_case_types, dead_code)]
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};

pub type OSStatus = i32;
pub type Boolean = u8;
pub type CFIndex = isize;
pub type CFTypeID = usize;
pub type CFTypeRef = *const c_void;
pub type CFAllocatorRef = *const c_void;
pub type CFStringRef = *const c_void;
pub type CFDictionaryRef = *const c_void;
pub type CFMutableDictionaryRef = *mut c_void;
pub type CFNumberRef = *const c_void;
pub type CFBooleanRef = *const c_void;
pub type CFDataRef = *const c_void;
pub type CFArrayRef = *const c_void;

pub type CMFormatDescriptionRef = *const c_void;
pub type CMBlockBufferRef = *mut c_void;
pub type CMSampleBufferRef = *mut c_void;
pub type CVPixelBufferRef = *mut c_void;
pub type CVPixelBufferPoolRef = *mut c_void;
pub type VTDecompressionSessionRef = *mut c_void;
pub type VTCompressionSessionRef = *mut c_void;
pub type AudioConverterRef = *mut c_void;

/// Opaque: only ever used by address.
#[repr(C)]
pub struct CFDictionaryKeyCallBacks {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CFDictionaryValueCallBacks {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CFArrayCallBacks {
    _private: [u8; 0],
}

pub const kCFStringEncodingUTF8: u32 = 0x0800_0100;
pub const kCFNumberSInt32Type: CFIndex = 3;
pub const kCFNumberSInt64Type: CFIndex = 4;
pub const kCFNumberFloat64Type: CFIndex = 6;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    pub static kCFTypeDictionaryKeyCallBacks: CFDictionaryKeyCallBacks;
    pub static kCFTypeDictionaryValueCallBacks: CFDictionaryValueCallBacks;
    pub static kCFTypeArrayCallBacks: CFArrayCallBacks;
    pub static kCFBooleanTrue: CFBooleanRef;
    pub static kCFBooleanFalse: CFBooleanRef;

    pub fn CFRelease(cf: CFTypeRef);
    pub fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    pub fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
    pub fn CFEqual(a: CFTypeRef, b: CFTypeRef) -> Boolean;
    pub fn CFStringGetTypeID() -> CFTypeID;
    pub fn CFDataGetTypeID() -> CFTypeID;
    pub fn CFDictionaryGetTypeID() -> CFTypeID;
    pub fn CFBooleanGetTypeID() -> CFTypeID;
    pub fn CFNumberGetTypeID() -> CFTypeID;
    pub fn CFDictionaryCreateMutable(
        allocator: CFAllocatorRef,
        capacity: CFIndex,
        keyCallBacks: *const CFDictionaryKeyCallBacks,
        valueCallBacks: *const CFDictionaryValueCallBacks,
    ) -> CFMutableDictionaryRef;
    pub fn CFDictionarySetValue(dict: CFMutableDictionaryRef, key: *const c_void, value: *const c_void);
    pub fn CFDictionaryGetValue(dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
    pub fn CFNumberCreate(allocator: CFAllocatorRef, theType: CFIndex, valuePtr: *const c_void) -> CFNumberRef;
    pub fn CFNumberGetValue(number: CFNumberRef, theType: CFIndex, valuePtr: *mut c_void) -> Boolean;
    pub fn CFBooleanGetValue(boolean: CFBooleanRef) -> Boolean;
    pub fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: *const u8,
        numBytes: CFIndex,
        encoding: u32,
        isExternalRepresentation: Boolean,
    ) -> CFStringRef;
    pub fn CFStringGetCString(s: CFStringRef, buffer: *mut c_char, bufferSize: CFIndex, encoding: u32) -> Boolean;
    pub fn CFDataCreate(allocator: CFAllocatorRef, bytes: *const u8, length: CFIndex) -> CFDataRef;
    pub fn CFDataGetBytePtr(data: CFDataRef) -> *const u8;
    pub fn CFDataGetLength(data: CFDataRef) -> CFIndex;
    pub fn CFArrayCreate(
        allocator: CFAllocatorRef,
        values: *const *const c_void,
        numValues: CFIndex,
        callBacks: *const CFArrayCallBacks,
    ) -> CFArrayRef;
    pub fn CFArrayGetCount(array: CFArrayRef) -> CFIndex;
    pub fn CFArrayGetValueAtIndex(array: CFArrayRef, idx: CFIndex) -> *const c_void;
}

// ------------------------------------------------------------------ CoreMedia

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CMTime {
    pub value: i64,
    pub timescale: i32,
    pub flags: u32,
    pub epoch: i64,
}

pub const kCMTimeFlags_Valid: u32 = 1;

impl CMTime {
    pub const INVALID: CMTime = CMTime { value: 0, timescale: 0, flags: 0, epoch: 0 };
    pub fn new(value: i64, timescale: i32) -> CMTime {
        CMTime { value, timescale, flags: kCMTimeFlags_Valid, epoch: 0 }
    }
    pub fn is_valid(&self) -> bool {
        self.flags & kCMTimeFlags_Valid != 0 && self.timescale != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CMSampleTimingInfo {
    pub duration: CMTime,
    pub presentationTimeStamp: CMTime,
    pub decodeTimeStamp: CMTime,
}

pub const kCMBlockBufferAssureMemoryNowFlag: u32 = 1;

pub const fn fcc(tag: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*tag)
}

pub const kCMVideoCodecType_H264: u32 = fcc(b"avc1");
pub const kCMVideoCodecType_HEVC: u32 = fcc(b"hvc1");
pub const kCMVideoCodecType_AV1: u32 = fcc(b"av01");
pub const kCMVideoCodecType_VP9: u32 = fcc(b"vp09");
pub const kCMVideoCodecType_AppleProRes4444XQ: u32 = fcc(b"ap4x");
pub const kCMVideoCodecType_AppleProRes4444: u32 = fcc(b"ap4h");
pub const kCMVideoCodecType_AppleProRes422HQ: u32 = fcc(b"apch");
pub const kCMVideoCodecType_AppleProRes422: u32 = fcc(b"apcn");
pub const kCMVideoCodecType_AppleProRes422LT: u32 = fcc(b"apcs");
pub const kCMVideoCodecType_AppleProRes422Proxy: u32 = fcc(b"apco");

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    pub static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: CFStringRef;
    pub static kCMFormatDescriptionExtension_FullRangeVideo: CFStringRef;
    pub static kCMFormatDescriptionExtension_YCbCrMatrix: CFStringRef;
    pub static kCMFormatDescriptionExtension_ColorPrimaries: CFStringRef;
    pub static kCMFormatDescriptionExtension_TransferFunction: CFStringRef;
    pub static kCMFormatDescriptionExtension_BitsPerComponent: CFStringRef;
    pub static kCMSampleAttachmentKey_NotSync: CFStringRef;

    pub fn CMVideoFormatDescriptionCreate(
        allocator: CFAllocatorRef,
        codecType: u32,
        width: i32,
        height: i32,
        extensions: CFDictionaryRef,
        formatDescriptionOut: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        parameterSetCount: usize,
        parameterSetPointers: *const *const u8,
        parameterSetSizes: *const usize,
        NALUnitHeaderLength: c_int,
        formatDescriptionOut: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFAllocatorRef,
        parameterSetCount: usize,
        parameterSetPointers: *const *const u8,
        parameterSetSizes: *const usize,
        NALUnitHeaderLength: c_int,
        extensions: CFDictionaryRef,
        formatDescriptionOut: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        videoDesc: CMFormatDescriptionRef,
        parameterSetIndex: usize,
        parameterSetPointerOut: *mut *const u8,
        parameterSetSizeOut: *mut usize,
        parameterSetCountOut: *mut usize,
        NALUnitHeaderLengthOut: *mut c_int,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        videoDesc: CMFormatDescriptionRef,
        parameterSetIndex: usize,
        parameterSetPointerOut: *mut *const u8,
        parameterSetSizeOut: *mut usize,
        parameterSetCountOut: *mut usize,
        NALUnitHeaderLengthOut: *mut c_int,
    ) -> OSStatus;
    pub fn CMFormatDescriptionGetExtension(desc: CMFormatDescriptionRef, extensionKey: CFStringRef) -> CFTypeRef;
    pub fn CMFormatDescriptionEqual(a: CMFormatDescriptionRef, b: CMFormatDescriptionRef) -> Boolean;

    pub fn CMBlockBufferCreateWithMemoryBlock(
        structureAllocator: CFAllocatorRef,
        memoryBlock: *mut c_void,
        blockLength: usize,
        blockAllocator: CFAllocatorRef,
        customBlockSource: *const c_void,
        offsetToData: usize,
        dataLength: usize,
        flags: u32,
        blockBufferOut: *mut CMBlockBufferRef,
    ) -> OSStatus;
    pub fn CMBlockBufferGetDataPointer(
        theBuffer: CMBlockBufferRef,
        offset: usize,
        lengthAtOffsetOut: *mut usize,
        totalLengthOut: *mut usize,
        dataPointerOut: *mut *mut c_char,
    ) -> OSStatus;
    pub fn CMBlockBufferGetDataLength(theBuffer: CMBlockBufferRef) -> usize;
    pub fn CMBlockBufferCopyDataBytes(
        theSourceBuffer: CMBlockBufferRef,
        offsetToData: usize,
        dataLength: usize,
        destination: *mut c_void,
    ) -> OSStatus;

    pub fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        dataBuffer: CMBlockBufferRef,
        formatDescription: CMFormatDescriptionRef,
        numSamples: CFIndex,
        numSampleTimingEntries: CFIndex,
        sampleTimingArray: *const CMSampleTimingInfo,
        numSampleSizeEntries: CFIndex,
        sampleSizeArray: *const usize,
        sampleBufferOut: *mut CMSampleBufferRef,
    ) -> OSStatus;
    pub fn CMSampleBufferGetDataBuffer(sbuf: CMSampleBufferRef) -> CMBlockBufferRef;
    pub fn CMSampleBufferGetFormatDescription(sbuf: CMSampleBufferRef) -> CMFormatDescriptionRef;
    pub fn CMSampleBufferGetPresentationTimeStamp(sbuf: CMSampleBufferRef) -> CMTime;
    pub fn CMSampleBufferGetDecodeTimeStamp(sbuf: CMSampleBufferRef) -> CMTime;
    pub fn CMSampleBufferGetSampleAttachmentsArray(sbuf: CMSampleBufferRef, createIfNecessary: Boolean) -> CFArrayRef;
}

// ------------------------------------------------------------------ CoreVideo

pub const kCVPixelBufferLock_ReadOnly: u64 = 1;

pub const PF_420V: u32 = fcc(b"420v");
pub const PF_420F: u32 = fcc(b"420f");
pub const PF_422V: u32 = fcc(b"422v");
pub const PF_422F: u32 = fcc(b"422f");
pub const PF_444V: u32 = fcc(b"444v");
pub const PF_444F: u32 = fcc(b"444f");
pub const PF_X420: u32 = fcc(b"x420");
pub const PF_XF20: u32 = fcc(b"xf20");
pub const PF_X422: u32 = fcc(b"x422");
pub const PF_XF22: u32 = fcc(b"xf22");
pub const PF_X444: u32 = fcc(b"x444");
pub const PF_XF44: u32 = fcc(b"xf44");

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    pub static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    pub static kCVPixelBufferWidthKey: CFStringRef;
    pub static kCVPixelBufferHeightKey: CFStringRef;
    pub static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;
    pub static kCVImageBufferPixelAspectRatioKey: CFStringRef;
    pub static kCVImageBufferPixelAspectRatioHorizontalSpacingKey: CFStringRef;
    pub static kCVImageBufferPixelAspectRatioVerticalSpacingKey: CFStringRef;

    pub fn CVPixelBufferCreate(
        allocator: CFAllocatorRef,
        width: usize,
        height: usize,
        pixelFormatType: u32,
        pixelBufferAttributes: CFDictionaryRef,
        pixelBufferOut: *mut CVPixelBufferRef,
    ) -> i32;
    pub fn CVPixelBufferPoolCreatePixelBuffer(
        allocator: CFAllocatorRef,
        pixelBufferPool: CVPixelBufferPoolRef,
        pixelBufferOut: *mut CVPixelBufferRef,
    ) -> i32;
    pub fn CVPixelBufferLockBaseAddress(pixelBuffer: CVPixelBufferRef, lockFlags: u64) -> i32;
    pub fn CVPixelBufferUnlockBaseAddress(pixelBuffer: CVPixelBufferRef, unlockFlags: u64) -> i32;
    pub fn CVPixelBufferGetPixelFormatType(pixelBuffer: CVPixelBufferRef) -> u32;
    pub fn CVPixelBufferGetWidth(pixelBuffer: CVPixelBufferRef) -> usize;
    pub fn CVPixelBufferGetHeight(pixelBuffer: CVPixelBufferRef) -> usize;
    pub fn CVPixelBufferGetPlaneCount(pixelBuffer: CVPixelBufferRef) -> usize;
    pub fn CVPixelBufferGetBaseAddressOfPlane(pixelBuffer: CVPixelBufferRef, planeIndex: usize) -> *mut c_void;
    pub fn CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer: CVPixelBufferRef, planeIndex: usize) -> usize;
    pub fn CVPixelBufferGetWidthOfPlane(pixelBuffer: CVPixelBufferRef, planeIndex: usize) -> usize;
    pub fn CVPixelBufferGetHeightOfPlane(pixelBuffer: CVPixelBufferRef, planeIndex: usize) -> usize;
    pub fn CVYCbCrMatrixGetStringForIntegerCodePoint(code: c_int) -> CFStringRef;
    pub fn CVColorPrimariesGetStringForIntegerCodePoint(code: c_int) -> CFStringRef;
    pub fn CVTransferFunctionGetStringForIntegerCodePoint(code: c_int) -> CFStringRef;
    pub fn CVYCbCrMatrixGetIntegerCodePointForString(s: CFStringRef) -> c_int;
    pub fn CVColorPrimariesGetIntegerCodePointForString(s: CFStringRef) -> c_int;
    pub fn CVTransferFunctionGetIntegerCodePointForString(s: CFStringRef) -> c_int;
}

// --------------------------------------------------------------- VideoToolbox

pub const kVTDecodeFrame_EnableAsynchronousDecompression: u32 = 1 << 0;
pub const kVTDecodeInfo_FrameDropped: u32 = 1 << 1;
pub const kVTEncodeInfo_FrameDropped: u32 = 1 << 1;

pub type VTDecompressionOutputCallback = extern "C" fn(
    decompressionOutputRefCon: *mut c_void,
    sourceFrameRefCon: *mut c_void,
    status: OSStatus,
    infoFlags: u32,
    imageBuffer: CVPixelBufferRef,
    presentationTimeStamp: CMTime,
    presentationDuration: CMTime,
);

#[repr(C)]
pub struct VTDecompressionOutputCallbackRecord {
    pub decompressionOutputCallback: VTDecompressionOutputCallback,
    pub decompressionOutputRefCon: *mut c_void,
}

pub type VTCompressionOutputCallback = extern "C" fn(
    outputCallbackRefCon: *mut c_void,
    sourceFrameRefCon: *mut c_void,
    status: OSStatus,
    infoFlags: u32,
    sampleBuffer: CMSampleBufferRef,
);

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    pub static kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: CFStringRef;
    pub static kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: CFStringRef;
    pub static kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder: CFStringRef;
    pub static kVTDecompressionPropertyKey_RealTime: CFStringRef;

    pub static kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: CFStringRef;
    pub static kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: CFStringRef;
    pub static kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder: CFStringRef;
    pub static kVTCompressionPropertyKey_RealTime: CFStringRef;
    pub static kVTCompressionPropertyKey_ProfileLevel: CFStringRef;
    pub static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    pub static kVTCompressionPropertyKey_AllowTemporalCompression: CFStringRef;
    pub static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    pub static kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: CFStringRef;
    pub static kVTCompressionPropertyKey_AverageBitRate: CFStringRef;
    pub static kVTCompressionPropertyKey_DataRateLimits: CFStringRef;
    pub static kVTCompressionPropertyKey_Quality: CFStringRef;
    pub static kVTCompressionPropertyKey_ExpectedFrameRate: CFStringRef;
    pub static kVTCompressionPropertyKey_H264EntropyMode: CFStringRef;
    pub static kVTCompressionPropertyKey_ColorPrimaries: CFStringRef;
    pub static kVTCompressionPropertyKey_TransferFunction: CFStringRef;
    pub static kVTCompressionPropertyKey_YCbCrMatrix: CFStringRef;
    pub static kVTCompressionPropertyKey_PixelAspectRatio: CFStringRef;
    pub static kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality: CFStringRef;
    pub static kVTCompressionPropertyKey_MaxFrameDelayCount: CFStringRef;
    pub static kVTH264EntropyMode_CAVLC: CFStringRef;
    pub static kVTH264EntropyMode_CABAC: CFStringRef;
    pub static kVTEncodeFrameOptionKey_ForceKeyFrame: CFStringRef;

    pub fn VTIsHardwareDecodeSupported(codecType: u32) -> Boolean;
    pub fn VTRegisterSupplementalVideoDecoderIfAvailable(codecType: u32);

    pub fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        videoFormatDescription: CMFormatDescriptionRef,
        videoDecoderSpecification: CFDictionaryRef,
        destinationImageBufferAttributes: CFDictionaryRef,
        outputCallback: *const VTDecompressionOutputCallbackRecord,
        decompressionSessionOut: *mut VTDecompressionSessionRef,
    ) -> OSStatus;
    pub fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);
    pub fn VTDecompressionSessionDecodeFrame(
        session: VTDecompressionSessionRef,
        sampleBuffer: CMSampleBufferRef,
        decodeFlags: u32,
        sourceFrameRefCon: *mut c_void,
        infoFlagsOut: *mut u32,
    ) -> OSStatus;
    pub fn VTDecompressionSessionFinishDelayedFrames(session: VTDecompressionSessionRef) -> OSStatus;
    pub fn VTDecompressionSessionWaitForAsynchronousFrames(session: VTDecompressionSessionRef) -> OSStatus;
    pub fn VTDecompressionSessionCanAcceptFormatDescription(
        session: VTDecompressionSessionRef,
        newFormatDesc: CMFormatDescriptionRef,
    ) -> Boolean;

    pub fn VTCompressionSessionCreate(
        allocator: CFAllocatorRef,
        width: i32,
        height: i32,
        codecType: u32,
        encoderSpecification: CFDictionaryRef,
        sourceImageBufferAttributes: CFDictionaryRef,
        compressedDataAllocator: CFAllocatorRef,
        outputCallback: VTCompressionOutputCallback,
        outputCallbackRefCon: *mut c_void,
        compressionSessionOut: *mut VTCompressionSessionRef,
    ) -> OSStatus;
    pub fn VTCompressionSessionInvalidate(session: VTCompressionSessionRef);
    pub fn VTCompressionSessionGetPixelBufferPool(session: VTCompressionSessionRef) -> CVPixelBufferPoolRef;
    pub fn VTCompressionSessionPrepareToEncodeFrames(session: VTCompressionSessionRef) -> OSStatus;
    pub fn VTCompressionSessionEncodeFrame(
        session: VTCompressionSessionRef,
        imageBuffer: CVPixelBufferRef,
        presentationTimeStamp: CMTime,
        duration: CMTime,
        frameProperties: CFDictionaryRef,
        sourceFrameRefcon: *mut c_void,
        infoFlagsOut: *mut u32,
    ) -> OSStatus;
    pub fn VTCompressionSessionCompleteFrames(
        session: VTCompressionSessionRef,
        completeUntilPresentationTimeStamp: CMTime,
    ) -> OSStatus;
    pub fn VTSessionSetProperty(session: *mut c_void, propertyKey: CFStringRef, propertyValue: CFTypeRef) -> OSStatus;
    pub fn VTSessionCopyProperty(
        session: *mut c_void,
        propertyKey: CFStringRef,
        allocator: CFAllocatorRef,
        propertyValueOut: *mut c_void,
    ) -> OSStatus;
}

// --------------------------------------------------------------- AudioToolbox

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStreamBasicDescription {
    pub mSampleRate: f64,
    pub mFormatID: u32,
    pub mFormatFlags: u32,
    pub mBytesPerPacket: u32,
    pub mFramesPerPacket: u32,
    pub mBytesPerFrame: u32,
    pub mChannelsPerFrame: u32,
    pub mBitsPerChannel: u32,
    pub mReserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AudioBuffer {
    pub mNumberChannels: u32,
    pub mDataByteSize: u32,
    pub mData: *mut c_void,
}

/// An `AudioBufferList` with exactly one buffer (all we ever use: interleaved data).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AudioBufferList {
    pub mNumberBuffers: u32,
    pub mBuffers: [AudioBuffer; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStreamPacketDescription {
    pub mStartOffset: i64,
    pub mVariableFramesInPacket: u32,
    pub mDataByteSize: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioConverterPrimeInfo {
    pub leadingFrames: u32,
    pub trailingFrames: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioValueRange {
    pub mMinimum: f64,
    pub mMaximum: f64,
}

/// `AudioChannelLayout` without channel descriptions (tag only).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioChannelLayout {
    pub mChannelLayoutTag: u32,
    pub mChannelBitmap: u32,
    pub mNumberChannelDescriptions: u32,
}

pub const kAudioFormatLinearPCM: u32 = fcc(b"lpcm");
pub const kAudioFormatMPEG4AAC: u32 = fcc(b"aac ");
pub const kAudioFormatMPEG4AAC_HE: u32 = fcc(b"aach");
pub const kAudioFormatMPEG4AAC_HE_V2: u32 = fcc(b"aacp");
pub const kAudioFormatMPEG4AAC_LD: u32 = fcc(b"aacl");
pub const kAudioFormatMPEG4AAC_ELD: u32 = fcc(b"aace");
pub const kAudioFormatAppleLossless: u32 = fcc(b"alac");
pub const kAudioFormatMPEGLayer3: u32 = fcc(b".mp3");
pub const kAudioFormatMPEGLayer2: u32 = fcc(b".mp2");
pub const kAudioFormatMPEGLayer1: u32 = fcc(b".mp1");

pub const kAudioFormatFlagIsFloat: u32 = 1 << 0;
pub const kAudioFormatFlagIsSignedInteger: u32 = 1 << 2;
pub const kAudioFormatFlagIsPacked: u32 = 1 << 3;

pub const kAudioConverterEncodeBitRate: u32 = fcc(b"brat");
pub const kAudioConverterCodecQuality: u32 = fcc(b"cdqu");
pub const kAudioConverterPrimeInfo: u32 = fcc(b"prim");
pub const kAudioConverterCompressionMagicCookie: u32 = fcc(b"cmgc");
pub const kAudioConverterDecompressionMagicCookie: u32 = fcc(b"dmgc");
pub const kAudioConverterPropertyMaximumOutputPacketSize: u32 = fcc(b"xops");
pub const kAudioConverterApplicableEncodeBitRates: u32 = fcc(b"aebr");
pub const kAudioConverterCurrentOutputStreamDescription: u32 = fcc(b"acod");
pub const kAudioConverterCurrentInputStreamDescription: u32 = fcc(b"acid");
pub const kAudioConverterInputChannelLayout: u32 = fcc(b"icl ");
pub const kAudioConverterOutputChannelLayout: u32 = fcc(b"ocl ");
pub const kAudioCodecPropertyBitRateControlMode: u32 = fcc(b"acbf");
pub const kAudioCodecPropertySoundQualityForVBR: u32 = fcc(b"vbrq");

pub const kAudioCodecBitRateControlMode_Constant: u32 = 0;
pub const kAudioCodecBitRateControlMode_LongTermAverage: u32 = 1;
pub const kAudioCodecBitRateControlMode_VariableConstrained: u32 = 2;
pub const kAudioCodecBitRateControlMode_Variable: u32 = 3;

pub type AudioConverterComplexInputDataProc = extern "C" fn(
    inAudioConverter: AudioConverterRef,
    ioNumberDataPackets: *mut u32,
    ioData: *mut AudioBufferList,
    outDataPacketDescription: *mut *mut AudioStreamPacketDescription,
    inUserData: *mut c_void,
) -> OSStatus;

#[link(name = "AudioToolbox", kind = "framework")]
extern "C" {
    pub fn AudioConverterNew(
        inSourceFormat: *const AudioStreamBasicDescription,
        inDestinationFormat: *const AudioStreamBasicDescription,
        outAudioConverter: *mut AudioConverterRef,
    ) -> OSStatus;
    pub fn AudioConverterDispose(inAudioConverter: AudioConverterRef) -> OSStatus;
    pub fn AudioConverterReset(inAudioConverter: AudioConverterRef) -> OSStatus;
    pub fn AudioConverterGetPropertyInfo(
        inAudioConverter: AudioConverterRef,
        inPropertyID: u32,
        outSize: *mut u32,
        outWritable: *mut Boolean,
    ) -> OSStatus;
    pub fn AudioConverterGetProperty(
        inAudioConverter: AudioConverterRef,
        inPropertyID: u32,
        ioPropertyDataSize: *mut u32,
        outPropertyData: *mut c_void,
    ) -> OSStatus;
    pub fn AudioConverterSetProperty(
        inAudioConverter: AudioConverterRef,
        inPropertyID: u32,
        inPropertyDataSize: u32,
        inPropertyData: *const c_void,
    ) -> OSStatus;
    pub fn AudioConverterFillComplexBuffer(
        inAudioConverter: AudioConverterRef,
        inInputDataProc: AudioConverterComplexInputDataProc,
        inInputDataProcUserData: *mut c_void,
        ioOutputDataPacketSize: *mut u32,
        outOutputData: *mut AudioBufferList,
        outPacketDescription: *mut AudioStreamPacketDescription,
    ) -> OSStatus;
}
