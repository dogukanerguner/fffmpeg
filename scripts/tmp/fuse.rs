#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::{aarch64::*,asm}; use std::time::Instant;
#[inline(always)] unsafe fn mm(mut a:int32x4_t,s:uint8x16_t,c:int8x16_t)->int32x4_t{asm!(".arch_extension i8mm","usmmla {0:v}.4s, {1:v}.16b, {2:v}.16b",inout(vreg) a,in(vreg) s,in(vreg) c,options(pure,nomem,nostack));a}
#[inline(always)] unsafe fn dt(mut a:int32x4_t,s:uint8x16_t,c:int8x16_t)->int32x4_t{asm!(".arch_extension i8mm","usdot {0:v}.4s, {1:v}.16b, {2:v}.16b",inout(vreg) a,in(vreg) s,in(vreg) c,options(pure,nomem,nostack));a}
#[inline(always)] unsafe fn sd8(a:&mut [int64x2_t;8],p:*const i16,c:int16x8_t){let [a0,a1,a2,a3,a4,a5,a6,a7]=a;
 asm!(".arch_extension sve","ldp q24,q25,[{p}]","ldp q26,q27,[{p},#32]","ldp q28,q29,[{p},#64]","ldp q30,q31,[{p},#96]",
 "sdot z16.d,z24.h,z7.h","sdot z17.d,z25.h,z7.h","sdot z18.d,z26.h,z7.h","sdot z19.d,z27.h,z7.h","sdot z20.d,z28.h,z7.h","sdot z21.d,z29.h,z7.h","sdot z22.d,z30.h,z7.h","sdot z23.d,z31.h,z7.h",
 p=in(reg) p,in("v7") c,inout("v16") *a0,inout("v17") *a1,inout("v18") *a2,inout("v19") *a3,inout("v20") *a4,inout("v21") *a5,inout("v22") *a6,inout("v23") *a7,
 out("v24") _,out("v25") _,out("v26") _,out("v27") _,out("v28") _,out("v29") _,out("v30") _,out("v31") _,options(readonly,nostack));}
static UP:[u8;16]=[255,0,1,2,255,4,5,6,255,8,9,10,255,12,13,14];
// r0 r1 of outputs 0..3 in turn
static WE:[u8;16]=[1,2,17,18,5,6,21,22,9,10,25,26,13,14,29,30];
// duo results [r0o0 r0o1 r1o0 r1o1] x2 rows pairs
static WD:[u8;16]=[1,2,9,10,17,18,25,26,5,6,13,14,21,22,29,30];
#[inline(always)] unsafe fn b(v:int32x4_t)->uint8x16_t{vreinterpretq_u8_s32(v)}
#[inline(always)] unsafe fn sh8(v:int32x4_t,up:uint8x16_t)->int32x4_t{vreinterpretq_s32_u8(vqtbl1q_u8(b(v),up))}
#[inline(always)] unsafe fn nar(x:int32x4_t,y:int32x4_t,na:uint8x16_t,o:int16x8_t)->int16x8_t{vqaddq_s16(vsubq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(uint8x16x2_t(b(x),b(y)),na)),o),o)}
#[inline(never)] unsafe fn v4<const Q:usize>(r:&[*const i16;Q],c:&[int16x8_t;Q],o:*mut u8,w:usize){
 let d=vdupq_n_s64(1<<18);
 for x in (0..w).step_by(16){let mut a=[d;8];
  for k in 0..Q{sd8(&mut a,r[k].add(4*x),c[k]);}
  let n=|p,q|vreinterpretq_s16_s32(vuzp1q_s32(vreinterpretq_s32_s64(p),vreinterpretq_s32_s64(q)));
  let h=|p,q|vuzp2q_s16(p,q);
  let(l,m)=(h(n(a[0],a[1]),n(a[2],a[3])),h(n(a[4],a[5]),n(a[6],a[7])));
  vst1q_u8(o.add(x),vqshrun_high_n_s16::<3>(vqshrun_n_s16::<3>(l),m));}}
#[inline(never)] unsafe fn h4<const DUO:bool>(b:*const u32,p:*const u8,c:*const i8,s:[*const u8;4],mut o:*mut i16,w:usize){
 let(up,we,wd,of)=(vld1q_u8(UP.as_ptr()),vld1q_u8(WE.as_ptr()),vld1q_u8(WD.as_ptr()),vdupq_n_s16(16384));
 for n in 0..w/4{
  if DUO{let mut q=[vdupq_n_s16(0);2];
   for j in 0..2{let m=2*n+j;let at=*b.add(m) as usize;let(h,l)=(vld1q_s8(c.add(32*m)),vld1q_s8(c.add(32*m+16)));
    let s0=vcombine_u8(vld1_u8(s[0].add(at)),vld1_u8(s[1].add(at)));let s1=vcombine_u8(vld1_u8(s[2].add(at)),vld1_u8(s[3].add(at)));let z=vdupq_n_s32(0);
    let a=mm(sh8(mm(z,s0,h),up),s0,l);let b=mm(sh8(mm(z,s1,h),up),s1,l);q[j]=nar(a,b,wd,of);}
   vst1q_s16(o,q[0]);vst1q_s16(o.add(8),q[1]);
  }else{let at=*b.add(n) as usize;let pk=vld1q_u8(p.add(16*n));let(h,l)=(vld1q_s8(c.add(32*n)),vld1q_s8(c.add(32*n+16)));
   let f=|k:usize|{let t=vqtbl1q_u8(vld1q_u8(s[k].add(at)),pk);dt(sh8(dt(vdupq_n_s32(0),t,h),up),t,l)};
   let a=vreinterpretq_s32_s16(nar(f(0),f(1),we,of));let b=vreinterpretq_s32_s16(nar(f(2),f(3),we,of));
   vst1q_s16(o,vreinterpretq_s16_s32(vzip1q_s32(a,b)));vst1q_s16(o.add(8),vreinterpretq_s16_s32(vzip2q_s32(a,b)));}
  o=o.add(16);}}
unsafe fn t(name:&str,w:usize,div:f64,g:f64,mut f:impl FnMut()){let n=10000;let mut m=f64::MAX;for _ in 0..7{let s=Instant::now();for _ in 0..n{f()}m=m.min(s.elapsed().as_secs_f64())}println!("{name}: {:.1} cycles",m*g*1e9/(n as f64*w as f64/16.0)/div);}
fn main(){let n=300_000_000u64;let s=Instant::now();unsafe{asm!("2:","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","subs {n},{n},#1","b.ne 2b",n=inout(reg) n=>_,out("x9") _);}let g=4.0*n as f64/s.elapsed().as_secs_f64()/1e9;
 unsafe{let w=1280;let src=vec![vec![7u8;4*w];4];let s:[*const u8;4]=std::array::from_fn(|k|src[k].as_ptr());let mut o=vec![0i16;4*w+64];let mut out=vec![0u8;w+64];
 let hc=vec![3i8;w*16+64];let pk=vec![1u8;w*4+64];
 let b2:Vec<u32>=(0..w/2).map(|i|3*i as u32).collect();let b4:Vec<u32>=(0..w/4).map(|i|(4.0*i as f64*0.667) as u32).collect();
 t("H4 duo, per 2 rows 16 px",w,2.0,g,||h4::<true>(b2.as_ptr(),pk.as_ptr(),hc.as_ptr(),s,o.as_mut_ptr(),w));
 t("H4 quad, per 2 rows 16 px",w,2.0,g,||h4::<false>(b4.as_ptr(),pk.as_ptr(),hc.as_ptr(),s,o.as_mut_ptr(),w));
 if std::arch::is_aarch64_feature_detected!("sve"){let rows=vec![vec![1000i16;4*w+64];3];let c=vdupq_n_s16(700);let r=|k:usize|rows[k].as_ptr();
 t("V4 1 quad",w,1.0,g,||v4::<1>(&[r(0)],&[c],out.as_mut_ptr(),w));t("V4 2 quads",w,1.0,g,||v4::<2>(&[r(0),r(1)],&[c;2],out.as_mut_ptr(),w));t("V4 3 quads",w,1.0,g,||v4::<3>(&[r(0),r(1),r(2)],&[c;3],out.as_mut_ptr(),w));}
 }}
