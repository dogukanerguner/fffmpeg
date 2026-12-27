#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::{aarch64::*,asm}; use std::time::Instant;
#[inline(always)] unsafe fn mm(mut a:int32x4_t,s:uint8x16_t,c:int8x16_t)->int32x4_t{asm!(".arch_extension i8mm","usmmla {0:v}.4s, {1:v}.16b, {2:v}.16b",inout(vreg) a,in(vreg) s,in(vreg) c,options(pure,nomem,nostack));a}
#[inline(always)] unsafe fn dt(mut a:int32x4_t,s:uint8x16_t,c:int8x16_t)->int32x4_t{asm!(".arch_extension i8mm","usdot {0:v}.4s, {1:v}.16b, {2:v}.16b",inout(vreg) a,in(vreg) s,in(vreg) c,options(pure,nomem,nostack));a}
#[inline(always)] unsafe fn vb<const T:usize>(r:&[*const i16;T],c:&[int16x4_t;T],x:usize,o:*mut u8){
 let d=vdupq_n_s32(1<<18); let mut a=[d;4];
 for k in 0..T{let(p,q)=(vld1q_s16(r[k].add(x)),vld1q_s16(r[k].add(x+8)));a[0]=vmlal_lane_s16::<0>(a[0],vget_low_s16(p),c[k]);a[1]=vmlal_high_lane_s16::<0>(a[1],p,c[k]);a[2]=vmlal_lane_s16::<0>(a[2],vget_low_s16(q),c[k]);a[3]=vmlal_high_lane_s16::<0>(a[3],q,c[k]);}
 let h=|a,b|vuzp2q_s16(vreinterpretq_s16_s32(a),vreinterpretq_s16_s32(b));
 vst1q_u8(o.add(x),vqshrun_high_n_s16::<3>(vqshrun_n_s16::<3>(h(a[0],a[1])),h(a[2],a[3])));}
static UP:[u8;16]=[255,0,1,2,255,4,5,6,255,8,9,10,255,12,13,14]; static NA:[u8;16]=[1,2,5,6,9,10,13,14,17,18,21,22,25,26,29,30];
#[inline(always)] unsafe fn b(v:int32x4_t)->uint8x16_t{vreinterpretq_u8_s32(v)}
#[inline(always)] unsafe fn sh8(v:int32x4_t,up:uint8x16_t)->int32x4_t{vreinterpretq_s32_u8(vqtbl1q_u8(b(v),up))}
#[inline(always)] unsafe fn nar(x:int32x4_t,y:int32x4_t,na:uint8x16_t,o:int16x8_t)->int16x8_t{vqaddq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(uint8x16x2_t(b(x),b(y)),na)),o)}
#[inline(always)] unsafe fn duo(b:*const u32,c:*const i8,s0:*const u8,s1:*const u8,o0:*mut i16,o1:*mut i16,i:usize){
 let(up,na,of,z)=(vld1q_u8(UP.as_ptr()),vld1q_u8(NA.as_ptr()),vdupq_n_s16(16384),vdupq_n_s32(-(16384<<8)));
 let mut v=[z;4]; for j in 0..4{let at=*b.add(4*i+j) as usize;let s=vcombine_u8(vld1_u8(s0.add(at)),vld1_u8(s1.add(at)));let c=c.add(32*(4*i+j));v[j]=mm(sh8(mm(vdupq_n_s32(-16384),s,vld1q_s8(c)),up),s,vld1q_s8(c.add(16)));}
 let a=vreinterpretq_s32_s16(nar(v[0],v[1],na,of));let b=vreinterpretq_s32_s16(nar(v[2],v[3],na,of));
 vst1q_s16(o0.add(8*i),vreinterpretq_s16_s32(vuzp1q_s32(a,b)));vst1q_s16(o1.add(8*i),vreinterpretq_s16_s32(vuzp2q_s32(a,b)));}
#[inline(always)] unsafe fn quad(b:*const u32,p:*const u8,c:*const i8,s0:*const u8,s1:*const u8,o0:*mut i16,o1:*mut i16,i:usize){
 let(up,na,of)=(vld1q_u8(UP.as_ptr()),vld1q_u8(NA.as_ptr()),vdupq_n_s16(16384));
 let z=vdupq_n_s32(-16384);let mut r=[[z;2];2];
 for j in 0..2{let n=2*i+j;let at=*b.add(n) as usize;let pk=vld1q_u8(p.add(16*n));let(h,l)=(vld1q_s8(c.add(32*n)),vld1q_s8(c.add(32*n+16)));
 for(k,s) in [s0,s1].into_iter().enumerate(){let t=vqtbl1q_u8(vld1q_u8(s.add(at)),pk);r[k][j]=dt(sh8(dt(z,t,h),up),t,l);}}
 vst1q_s16(o0.add(8*i),nar(r[0][0],r[0][1],na,of));vst1q_s16(o1.add(8*i),nar(r[1][0],r[1][1],na,of));}
#[inline(never)] unsafe fn vonly<const T:usize>(r:&[*const i16;T],c:&[int16x4_t;T],o:*mut u8,w:usize){for x in (0..w).step_by(16){vb(r,c,x,o)}}
#[inline(never)] unsafe fn honly<const D:bool>(b:*const u32,p:*const u8,c:*const i8,s0:*const u8,s1:*const u8,o0:*mut i16,o1:*mut i16,w:usize){for i in 0..w/8{if D{duo(b,c,s0,s1,o0,o1,i)}else{quad(b,p,c,s0,s1,o0,o1,i)}}}
#[inline(never)] unsafe fn both<const T:usize,const D:bool>(r:&[*const i16;T],c:&[int16x4_t;T],o:*mut u8,b:*const u32,p:*const u8,hc:*const i8,s0:*const u8,s1:*const u8,o0:*mut i16,o1:*mut i16,w:usize){
 for x in (0..w/16){vb(r,c,16*x,o);for i in [2*x,2*x+1]{if D{duo(b,hc,s0,s1,o0,o1,i)}else{quad(b,p,hc,s0,s1,o0,o1,i)}}}}
unsafe fn go<const T:usize,const D:bool>(w:usize,step:f64,ghz:f64){
 let rows=vec![vec![1000i16;w+64];T+2];let r:[*const i16;T]=std::array::from_fn(|k|rows[k].as_ptr());let c=[vdup_n_s16(700);T];
 let mut o=vec![0u8;w+64];let src=vec![7u8;(w as f64*step) as usize+64];let src2=src.clone();
 let base:Vec<u32>=if D{(0..w/2).map(|i|(2.0*i as f64*step) as u32).collect()}else{(0..w/4).map(|i|(4.0*i as f64*step) as u32).collect()};
 let hc=vec![3i8;w*16+64];let pk=vec![1u8;w*4+64];let(mut a,mut b)=(vec![0i16;w+64],vec![0i16;w+64]);
 let n=20000;let mut t=[f64::MAX;3];
 for _ in 0..5{let s=Instant::now();for _ in 0..n{vonly::<T>(&r,&c,o.as_mut_ptr(),w)}t[0]=t[0].min(s.elapsed().as_secs_f64());
 let s=Instant::now();for _ in 0..n{honly::<D>(base.as_ptr(),pk.as_ptr(),hc.as_ptr(),src.as_ptr(),src2.as_ptr(),a.as_mut_ptr(),b.as_mut_ptr(),w)}t[1]=t[1].min(s.elapsed().as_secs_f64());
 let s=Instant::now();for _ in 0..n{both::<T,D>(&r,&c,o.as_mut_ptr(),base.as_ptr(),pk.as_ptr(),hc.as_ptr(),src.as_ptr(),src2.as_ptr(),a.as_mut_ptr(),b.as_mut_ptr(),w)}t[2]=t[2].min(s.elapsed().as_secs_f64());}
 let k=ghz*1e9/(n as f64*w as f64/16.0);println!("T={T} duo={D}: V {:.1} H(2 rows) {:.1} fused {:.1} cycles per 16 px",t[0]*k,t[1]*k,t[2]*k);}
fn main(){let n=300_000_000u64;let s=Instant::now();unsafe{asm!("2:","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","subs {n},{n},#1","b.ne 2b",n=inout(reg) n=>_,out("x9") _);}let g=4.0*n as f64/s.elapsed().as_secs_f64()/1e9;
 unsafe{go::<6,true>(1280,1.5,g);go::<4,false>(1920,0.667,g);go::<8,true>(960,2.0,g);go::<4,true>(1280,1.5,g);go::<2,false>(1280,1.5,g);}}
