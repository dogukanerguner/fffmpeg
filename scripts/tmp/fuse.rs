#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::{aarch64::*,asm}; use std::time::Instant;
#[inline(never)] unsafe fn plain<const T:usize>(r:&[*const i16;T],c:&[i16;T],o:*mut u8,w:usize){
 let cs:[int16x4_t;T]=std::array::from_fn(|k|vdup_n_s16(c[k]));let d=vdupq_n_s32(64<<12);
 for x in (0..w).step_by(16){let mut a=[d;4];for k in 0..T{let(p,q)=(vld1q_s16(r[k].add(x)),vld1q_s16(r[k].add(x+8)));
  a[0]=vmlal_lane_s16::<0>(a[0],vget_low_s16(p),cs[k]);a[1]=vmlal_high_lane_s16::<0>(a[1],p,cs[k]);a[2]=vmlal_lane_s16::<0>(a[2],vget_low_s16(q),cs[k]);a[3]=vmlal_high_lane_s16::<0>(a[3],q,cs[k]);}
  let h=|a,b|vuzp2q_s16(vreinterpretq_s16_s32(a),vreinterpretq_s16_s32(b));
  vst1q_u8(o.add(x),vqshrun_high_n_s16::<3>(vqshrun_n_s16::<3>(h(a[0],a[1])),h(a[2],a[3])));}}
// K: 0 sqdmlal, 1 smlal (wrong shift, for timing), 2 subtract with ssubl-free smlsl of the centre
#[inline(never)] unsafe fn diff<const T:usize,const K:usize>(r:&[*const i16;T],c:&[i16;T],o:*mut u8,w:usize){
 let cs:[int16x4_t;T]=std::array::from_fn(|k|vdup_n_s16(c[k]));
 for x in (0..w).step_by(16){
  let e=|x:usize|{let z=vld1q_s16(r[0].add(x));let(mut l,mut h)=(vdupq_n_s32(0),vdupq_n_s32(0));
   for k in 1..T{let p=vsubq_s16(vld1q_s16(r[k].add(x)),z);
    if K==0{ if k==1{l=vqdmull_lane_s16::<0>(vget_low_s16(p),cs[k]);h=vqdmull_high_lane_s16::<0>(p,cs[k]);}else{l=vqdmlal_lane_s16::<0>(l,vget_low_s16(p),cs[k]);h=vqdmlal_high_lane_s16::<0>(h,p,cs[k]);}}
    else{ if k==1{l=vmull_lane_s16::<0>(vget_low_s16(p),cs[k]);h=vmull_high_lane_s16::<0>(p,cs[k]);}else{l=vmlal_lane_s16::<0>(l,vget_low_s16(p),cs[k]);h=vmlal_high_lane_s16::<0>(h,p,cs[k]);}}}
   vqaddq_s16(z,vuzp2q_s16(vreinterpretq_s16_s32(l),vreinterpretq_s16_s32(h)))};
  let(a,b)=(e(x),e(x+8));vst1q_u8(o.add(x),vqrshrun_high_n_s16::<7>(vqrshrun_n_s16::<7>(a),b));}}
// 16-bit halves: mla of low halves is not enough; sqrdmlah for reference
#[inline(never)] unsafe fn rdm<const T:usize>(r:&[*const i16;T],c:&[i16;T],o:*mut u8,w:usize){
 let cs:[int16x8_t;T]=std::array::from_fn(|k|vdupq_n_s16(c[k]));
 for x in (0..w).step_by(16){let e=|x:usize|{let mut a=vdupq_n_s16(0);for k in 0..T{let s=vld1q_s16(r[k].add(x));asm!(".arch_extension rdma","sqrdmlah {0:v}.8h,{1:v}.8h,{2:v}.8h",inout(vreg) a,in(vreg) s,in(vreg) cs[k]);}a};
  let(a,b)=(e(x),e(x+8));vst1q_u8(o.add(x),vqrshrun_high_n_s16::<7>(vqrshrun_n_s16::<7>(a),b));}}
unsafe fn t(name:&str,w:usize,g:f64,mut f:impl FnMut()){let n=20000;let mut m=f64::MAX;for _ in 0..7{let s=Instant::now();for _ in 0..n{f()}m=m.min(s.elapsed().as_secs_f64())}println!("{name}: {:.1} cycles per 16",m*g*1e9/(n as f64*w as f64/16.0));}
unsafe fn all<const T:usize>(g:f64){let w=1280;let rows=vec![vec![1000i16;w+64];T];let r:[*const i16;T]=std::array::from_fn(|k|rows[k].as_ptr());let c=[700i16;T];let mut o=vec![0u8;w+64];let p=o.as_mut_ptr();
 t(&format!("T={T} plain"),w,g,||plain::<T>(&r,&c,p,w));t(&format!("T={T} sqdmlal diff"),w,g,||diff::<T,0>(&r,&c,p,w));t(&format!("T={T} smlal diff"),w,g,||diff::<T,1>(&r,&c,p,w));t(&format!("T={T} sqrdmlah"),w,g,||rdm::<T>(&r,&c,p,w));}
fn main(){let n=300_000_000u64;let s=Instant::now();unsafe{asm!("2:","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","subs {n},{n},#1","b.ne 2b",n=inout(reg) n=>_,out("x9") _);}let g=4.0*n as f64/s.elapsed().as_secs_f64()/1e9;
 unsafe{all::<2>(g);all::<3>(g);all::<4>(g);all::<6>(g);all::<8>(g);}}
