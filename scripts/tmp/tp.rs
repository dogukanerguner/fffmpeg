// instruction throughput on AArch64
use std::arch::asm; use std::time::Instant;
macro_rules! t { ($name:expr,$ghz:expr,$($l:expr),*) => {{
    let n=20_000_000u64; let mut best=f64::MAX;
    for _ in 0..5 { let s=Instant::now(); unsafe{ asm!(".arch_extension i8mm",".arch_extension dotprod",".arch_extension rdma","2:",$($l),*,"subs {n},{n},#1","b.ne 2b /* {p} */",n=inout(reg) n=>_,p=in(reg) BUF.as_ptr(),
      out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v6") _,out("v7") _,out("v15") _,out("v16") _,out("v17") _,out("v18") _,out("v19") _);} best=best.min(s.elapsed().as_secs_f64()); }
    println!("{:24} {:.2} cycles per 8", $name, best*$ghz*1e9/n as f64); }}}
static BUF:[u8;256]=[1;256];
fn main(){
  // frequency: a chain of dependent adds
  let n=300_000_000u64; let s=Instant::now(); unsafe{asm!("2:","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","add x9,x9,#1","subs {n},{n},#1","b.ne 2b",n=inout(reg) n=>_,out("x9") _);} let ghz=4.0*n as f64/s.elapsed().as_secs_f64()/1e9; println!("{ghz:.2} GHz");
  macro_rules! eight{($n:expr,$f:literal,$b:literal)=>{t!($n,ghz,concat!($f," v0.",$b),concat!($f," v1.",$b),concat!($f," v2.",$b),concat!($f," v3.",$b),concat!($f," v4.",$b),concat!($f," v5.",$b),concat!($f," v6.",$b),concat!($f," v7.",$b))}}
  eight!("smlal lane","smlal","4s,v16.4h,v15.h[0]"); eight!("smlal","smlal","4s,v16.4h,v17.4h"); eight!("sqrdmlah","sqrdmlah","8h,v16.8h,v15.h[0]"); eight!("mla 8h","mla","8h,v16.8h,v17.8h");
  eight!("smull","smull","4s,v16.4h,v17.4h"); eight!("smull8 b","smull","8h,v16.8b,v17.8b"); eight!("smlal8 b","smlal","8h,v16.8b,v17.8b"); eight!("sqrdmulh","sqrdmulh","8h,v16.8h,v17.8h");eight!("mul 8h","mul","8h,v16.8h,v17.8h");
  eight!("usdot","usdot","4s,v16.16b,v17.16b"); eight!("sdot","sdot","4s,v16.16b,v17.16b"); eight!("usmmla","usmmla","4s,v16.16b,v17.16b");
  eight!("tbl1","tbl","16b,{{v16.16b}},v17.16b"); eight!("tbl2","tbl","16b,{{v16.16b,v17.16b}},v18.16b"); eight!("zip1","zip1","2d,v16.2d,v17.2d"); eight!("uzp2 8h","uzp2","8h,v16.8h,v17.8h");
  eight!("shl","shl","4s,v16.4s,#8"); eight!("ssra","ssra","4s,v16.4s,#7"); eight!("sqshrn","sqshrn","4h,v16.4s,#7"); eight!("sqxtn","sqxtn","4h,v16.4s"); eight!("add","add","4s,v16.4s,v17.4s"); eight!("sqadd","sqadd","8h,v16.8h,v17.8h"); eight!("uxtl","uxtl","8h,v16.8b"); eight!("addhn","addhn","4h,v16.4s,v17.4s");eight!("shll","shll","4s,v16.4h,#16");
  t!("ldr q",ghz,"ldr q0,[{p}]","ldr q1,[{p},#16]","ldr q2,[{p}]","ldr q3,[{p},#16]","ldr q4,[{p}]","ldr q5,[{p},#16]","ldr q6,[{p}]","ldr q7,[{p},#16]");
  t!("ldp q x8",ghz,"ldp q0,q1,[{p}]","ldp q2,q3,[{p},#32]","ldp q4,q5,[{p}]","ldp q6,q7,[{p},#32]","ldp q0,q1,[{p}]","ldp q2,q3,[{p},#32]","ldp q4,q5,[{p}]","ldp q6,q7,[{p},#32]");
  t!("ld1 lane d",ghz,"ld1 {{v0.d}}[1],[{p}]","ld1 {{v1.d}}[1],[{p}]","ld1 {{v2.d}}[1],[{p}]","ld1 {{v3.d}}[1],[{p}]","ld1 {{v4.d}}[1],[{p}]","ld1 {{v5.d}}[1],[{p}]","ld1 {{v6.d}}[1],[{p}]","ld1 {{v7.d}}[1],[{p}]");
}
