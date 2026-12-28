//! Says what to do when nasm is missing.
use std::process::{exit, Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=NASM");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        return;
    }
    let nasm = std::env::var("NASM").unwrap_or_else(|_| "nasm".into());
    if Command::new(nasm).arg("-v").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    eprintln!(
        "\nnasm was not found. FFFmpeg needs it on x86-64 to build the assembly of the AV1 codecs.\n\n\
         Install it (apt install nasm / dnf install nasm / brew install nasm / winget install NASM.NASM)\n\
         and see that it is on the PATH, or build without (AV1 then decodes about three times slower):\n\n    \
         cargo build --release --no-default-features --features native,bridges,hardware,network\n"
    );
    exit(1);
}
