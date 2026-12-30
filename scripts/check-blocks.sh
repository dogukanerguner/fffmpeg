#!/usr/bin/env bash
# The unit tests of the macOS allocator (crates/fffmpeg/src/blocks.rs, which needs nothing but
# std) with the address and the thread sanitizer and in Miri. Needs a nightly toolchain:
#   rustup toolchain install nightly --profile minimal -c miri -c rust-src
set -eu
SRC="$(cd "$(dirname "$0")/.." && pwd)/crates/fffmpeg/src/blocks.rs"
TARGET="$(uname -m | sed s/arm64/aarch64/)-apple-darwin"
D="$(mktemp -d)"; trap 'rm -r "$D"' EXIT
mkdir "$D/src"
printf '[package]\nname = "blocks"\nversion = "0.0.0"\nedition = "2021"\n[workspace]\n' > "$D/Cargo.toml"
printf '#[path = "%s"]\npub mod blocks;\n' "$SRC" > "$D/src/lib.rs"
cd "$D"
for s in address thread; do
  echo "== $s sanitizer"
  # (the standard library is instrumented as well: its locks are what is looked at)
  RUSTFLAGS="-Zsanitizer=$s" cargo +nightly test -q --lib -Zbuild-std --target "$TARGET" --target-dir "$D/$s"
done
echo "== Miri"
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-permissive-provenance -Zmiri-many-seeds=0..${SEEDS:-8}" cargo +nightly miri test -q --lib --target-dir "$D/miri"
