#!/bin/sh
# FFFmpeg installer for macOS and Linux.
#
#   curl -fsSL --retry 3 https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh
#
# Downloads the prebuilt fffmpeg and fffprobe binaries of a GitHub release, verifies
# their SHA-256 checksum and copies them into a directory of the current user. It never
# calls sudo and writes nothing outside the install directory.
#
# Environment:
#   FFFMPEG_VERSION      release to install, e.g. v0.1.0 or 0.1.0 (default: the latest release)
#   FFFMPEG_INSTALL_DIR  where the binaries go (default: ~/.local/bin)
#   FFFMPEG_LIBC         Linux only: gnu or musl. Default: the glibc build when the system has
#                        glibc 2.28 or newer, else the static musl build (Alpine, old distributions).
#   FFFMPEG_BASE_URL     release base URL (default: https://github.com/dogukanerguner/fffmpeg/releases);
#                        for mirrors and tests. Layout: <base>/latest redirects to <base>/tag/<tag>,
#                        files live at <base>/download/<tag>/<file>.
set -eu

REPO="dogukanerguner/fffmpeg"

say() { printf '%s\n' "$*"; }
err() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# fetch URL FILE
fetch() {
  if have curl; then
    curl -fsSL --retry 3 -o "$2" "$1"
  elif have wget; then
    wget -q -O "$2" "$1"
  else
    err "curl or wget is required"
  fi
}

# final_url URL -> the URL after following redirects
final_url() {
  if have curl; then
    curl -fsSL --retry 3 -o /dev/null -w '%{url_effective}' "$1"
  elif have wget; then
    # The last Location header of the redirect chain. BusyBox wget has no -S for
    # this; it fails here and the caller asks for FFFMPEG_VERSION.
    wget -q -S -O /dev/null "$1" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tr -d '\r' | tail -n 1
  else
    err "curl or wget is required"
  fi
}

# sha256_of FILE -> lowercase hex digest
sha256_of() {
  if have sha256sum; then
    sha256sum "$1" | cut -d ' ' -f 1
  elif have shasum; then
    shasum -a 256 "$1" | cut -d ' ' -f 1
  elif have openssl; then
    openssl dgst -sha256 -r "$1" | cut -d ' ' -f 1
  else
    err "sha256sum, shasum or openssl is required to verify the download"
  fi
}

detect_target() {
  os=$(uname -s)
  arch=$(uname -m)
  case "$arch" in
    x86_64 | amd64) arch=x86_64 ;;
    aarch64 | arm64) arch=aarch64 ;;
    *) err "no prebuilt binary for CPU architecture '$arch'; build from source: cargo install --git https://github.com/$REPO fffmpeg" ;;
  esac
  case "$os" in
    Darwin)
      # A shell running under Rosetta 2 reports x86_64 on Apple Silicon.
      if [ "$arch" = x86_64 ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" = 1 ]; then
        arch=aarch64
      fi
      target="$arch-apple-darwin"
      ;;
    Linux)
      if [ "$(uname -o 2>/dev/null || true)" = Android ]; then
        err "Android is not supported by the prebuilt binaries"
      fi
      detect_libc
      target="$arch-unknown-linux-$libc"
      ;;
    MINGW* | MSYS* | CYGWIN*)
      err "on Windows use PowerShell:  irm https://raw.githubusercontent.com/$REPO/main/install.ps1 | iex"
      ;;
    *) err "no prebuilt binary for operating system '$os'; build from source: cargo install --git https://github.com/$REPO fffmpeg" ;;
  esac
}

# Linux: sets libc to gnu or musl, and libc_note to the reason when it is musl.
# The glibc build needs glibc 2.28 or newer. The musl build is linked statically and
# runs on any Linux system, whatever its C library; it is taken where the glibc build
# cannot run.
detect_libc() {
  libc_note=
  libc_forced=
  case "${FFFMPEG_LIBC:-}" in
    gnu | musl) libc=$FFFMPEG_LIBC; libc_forced=1; return 0 ;;
    "") ;;
    *) err "FFFMPEG_LIBC must be gnu or musl" ;;
  esac
  libc=gnu
  ver=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed 's/^[^0-9]*//' || true)
  if [ -z "$ver" ]; then
    # No getconf (or not glibc's): ask ldd. glibc: "ldd (GNU libc) 2.31"; musl says "musl libc".
    lddout=$(ldd --version 2>&1 || true)
    if printf '%s\n' "$lddout" | grep -qi musl; then
      libc=musl
      libc_note="this system uses musl libc"
      return 0
    fi
    ver=$(printf '%s\n' "$lddout" | sed -n '1s/^.* \([0-9][0-9]*\.[0-9][0-9.]*\)$/\1/p')
  fi
  if [ -z "$ver" ]; then
    for f in /lib/ld-musl-*; do
      if [ -e "$f" ]; then
        libc=musl
        libc_note="this system uses musl libc"
        return 0
      fi
    done
    # Unknown C library: try the glibc build; main falls back to the static one if it
    # does not start.
    return 0
  fi
  major=${ver%%.*}
  minor=${ver#*.}
  minor=${minor%%.*}
  case "$major$minor" in *[!0-9]* | "") return 0 ;; esac
  if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "$minor" -lt 28 ]; }; then
    libc=musl
    libc_note="glibc $ver is older than 2.28, which the glibc build needs"
  fi
}

not_starting() {
  err "installed to $dir, but $dir/fffmpeg does not start on this system; please report it at https://github.com/$REPO/issues"
}

# Downloads, verifies and installs the build for $target. Returns 1 when everything
# went well except that the installed fffmpeg does not start; exits on any other error.
install_build() {
  name="fffmpeg-$version-$target"
  asset="$name.tar.gz"

  say "Downloading $asset ($tag)"
  if ! fetch "$base/download/$tag/$asset" "$tmp/$asset"; then
    case "$target" in
      *-linux-musl)
        err "download failed: $base/download/$tag/$asset
${libc_note:-the static (musl) build was asked for}, and release $tag may not have a static (musl) build (0.1.1 and older have none).
The glibc build needs glibc 2.28 or newer. Or build from source: cargo install --git https://github.com/$REPO fffmpeg"
        ;;
    esac
    err "download failed: $base/download/$tag/$asset"
  fi
  fetch "$base/download/$tag/SHA256SUMS" "$tmp/SHA256SUMS" \
    || err "download failed: $base/download/$tag/SHA256SUMS"

  want=$(awk -v f="$asset" '{ n = $2; sub(/^\*/, "", n); if (n == f) { print $1; exit } }' "$tmp/SHA256SUMS")
  [ -n "$want" ] || err "SHA256SUMS has no entry for $asset"
  got=$(sha256_of "$tmp/$asset")
  if [ "$got" != "$want" ]; then
    err "checksum mismatch for $asset (expected $want, got $got); nothing was installed"
  fi
  say "Checksum verified (sha256 $got)"

  rm -rf "$tmp/x"
  mkdir "$tmp/x"
  tar -xzf "$tmp/$asset" -C "$tmp/x"
  for bin in fffmpeg fffprobe; do
    [ -f "$tmp/x/$name/$bin" ] || err "the archive does not contain $name/$bin"
  done

  mkdir -p "$dir" || err "cannot create $dir (set FFFMPEG_INSTALL_DIR to a directory you can write to)"
  for bin in fffmpeg fffprobe; do
    # Copy next to the destination and rename: a running fffmpeg is never half replaced.
    cp "$tmp/x/$name/$bin" "$dir/.$bin.new.$$" \
      || err "cannot write to $dir (set FFFMPEG_INSTALL_DIR to a directory you can write to)"
    chmod 755 "$dir/.$bin.new.$$"
    mv -f "$dir/.$bin.new.$$" "$dir/$bin"
  done

  "$dir/fffmpeg" -version >/dev/null 2>&1
}

main() {
  base=${FFFMPEG_BASE_URL:-https://github.com/$REPO/releases}
  base=${base%/}
  dir=${FFFMPEG_INSTALL_DIR:-}
  if [ -z "$dir" ]; then
    [ -n "${HOME:-}" ] || err "HOME is not set; set FFFMPEG_INSTALL_DIR"
    dir="$HOME/.local/bin"
  fi

  have tar || err "tar is required"
  detect_target

  tag=${FFFMPEG_VERSION:-}
  if [ -z "$tag" ]; then
    url=$(final_url "$base/latest") || err "could not look up the latest release at $base/latest"
    case "$url" in
      */tag/*) tag=${url##*/tag/} ;;
      *) err "no published release found at $base (set FFFMPEG_VERSION to install a specific one)" ;;
    esac
  fi
  case "$tag" in v*) ;; *) tag="v$tag" ;; esac
  case "$tag" in
    *[!A-Za-z0-9._+-]*) err "unexpected release name '$tag'" ;;
  esac
  version=${tag#v}

  tmp=$(mktemp -d 2>/dev/null || mktemp -d -t fffmpeg-install)
  # shellcheck disable=SC2064  # expand $tmp now: it is a local of this function
  trap "rm -rf '$tmp'" EXIT
  trap 'exit 1' INT TERM HUP

  [ -z "${libc_note:-}" ] || say "Note: $libc_note; installing the static (musl) build."
  if ! install_build; then
    # Linux with a C library the detection could not place: the static build runs anywhere.
    if [ "$target" = "$arch-unknown-linux-gnu" ] && [ -z "${libc_forced:-}" ]; then
      say "The glibc build does not start on this system; installing the static (musl) build instead."
      libc_note="the glibc build does not start on this system"
      target="$arch-unknown-linux-musl"
      install_build || not_starting
    else
      not_starting
    fi
  fi
  say "Installed fffmpeg and fffprobe $version to $dir"

  case ":${PATH:-}:" in
    *":$dir:"*) ;;
    *)
      say ""
      say "$dir is not on your PATH. Add it, for example:"
      case "${SHELL:-}" in
        */zsh) say "  echo 'export PATH=\"$dir:\$PATH\"' >> ~/.zshrc && exec zsh" ;;
        */fish) say "  fish_add_path $dir" ;;
        */bash) say "  echo 'export PATH=\"$dir:\$PATH\"' >> ~/.bashrc && exec bash" ;;
        *) say "  export PATH=\"$dir:\$PATH\"    # put this line in your shell's start-up file" ;;
      esac
      ;;
  esac
}

# Everything runs from main, called on the last line: a download that was cut off
# cannot execute half of the script.
main "$@"
