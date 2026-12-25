#!/bin/sh
# FFFmpeg installer for macOS and Linux.
#
#   curl -fsSL https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh
#
# Downloads the prebuilt fffmpeg and fffprobe binaries of a GitHub release, verifies
# their SHA-256 checksum and copies them into a directory of the current user. It never
# calls sudo and writes nothing outside the install directory.
#
# Environment:
#   FFFMPEG_VERSION      release to install, e.g. v0.1.0 or 0.1.0 (default: the latest release)
#   FFFMPEG_INSTALL_DIR  where the binaries go (default: ~/.local/bin)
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
    curl -fsSL -o /dev/null -w '%{url_effective}' "$1"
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
      check_glibc
      target="$arch-unknown-linux-gnu"
      ;;
    MINGW* | MSYS* | CYGWIN*)
      err "on Windows use PowerShell:  irm https://raw.githubusercontent.com/$REPO/main/install.ps1 | iex"
      ;;
    *) err "no prebuilt binary for operating system '$os'; build from source: cargo install --git https://github.com/$REPO fffmpeg" ;;
  esac
}

# The Linux binaries are linked against glibc 2.28 or newer.
check_glibc() {
  for f in /lib/ld-musl-*; do
    if [ -e "$f" ] && ! have getconf; then
      err "this system uses musl libc; the prebuilt binaries need glibc. Build from source: cargo install --git https://github.com/$REPO fffmpeg"
    fi
  done
  ver=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed 's/^[^0-9]*//' || true)
  if [ -z "$ver" ]; then
    if ldd --version 2>&1 | grep -qi musl; then
      err "this system uses musl libc; the prebuilt binaries need glibc. Build from source: cargo install --git https://github.com/$REPO fffmpeg"
    fi
    # Unknown C library version: go on, the check after installation tells.
    return 0
  fi
  major=${ver%%.*}
  minor=${ver#*.}
  minor=${minor%%.*}
  case "$major$minor" in *[!0-9]*) return 0 ;; esac
  if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "$minor" -lt 28 ]; }; then
    err "glibc $ver is too old; the prebuilt binaries need glibc 2.28 or newer. Build from source: cargo install --git https://github.com/$REPO fffmpeg"
  fi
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
  name="fffmpeg-$version-$target"
  asset="$name.tar.gz"

  tmp=$(mktemp -d 2>/dev/null || mktemp -d -t fffmpeg-install)
  # shellcheck disable=SC2064  # expand $tmp now: it is a local of this function
  trap "rm -rf '$tmp'" EXIT
  trap 'exit 1' INT TERM HUP

  say "Downloading $asset ($tag)"
  fetch "$base/download/$tag/$asset" "$tmp/$asset" \
    || err "download failed: $base/download/$tag/$asset"
  fetch "$base/download/$tag/SHA256SUMS" "$tmp/SHA256SUMS" \
    || err "download failed: $base/download/$tag/SHA256SUMS"

  want=$(awk -v f="$asset" '{ n = $2; sub(/^\*/, "", n); if (n == f) { print $1; exit } }' "$tmp/SHA256SUMS")
  [ -n "$want" ] || err "SHA256SUMS has no entry for $asset"
  got=$(sha256_of "$tmp/$asset")
  if [ "$got" != "$want" ]; then
    err "checksum mismatch for $asset (expected $want, got $got); nothing was installed"
  fi
  say "Checksum verified (sha256 $got)"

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

  if ! "$dir/fffmpeg" -version >/dev/null 2>&1; then
    err "installed to $dir, but $dir/fffmpeg does not start on this system; please report it at https://github.com/$REPO/issues"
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
