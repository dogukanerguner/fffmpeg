#!/bin/sh
# Writes the package-manager manifests of a release, with version, URLs and checksums
# filled in from the release's SHA256SUMS:
#
#   OUTDIR/homebrew/fffmpeg.rb, fffmpeg-source.rb   Homebrew formulas (packaging/homebrew/fill.sh)
#   OUTDIR/scoop/fffmpeg.json                       Scoop manifest
#   OUTDIR/winget/dogukanerguner.FFFmpeg*.yaml      winget manifest (three files)
#
#   usage: release-manifests.sh VERSION SHA256SUMS OUTDIR [SOURCE_URL]
#
# VERSION has no leading v. SOURCE_URL is passed to fill.sh (default: the tag's tarball).
# A manifest whose archives SHA256SUMS does not list (a dry run of some targets) is
# skipped with a note.
#
# The release workflow runs this and attaches the results to the release; the copies in
# the repository (packaging/homebrew, bucket/fffmpeg.json, packaging/winget) are the
# ones of the latest release, written by:
#   packaging/release-manifests.sh 0.1.1 SHA256SUMS out && packaging/release-manifests.sh --install out
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)

# --install DIR: copy generated manifests over the copies kept in the repository.
if [ "${1:-}" = --install ]; then
  src=${2:?usage: release-manifests.sh --install OUTDIR}
  root=$(cd "$HERE/.." && pwd)
  if [ -d "$src/homebrew" ]; then cp "$src"/homebrew/*.rb "$root/packaging/homebrew/"; fi
  if [ -d "$src/scoop" ]; then mkdir -p "$root/bucket" && cp "$src/scoop/fffmpeg.json" "$root/bucket/"; fi
  if [ -d "$src/winget" ]; then
    mkdir -p "$root/packaging/winget"
    rm -f "$root"/packaging/winget/*.yaml
    cp "$src"/winget/*.yaml "$root/packaging/winget/"
  fi
  exit 0
fi

[ $# -ge 3 ] || { echo "usage: $0 VERSION SHA256SUMS OUTDIR [SOURCE_URL]" >&2; exit 2; }
VERSION=$1
SUMS=$2
OUT=$3
SOURCE_URL=${4:-}
REPO=${REPO:-dogukanerguner/fffmpeg}
mkdir -p "$OUT"

sum_of() { awk -v f="$1" '{ n = $2; sub(/^\*/, "", n); if (n == f) { print $1; exit } }' "$SUMS"; }

# --- Homebrew -------------------------------------------------------------------
missing=
for t in aarch64-apple-darwin x86_64-apple-darwin aarch64-unknown-linux-gnu x86_64-unknown-linux-gnu; do
  [ -n "$(sum_of "fffmpeg-$VERSION-$t.tar.gz")" ] || missing="$missing $t"
done
if [ -z "$missing" ]; then
  # shellcheck disable=SC2086  # SOURCE_URL is one word or empty
  REPO="$REPO" sh "$HERE/homebrew/fill.sh" "$VERSION" "$SUMS" "$OUT/homebrew" $SOURCE_URL
else
  echo "note: no Homebrew formulas (SHA256SUMS lacks:$missing)"
fi

# --- Scoop and winget -----------------------------------------------------------
zip="fffmpeg-$VERSION-x86_64-pc-windows-msvc.zip"
zip_sha=$(sum_of "$zip")
if [ -z "$zip_sha" ]; then
  echo "note: no Scoop / winget manifests (SHA256SUMS lacks $zip)"
  exit 0
fi
url="https://github.com/$REPO/releases/download/v$VERSION/$zip"
dir="fffmpeg-$VERSION-x86_64-pc-windows-msvc"

mkdir -p "$OUT/scoop" "$OUT/winget"
# The x64 build is also what Windows on ARM gets (it runs under emulation; there is no
# native ARM64 build). Scoop needs the architecture spelled out for that.
cat > "$OUT/scoop/fffmpeg.json" <<JSON
{
    "version": "$VERSION",
    "description": "Media toolkit written in Rust with an ffmpeg-compatible command line (fffmpeg, fffprobe)",
    "homepage": "https://github.com/$REPO",
    "license": "MIT|Apache-2.0",
    "notes": "Prebuilt binaries: AV1 is encoded by rav1e and H.264 by OpenH264 (no SVT-AV1, no libx264).",
    "architecture": {
        "64bit": {
            "url": "$url",
            "hash": "$zip_sha",
            "extract_dir": "$dir"
        },
        "arm64": {
            "url": "$url",
            "hash": "$zip_sha",
            "extract_dir": "$dir"
        }
    },
    "bin": [
        "fffmpeg.exe",
        "fffprobe.exe"
    ],
    "checkver": {
        "github": "https://github.com/$REPO"
    },
    "autoupdate": {
        "architecture": {
            "64bit": {
                "url": "https://github.com/$REPO/releases/download/v\$version/fffmpeg-\$version-x86_64-pc-windows-msvc.zip",
                "extract_dir": "fffmpeg-\$version-x86_64-pc-windows-msvc"
            },
            "arm64": {
                "url": "https://github.com/$REPO/releases/download/v\$version/fffmpeg-\$version-x86_64-pc-windows-msvc.zip",
                "extract_dir": "fffmpeg-\$version-x86_64-pc-windows-msvc"
            }
        },
        "hash": {
            "url": "\$baseurl/SHA256SUMS"
        }
    }
}
JSON

id=dogukanerguner.FFFmpeg
upper_sha=$(printf '%s' "$zip_sha" | tr 'a-f' 'A-F')
cat > "$OUT/winget/$id.yaml" <<YAML
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json
PackageIdentifier: $id
PackageVersion: $VERSION
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.6.0
YAML
cat > "$OUT/winget/$id.installer.yaml" <<YAML
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json
PackageIdentifier: $id
PackageVersion: $VERSION
InstallerType: zip
NestedInstallerType: portable
NestedInstallerFiles:
- RelativeFilePath: $dir\\fffmpeg.exe
  PortableCommandAlias: fffmpeg
- RelativeFilePath: $dir\\fffprobe.exe
  PortableCommandAlias: fffprobe
Installers:
- Architecture: x64
  InstallerUrl: $url
  InstallerSha256: $upper_sha
ManifestType: installer
ManifestVersion: 1.6.0
YAML
cat > "$OUT/winget/$id.locale.en-US.yaml" <<YAML
# yaml-language-server: \$schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json
PackageIdentifier: $id
PackageVersion: $VERSION
PackageLocale: en-US
Publisher: FFFmpeg project
PublisherUrl: https://github.com/$REPO
PublisherSupportUrl: https://github.com/$REPO/issues
PackageName: FFFmpeg
PackageUrl: https://github.com/$REPO
License: MIT OR Apache-2.0
LicenseUrl: https://github.com/$REPO/blob/v$VERSION/LICENSE-MIT
ShortDescription: Media toolkit written in Rust with an ffmpeg-compatible command line
Description: |-
  fffmpeg converts, filters and streams audio and video; fffprobe inspects media files.
  Prebuilt binaries: AV1 is encoded by rav1e and H.264 by OpenH264 (no SVT-AV1, no libx264).
Moniker: fffmpeg
Tags:
- audio
- ffmpeg
- media
- transcoding
- video
ReleaseNotesUrl: https://github.com/$REPO/releases/tag/v$VERSION
ManifestType: defaultLocale
ManifestVersion: 1.6.0
YAML
echo "wrote $OUT/scoop/fffmpeg.json and $OUT/winget/$id*.yaml for $VERSION"
