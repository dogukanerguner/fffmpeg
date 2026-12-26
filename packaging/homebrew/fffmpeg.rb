# Homebrew formula for FFFmpeg: installs the prebuilt binaries of a GitHub release (the
# same archives install.sh downloads). Nothing is compiled; it installs in seconds.
# The prebuilt binaries have no SVT-AV1 and no libx264 encoder; the formula
# `fffmpeg-source` builds from source with SVT-AV1.
#
#   brew install dogukanerguner/fffmpeg/fffmpeg
#
# `version`, the URLs and the checksums are rewritten for each release by
# packaging/homebrew/fill.sh (run by .github/workflows/release.yml, which attaches the
# result to the GitHub release).
class Fffmpeg < Formula
  desc "Media toolkit written in Rust with an ffmpeg-compatible command-line"
  homepage "https://github.com/dogukanerguner/fffmpeg"
  version "0.2.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.2.0/fffmpeg-0.2.0-aarch64-apple-darwin.tar.gz"
      sha256 "c6c7cc2d0ae3c52167a9d8073a101d8ff8a9ef2627972dc0c67885e98653a152"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.2.0/fffmpeg-0.2.0-x86_64-apple-darwin.tar.gz"
      sha256 "33397f541695154002aa45ed2df490b833564ee213228c09efd90f168be71c86"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.2.0/fffmpeg-0.2.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "82898902aee5a91be57094631214b5de010e6df9a5731156dcd369fbcab48684"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.2.0/fffmpeg-0.2.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "8ce3f81dc97a11675eb8852beed7586d5728c0b91f407c2bc03c5a37ca59f368"
    end
  end

  conflicts_with "fffmpeg-source", because: "both install `fffmpeg` and `fffprobe`"

  def install
    bin.install "fffmpeg", "fffprobe"
    doc.install "README.md", "CHANGELOG.md", "THIRD-PARTY-LICENSES.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/fffmpeg -version")
    system bin/"fffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", "tone.flac"
    probe = "#{bin}/fffprobe -v error -show_entries stream=codec_name -of csv=p=0 tone.flac"
    assert_match "flac", shell_output(probe)
  end
end
