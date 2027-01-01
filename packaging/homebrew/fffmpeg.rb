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
  version "1.4.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.4.0/fffmpeg-1.4.0-aarch64-apple-darwin.tar.gz"
      sha256 "a767acd8cb26be69b1f8e3cd2fde61e4287b1dea99cad28f81d1b8c57c10c9ad"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.4.0/fffmpeg-1.4.0-x86_64-apple-darwin.tar.gz"
      sha256 "7b8ffb9e62af84ca04415ed2a98edcca1ec7cc94ff81980bc5ade4c3f79e6f1d"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.4.0/fffmpeg-1.4.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "b88b25a994fc57b175c75903aa7e2dfbc34ebe12f9fc67b2062a622e48e43aab"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.4.0/fffmpeg-1.4.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "ba24503d12da8e776819a9289d7d639e595f6ddfbc2afbaea2c3d1486c90ac22"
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
