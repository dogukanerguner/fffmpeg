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
  version "0.7.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.0/fffmpeg-0.7.0-aarch64-apple-darwin.tar.gz"
      sha256 "bcaae53a0888ef31f7164a3955e56c1f34a8ca553a8072bb45dcedc8756fd405"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.0/fffmpeg-0.7.0-x86_64-apple-darwin.tar.gz"
      sha256 "73c33fbcd7b411074bbbfcee1875bc172183b3603588685cf6b8387d6be2f68d"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.0/fffmpeg-0.7.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "de88fbdd8186ec294250b49f98f1b81b6f9c11ccb104cac3401290fafac79f0d"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.0/fffmpeg-0.7.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "004494adebe5d6458cb9a520a4c4e8c18bd4f927508491026305bd7dbe7a3c21"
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
