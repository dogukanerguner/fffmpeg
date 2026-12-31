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
  version "1.1.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.1.0/fffmpeg-1.1.0-aarch64-apple-darwin.tar.gz"
      sha256 "b042dc22593380255f262774ee3dac213cbb785c6948ae6b824a824f776a6175"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.1.0/fffmpeg-1.1.0-x86_64-apple-darwin.tar.gz"
      sha256 "ee12157cf8f1cb7c7a565f2e2eef7b40727a70039c7f455dfb1cbf3b548f689e"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.1.0/fffmpeg-1.1.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "d92c42671c1f734a620323707ce8fb9a280a1961ae0a100e8d1905be18f4942c"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.1.0/fffmpeg-1.1.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "b3d147089bef026b15a9bc9283e3ed47b4770163bc1ec443a7ba83e596b6001b"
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
