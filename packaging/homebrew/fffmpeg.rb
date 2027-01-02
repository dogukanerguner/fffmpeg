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
  version "1.6.1"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.1/fffmpeg-1.6.1-aarch64-apple-darwin.tar.gz"
      sha256 "986cfd995da4d0a93c1e96534a345131204ec642a8161c431f70ac0fe1539a65"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.1/fffmpeg-1.6.1-x86_64-apple-darwin.tar.gz"
      sha256 "1095aed23f5824b7d0a5672fa690546b212184c6d95275999d73af8316009191"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.1/fffmpeg-1.6.1-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "54613a0ea2b5cbefbe45b16017387d697ca677687553e4ab865460e95f6243d2"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.1/fffmpeg-1.6.1-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "d22d19d378ba740d59c90de80789d34f176784e3e1fec155c642b4793217607a"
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
