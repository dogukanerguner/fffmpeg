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
  version "0.5.1"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.1/fffmpeg-0.5.1-aarch64-apple-darwin.tar.gz"
      sha256 "1a67687a40c3fcb735a6b4686f8791ba67c93a9b16ccbf92994982a999bc9c79"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.1/fffmpeg-0.5.1-x86_64-apple-darwin.tar.gz"
      sha256 "f8fd180af7ec457a785d27b69ac657fcd02429fdc82f14c77f4fce9fd65a3f88"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.1/fffmpeg-0.5.1-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "66927ba7ff5c2ac329dbbb5b1cba78352de6011531f456df9eefc1f64419a894"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.1/fffmpeg-0.5.1-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "9a80da54289a1e3aa713cd47de5a0ce8c5c11c2346f995d43592d442296b5901"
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
