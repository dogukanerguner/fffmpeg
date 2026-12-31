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
  version "1.2.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.2.0/fffmpeg-1.2.0-aarch64-apple-darwin.tar.gz"
      sha256 "b6a4f2780b5c86541373831b4153355dd505745361cc792d2c397d1cbdc6a63c"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.2.0/fffmpeg-1.2.0-x86_64-apple-darwin.tar.gz"
      sha256 "8dcebd771aadced1b5ac8a6b8d12f1388c4bbefb87d6cae96c5f9408d1625a84"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.2.0/fffmpeg-1.2.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "99d89a5d9cc851f4866c8a7c7275541bfb5bd9aa1f145cf7c4d3745be107a590"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.2.0/fffmpeg-1.2.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "5629010db954da25a2c949c8e9d0ad34d7ea2af13cbdbedf5fd5195ed0e0caf2"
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
