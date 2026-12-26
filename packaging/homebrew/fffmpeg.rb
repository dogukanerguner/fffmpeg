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
  version "0.1.1"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.1.1/fffmpeg-0.1.1-aarch64-apple-darwin.tar.gz"
      sha256 "65d2ba9f1769acf6ac9aee952ead55cd0ef7c3a7641f1bd406efb84a2ac4068b"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.1.1/fffmpeg-0.1.1-x86_64-apple-darwin.tar.gz"
      sha256 "eae7a206a7ed8eaaf36e3a8f092512b209e5aa78a1e12c24c46f2c31b02d1f0d"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.1.1/fffmpeg-0.1.1-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "58140c7cb37ca76b921aba6a10b09ea5c93fdf3b161dc558ae81a989b698fad3"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.1.1/fffmpeg-0.1.1-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "ee12e5b64a3f4f1cf92006e0a95a9ee0f09ee7c5cfdbf4ad4a02e6241fb17330"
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
