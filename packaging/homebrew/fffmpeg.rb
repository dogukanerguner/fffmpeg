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
  version "1.0.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.0.0/fffmpeg-1.0.0-aarch64-apple-darwin.tar.gz"
      sha256 "263f7850d51b907ddc40e5988a86b360248c6f63ed9710f8ca44676d438f6c14"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.0.0/fffmpeg-1.0.0-x86_64-apple-darwin.tar.gz"
      sha256 "13acdaee329717eb12e4d6ee5ab2e1409cfb5cb47d4ef5b101515fbbb0c1a5df"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.0.0/fffmpeg-1.0.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "615daf827531d8681e83b919da076a492028141b6f91f343cf50ce9ad4288159"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.0.0/fffmpeg-1.0.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "d77a189c4ec8cdf3282897f85d8414e7d5d53ee40a27a8669545546cbe1d458b"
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
