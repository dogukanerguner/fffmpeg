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
  version "1.5.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.5.0/fffmpeg-1.5.0-aarch64-apple-darwin.tar.gz"
      sha256 "2ca9d348891ce5ddac2f3d1d1e09804d8fbdd3218ba1ccbff12a28bb2a7766f3"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.5.0/fffmpeg-1.5.0-x86_64-apple-darwin.tar.gz"
      sha256 "8237c61f94814b76908cc7d769b4854d2349a78a18271238196c5175e4147e7d"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.5.0/fffmpeg-1.5.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "0c6dfd913b76260b2a2a017b0ea9395e48faffa252b7bedeb0843978dce82aed"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.5.0/fffmpeg-1.5.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "0571d0b5c95f5597aca0ac0cfd5731483acf33ca2c5512eef2051baece45b88a"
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
