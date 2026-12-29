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
  version "0.6.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.6.0/fffmpeg-0.6.0-aarch64-apple-darwin.tar.gz"
      sha256 "8990bbbe96cc21d81bd6524014ed67704b925cc0c9c83251599a50cda192067c"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.6.0/fffmpeg-0.6.0-x86_64-apple-darwin.tar.gz"
      sha256 "fb7cc800e35fbd1cdbaf38fe82f575a4fc9c53e9f18c1ab25977a0ef071dc931"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.6.0/fffmpeg-0.6.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "c8cfa34daa6d31c40b865fe2685e3c7aaf582338af3d4290b9aa93255362b0ee"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.6.0/fffmpeg-0.6.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "90a2d38206eebe0b1498b3323c439efc313e7d8abe1f3ee4760edf7aac080f98"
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
