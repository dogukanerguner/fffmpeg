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
  version "0.5.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.0/fffmpeg-0.5.0-aarch64-apple-darwin.tar.gz"
      sha256 "24e714a748312e33c61f53cf39dfe1da6d573897a9643199030f0b667e2c9e79"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.0/fffmpeg-0.5.0-x86_64-apple-darwin.tar.gz"
      sha256 "84c852133e51a4948477e2058af28d7f9f75387254b5deea1283e9713e276642"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.0/fffmpeg-0.5.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "eb93ed17cc4c1d901f5c0e5445cce7c9b457689c6a88b1c15ee821c13ab27757"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.5.0/fffmpeg-0.5.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "bd92ecdcf6f50bf3d0c20a44185ef2ec24a4d18a50eef9186a1349af3707dbed"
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
