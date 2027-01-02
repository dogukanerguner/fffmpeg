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
  version "1.6.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.0/fffmpeg-1.6.0-aarch64-apple-darwin.tar.gz"
      sha256 "e6474ab4a3bb0671afeb09adf166e0938917311033321dcc3d0861717639f609"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.0/fffmpeg-1.6.0-x86_64-apple-darwin.tar.gz"
      sha256 "4f8915e94039dcf9b30f10bcd3d5ea57baf71fd6baca505cc6357a000efd8917"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.0/fffmpeg-1.6.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "7eb1c844c4f673ce0287b6f546426fa41cd7578851d6fd4135f1522ffd20c5ba"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.6.0/fffmpeg-1.6.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "02f09d9c1c42558fa04e0b5c014dd3e7c4646061047f5e16e80c24c7ac2ecc02"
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
