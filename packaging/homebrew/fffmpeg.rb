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
  version "1.3.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.3.0/fffmpeg-1.3.0-aarch64-apple-darwin.tar.gz"
      sha256 "e5fa61411a272913a66fd415e634019a5102d9072c5ae09893eac02384dbfcdc"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.3.0/fffmpeg-1.3.0-x86_64-apple-darwin.tar.gz"
      sha256 "8bd9868a3a5d54c94fd6c811a6da5f45c0e30c5dd677004d8973dad4b37d4193"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.3.0/fffmpeg-1.3.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "89021206c49f5e132d6f95fbb2d89955bbf829e554fc498e473793527c396eb3"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v1.3.0/fffmpeg-1.3.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "3d0cb7a3ee54a9b3bc09a8c10d36d6caa39594e484607088d08cc0cc62d8cd65"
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
