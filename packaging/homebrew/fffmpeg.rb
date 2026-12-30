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
  version "0.8.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.8.0/fffmpeg-0.8.0-aarch64-apple-darwin.tar.gz"
      sha256 "5c193d93f6ac8ad4ea4801640f80f79568539066dfb95c0a93c49fdcf0d035c1"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.8.0/fffmpeg-0.8.0-x86_64-apple-darwin.tar.gz"
      sha256 "30b8feafd61fb7d72aefd3a4d5d186753d6cc12a9a55f69a4cae908a92bfd549"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.8.0/fffmpeg-0.8.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "e091f2f8a6f74dd5c68ee3d4882acad5411eab84e04d9cfc0bdf15f2d0ba9c1f"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.8.0/fffmpeg-0.8.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "bfe862aee2918e572932ce2d1e3053d21cc4bc97a5d95a0d4a39e145d351bd96"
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
