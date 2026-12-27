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
  version "0.3.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.3.0/fffmpeg-0.3.0-aarch64-apple-darwin.tar.gz"
      sha256 "fbc6dde3f21cff6d0ae77c44a4648d69f6b06b92f50c2ae3fd08596871cd7838"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.3.0/fffmpeg-0.3.0-x86_64-apple-darwin.tar.gz"
      sha256 "3a2aee9f7093cdc2bb2f952969acdcf17d932a26b795f7659706030c237e2c21"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.3.0/fffmpeg-0.3.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "fb15e6deecf88fabaec273af3c3b118db5aaa94e4734f9bd05e87c3044b4d6c0"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.3.0/fffmpeg-0.3.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "3219a06d6077dc345635dfa54b8913dd7c52ad3d92067fa2d3946ee256fbff11"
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
