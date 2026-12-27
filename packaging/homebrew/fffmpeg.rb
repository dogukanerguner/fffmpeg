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
  version "0.4.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.4.0/fffmpeg-0.4.0-aarch64-apple-darwin.tar.gz"
      sha256 "7b440615fd4ce50b033388e5ee2fe32c900ec2553a5f4e556e41007476545e6a"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.4.0/fffmpeg-0.4.0-x86_64-apple-darwin.tar.gz"
      sha256 "3013bc37dd4ac4d5982c55386d44193e759bcf0b3b9cd941642e79bb744dfc24"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.4.0/fffmpeg-0.4.0-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "ec8f494f8a606091923bd4e441bcf924f4b9bc5da7bb9e18a9bd4a79e8a48d54"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.4.0/fffmpeg-0.4.0-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "6ea39f4c7f07ee13b94d2d7754ec8785a09c854bad24a18146f500d66474f477"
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
