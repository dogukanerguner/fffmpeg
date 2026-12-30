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
  version "0.7.1"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.1/fffmpeg-0.7.1-aarch64-apple-darwin.tar.gz"
      sha256 "d535a20994bfe3e5fc4b5ed983eaa321e2d330c6ec8854b5cd1e72c166320821"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.1/fffmpeg-0.7.1-x86_64-apple-darwin.tar.gz"
      sha256 "33bdf6910a31b1b695478bd7c5ede3f1e292efa945c2d969410336780b2ce1e4"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.1/fffmpeg-0.7.1-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "d9a69485afc5bdcf9cb8ddaa7ffa7405108612f5e13b6ccf882f939999bb9267"
    end
    on_intel do
      url "https://github.com/dogukanerguner/fffmpeg/releases/download/v0.7.1/fffmpeg-0.7.1-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "85bc8f9a9e01e2416a670383e09407c7512cb283e31e09a85739d2fc8a296d5c"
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
