# Homebrew formula for FFFmpeg: builds from the tagged source, with SVT-AV1 linked in
# (the prebuilt release binaries leave SVT-AV1 out).
#
# `url` and `sha256` below are placeholders. The release workflow
# (.github/workflows/release.yml) writes a copy of this file with both filled in for
# the tag being released and attaches it to the GitHub release as `fffmpeg.rb`.
# Publishing is a manual step: copy that file to `Formula/fffmpeg.rb` in a tap
# repository named `homebrew-fffmpeg`; users then run
#
#   brew install dogukanerguner/fffmpeg/fffmpeg
#
# To fill the placeholders by hand:
#   curl -fsSL https://github.com/dogukanerguner/fffmpeg/archive/refs/tags/vX.Y.Z.tar.gz | shasum -a 256
class Fffmpeg < Formula
  desc "Media toolkit written in Rust with an ffmpeg-compatible command-line"
  homepage "https://github.com/dogukanerguner/fffmpeg"
  url "https://github.com/dogukanerguner/fffmpeg/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license any_of: ["MIT", "Apache-2.0"]
  head "https://github.com/dogukanerguner/fffmpeg.git", branch: "main"

  depends_on "pkgconf" => :build
  depends_on "rust" => :build
  # The AV1 encoder bridge links libSvtAv1Enc 4.x; with another major version the build
  # still succeeds and AV1 is encoded by rav1e.
  depends_on "svt-av1"

  on_intel do
    # OpenH264's x86 assembly
    depends_on "nasm" => :build
  end

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/fffmpeg")
    doc.install "README.md", "CHANGELOG.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/fffmpeg -version")
    system bin/"fffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", "tone.flac"
    probe = "#{bin}/fffprobe -v error -show_entries stream=codec_name -of csv=p=0 tone.flac"
    assert_match "flac", shell_output(probe)
  end
end
