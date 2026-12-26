# Homebrew formula for FFFmpeg, built from source with SVT-AV1 linked in (the prebuilt
# binaries, formula `fffmpeg`, leave SVT-AV1 out and install in seconds).
#
#   brew install dogukanerguner/fffmpeg/fffmpeg-source
#
# `url` and `sha256` are rewritten for each release by packaging/homebrew/fill.sh (run
# by .github/workflows/release.yml, which attaches the result to the GitHub release).
class FffmpegSource < Formula
  desc "Media toolkit with an ffmpeg-compatible command-line (source build)"
  homepage "https://github.com/dogukanerguner/fffmpeg"
  url "https://github.com/dogukanerguner/fffmpeg/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "4b3e400f33af76c67cba364e6d7db26f0b32c0f474909b9c82b6f0236d30bfdd"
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

  conflicts_with "fffmpeg", because: "both install `fffmpeg` and `fffprobe`"

  def install
    # libx264 is GPL: never link it into a build that is distributed as MIT / Apache-2.0,
    # whatever happens to be installed on the build machine.
    ENV["FFFMPEG_NO_X264"] = "1"
    system "cargo", "install", *std_cargo_args(path: "crates/fffmpeg")
    doc.install "README.md", "CHANGELOG.md", "THIRD-PARTY-LICENSES.md"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/fffmpeg -version")
    system bin/"fffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", "tone.flac"
    probe = "#{bin}/fffprobe -v error -show_entries stream=codec_name -of csv=p=0 tone.flac"
    assert_match "flac", shell_output(probe)
    assert_match "libsvtav1", shell_output("#{bin}/fffmpeg -hide_banner -encoders")
  end
end
