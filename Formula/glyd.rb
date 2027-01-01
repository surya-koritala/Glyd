# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.49.0"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.49.0/glyd-v0.49.0-macos-arm64.tar.gz"
      sha256 "f668eb85cc0801246ee68716f5a8eafa612489f51ef4d6bfa57ea831a2bff3b8"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.49.0.tar.gz"
      sha256 "5946b81fe3a59d3af9a7a94dc8939f723b2615d3528ecb309850edad3c76db79"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.49.0/glyd-v0.49.0-linux-x86_64.tar.gz"
      sha256 "f850139ce7411112f8578dc38277b8a5ff74f0a11b0ac14b8417e205fc18aecf"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.49.0/glyd-v0.49.0-linux-aarch64.tar.gz"
      sha256 "c62085f509df5251e61c39056f62249c4057fe49aa07ba3dfe2f03abc930e946"
    end
  end

  def install
    if File.exist?("Cargo.toml")
      system "cargo", "install", *std_cargo_args
      system "cargo", "install", *std_cargo_args(path: "glyd-store")
      include.install "include/glyd.h"
    else
      bin.install "glyd", "glyd-store"
      bin.install "glyd-tray" if File.exist?("glyd-tray")
      include.install "glyd.h"
    end
  end

  test do
    (testpath/"a.txt").write("hello hello hello hello glyd\n" * 100)
    system bin/"glyd", "--max", testpath/"a.txt", "-o", testpath/"a.glyd"
    system bin/"glyd", "-d", testpath/"a.glyd", "-o", testpath/"b.txt"
    assert_equal (testpath/"a.txt").read, (testpath/"b.txt").read
  end
end
