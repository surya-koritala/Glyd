# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.46.2"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.2/glyd-v0.46.2-macos-arm64.tar.gz"
      sha256 "e66b50f8a4c26ea1b482d20941a7f06afa6ad692217a4de4f36381072ec4b5d4"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.46.2.tar.gz"
      sha256 "fef63021d328d11f577f16c5fffd3eee9c0e3b028bd23389f4dc8b2778802fe2"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.2/glyd-v0.46.2-linux-x86_64.tar.gz"
      sha256 "7483a1a0d220110a75b012e0671d2400cf036987abe1b4b022481be3f4a625f1"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.2/glyd-v0.46.2-linux-aarch64.tar.gz"
      sha256 "2ed4b53ccfdf5189555894f191ff705726586815fa44312c7d1d513cb3c93e31"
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
