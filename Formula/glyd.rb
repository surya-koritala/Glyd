# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.35.1"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.35.1/glyd-v0.35.1-macos-arm64.tar.gz"
      sha256 "0a2e622b4bbf5db8b7b3924a984d4b3b8d1f0dfe2d1aece8d70c66b143e5d620"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.35.1.tar.gz"
      sha256 "9b28322cb7a3683ebad5b7e6c4fcdcd838074f959fb9093aeaa0e56c422aa508"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.35.1/glyd-v0.35.1-linux-x86_64.tar.gz"
      sha256 "022d05fc4eb6118a271b3656e4f34676ea04d1a35778ce2d0243778f1f79b9dc"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.35.1/glyd-v0.35.1-linux-aarch64.tar.gz"
      sha256 "f58df44a8dbe677ab4eb6d1a88275ebc99d87438964472d09a667cfaf9b77a92"
    end
  end

  def install
    if File.exist?("Cargo.toml")
      system "cargo", "install", *std_cargo_args
      system "cargo", "install", *std_cargo_args(path: "glyd-store")
      include.install "include/glyd.h"
    else
      bin.install "glyd", "glyd-store"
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
