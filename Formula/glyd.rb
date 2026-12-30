# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.45.1"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.45.1/glyd-v0.45.1-macos-arm64.tar.gz"
      sha256 "459e56682b8330aa21214cb6bf961f0c6363d2ac0b1276b72b730b571e0a909d"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.45.1.tar.gz"
      sha256 "b722c571e34f3e4f8f2edbc14efd578d6c35467de797d4903e693c47ff7b8e3b"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.45.1/glyd-v0.45.1-linux-x86_64.tar.gz"
      sha256 "be69835c7c38fcc50c7cd8a3f5f45b47552cd6b39b8b5960fabbca332dfbf21e"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.45.1/glyd-v0.45.1-linux-aarch64.tar.gz"
      sha256 "ca653fbb645082a693c3f43958a8edccbd687feda64425f5e59ee8408e872326"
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
