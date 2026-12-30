# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.46.1"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.1/glyd-v0.46.1-macos-arm64.tar.gz"
      sha256 "f764be0d1eddba51302f0dd41b8d7cb0794b4d8fc8336a4093207063fd571f35"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.46.1.tar.gz"
      sha256 "e6c688d6c8cb1e1dc33e89f0ed998a0fe6a1c1393d74846f01719a5b07f26f00"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.1/glyd-v0.46.1-linux-x86_64.tar.gz"
      sha256 "0587158273775c0d6433d14d2329bcf064f80240d6c0722b4155dcf497d08164"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.46.1/glyd-v0.46.1-linux-aarch64.tar.gz"
      sha256 "5483136a3e5274179ab5b6dc78c553c33410f1169b08f64d39fd3a929880bc4c"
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
