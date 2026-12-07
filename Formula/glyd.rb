# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.36.2"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.36.2/glyd-v0.36.2-macos-arm64.tar.gz"
      sha256 "68e3ecc06d83b7ba4856fa4e3f2feb791e77b220ae6259f132c44cc5a144113e"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.36.2.tar.gz"
      sha256 "b70e98422a22f7aed663bb6f96dccc467bc361c3a92ae00e4023ea6ce57b49c4"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.36.2/glyd-v0.36.2-linux-x86_64.tar.gz"
      sha256 "6e3c5be4a6e8a2e86116bda764e2fa55f390eff7181f60581dd2f3aed8341a43"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.36.2/glyd-v0.36.2-linux-aarch64.tar.gz"
      sha256 "46be87c4449c3aed8181af5d546e1cd707b55ea886e9da83dd64d951820ce302"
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
