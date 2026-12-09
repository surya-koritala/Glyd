# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.38.2"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.38.2/glyd-v0.38.2-macos-arm64.tar.gz"
      sha256 "366df6e4a26ab109657d36193dafc2c200d2b4dc016e1ba43a5fe77523207300"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.38.2.tar.gz"
      sha256 "9b0964e12990a03109f4a8407aa114f85c95c53eab27d608a956281b61c717ff"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.38.2/glyd-v0.38.2-linux-x86_64.tar.gz"
      sha256 "c9bb1221b5af9b9b0070eb69c585ba5b35be3080e8fbad804d4c57566a2c4c44"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.38.2/glyd-v0.38.2-linux-aarch64.tar.gz"
      sha256 "55eff1cf2e503cf507d6170f6d8dd9f9de09bf3415a30b8b8f80155a75fb78d4"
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
