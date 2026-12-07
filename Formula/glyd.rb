# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.37.0"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.37.0/glyd-v0.37.0-macos-arm64.tar.gz"
      sha256 "ad559c7d7ed4b3cc75fd2b3fb5185313ecd5f7ed908a0a2a90887198d3bbd085"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.37.0.tar.gz"
      sha256 "90b6545a9c4c5e8dfbd0f5e04e6b6fcf9f8d01f8eab41589317049b293d8e01c"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.37.0/glyd-v0.37.0-linux-x86_64.tar.gz"
      sha256 "26346ae7eb0cd85766a5883c5cb8fc98f8820bab6a85119037a23181e3cf0181"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.37.0/glyd-v0.37.0-linux-aarch64.tar.gz"
      sha256 "87f4a33da521e6122f4c81040e9236c78b02d3c0b3d9fe1d97c3e1785283c165"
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
