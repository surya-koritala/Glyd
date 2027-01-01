# Homebrew formula: `brew install surya-koritala/glyd/glyd` (the tap
# github.com/surya-koritala/homebrew-glyd carries a copy of this file).
# Apple silicon and Linux (x86_64, arm64) install the release's prebuilt
# binaries in seconds; an Intel Mac and --HEAD build from source with cargo.
# Each release: cargo xtask bump-formula X.Y.Z, then copy this file to the tap.
class Glyd < Formula
  desc "Compression for object storage: record mode, packs, a cross-object store"
  homepage "https://getglyd.com"
  version "0.50.0"
  # Apache-2.0 from the release after v0.32.1 (v0.29.0 to v0.32.1: BUSL-1.1; v0.28.0 and earlier: glyd BSD-3-Clause or GPL-2.0, glyd-store BUSL-1.1).
  license "Apache-2.0"

  head do
    url "https://github.com/surya-koritala/Glyd.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.50.0/glyd-v0.50.0-macos-arm64.tar.gz"
      sha256 "9b64723f93dcf3800e84619fb348737d02581fa03395f1c9ccad1d06719a1e3e"
    end
    on_intel do
      url "https://github.com/surya-koritala/Glyd/archive/refs/tags/v0.50.0.tar.gz"
      sha256 "6f5cae6529e5f7f10777d1852a1adf060d41badd99943d52bb8f0a3377c611e8"
      depends_on "rust" => :build
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.50.0/glyd-v0.50.0-linux-x86_64.tar.gz"
      sha256 "4e2ceb7562b8b0c3851314447a72dd9ee461cd3ee839c282892e34e8fc928034"
    end
    on_arm do
      url "https://github.com/surya-koritala/Glyd/releases/download/v0.50.0/glyd-v0.50.0-linux-aarch64.tar.gz"
      sha256 "087ed23b21feff9815bdb45fac5379b091bb2911dff218cc61d9d6ba18f0eeeb"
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
