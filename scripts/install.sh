#!/bin/sh
# Glyd's installer:  curl -LsSf https://getglyd.com/install.sh | sh
#
# On Linux with an NVIDIA GPU (x86_64 or aarch64) or an AMD one (x86_64) it installs Glyd: the compression program and Glyd's engine (Rust, no Python: `glyd run`, `serve`,
# `pull`, `fit` and the rest), from the release's tarballs, each checked against the sha256 the release lists and its signature; it sets up the
# background service and ends with what `glyd doctor` finds, in short, and the command to type next. On a Mac (Apple silicon) it installs the release's glyd for the Mac, checked the same way, whose
# engine (linked in) runs dense models on the Apple GPU (from 0.41.0) and the others on the CPU backend (correct and slow). On a Linux machine with neither,
# or one older than the engine runs on (NVIDIA: Turing or newer; AMD: RX 6000 or newer), it installs the compression program (glyd FILE -o OUT), and with --engine=cpu
# Glyd's engine too, which runs models there on the CPU backend. An AMD GPU needs AMD's runtime (HIP), which the program brings from the release where the
# computer has none, with no sudo. On Linux it says first, in one line, the GPU it found (its name, its driver and its compute capability, as nvidia-smi gives them; an AMD one is
# read from /sys) and what it installs for it; --engine=gpu|cpu|none chooses instead.
#
# All of it is under your home directory, and there is no sudo. What it puts there:
#   Glyd     the release pinned below: glyd (Glyd's engine linked into it, where the engine is installed), glyd-store and the link glyd-engine, in
#            ~/.local/share/glyd/cli (XDG_DATA_HOME); links to them in ~/.local/bin (XDG_BIN_HOME). Beside glyd where the engine is: glyd-tray, the icon that
#            glyd tray shows (docs/tray.md)
#   service  on Linux with a GPU, a user unit of this account that answers on 127.0.0.1:11434 (docs/service.md), unless GLYD_NO_SERVICE=1
# It stops, before it downloads anything, where ~/.local/bin/glyd is not a link of its own: it does not replace a program it did not make.
# The whole script is one function, called on its last line, so a download that is cut short runs nothing.
#
#   GLYD_VERSION      the release to install (default below; a pre-release is named here, e.g. 0.26.0rc3, and only that one is taken)
#   GLYD_RELEASE_URL  a mirror (https://...) or a folder (file:///DIR) that holds the release's tarballs and their .sha256 files, in place of
#                     the GitHub release's (a build of one's own, the release's tests before it exists)
#   GLYD_ENGINE_TARBALL  a local glyd-engine-vX.Y.Z-PLATFORM.tar.gz (every GPU's kernels in it) or glyd-core-... to install in place of the release's (a build of one's own, the release's tests)
#   GLYD_SKIP_VERIFY 1: install a release's tarball without checking its signature (the sha256 is still checked). From release 0.34.0 each tarball
#                     is signed by the release workflow that built it (Sigstore, keyless: docs/verify-releases.md); this installer checks that with cosign
#                     (yours if you have one, else cosign $COSIGN_VERSION, downloaded and checked against its sha256) and stops on a tarball that is not signed
#                     by the release workflow that built it, at that release's tag. An earlier release has no signature: it says so and goes on with the sha256.
#   HTTPS_PROXY, NO_PROXY, CURL_CA_BUNDLE   curl's own: a proxy, the hosts past it, and a company's certificate authority (a PEM file). cosign reads HTTPS_PROXY and
#                     SSL_CERT_FILE. With no network at all: GLYD_RELEASE_URL=file:///DIR with the release's files in DIR, and GLYD_SKIP_VERIFY=1 once their
#                     signatures were checked where there is a network (docs/guide/src/corporate-networks.md)
#   GLYD_NO_SERVICE   1: leave out the background service that the engine install sets up (a user unit of this account, 127.0.0.1:11434; docs/service.md)
#   GLYD_NO_PATH      1: leave your shell's startup file as it is. Else, where typing glyd does not reach the one installed, one line at the end of it (.bashrc,
#                     .zshrc, or a file of its own for fish) puts ~/.local/bin on the PATH of every new terminal; --uninstall takes that line out again
#   GLYD_NO_START     1: end on the command to type. Else, with a person at the terminal, the install goes on with glyd run, which finds a model that fits this
#                     computer, says how large its download is and asks before it
#   GLYD_VERBOSE      1: every step in full, as a log has it
#   GLYD_ENGINE       gpu, cpu or none, or the option --engine=gpu|cpu|none (curl -LsSf https://getglyd.com/install.sh | sh -s -- --engine=cpu): on Linux, what to
#                     install whatever GPU it finds: gpu, the compression program and Glyd's engine for a GPU (with the service and glyd doctor), even
#                     where no GPU answers yet (a driver to be installed after); cpu, the program and the engine, which runs models on the CPU backend
#                     (correct and slow); none, the compression program alone. On a Mac there is one build, which is installed.
#   GLYD_CPU_ENGINE   1: on Linux with no GPU Glyd runs on, as --engine=cpu
#   GLYD_UNINSTALL    1, or the option --uninstall (curl -LsSf https://getglyd.com/install.sh | sh -s -- --uninstall): take out what this installer put in: the
#                     background service, the program's folder and the links to it it made. Models, the cache and the config file stay (it says where they are).
set -eu

GLYD_VERSION="${GLYD_VERSION:-0.49.0}"
DRIVER_MIN=580  # the NVIDIA driver the engine's CUDA 13 kernels need (install_engine lowers it, ENGINE_DRIVER_MIN, where the release carries CUDA 12's too)
REPO=https://github.com/surya-koritala/Glyd
SIGNED_FROM=0.34.0  # the first release whose tarballs are signed (.github/workflows/release.yml, release-gpu.yml; docs/verify-releases.md)
COSIGN_VERSION=v3.1.4  # the cosign the release workflows sign with (.github/actions/sign-release), and its sha256 for each platform, from its cosign_checksums.txt
COSIGN_SHA256_linux_x86_64=424e2c97d0b45fd7a6b608a87f090f35633f4c23ece5f092d48bba11aaf4bbfa
COSIGN_SHA256_linux_aarch64=ade83b7aac62e131cacfe96d958948b2150cc9efec46a570a2649b8e27dedad2
COSIGN_SHA256_darwin_arm64=9f9b8cd557cf2e5b3df3373a00baa005a86b02391e3e06dd0ce37b3a1533d3a4
# who may have signed a tarball: the release workflow that builds it (release.yml for the compression program's, release-gpu.yml for the engine's), run for exactly this
# version's tag (for the dry run of a release from a branch GLYD_VERIFY_REF, refs/heads/BRANCH, replaces the tag, and GLYD_VERIFY_IDENTITY the whole identity)

say() { printf '==> %s\n' "$*"; }
# A person at a terminal reads a few lines; a log (output that is no terminal) and GLYD_VERBOSE=1 have every step.
brief=
if [ -t 1 ] && [ "${GLYD_VERBOSE:-}" != 1 ]; then brief=1; fi
step() { [ -n "${brief:-}" ] || say "$*"; }
# A command whose words are a step's: shown to a person only where it fails.
quietly() {
  if [ -z "${brief:-}" ]; then "$@"; return; fi
  if "$@" >"$tmp/said" 2>&1; then return 0; fi
  cat "$tmp/said" >&2
  return 1
}
warn() { printf 'glyd install: %s\n' "$*" >&2; }
die() { printf 'glyd install: %s\n' "$*" >&2; exit 1; }

tmp=
finish() {
  [ -z "$tmp" ] || rm -rf "$tmp"
}

# HTTPS only (a folder too where GLYD_RELEASE_URL names one), and a failing status is a failure (a 404 page is not a file)
fetch() {
  if [ -n "${GLYD_RELEASE_URL:-}" ]; then proto='=https,file'; else proto='=https'; fi
  curl --proto "$proto" --tlsv1.2 -fsSL --retry 3 --retry-delay 2 -o "$2" "$1"
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d ' ' -f 1
  else return 1
  fi
}

# cosign: the one on PATH, else the pinned release from GitHub, checked against its sha256. Prints its path.
find_cosign() {
  if command -v cosign >/dev/null 2>&1; then command -v cosign; return 0; fi
  case "$os-$arch" in
    Linux-x86_64) cp=linux-amd64; want=$COSIGN_SHA256_linux_x86_64 ;;
    Linux-aarch64 | Linux-arm64) cp=linux-arm64; want=$COSIGN_SHA256_linux_aarch64 ;;
    Darwin-arm64) cp=darwin-arm64; want=$COSIGN_SHA256_darwin_arm64 ;;
    *) return 1 ;;
  esac
  curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --retry-delay 2 -o "$tmp/cosign" "https://github.com/sigstore/cosign/releases/download/$COSIGN_VERSION/cosign-$cp" || return 1
  [ "$(sha256_of "$tmp/cosign")" = "$want" ] || return 1
  chmod +x "$tmp/cosign" && printf '%s\n' "$tmp/cosign"
}

# $1: the folder the tarball was downloaded from, $2: the file, $3: its name, $4: the workflow that signs it. Its signature (the cosign bundle beside it in the release) must be that workflow's, at this version's tag.
verify_signature() {
  if [ "${GLYD_SKIP_VERIFY:-}" = 1 ]; then signed=0; warn "GLYD_SKIP_VERIFY=1: the signature of $3 is not checked (its sha256 was)."; return 0; fi
  if ! fetch "$1/$3.sigstore.json" "$tmp/$3.sigstore.json"; then
    base=${GLYD_VERSION%%[!0-9.]*}
    if [ "$base" != "$SIGNED_FROM" ] && [ "$(printf '%s\n%s\n' "$base" "$SIGNED_FROM" | sort -t. -k1,1n -k2,2n -k3,3n | head -n 1)" = "$base" ]; then
      signed=0
      warn "release $GLYD_VERSION is older than the signed releases ($SIGNED_FROM on): $3 is checked against its sha256 only."
      return 0
    fi
    die "release $GLYD_VERSION has no signature for $3 ($1/$3.sigstore.json), so it is not installed. If you trust where it comes from, GLYD_SKIP_VERIFY=1 installs it anyway."
  fi
  cosign=$(find_cosign) || die "cosign is needed to check $3's signature, and could not be found or downloaded for $os on $arch. Install it (https://docs.sigstore.dev/cosign/system_config/installation/), or GLYD_SKIP_VERIFY=1 to install without the check."
  if ! "$cosign" verify-blob --bundle "$tmp/$3.sigstore.json" \
      --certificate-identity "${GLYD_VERIFY_IDENTITY:-$REPO/.github/workflows/$4@${GLYD_VERIFY_REF:-refs/tags/v$GLYD_VERSION}}" \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com "$2" >"$tmp/cosign.log" 2>&1; then
    cat "$tmp/cosign.log" >&2
    die "$3 is not signed by Glyd's release workflows (cosign refused it, above): it is not installed. Run this again; if it happens again, tell the Glyd project."
  fi
  : "${signed:=1}"
  step "Signature of $3 checked (Sigstore, signed by Glyd's release workflow)"
}

# Whether typing glyd reaches the one just installed ($bin/glyd).
glyd_reached() {
  first=$(command -v glyd 2>/dev/null || true)
  [ "$first" = "$bin/glyd" ] || { [ -n "$first" ] && [ "$first" -ef "$bin/glyd" ]; } 2>/dev/null
}

# Where another glyd comes first on PATH (an earlier release's Python tool, a pip install of glyd, or a program of another's): said here, and next_is says last what to do.
check_first() {
  if glyd_reached || [ -z "$first" ]; then return 0; fi
  warn "another glyd comes first on your PATH: $first. Typing glyd reaches that one, not $bin/glyd, the one just installed, until $bin comes first."
}

# The startup file of the shell $1 and the line that puts $bin first on the PATH there: sets rc and line, or returns 1 where the shell is another one or the
# folder's name cannot stand in the line as it is.
path_line() {
  case "$bin" in *[\"\$\`\\]* | *:* | *"
"*) return 1 ;; esac
  line="export PATH=\"$bin:\$PATH\"  # Glyd's installer"
  case "$os-$1" in
    *-*/zsh) rc=${ZDOTDIR:-$HOME}/.zshrc ;;
    Darwin-*/bash) rc=$HOME/.bash_profile ;;
    *-*/bash) rc=$HOME/.bashrc ;;
    *-*/fish) rc=${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/glyd.fish line="fish_add_path --path \"$bin\"  # Glyd's installer" ;;
    *) return 1 ;;
  esac
}

# Every new terminal finds glyd: the line at the end of the shell's startup file, once. Returns 1 where it was not written (next_is then says what to type).
on_path() {
  [ "${GLYD_NO_PATH:-}" != 1 ] && path_line "${SHELL:-}" || return 1
  if [ -f "$rc" ] && grep -qxF -e "$line" "$rc" 2>/dev/null; then return 0; fi
  mkdir -p "$(dirname "$rc")" 2>/dev/null || return 1
  # (a file whose last line has no end gets one first)
  if [ -s "$rc" ] && [ -n "$(tail -c 1 "$rc" 2>/dev/null)" ]; then printf '\n' 2>/dev/null >>"$rc" || return 1; fi
  { printf '%s\n' "$line" >>"$rc"; } 2>/dev/null || return 1
  say "New terminals find glyd: one line was added to $rc"
}

# The line of on_path taken out again, from the startup file of any shell it may have been written for.
off_path() {
  for shell in /bin/bash /bin/zsh /bin/fish; do
    path_line "$shell" && [ -f "$rc" ] && grep -qxF -e "$line" "$rc" || continue
    # (written over in place: the file may be a link, and its permissions are its owner's)
    grep -vxF -e "$line" "$rc" >"$tmp/rc" || [ $? = 1 ] || continue
    cat "$tmp/rc" >"$rc" && gone="$gone (the line in $rc)"
    case $rc in */conf.d/glyd.fish) [ -s "$rc" ] || rm -f "$rc" ;; esac
  done
}

# The one line of a whole install that a person reads. (signed: every file's signature was checked; one that was not has been named above)
installed() {
  if [ "${signed:-0}" = 1 ]; then say "Glyd $GLYD_VERSION is installed, its signature checked"; else say "Glyd $GLYD_VERSION is installed"; fi
}

# Whether a person is at the terminal and this glyd's run needs no model's name: the install then goes on with it.
goes_on() {
  [ -n "${brief:-}" ] && [ "${GLYD_NO_START:-}" != 1 ] && [ -z "${CI:-}" ] && (: </dev/tty) 2>/dev/null \
    && "$bin/glyd" help run 2>/dev/null | grep -q 'With no MODEL'
}

# The last step for a person (with the options $@): glyd run finds a model, asks and opens the chat. What it ends with is not this install's: Glyd is installed either way.
first_chat() {
  if glyd_reached; then again="To chat again: glyd run"
  elif on_path; then again="To chat again, in a new terminal: glyd run"
  else again="To chat again: $bin/glyd run"; fi
  finish
  tmp=
  echo
  "$bin/glyd" run "$@" </dev/tty || true
  echo
  say "$again"
}

# The last words of an install: the command to type next ($1), and what there is to say of it (the lines after it). Where typing glyd does not reach the one just installed
# (its folder is not on PATH, or another's comes first), the line that puts the folder first is said before the command, so that the two work as they are copied, and after
# it how every new terminal has it.
next_is() {
  puts_first="export PATH=\"$bin:\$PATH\""
  say "Next:"
  echo
  glyd_reached || printf '    %s\n' "$puts_first"
  printf '    %s\n\n' "$1"
  shift
  printf '%s\n' "$@"
  if glyd_reached; then return 0; fi
  if on_path; then
    echo "The export line is for this terminal."
    return 0
  fi
  case "$os-${SHELL:-}" in
    *-*/zsh) startup=.zshrc ;;
    Darwin-*/bash) startup=.bash_profile ;;
    *-*/bash) startup=.bashrc ;;
    *)
      printf '%s\n' "The export line is for this terminal. For every new one, put it in your shell's" "startup file (~/.bashrc for bash, ~/.zshrc for zsh)."
      return 0 ;;
  esac
  printf 'The export line is for this terminal. For every new one:\n\n    echo '\''%s'\'' >> ~/%s\n' "$puts_first" "$startup"
}

# What install_cli says it installs for the platform $1: on a Mac the release's glyd, whose engine is linked in and runs models on the Apple GPU or
# the CPU backend; elsewhere the compression program, which install_engine follows where the engine is wanted.
cli_said() {
  case $1 in
    macos-*) echo "glyd $GLYD_VERSION for $1, with Glyd's engine linked in (it runs models on the Apple GPU, or on the CPU backend) and the compression commands" ;;
    *) echo "the compression program, glyd $GLYD_VERSION for $1" ;;
  esac
}

# The compression program, for a machine that has no use for glyd run (on a Mac, the release's glyd: cli_said).
install_cli() {
  case "$os-$arch" in
    Linux-x86_64) plat=linux-x86_64 ;;
    Linux-aarch64 | Linux-arm64) plat=linux-aarch64 ;;
    Darwin-arm64) plat=macos-arm64 ;;
    *) die "there is no prebuilt compression program for $os on $arch. Homebrew builds one (brew trust --formula surya-koritala/glyd/glyd, then brew install surya-koritala/glyd/glyd), or: cargo install --git $REPO glyd glyd-store" ;;
  esac
  bin=${XDG_BIN_HOME:-$HOME/.local/bin}
  cli=${XDG_DATA_HOME:-$HOME/.local/share}/glyd/cli
  name=glyd-v$GLYD_VERSION-$plat
  url=${GLYD_RELEASE_URL:-$REPO/releases/download/v$GLYD_VERSION}
  for f in glyd glyd-store; do  # (before anything is downloaded: only a link of this installer's own is replaced)
    if [ -e "$bin/$f" ] || [ -L "$bin/$f" ]; then
      case $(readlink "$bin/$f" 2>/dev/null || true) in
        "$cli"/*) ;;
        *) [ "$f" != glyd ] || ! is_python_tool "$bin/glyd" \
             || die "$bin/glyd is Glyd's Python tool from an earlier release (the vLLM path, which was removed in v0.36.0), and this installer does not replace it: remove it (uv tool uninstall glyd, or pip uninstall glyd where pip installed it), then run this again."
           die "$bin/$f exists, and this installer did not make it: it does not replace a program it did not make. Move it away (or set XDG_BIN_HOME to another folder on your PATH), then run this again." ;;
      esac
    fi
  done
  step "Installing $(cli_said "$plat") (the release's tarball, checked against its sha256)"
  fetch "$url/$name.tar.gz" "$tmp/$name.tar.gz" || die "could not download $url/$name.tar.gz: check the network, and that release $GLYD_VERSION has a $plat tarball."
  fetch "$url/$name.tar.gz.sha256" "$tmp/$name.sha256" || die "could not download the release's checksum ($url/$name.tar.gz.sha256)."
  want=$(cut -d ' ' -f 1 "$tmp/$name.sha256")
  got=$(sha256_of "$tmp/$name.tar.gz") || die "there is no sha256sum or shasum here to check the download with."
  [ -n "$want" ] && [ "$got" = "$want" ] || die "the download is not the file the release lists (its sha256 is $got, the release says ${want:-nothing}). Run this again; if it happens again, tell the Glyd project."
  verify_signature "$url" "$tmp/$name.tar.gz" "$name.tar.gz" release.yml
  mkdir "$tmp/x"
  # (the whole of it at once, since each look into it reads all of it; but for the libraries a program of one's own is linked with, which are not installed)
  { tar -xzf "$tmp/$name.tar.gz" -C "$tmp/x" --exclude '*.a' "$name" && [ -f "$tmp/x/$name/glyd" ] && [ -f "$tmp/x/$name/glyd-store" ] && [ -f "$tmp/x/$name/LICENSE" ]; } \
    || die "the release's tarball is not laid out as this installer expects ($name/glyd, ...): run this again, or take the program from $REPO/releases."
  mkdir -p "$cli.new" "$bin"  # (tried where it will live: a temporary folder can be noexec)
  # (NOTICE, the credits of others' work in the programs, and glyd-tray, the icon of the menu bar or the system tray: an earlier release's tarball has none)
  for f in glyd glyd-store LICENSE NOTICE glyd-tray; do
    [ ! -f "$tmp/x/$name/$f" ] || cp "$tmp/x/$name/$f" "$cli.new"/ || die "could not write to $cli.new."
  done
  "$cli.new/glyd" --version >/dev/null 2>&1 \
    || { rm -rf "$cli.new"; die "the compression program from the release does not start on this machine (the Linux x86_64 one needs a CPU with AVX2 and BMI2). Build it: cargo install --git $REPO glyd"; }
  rm -rf "$cli"
  mv "$cli.new" "$cli"
  for f in glyd glyd-store; do ln -sf "$cli/$f" "$bin/$f"; done
  step "$("$bin/glyd" --version | head -n 1) is installed in $cli, linked from $bin (glyd, glyd-store)"
  check_first
  [ -n "${engine_follows:-}" ] || next_is "glyd" "It shows the commands. glyd FILE -o FILE.glyd compresses a file, and" "glyd FILE.glyd -o FILE gives it back."
}

# Whether Glyd's Python tool of an earlier release is installed here (uv's tool list): the vLLM path, which was removed in v0.36.0. This installer
# does not update it and does not remove it.
python_tool_here() {
  for c in "$(command -v uv 2>/dev/null || true)" "${XDG_BIN_HOME:-$HOME/.local/bin}/uv" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [ -n "$c" ] && [ -x "$c" ] && "$c" tool list 2>/dev/null | grep -q '^glyd '; then return 0; fi
  done
  return 1
}

# Whether $1 is the console script of Glyd's Python tool (an earlier release's): a link into uv's tool folder, or a script that imports glyd.cli.
is_python_tool() {
  case $(readlink "$1" 2>/dev/null || true) in */uv/tools/glyd/*) return 0 ;; esac
  [ -f "$1" ] && grep -qs 'glyd\.cli' "$1"
}

# The NVIDIA GPU nvidia-smi lists first, as NAME|DRIVER|CC (its compute capability, 8.9: empty where the driver does not give it, before R510), or
# nothing where no NVIDIA driver answers.
gpu_found() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 || return 0
  q=$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)
  case "$q" in
    *,*,*) ;;
    *) q=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true) ;;
  esac
  name=$(printf '%s\n' "$q" | cut -d, -f1 | sed 's/^ *//; s/ *$//')
  driver=$(printf '%s\n' "$q" | cut -s -d, -f2 | sed 's/^ *//; s/ *$//')
  cc=$(printf '%s\n' "$q" | cut -s -d, -f3 | sed 's/^ *//; s/ *$//')
  case "$cc" in [0-9]*.[0-9]*) ;; *) cc= ;; esac
  printf '%s|%s|%s\n' "${name:-an NVIDIA GPU}" "$driver" "$cc"
}

# Whether an NVIDIA display controller is on the PCI bus, whatever driver it has (0x10de: NVIDIA; class 0x03: display).
nvidia_card() {
  for d in "${GLYD_PCI:-/sys/bus/pci/devices}"/*; do
    if [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ]; then case $(cat "$d/class" 2>/dev/null) in 0x03*) return 0 ;; esac; fi
  done
  return 1
}

# Whether Linux's own driver lists a GPU of AMD's that Glyd has kernels for (its compute part, which /sys shows to anyone): the Radeon RX 6000 cards and newer, the larger GPUs
# inside Ryzen AI processors, Instinct MI300 and newer. A processor's few compute units (under 8: a desktop Ryzen has 2) are none: the processor itself is faster.
amd_card() {
  for node in "${GLYD_KFD:-/sys/class/kfd/kfd/topology/nodes}"/*/properties; do
    [ -r "$node" ] || continue
    gfx=0 simds=0 per=0
    while read -r prop value; do
      case $prop in gfx_target_version) gfx=$value ;; simd_count) simds=$value ;; simd_per_cu) per=$value ;; esac
    done <"$node"
    # (100300 is gfx1030, 110501 gfx1151, 90402 gfx942)
    case $gfx in 1003[0-9][0-9] | 11[0-9][0-9][0-9][0-9] | 12[0-9][0-9][0-9][0-9] | 904[0-9][0-9] | 905[0-9][0-9]) ;; *) continue ;; esac
    if [ "$per" -gt 0 ] && [ $((simds / per)) -ge 8 ]; then return 0; fi
  done
  return 1
}

# What this installer puts in on Linux: sets choice to gpu (the compression program and Glyd's engine for the GPU found), cpu (the program and the engine,
# which runs models on the CPU backend) or none (the compression program alone), from the GPU found (gpu_found, amd_card) or from GLYD_ENGINE (--engine=...), and
# says in one line what it found and what it installs. A GPU of compute capability under 7.5 (older than Turing) is one the engine does not run on.
choose() {
  found=$(gpu_found) amd=''
  # (no AMD GPU is looked for beside one of NVIDIA's that answers; on x86-64 alone, for which AMD has its runtime)
  if [ -z "$found" ] && [ "$arch" = x86_64 ] && amd_card; then amd=1 found="AMD graphics card||"; fi
  gname=${found%%|*}
  rest=${found#*|}
  gdriver=${rest%%|*}
  gcc=${rest#*|}
  if [ -z "$found" ]; then seen="none answered here (nvidia-smi)"; else seen="$gname${gdriver:+, driver $gdriver}${gcc:+, compute capability $gcc}"; fi
  want=${GLYD_ENGINE:-}
  if [ -z "$want" ] && [ -z "$found" ] && [ "${GLYD_CPU_ENGINE:-}" = 1 ]; then want=cpu; fi
  case "$want" in
    '')
      if [ -z "$found" ] && [ -n "${brief:-}" ]; then
        # (a person gets what runs models, whatever the computer has; a log and a script the compression program alone, as they always did)
        choice=cpu
        if nvidia_card; then
          nodriver=1
          say "This computer has an NVIDIA card, but its driver is not installed: installing Glyd, which uses the card once the driver is there"
        else
          say "No graphics card here that Glyd runs on: installing Glyd to run models on this computer's processor, which is slow"
        fi
      elif [ -z "$found" ]; then
        choice=none
        say "GPU: $seen: installing the compression program. --engine=cpu installs Glyd's engine too, which runs models on the CPU backend (correct and slow); with an NVIDIA GPU, install its driver first (Ubuntu: sudo apt install nvidia-driver-$DRIVER_MIN, then reboot) and run this again."
      elif case "$gcc" in [1-6].* | 7.[0-4]) true ;; *) false ;; esac; then
        if [ -n "${brief:-}" ]; then
          choice=cpu
          say "${found%%|*} is older than Glyd can use (Turing, the RTX 20 series, or newer): installing Glyd to run models on this computer's processor, which is slow"
          return 0
        fi
        choice=none
        say "GPU: $seen, older than Glyd's engine runs on (Turing or newer): installing the compression program. --engine=cpu installs the engine too, which runs models on the CPU backend (correct and slow)."
      else
        choice=gpu
        step "GPU: $seen: installing the compression program and Glyd's engine for this GPU."
        [ -z "${brief:-}" ] || say "$gname: downloading Glyd $GLYD_VERSION for it"
      fi ;;
    gpu)
      choice=gpu
      say "GPU: $seen; --engine=gpu: installing the compression program and Glyd's engine for an NVIDIA GPU." ;;
    cpu)
      choice=cpu
      say "GPU: $seen; --engine=cpu: installing the compression program and Glyd's engine, which runs models on the CPU backend (correct and slow)." ;;
    none)
      choice=none
      say "GPU: $seen; --engine=none: installing the compression program alone." ;;
    *) die "--engine=$want: one of gpu, cpu or none." ;;
  esac
}

# The NVIDIA driver against the engine's minimum (ENGINE_DRIVER_MIN: DRIVER_MIN, or 535 where the release's bundle carries the CUDA 12 library): a warning, the install goes on.
driver_check() {
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || true)
  major=${driver%%.*}
  case "$major" in
    '' | *[!0-9]*) ;;
    *) if [ "$major" -lt "${ENGINE_DRIVER_MIN:-$DRIVER_MIN}" ]; then
         warn "your NVIDIA driver ($driver) is older than ${ENGINE_DRIVER_MIN:-$DRIVER_MIN}, which Glyd's GPU code needs. Before you run a model, update it (Ubuntu: sudo apt install nvidia-driver-${ENGINE_DRIVER_MIN:-$DRIVER_MIN}, then reboot)."
       fi ;;
  esac
}

# Glyd's engine (Rust) in $cli: `glyd run`, `serve`, `pull`, `fit` and `verify` of a model the engine runs, with no Python and no GPU library (the engine's kernels
# are in the program). From release
# 0.33 the engine is linked into glyd (one program, and glyd-engine a link to it); before that it is the program glyd-engine beside the compression program,
# which finds it there. The release's tarball, checked against its sha256.
install_engine() {
  case "$arch" in
    x86_64) eplat=linux-x86_64 ;;
    aarch64 | arm64) eplat=linux-aarch64 ;;
    *) die "there is no prebuilt engine for $arch." ;;
  esac
  ename=glyd-engine-v$GLYD_VERSION-$eplat
  if [ -n "${GLYD_ENGINE_TARBALL:-}" ]; then
    signed=0
    say "Installing Glyd's engine from $GLYD_ENGINE_TARBALL (GLYD_ENGINE_TARBALL)"
    # (either of the two: glyd-engine-* with every GPU's kernels in it, or glyd-core-*, whose kernels are fetched below; its folder is named as it is)
    if tar -tzf "$GLYD_ENGINE_TARBALL" "glyd-core-v$GLYD_VERSION-$eplat/glyd" >/dev/null 2>&1; then ename=glyd-core-v$GLYD_VERSION-$eplat; fi
    cp "$GLYD_ENGINE_TARBALL" "$tmp/$ename.tar.gz" || die "could not read $GLYD_ENGINE_TARBALL."
  else
    eurl=${GLYD_RELEASE_URL:-$REPO/releases/download/v$GLYD_VERSION}
    step "Installing Glyd's engine, $GLYD_VERSION for $eplat (the release's tarball, checked against its sha256)"
    # From 0.42.0 the engine without its GPU kernels, which come as a package for this computer's GPU (below; docs/backends.md); before it, all in one.
    if fetch "$eurl/glyd-core-v$GLYD_VERSION-$eplat.tar.gz.sha256" "$tmp/core.sha256" 2>/dev/null; then ename=glyd-core-v$GLYD_VERSION-$eplat; fi
    fetch "$eurl/$ename.tar.gz" "$tmp/$ename.tar.gz" || die "could not download $eurl/$ename.tar.gz: check the network, and that release $GLYD_VERSION has it ($REPO/releases)."
    fetch "$eurl/$ename.tar.gz.sha256" "$tmp/$ename.sha256" || die "could not download the engine's checksum ($eurl/$ename.tar.gz.sha256)."
    got=$(sha256_of "$tmp/$ename.tar.gz") || die "there is no sha256sum or shasum here to check the download with."
    want=$(cut -d ' ' -f 1 "$tmp/$ename.sha256")
    [ -n "$want" ] && [ "$got" = "$want" ] || die "the engine's download is not the file the release lists (its sha256 is $got, the release says ${want:-nothing}). Run this again; if it happens again, tell the Glyd team."
    verify_signature "$eurl" "$tmp/$ename.tar.gz" "$ename.tar.gz" release-gpu.yml
  fi
  mkdir -p "$tmp/e"
  # A release from 0.33 holds glyd itself with the engine linked (and glyd-engine as a link to it): the one program, which replaces the compression program
  # of the same release beside it. An earlier release's tarball holds the engine as a program of its own, which stays beside glyd.
  # (the whole of it at once: each look into it reads all of it)
  tar -xzf "$tmp/$ename.tar.gz" -C "$tmp/e" "$ename" || die "the engine's tarball could not be unpacked: is there room in $tmp? Run this again, or take it from $REPO/releases."
  if [ -f "$tmp/e/$ename/glyd" ]; then one=glyd; else one=glyd-engine; fi
  { [ -f "$tmp/e/$ename/$one" ] && [ -f "$tmp/e/$ename/LICENSE" ]; } \
    || die "the engine's tarball is not laid out as this installer expects ($ename/$one, ...): run this again, or take it from $REPO/releases."
  cp "$tmp/e/$ename/LICENSE" "$cli/LICENSE-engine" || die "could not write to $cli."
  # (the credits of others' work in the engine and its kernels: an earlier release's tarball has none)
  if [ -f "$tmp/e/$ename/NOTICE" ]; then
    cp "$tmp/e/$ename/NOTICE" "$cli/NOTICE-engine" || die "could not write to $cli."
  fi
  if [ -f "$tmp/e/$ename/libglyd_gpu_cuda13.so" ]; then
    # (a release before the engine took its kernels in: its GPU library beside it, the CUDA 12 one too from 0.33.2, for a driver down to R535)
    cp "$tmp/e/$ename/libglyd_gpu_cuda13.so" "$cli"/ || die "could not write to $cli."
    if [ -f "$tmp/e/$ename/libglyd_gpu_cuda12.so" ]; then
      cp "$tmp/e/$ename/libglyd_gpu_cuda12.so" "$cli"/ || die "could not write to $cli."
      ENGINE_DRIVER_MIN=535  # (CUDA 12.2: Blackwell GPUs need 570)
    fi
  else
    # (the engine's kernels are in the program, CUDA 12's among them: no GPU library, a driver down to R535)
    rm -f "$cli/libglyd_gpu_cuda13.so" "$cli/libglyd_gpu_cuda12.so"
    ENGINE_DRIVER_MIN=535  # (CUDA 12.2: Blackwell GPUs need 570)
  fi
  if [ "$one" = glyd ]; then
    cp "$tmp/e/$ename/glyd" "$cli/glyd.new" && chmod +x "$cli/glyd.new" && mv -f "$cli/glyd.new" "$cli/glyd" || die "could not write to $cli."
    ln -sf glyd "$cli/glyd-engine"  # (glyd takes the name it is started by for the engine's own command line)
  else
    cp "$tmp/e/$ename/glyd-engine" "$cli"/ || die "could not write to $cli."
  fi
  # (the system tray's icon, glyd tray: from 0.42.0)
  rm -f "$cli/glyd-tray"
  if [ -f "$tmp/e/$ename/glyd-tray" ]; then
    cp "$tmp/e/$ename/glyd-tray" "$cli"/ && chmod +x "$cli/glyd-tray" || die "could not write to $cli."
  fi
  chmod +x "$cli/glyd-engine"
  "$cli/glyd-engine" --version >/dev/null 2>&1 || die "Glyd's engine does not start on this machine ($cli/glyd-engine --version): it needs Linux with glibc 2.28 or newer."
  ln -sf "$cli/glyd-engine" "$bin/glyd-engine"
  step "$("$cli/glyd-engine" --version | head -n 1) is installed in $cli beside glyd (no Python)"
  # (an AMD GPU, and a release whose engine has no kernels for one: the processor runs the models, and this says so)
  if [ -n "${amd:-}" ] && ! "$cli/glyd" backend list 2>/dev/null | grep -q 'rocm-'; then
    amd='' found=''
    say "Glyd $GLYD_VERSION runs on NVIDIA graphics cards and has nothing for AMD's yet: models run on this computer's processor, which is slow"
  elif [ -n "${amd:-}" ]; then
    say "AMD graphics cards are a preview: if something goes wrong, glyd doctor says what it sees, and github.com/surya-koritala/Glyd/issues is the place to tell it"
  fi
  # This GPU's kernels, checked by the program against the sha256 it was built with, and AMD's runtime where an AMD GPU has none (a computer with no GPU: none, and it says so)
  case $ename in
    glyd-core-*) quietly "$cli/glyd" backend fetch || warn "this GPU's kernels were not fetched (above): the first glyd run does it, or glyd backend fetch." ;;
  esac
  # The background service, a user unit of this account (no sudo): it answers on 127.0.0.1:11434 from now and at every login, loads a model when a request names one
  # (downloaded with glyd pull) and unloads it when it is idle. GLYD_NO_SERVICE=1: not installed. A release before 0.33 has none.
  if [ -z "${GLYD_NO_SERVICE:-}" ] && "$cli/glyd" service --help >/dev/null 2>&1 && quietly "$cli/glyd" service install; then
    [ -z "${brief:-}" ] || say "A background service answers other programs on this computer (glyd service uninstall takes it out)"
  elif [ -z "${GLYD_NO_SERVICE:-}" ]; then
    warn "the background service was not set up (glyd service install says why); glyd run and glyd serve work without it."
  fi
}

# The folders an uninstall leaves with nothing in them (rmdir takes an empty one only): a folder that still holds a file, a conversation of glyd code's or the
# settings, stays as it is.
empty_dirs() {
  data=${XDG_DATA_HOME:-$HOME/.local/share}/glyd
  state=${XDG_STATE_HOME:-$HOME/.local/state}/glyd
  conf=${XDG_CONFIG_HOME:-$HOME/.config}/glyd
  for d in "$state/logs" "$state/crashes" "$conf/code" "$data" "$state" "$conf"; do
    if [ -d "$d" ] && [ ! -L "$d" ] && rmdir "$d" 2>/dev/null; then gone="$gone $d"; fi
  done
}

# What install_cli and install_engine put in, taken out again; what the models need is kept: the Hub's downloads, Glyd's cache and the config file.
uninstall() {
  bin=${XDG_BIN_HOME:-$HOME/.local/bin}
  cli=${XDG_DATA_HOME:-$HOME/.local/share}/glyd/cli
  if [ -x "$cli/glyd" ] && "$cli/glyd" service --help >/dev/null 2>&1; then
    # (where no service was set up this says so, and the uninstall goes on)
    "$cli/glyd" service uninstall || warn "glyd service uninstall did not finish (above): the rest is removed; run it again if a service is left."
  fi
  gone=
  for f in glyd glyd-store glyd-engine; do  # (a link of this installer's own only: a glyd that something else put there stays)
    case $(readlink "$bin/$f" 2>/dev/null || true) in
      "$cli"/*) rm -f "$bin/$f" && gone="$gone $bin/$f" ;;
    esac
  done
  if [ -d "$cli" ]; then rm -rf "$cli" && gone="$gone $cli"; fi
  # (and glyd update's: the build an update replaced, and its staging folder)
  for d in "$cli.previous" "$cli.previous.new" "$(dirname "$cli")/.cli.update"; do
    if [ -d "$d" ]; then rm -rf "$d" && gone="$gone $d"; fi
  done
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/glyd-install.XXXXXX") && off_path
  empty_dirs
  finish
  tmp=
  if [ -n "$gone" ]; then say "Removed:$gone"; else say "Nothing of this installer's is in $cli or $bin: nothing to remove."; fi
  cache=${GLYD_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/glyd}
  hub=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}
  say "Kept: the models and the cache ($hub, $cache) the config file (${XDG_CONFIG_HOME:-$HOME/.config}/glyd) and glyd code's conversations (${XDG_DATA_HOME:-$HOME/.local/share}/glyd/code). Delete those folders to free the space."
  first=$(command -v glyd 2>/dev/null || true)
  [ -z "$first" ] || say "Another glyd is still on your PATH: $first (Homebrew's, pip's or one of your own; this installer did not make it)."
}

# The end of an install of the engine for a GPU: what glyd doctor finds, and the command to type next. Of doctor, a few lines and in full only what there is to fix (--short;
# all of it from a release that has no short form, up to 0.43.0). Where no GPU answered (`choose` left found empty; --engine=gpu asked for it all the same), doctor's
# exit status 0 is true of the CPU backend, which is what a run uses until a GPU and its driver are here: it is said, not glyd run granite4.2:3b.
ended() {
  if "$bin/glyd" help doctor 2>/dev/null | grep -q -e --short; then short=--short; else short=; fi
  [ -z "${brief:-}" ] || installed
  if [ -n "${found:-}" ] && goes_on && "$bin/glyd" doctor $short >/dev/null 2>&1; then
    first_chat
    return 0
  fi
  say "This computer${short:+ (glyd doctor says all of it)}:"
  if ! "$bin/glyd" doctor $short; then
    next_is "glyd doctor" "Do what each fix: line above says first: this then checks again."
  elif [ -z "${found:-}" ]; then
    [ "${choice:-}" = gpu ] && [ -z "${GLYD_ENGINE:-}" ] || say "No NVIDIA GPU answered here (nvidia-smi), so glyd run uses the CPU backend (correct and slow) until one does. Install the NVIDIA driver (Ubuntu: sudo apt install nvidia-driver-$DRIVER_MIN, then reboot), then run: glyd doctor."
    next_is "glyd fit granite4.2:3b" "It says whether that model fits this computer's memory." "glyd run granite4.2:3b then runs it, on the CPU until a GPU answers."
  else
    next_is "glyd run granite4.2:3b" "glyd ls --all lists the models of the last six months, and glyd pull MODEL" "downloads one without running it."
  fi
}

main() {
  for a in "$@"; do
    case "$a" in
      --uninstall) GLYD_UNINSTALL=1 ;;
      --engine=*) GLYD_ENGINE=${a#--engine=} ;;
      *) die "unknown option: $a (the options are --uninstall and --engine=gpu|cpu|none; the rest are environment variables: the top of this script lists them)" ;;
    esac
  done
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Linux | Darwin) ;;
    *) die "this installer is for Linux and macOS (on Windows, use WSL2 with the NVIDIA driver of Windows)." ;;
  esac
  case "${HOME:-}" in
    /*) [ -d "$HOME" ] || die "HOME ($HOME) is not a folder: this installs under your home directory." ;;
    *) die "HOME is not set to your home directory: this installs under it." ;;
  esac
  if [ "${GLYD_UNINSTALL:-}" = 1 ]; then uninstall; return 0; fi
  command -v curl >/dev/null 2>&1 || die "curl is needed (Ubuntu: sudo apt install curl)."
  trap finish EXIT
  trap 'exit 130' INT
  trap 'exit 143' HUP TERM
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/glyd-install.XXXXXX") || die "could not make a temporary folder in ${TMPDIR:-/tmp}."

  # (an update over an earlier release's Python tool: said once, here, or by install_cli where the tool's glyd is in the way)
  if python_tool_here && ! is_python_tool "${XDG_BIN_HOME:-$HOME/.local/bin}/glyd"; then
    say "Glyd's Python tool from an earlier release is installed here (uv's tool glyd). The vLLM path it ran was removed in v0.36.0, and this installer leaves the tool as it is: uv tool uninstall glyd removes it."
  fi

  if [ "$os" = Darwin ]; then
    case "${GLYD_ENGINE:-cpu}" in cpu) ;; *) say "--engine=$GLYD_ENGINE: a Mac has one build, glyd with the engine linked in, which this installs." ;; esac
    [ -z "$brief" ] || say "Downloading Glyd $GLYD_VERSION for this Mac"
    step "This computer is a Mac: Glyd runs a model on its GPU (Metal; nothing more to install) where all of its layers are built for it, any other on the CPU backend (correct and slow), and compresses files."
    engine_follows=1
    install_cli
    if [ -n "$brief" ]; then installed; fi
    if goes_on; then
      first_chat
    elif "$bin/glyd" --version 2>/dev/null | grep -q '^engine: linked'; then
      next_is "glyd fit granite4.2:3b" "It says whether that model fits this Mac's memory, and whether the Apple GPU or" "the CPU runs it. glyd run granite4.2:3b then runs it."
    else
      say "Release $GLYD_VERSION's glyd for the Mac has the compression commands alone: the releases after 0.37.0 link the engine in (GLYD_VERSION=... chooses one)."
      next_is "glyd" "It shows the commands."
    fi
    return 0
  fi
  choose
  if [ "$choice" = cpu ]; then
    engine_follows=1
    install_cli
    install_engine
    if [ -n "${brief:-}" ]; then installed; fi
    if [ -n "${nodriver:-}" ]; then
      next_is "sudo apt install nvidia-driver-$DRIVER_MIN" "That is Ubuntu's; other systems have NVIDIA's driver under another name." "Then restart the computer and type: glyd run granite4.2:3b"
      return 0
    fi
    if goes_on; then
      # shellcheck disable=SC2086  # (two words, or none)
      first_chat ${found:+--device cpu}
      return 0
    fi
    # (--device cpu where a GPU answered: a run would take the GPU)
    next_is "glyd fit granite4.2:3b${found:+ --device cpu}" "It says whether that model fits this computer's memory." "glyd run granite4.2:3b${found:+ --device cpu} then runs it on the CPU (correct and slow)."
  elif [ "$choice" = none ]; then
    install_cli
  elif [ "$arch" = x86_64 ] || [ "$arch" = aarch64 ]; then
    if [ -n "${amd:-}" ]; then with=" with an AMD GPU"; else with=${found:+ with an NVIDIA GPU}; fi
    step "Installing Glyd on Linux$with: the compression program and Glyd's engine (Rust, no Python)"
    engine_follows=1
    install_cli
    install_engine
    driver_check
    ended
  else
    say "There is no prebuilt engine for $arch: glyd run (the local chat) is not available here. The compression commands work."
    install_cli
  fi
}

main "$@" </dev/null
