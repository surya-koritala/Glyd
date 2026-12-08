#!/bin/bash
# The image of the Linux CI runners (.github/scripts/aws/runners.sh's x86_64 pools, and aws-linux-arm64), made by image.sh from Canonical's Ubuntu 24.04: what
# runner-linux.sh would otherwise install at every boot (the packages, the user `runner`, rustup with the pinned toolchain and the minimum one and the
# components and target the jobs add, the Actions runner, unconfigured), and a build of main at __COMMIT__ for each kind of job (/home/runner/warm/NAME,
# NAME the keep-target a job gives .github/actions/pc-job), made at the job's checkout path with its commands and environment, so that cargo takes it as
# fresh where the job's sources are the same (warm-target.sh) and a job builds only what changed since. Run as root, as the user data of a fresh
# machine (a one-time spot machine, which cannot be stopped) whose own shutdown ends it: a failure ends it; when done it says so and waits, image.sh makes
# the image (EC2 shuts the machine down, takes the snapshot, and boots it again), and at that boot the machine ends itself (per-boot glyd-image-done, which
# on any other machine does nothing). Progress goes to the serial console (aws ec2 get-console-output) as lines that start with "glyd-image:"; the last
# says "done" or "FAILED". No credential is used here or left in the image.
shutdown -h +__HARD_MIN__
umask 022
say() { echo "glyd-image: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-image.log > /dev/console; }
exec >> /var/log/glyd-image-build.log 2>&1
set -Eeuo pipefail
line=0
trap 'line=$LINENO' ERR
# (a failure says where, with the end of the build's log, and ends the machine)
trap 'rc=$?; if [ "$rc" != 0 ]; then say "FAILED ($rc) near line $line"; tail -n 25 /var/log/glyd-image-build.log | cut -c1-250 | sed "s/^/glyd-image: | /" > /dev/console; sync; sleep 150; shutdown -h now; fi' EXIT
COMMIT=__COMMIT__
REPO=__REPO__
case "$(dpkg --print-architecture)" in amd64) arch=x64 ;; arm64) arch=arm64 ;; esac
say "start: linux-$arch, main at $COMMIT"

# The jobs' own: git ls-files' modes, blobs and paths against the image's, the files as built given the image's time (warm-target.sh)
cat > /usr/local/bin/glyd-warm-target <<'WARM'
__WARM_TARGET_SH__
WARM
chmod 755 /usr/local/bin/glyd-warm-target

say "packages"
export DEBIAN_FRONTEND=noninteractive
apt() { apt-get -o DPkg::Lock::Timeout=600 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold "$@"; }
# (a machine runs one job: no background updates, snaps or timers beside it; masked, so no first-boot preset turns them on again)
for t in apt-daily.timer apt-daily-upgrade.timer man-db.timer motd-news.timer fwupd-refresh.timer; do systemctl mask "$t" || true; done
apt update -q
apt purge -yq snapd unattended-upgrades
apt dist-upgrade -yq
apt install -yq --no-install-recommends build-essential pkg-config clang libclang-dev zstd jq unzip file git curl ca-certificates iptables
apt autoremove -yq --purge
apt clean
rm -rf /var/lib/apt/lists/*

useradd -m -s /bin/bash runner
chmod 755 /home/runner
# (as the runner's job runs: runner-linux.sh's glyd-job, then dtolnay/rust-toolchain's CARGO_HOME, CARGO_INCREMENTAL and CARGO_TERM_COLOR)
R() {
  runuser -u runner -- env -i HOME=/home/runner USER=runner LOGNAME=runner LANG=C.UTF-8 CI=true GITHUB_ACTIONS=true \
    CARGO_HOME=/home/runner/.cargo CARGO_INCREMENTAL=0 CARGO_TERM_COLOR=always \
    PATH=/home/runner/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin "$@"
}

say "source"
# (the runner's work folder is _work: a job's checkout is here, and the paths cargo hashes and records must be the job's)
ws=/home/runner/actions-runner/_work/Glyd/Glyd
warm=/home/runner/warm
checkout() {
  R rm -rf "$ws"
  R mkdir -p "$ws"
  R git -C "$ws" init -q
  R git -C "$ws" remote add origin "$REPO"
  R git -C "$ws" fetch -q --depth 1 origin "$COMMIT"
  R git -C "$ws" checkout -q FETCH_HEAD
}
checkout
R mkdir -p "$warm"
# (every source of the build at one old time; warm-target.sh gives a job's unchanged files the same)
t0=1577836800
R bash -c "cd '$ws' && git ls-files -z | xargs -0 touch -m -d @$t0 -- && git ls-files -s -z > '$warm/sources' && echo $t0 > '$warm/t0' && echo $COMMIT > '$warm/commit'"
channel=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$ws/rust-toolchain.toml")
msrv=$(sed -n 's/^ *RUSTUP_TOOLCHAIN: *"\(.*\)"/\1/p' "$ws/.github/workflows/ci.yml" | head -1)
if [ -z "$channel" ] || [ -z "$msrv" ]; then say "no toolchain in rust-toolchain.toml or no RUSTUP_TOOLCHAIN in ci.yml"; exit 1; fi

say "rust $channel and $msrv"
R bash -c "curl --proto '=https' --tlsv1.2 -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain $channel -c clippy -c rustfmt"
if [ "$arch" = x64 ]; then R rustup target add --toolchain "$channel" wasm32-unknown-unknown; fi
R rustup toolchain install "$msrv" --profile minimal

say "actions runner"
R mkdir -p /home/runner/actions-runner
v=$(curl -fsSL --retry 5 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//')
R curl -fsSL --retry 5 -o /home/runner/actions-runner/runner.tgz "https://github.com/actions/runner/releases/download/v${v}/actions-runner-linux-${arch}-${v}.tar.gz"
R tar xzf /home/runner/actions-runner/runner.tgz -C /home/runner/actions-runner
R rm /home/runner/actions-runner/runner.tgz

# NAME|ENVIRONMENT|COMMANDS: the cargo commands of the jobs that keep NAME (ci.yml's pc-job keep-target), their tests built and not run, in the job's
# order. Keep in step with the jobs: a command or a variable that differs builds again in the job (correct, only slower). A job's commands can build
# one crate in two ways (codec's second command builds glyd for itself alone, with other features of its dependencies, and the first then builds it
# again, on the PC too): the build here ends with the first command again, so that a job starts with nothing to build.
case $arch in
  x64) builds="xtask||cargo xtask bump-version --check && cargo test --locked -p xtask --no-run
codec|export RUSTFLAGS='-C target-cpu=x86-64-v3'|cargo test --profile ci --all-targets -p glyd -p glyd-store --no-run && cargo test --profile ci -p glyd --test regression_floors --no-run && cargo build --profile ci -p glyd --lib && cargo build --profile ci -p glyd --bin glyd
gpu||cargo test --profile ci --all-targets -p glyd-gpu --no-run
engine||cargo test --profile ci -p glyd-engine --no-run && cargo run --profile ci -q -p glyd-engine -- --version && cargo test --profile ci -p glyd --test cli_engine_program --no-run
engine-release||cargo test --profile ci -p glyd-engine --no-default-features --no-run
lint|export CARGO_PROFILE_RELEASE_LTO=false|cargo clippy --workspace --all-targets -- -D warnings && cargo clippy -p glyd-engine --no-default-features --all-targets -- -D warnings && cargo check -p glyd-engine --lib --no-default-features --target wasm32-unknown-unknown
msrv|export RUSTUP_TOOLCHAIN=$msrv|cargo check --workspace --exclude 'starlings-*' --all-targets" ;;
  # (ci.yml's platform and platform-release jobs on aarch64 Linux)
  arm64) builds="platform-codec||cargo build --profile ci -p glyd --bin glyd && cargo build --profile ci -p glyd-store && cargo test --profile ci -p glyd -p glyd-store -p glyd-gpu --lib --bins --no-run
platform-engine||cargo test --profile ci -p glyd-engine --no-run
platform-engine-release||cargo test --profile ci -p glyd-engine --no-default-features --no-run" ;;
esac

built=""
while IFS='|' read -r name envs cmds; do
  [ -n "$name" ] || continue
  say "build $name"
  s=$(date +%s)
  R mkdir -p "$warm/$name"
  if R bash -c "set -euo pipefail; cd '$ws'; ${envs:-:}; rm -rf target; ln -s '$warm/$name' target; $cmds && ${cmds%% && *}" < /dev/null; then
    built="$built $name"; say "build $name: $(($(date +%s) - s)) s, $(du -sh "$warm/$name" | cut -f1)"
  else
    # (main that does not build or pass clippy: the build is kept as far as it got, its dependencies at least, and not checked below)
    say "build $name FAILED after $(($(date +%s) - s)) s: kept as far as it got"
  fi
done <<< "$builds"
if [ -z "$built" ]; then say "no build succeeded"; exit 1; fi

# A job's start, done here: a fresh checkout (every file new), warm-target.sh, the job's first command: cargo must build nothing
say "check: a job's fresh checkout and first command build nothing"
checkout
while IFS='|' read -r name envs cmds; do
  case " $built " in *" $name "*) ;; *) continue ;; esac
  log=/var/log/glyd-image-check-$name.log
  if ! R bash -c "set -euo pipefail; cd '$ws'; glyd-warm-target '$name'; ${envs:-:}; export CARGO_TERM_VERBOSE=true CARGO_TERM_COLOR=never; ${cmds%% && *}" < /dev/null > "$log" 2>&1; then
    say "check $name: the commands failed"; tail -n 15 "$log" | cut -c1-230 | sed 's/^/glyd-image: | /' > /dev/console
    exit 1
  fi
  fresh=$(grep -cE '^ +Fresh ' "$log" || true)
  if grep -qE '^ +(Compiling|Checking|Dirty) ' "$log"; then
    say "check $name: NOT fresh ($fresh fresh):"; grep -E '^ +(Dirty|Compiling|Checking) ' "$log" | head -8 | cut -c1-230 | sed 's/^ */glyd-image: | /' > /dev/console
    exit 1
  fi
  say "check $name: $fresh units fresh, none built"
done <<< "$builds"

say "tidy"
R rm -rf /home/runner/actions-runner/_work /home/runner/.cache
rm -rf /tmp/* /var/tmp/* /root/.cache /var/log/glyd-image-build.log /var/log/glyd-image-check-*.log
printf 'glyd-ci-linux-%s main=%s built=%s rust=%s,%s runner=%s\n' "$arch" "$COMMIT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$channel" "$msrv" "$v" > /etc/glyd-ci-image
# (as Canonical's image: each machine gets its own machine id and SSH host keys at its first boot)
truncate -s 0 /etc/machine-id
rm -f /etc/ssh/ssh_host_*
# (the boot after the image's snapshot is this machine's last; on a runner, another machine, this does nothing)
mkdir -p /var/lib/cloud/scripts/per-boot
printf '#!/bin/sh\n# (the machine the CI image was built on ends at its boot after the snapshot)\n[ "$(cloud-init query instance_id 2> /dev/null)" = "%s" ] && shutdown -h now\nexit 0\n' \
  "$(cloud-init query instance_id)" > /var/lib/cloud/scripts/per-boot/glyd-image-done
chmod 755 /var/lib/cloud/scripts/per-boot/glyd-image-done
say "disk: $(df -h --output=used,size / | tail -1 | tr -s ' '), warm $(du -sh "$warm" | cut -f1)"
sync
# (should the image never be made, the machine ends anyway)
shutdown -h +90
say "done: $(cat /etc/glyd-ci-image)"
