#!/bin/bash
# The first boot of a Linux CI runner (Ubuntu 24.04, x86_64 or aarch64), the user data .github/scripts/aws/runners.sh launches it with. As root: on the
# project's CI image (image-linux.sh, /etc/glyd-ci-image) everything is installed already, with a warm build of main for each kind of job; on Canonical's
# plain image (AWS_LINUX_*_AMI set back to it) the tools the jobs use (a C compiler, libclang for bindgen, zstd for actions/cache), a user `runner` with no
# sudo and rustup with the pinned toolchain in its home, and the Actions runner are installed here. Then, on both, a firewall rule that lets only root reach
# the instance metadata service (no job can read this user data back). Then the runner runs
# ONCE, as `runner`, from a just-in-time configuration: one job, after which GitHub removes the runner and the machine ends itself (it was launched to
# terminate at its own shutdown). It also ends when no job has come in __IDLE_MIN__ minutes, and __HARD_MIN__ minutes after it starts whatever happens.
# Each step is written to the serial console (aws ec2 get-console-output) as a line that starts with "glyd-runner:".
shutdown -h +__HARD_MIN__
umask 077
say() { echo "glyd-runner: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-runner.log > /dev/console; }
exec >> /var/log/glyd-runner-setup.log 2>&1
set -euo pipefail
trap 'say "setup FAILED at line $LINENO; the machine ends now"; shutdown -h now' ERR
say "boot"
# (the runner's one-use configuration: root's only, never in a log)
cat > /root/glyd-jit <<'JIT'
__JIT__
JIT
case "$(dpkg --print-architecture)" in amd64) arch=x64 ;; arm64) arch=arm64 ;; esac

if [ -s /etc/glyd-ci-image ]; then
  say "image: $(cat /etc/glyd-ci-image)"
else
  say "packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o DPkg::Lock::Timeout=600 update -q
  apt-get -o DPkg::Lock::Timeout=600 install -yq --no-install-recommends build-essential pkg-config clang libclang-dev zstd jq unzip file git curl ca-certificates iptables

  useradd -m -s /bin/bash runner
  chmod 755 /home/runner
  umask 022
  say "rust"
  runuser -u runner -- bash -c "curl --proto '=https' --tlsv1.2 -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.97.1 -c clippy -c rustfmt"

  say "runner"
  mkdir -p /home/runner/actions-runner && cd /home/runner/actions-runner
  v=$(curl -fsSL --retry 5 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//')
  curl -fsSL --retry 5 -o runner.tgz "https://github.com/actions/runner/releases/download/v${v}/actions-runner-linux-${arch}-${v}.tar.gz"
  tar xzf runner.tgz && rm runner.tgz
  chown -R runner:runner /home/runner
  umask 077
fi

# Only root reaches the metadata service from here on: a job runs as `runner` and cannot read the user data (nor change the rule: no sudo).
iptables -I OUTPUT -d 169.254.169.254 -m owner ! --uid-owner 0 -j REJECT
chmod 600 /var/log/glyd-runner.log /var/log/glyd-runner-setup.log

# The one job: the runner as `runner`, then the machine ends.
cat > /usr/local/bin/glyd-job <<'W'
#!/bin/bash
say() { echo "glyd-runner: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-runner.log > /dev/console; }
cfg=$(cat /root/glyd-jit); rm -f /root/glyd-jit
cd /home/runner/actions-runner
runuser -u runner -- env -i HOME=/home/runner USER=runner LOGNAME=runner LANG=C.UTF-8 \
  PATH=/home/runner/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin ./run.sh --jitconfig "$cfg"
say "runner exited ($?): the machine ends"
shutdown -h now
W
# The idle stop: a machine whose runner has not started a job (no Runner.Worker process) in __IDLE_MIN__ minutes ends.
cat > /usr/local/bin/glyd-idle-stop <<'W'
#!/bin/bash
f=/var/run/glyd-idle
say() { echo "glyd-runner: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-runner.log > /dev/console; }
[ -e /var/run/glyd-had-job ] && exit 0
if pgrep -f 'Runner\.Worker' > /dev/null; then touch /var/run/glyd-had-job; say "job started"; exit 0; fi
n=$(( $(cat $f 2>/dev/null || echo 0) + 1 )); echo $n > $f
say "no job yet: $n of __IDLE_MIN__ minutes"
[ "$n" -lt __IDLE_MIN__ ] && exit 0
systemctl stop glyd-job
say "idle stop: the machine ends"
shutdown -h now
W
chmod 700 /usr/local/bin/glyd-job /usr/local/bin/glyd-idle-stop
printf 'PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n* * * * * root /usr/local/bin/glyd-idle-stop\n' > /etc/cron.d/glyd-idle-stop
chmod 644 /etc/cron.d/glyd-idle-stop
systemd-run --unit=glyd-job --no-block /usr/local/bin/glyd-job
say "ready: __NAME__"
