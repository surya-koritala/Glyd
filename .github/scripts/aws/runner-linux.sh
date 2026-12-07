#!/bin/bash
# The first boot of a Linux CI runner (Ubuntu 24.04, x86_64 or aarch64), the user data .github/scripts/aws/runners.sh launches it with: the tools the jobs
# that run here use (a C compiler, libclang for bindgen, zstd for actions/cache, rustup with the pinned toolchain), the Actions runner as a service of a
# user `runner` (passwordless sudo, as on GitHub's machines; /home/runner/work as there), registered for this repository with the pool's label. The machine
# ends itself (it was launched to terminate at its own shutdown) when its runner has had no job for __IDLE_MIN__ minutes, and __HARD_MIN__ minutes after it
# starts whatever happens. Each step is written to the serial console (aws ec2 get-console-output) as a line that starts with "glyd-runner:".
shutdown -h +__HARD_MIN__
say() { echo "glyd-runner: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-runner.log > /dev/console; }
exec >> /var/log/glyd-runner-setup.log 2>&1
set -euxo pipefail
trap 'say "setup FAILED at line $LINENO; the machine ends now"; shutdown -h now' ERR
say "boot"
imds=$(curl -fsS -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
id=$(curl -fsS -H "X-aws-ec2-metadata-token: $imds" http://169.254.169.254/latest/meta-data/instance-id)
case "$(dpkg --print-architecture)" in amd64) arch=x64 ;; arm64) arch=arm64 ;; esac

useradd -m -s /bin/bash runner
echo 'runner ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/runner
chmod 440 /etc/sudoers.d/runner

say "packages"
export DEBIAN_FRONTEND=noninteractive
apt-get -o DPkg::Lock::Timeout=600 update -q
apt-get -o DPkg::Lock::Timeout=600 install -yq --no-install-recommends build-essential pkg-config clang libclang-dev zstd jq unzip file git curl ca-certificates

say "rust"
sudo -u runner -H bash -c "curl --proto '=https' --tlsv1.2 -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.97.1 -c clippy -c rustfmt"

say "runner"
mkdir -p /home/runner/actions-runner && cd /home/runner/actions-runner
v=$(curl -fsSL --retry 5 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//')
curl -fsSL --retry 5 -o runner.tgz "https://github.com/actions/runner/releases/download/v${v}/actions-runner-linux-${arch}-${v}.tar.gz"
tar xzf runner.tgz && rm runner.tgz
chown -R runner:runner /home/runner
set +x
sudo -u runner -H env PATH="/home/runner/.cargo/bin:$PATH" ./config.sh --unattended --url https://github.com/__REPO__ --token "__TOKEN__" \
  --name "__POOL__-$id" --labels "__POOL__" --work /home/runner/work --replace
set -x
./svc.sh install runner
./svc.sh start

# The idle stop: every minute, a runner with no job (no Runner.Worker process) adds a minute; a job sets it back to nought. At __IDLE_MIN__, the runner's
# service stops first (so no job is handed to a machine on its way out) and, if no job started in between, the machine ends.
cat > /usr/local/bin/glyd-idle-stop <<'W'
#!/bin/bash
f=/var/run/glyd-idle
say() { echo "glyd-runner: $(date -u +%H:%M:%S) $*" | tee -a /var/log/glyd-runner.log > /dev/console; }
if pgrep -f 'Runner\.Worker' > /dev/null; then echo 0 > $f; exit 0; fi
n=$(( $(cat $f 2>/dev/null || echo 0) + 1 )); echo $n > $f
say "idle $n of __IDLE_MIN__ minutes"
[ "$n" -lt __IDLE_MIN__ ] && exit 0
cd /home/runner/actions-runner && ./svc.sh stop > /dev/null 2>&1
if pgrep -f 'Runner\.Worker' > /dev/null; then ./svc.sh start > /dev/null 2>&1; echo 0 > $f; exit 0; fi
say "idle stop: the machine ends"
shutdown -h now
W
chmod +x /usr/local/bin/glyd-idle-stop
printf 'PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n* * * * * root /usr/local/bin/glyd-idle-stop\n' > /etc/cron.d/glyd-idle-stop
say "ready: __POOL__-$id"
