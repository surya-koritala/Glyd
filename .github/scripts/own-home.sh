#!/usr/bin/env bash
# On a self-hosted runner that runs as a person's own user (the owner's Mac): the job stops when its HOME is still that user's home, so that
# nothing after this step reads or writes there. .github/actions/pc-job gives the job its own home under the runner's temp folder, which the
# runner empties; this checks it did. Prints no path and nothing of the environment. Run by ci.yml's macOS jobs on the Mac.
set -euo pipefail
user=$(id -un)
# (the account's home as the system has it, not as the environment says: dscl on macOS, getent elsewhere)
if command -v dscl > /dev/null 2>&1; then
  real=$(dscl . -read "/Users/$user" NFSHomeDirectory | sed -n 's/^NFSHomeDirectory: *//p')
else
  real=$(getent passwd "$user" | cut -d: -f6)
fi
if [ -z "$real" ]; then echo "::error::the runner user's home could not be read: the job stops"; exit 1; fi
if [ -z "${HOME:-}" ] || [ "${HOME%/}" = "${real%/}" ]; then
  echo "::error::HOME is the runner user's own home (pc-job did not give the job its own): the job stops before it reads or writes there"; exit 1
fi
case "$HOME" in
  "${RUNNER_TEMP:?}"/*) echo "HOME is the job's own folder in the runner's temp folder, not the runner user's home" ;;
  *) echo "::error::HOME is not the job's own folder in the runner's temp folder: the job stops"; exit 1 ;;
esac
