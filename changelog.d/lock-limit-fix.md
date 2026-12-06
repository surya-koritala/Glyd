- The warning of `--load-mode lock` under a lock limit that is too low, and `glyd doctor`'s `locked memory` line, say on Linux each
  thing to run to raise the limit: `ulimit -l unlimited` in the shell that starts glyd, the line `* - memlock unlimited` in
  /etc/security/limits.conf where the hard limit is lower, `--ulimit memlock=-1:-1` for a container, and `LimitMEMLOCK=infinity`
  under `[Service]` in the service's unit with the two `systemctl --user` commands that apply it. The server still warns and serves.
