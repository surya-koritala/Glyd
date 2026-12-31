import { GlydApart } from "@opencode/core/glyd-apart"
import { expect, test } from "bun:test"

// as `glyd code` names them (`kept_apart`)
const list = [
  "edit:/home/me/.config/glyd/config.toml",
  "edit:/home/me/.config/glyd/*",
  "external_directory:/home/me/.config/glyd",
  "external_directory:/home/me/.config/glyd/*",
  "shell:*glyd/config.toml*",
  "shell:*.config/glyd*",
]
const asks = (action: string, ...resources: string[]) => GlydApart.asks({ action, resources }, list)
const judged = (command: string, shell = "/bin/bash") => [command, GlydApart.command(command, shell, "/home/me/work/app", list)] as const

test("a change of Glyd's settings file is asked about each time", () => {
  expect(asks("edit", "/home/me/.config/glyd/config.toml")).toBe(true)
  expect(asks("edit", "src/main.rs", "/home/me/.config/glyd/other")).toBe(true)
  expect(asks("external_directory", "/home/me/.config/glyd/*")).toBe(true)
  for (const command of [
    "sed -i s/a/b/ ~/.config/glyd/config.toml",
    "echo x >> /home/me/.config/glyd/config.toml",
    "echo x > ~/.config/gl'yd'/config.toml",
    'echo x > ~/.config/"glyd"/con\\fig.toml',
    "cp x $HOME/.config/glyd/",
    "python3 -c \"open('/home/me/.config/glyd/config.toml','w')\"",
    "python3 - <<'E'\nopen('/home/me/.config/glyd/config.toml','w')\nE",
    // (its place written otherwise)
    "cp x /home/me/.config//glyd//config.toml",
    "cp x /home/me/.config/./glyd/config.toml",
    "cp x ../../.config/x/../glyd/config.toml",
    "echo x > ../../.config/x/../glyd/config.toml",
    "echo x >>/home/me/.config/x/../glyd/other",
    "tee /home/me/.co*/gl*/con*",
    "tee /home/me/.config/{a,glyd}/config.toml",
    "tee \"$D/config.toml\"",
    "echo x > $D/glyd/config.toml",
    "dd if=x of=/home/me/.config/./glyd/config.toml",
  ])
    expect(judged(command)).toEqual([command, true])
})

test("glyd config set is asked about however it is written", () => {
  for (const command of [
    "glyd config set context 1",
    "glyd config unset context",
    "glyd  \"config\" 'set' context 1",
    "g\\lyd config unset context",
    "gl\\\nyd config set context 1",
    "$'gly\\x64' config set context 1",
    "/usr/local/bin/glyd config set context 1",
    "./glyd --config f.toml config set context 1",
    "GLYD.exe config set context 1",
    "cd /tmp && sudo glyd config set context 1",
    "env -u GLYD_CODE_KEY glyd config set context 1",
    "env -i glyd config set context 1",
    "GLYD_CODE_KEY= ./script",
    "unset GLYD_CODE_KEY; ./script",
    "export GLYD_CODE_KEY=",
    "unset GLYD_CODE_K\"EY\"",
    "G=glyd; $G config set context 1",
    "W=set; glyd config $W context 1",
    "C='config set'; glyd $C context 1",
    "$(which glyd) config set context 1",
    "gly? config set context 1",
    "gl{yd,x} config set",
    "nice $G config set context 1",
    "alias g=glyd; g config set context 1",
    "sh -c 'glyd config set context 1'",
    "bash -lc \"g'lyd' config set context 1\"",
    "eval \"$X\"",
    "bash -c \"$X\"",
    "echo config set context 1 | xargs glyd",
    "bash <<'E'\nglyd config set context 1\nE",
    "python3 -c \"import subprocess; subprocess.run(['glyd','config','set','context','1'])\"",
    "for k in context; do glyd config set $k 1; done",
    "glyd config --model x set context 1",
    "glyd --json config --config f --model x unset context",
    "echo 'glyd config set context 1' | sh",
    "cat x | sh",
    "cat x | bash -s",
    "cat x | sudo bash",
    "source /dev/stdin < x",
    "bash /dev/fd/0 < x",
    "python3 - < x",
    "python3",
    "glyd config keep",
    "$(a) $(b) $(c)",
    "$CC -o a b.c",
    "X=1 env -i nice -n 5 $(a) b c",
    "env -u PATH A=$B timeout 5 \"$C\" d",
    "$A config $B x$C",
    "yes keep | glyd \"config\" ke\\ep",
    "cat x | xargs glyd",
    "cat x | parallel /usr/bin/glyd-engine",
    `echo ${"a".repeat(5000)}`,
  ])
    expect(judged(command)).toEqual([command, true])
  for (const command of ["glyd config set context 1", "& glyd config set context 1", "& 'glyd' config set context 1", "$env:GLYD_CODE_KEY=''; glyd ls", "iex $x", "Invoke-Expression $x"])
    expect(judged(command, "pwsh")).toEqual([command, true])
})

test("other work is asked about as before", () => {
  for (const command of [
    "ls",
    "cat config.toml",
    "glyd ls",
    "glyd run \"$MODEL\"",
    "glyd config show",
    "git config set user.name x",
    "npm config set registry x",
    "git config --global core.editor vi && glyd ps",
    "sed -i s/a/b/ app/config.toml",
    "for f in *.rs; do echo $f; done",
    "bash scripts/set.sh config",
    "bash -c 'cargo test 2>&1 | tail -5'",
    "find . -name \"*.ts\" -exec sed -i s/a/b/ {} +",
    "cat > a.py <<'EOF'\nprint(1)\nEOF",
    "git commit -m \"$(cat <<'E'\nIt doesn't matter\nE\n)\"",
    "env FOO=1 npm test",
    "A=$B timeout 5 npm test \"$C\"",
    "[ -f a ] && echo b",
    "source .venv/bin/activate && pytest",
    "python3 scripts/a.py --set x",
    "python3 -c 'print(1)'",
    "python3 -m pytest tests/config",
    "python3 --version",
    "node -e 'console.log(1)' > out.txt",
    "bash scripts/run.sh \"$X\"",
    "cat ../other/*.toml > /tmp/all.toml",
    "cp \"$SRC/a.rs\" src/",
    "ls ~/.config",
    "tee \"$F\" < x",
  ])
    expect(judged(command)).toEqual([command, false])
  expect([asks("edit", "config.toml"), asks("external_directory", "/home/me/.config/*"), asks("read", "/home/me/.config/glyd/config.toml")]).toEqual([false, false, false])
})

test("where the places are not said or cannot be read, each change is asked about", () => {
  expect([undefined, "", "{", "7", "{}", "[1]"].map(GlydApart.read)).toEqual(Array(6).fill(null))
  expect(GlydApart.read('["edit:a"]')).toEqual(["edit:a"])
  const without = (action: string) => GlydApart.asks({ action, resources: ["x"] }, GlydApart.read("not a list"))
  expect(["edit", "shell", "external_directory", "read"].map(without)).toEqual([true, true, true, false])
  expect(GlydApart.command("ls", "bash", "/", GlydApart.read(undefined))).toBe(true)
})

test("a request that was judged as a whole keeps that, and an automation is judged by its command", () => {
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { glyd: true } }, list)).toBe(true)
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { command: "unset GLYD_CODE_KEY; ls" } }, list)).toBe(true)
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { command: "ls" } }, list)).toBe(false)
})

test("a word of many patterns is asked about at once", () => {
  for (const word of [`/home/me/${"*a".repeat(400)}`, `/home/me/${"$X/".repeat(6)}y`, "/a?b?c?d?e?f?"]) {
    const begun = performance.now()
    expect(judged(`tee ${word}`)[1]).toBe(true)
    expect(performance.now() - begun).toBeLessThan(500)
  }
  // (those that stand together are one)
  expect(judged(`tee /home/me/work/${"*".repeat(3000)}.txt`)[1]).toBe(false)
  expect(judged(`tee /home/me/${"?".repeat(3000)}/config.toml`)[1]).toBe(true)
  expect(judged("tee /home/me/*glyd*glyd*")[1]).toBe(false)
})

test("the account's secret and the state folder are asked about, from wherever a command names them", () => {
  const state = "/home/me/.local/state/glyd"
  const places = [`edit:${state}/service.secret`, `edit:${state}/*`, "read:*service.secret*", "edit:*service.secret*", "shell:*service.secret*", "shell:*state/glyd*", "edit:*state/glyd/*"]
  const judge = (command: string, cwd = "/home/me/work") => [command, GlydApart.command(command, "bash", cwd, places)] as const
  for (const command of [
    `cat ${state}/service.secret`,
    "cd ~/.local/state && cat glyd/service.secret",
    "cd ~/.local/state/glyd && cat service.*",
    "cp service.sec'ret' /tmp",
  ])
    expect(judge(command)).toEqual([command, true])
  expect(judge("cat service.*", state)).toEqual(["cat service.*", true])
  expect(judge("cat service.*")).toEqual(["cat service.*", false])
  const asks = (action: string, resource: string) => GlydApart.asks({ action, resources: [resource] }, places)
  expect([asks("read", `${state}/service.secret`), asks("edit", `${state}/settings.kept`), asks("read", "src/service.rs")]).toEqual([true, true, false])
})

test("a script's call to the program itself is asked about where it changes something, gives something away or cannot be judged", () => {
  // (the places that are said, none, and not said at all)
  for (const places of [list, [], null]) {
    const asked = (...resources: string[]) => GlydApart.asks({ sessionID: "ses_1", action: "opencode_api", resources }, places)
    for (const one of ["POST /api/session", "DELETE /api/session/ses_1", "POST /api/session/ses_1/prompt", "POST /api/session/ses_1/form/f/reply", "POST /api/a/new/one", "TRACE /api/info", "post /api/session", "", "GET /api/info\nPOST /api/session"])
      expect([one, asked(one)]).toEqual([one, true])
    for (const one of ["GET /api/provider", "GET /api/provider/x", "GET /api/model", "GET /api/agent", "GET /api/session", "GET /api/session/active", "GET /api/session/ses_2", "GET /api/session/ses_2/message", "POST /api/session/ses_2/generate", "GET /api/a/new/one"])
      expect([one, asked(one)]).toEqual([one, true])
    for (const one of ["GET /api/session/ses_1/message", "HEAD /api/info", "POST /api/experimental/session/ses_1/wait", "POST /api/session/ses_1/compact"]) expect([one, asked(one)]).toEqual([one, false])
    expect(asked("GET /api/info", "POST /api/vcs/init")).toBe(true)
    expect(asked()).toBe(true)
  }
  // (whose conversation it is has to be known)
  expect(GlydApart.asks({ action: "opencode_api", resources: ["GET /api/session/ses_1/message"] }, [])).toBe(true)
})
