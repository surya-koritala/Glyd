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
const judged = (command: string, shell = "/bin/bash") => [command, GlydApart.command(command, shell, list)] as const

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
  ])
    expect(judged(command)).toEqual([command, true])
  for (const command of ["glyd config set context 1", "& glyd config set context 1", "& 'glyd' config set context 1", "$env:GLYD_CODE_KEY=''; glyd ls"])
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
    "$CC -o a b.c",
    "for f in *.rs; do echo $f; done",
    "bash scripts/set.sh config",
    "bash -c 'cargo test 2>&1 | tail -5'",
    "find . -name \"*.ts\" -exec sed -i s/a/b/ {} +",
    "cat > a.py <<'EOF'\nprint(1)\nEOF",
    "git commit -m \"$(cat <<'E'\nIt doesn't matter\nE\n)\"",
    "env FOO=1 npm test",
    "source .venv/bin/activate && pytest",
  ])
    expect(judged(command)).toEqual([command, false])
  expect([asks("edit", "config.toml"), asks("external_directory", "/home/me/.config/*"), asks("read", "/home/me/.config/glyd/config.toml")]).toEqual([false, false, false])
})

test("where the places are not said or cannot be read, each change is asked about", () => {
  expect([undefined, "", "{", "7", "{}", "[1]"].map(GlydApart.read)).toEqual(Array(6).fill(null))
  expect(GlydApart.read('["edit:a"]')).toEqual(["edit:a"])
  const without = (action: string) => GlydApart.asks({ action, resources: ["x"] }, GlydApart.read("not a list"))
  expect(["edit", "shell", "external_directory", "read"].map(without)).toEqual([true, true, true, false])
  expect(GlydApart.command("ls", "bash", GlydApart.read(undefined))).toBe(true)
})

test("a request that was judged as a whole keeps that, and an automation is judged by its command", () => {
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { glyd: true } }, list)).toBe(true)
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { command: "unset GLYD_CODE_KEY; ls" } }, list)).toBe(true)
  expect(GlydApart.asks({ action: "shell", resources: ["ls"], metadata: { command: "ls" } }, list)).toBe(false)
})
