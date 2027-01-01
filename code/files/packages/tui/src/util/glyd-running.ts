// The command that the agent waits for: which of the conversation's it is, and what is said of it. (The page's own is in packages/desktop/plugins/glyd/running.js.)

/** A command of the server's list, as much of it as is read here. */
export type Shell = {
  readonly id: string
  readonly status: string
  readonly command: string
  readonly metadata: Readonly<Record<string, unknown>>
  readonly time: { readonly started: number }
}

/** A command is one that a person waits for after this long. */
export const SOON = 3_000

/** The first that runs and that a call of the agent waits for. `background`: the commands that go on beside it, which have a list of their own with a way to stop them. */
export function awaited<T extends Shell>(shells: readonly T[], background: ReadonlySet<string>): T | undefined {
  return shells
    .filter((one) => one.status === "running" && typeof one.metadata.callID === "string" && one.metadata.background !== true && !background.has(one.id))
    .toSorted((a, b) => a.time.started - b.time.started)[0]
}

/** A command in a line: its first, without the folder that it is run in. */
export function short(command: string) {
  const line = command.trim().split("\n", 1)[0]!.trim()
  return line.replace(/^cd\s+("[^"]*"|'[^']*'|[^\s&;|]+)\s*&&\s*/, "") || line
}

/** How long, as a clock says it: 0:07, 2:10, 1:02:10. */
export function clock(ms: number) {
  const all = Math.max(0, Math.floor(ms / 1000))
  const [hours, minutes, seconds] = [Math.floor(all / 3600), Math.floor(all / 60) % 60, all % 60]
  const two = (value: number) => String(value).padStart(2, "0")
  return hours > 0 ? `${hours}:${two(minutes)}:${two(seconds)}` : `${minutes}:${two(seconds)}`
}
