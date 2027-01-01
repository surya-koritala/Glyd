import { GlydCopy } from "@opencode/util/glyd-copy"
import path from "node:path"
import { onCleanup } from "solid-js"
import { useTuiPaths } from "../context/runtime"
import { useToast } from "../ui/toast"

/** Says once where the chats were copied to, before this version changed their database. The program behind the screen makes the copy as it starts: it is looked for a while. */
export function useGlydCopy() {
  const paths = useTuiPaths()
  const toast = useToast()
  let looks = 30
  const timer = setInterval(() => {
    const words = GlydCopy.told(path.dirname(paths.worktree))
    if (words) toast.show({ variant: "info", message: words, duration: 20_000 })
    if (words || --looks === 0) clearInterval(timer)
  }, 2_000)
  onCleanup(() => clearInterval(timer))
}
