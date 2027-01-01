import { useRenderer } from "@opentui/solid"
import { appendToSessionPrompt } from "../component/prompt/draft-stash"
import { useClient } from "../context/client"
import { useData } from "../context/data"
import { useToast } from "../ui/toast"
import { usePromptRestore } from "./restore"

/**
 * After a No to a provider that the project brings: the question, which went to nobody, stands in the prompt again, and its turn is gone from the chat, as with one that is stopped before there is
 * an answer (component/prompt/index.tsx). Where anything else came after it in the chat, it stays where it is.
 */
export function useQuestionBack() {
  const client = useClient()
  const data = useData()
  const toast = useToast()
  const renderer = useRenderer()
  const restorePrompt = usePromptRestore()
  return async (sessionID: string) => {
    await client.api.experimental.session.wait({ sessionID })
    const messages = data.session.message.list(sessionID)
    const at = messages.findLastIndex((message) => message.type === "user")
    const message = messages[at]
    if (message?.type !== "user") return
    if (messages.slice(at + 1).some((item) => item.type === "shell" || item.type === "compaction" || item.type === "synthetic" || (item.type === "assistant" && item.content.length > 0))) return
    const restored = await restorePrompt(message)
    await client.api.session.revert.stage({ sessionID, messageID: message.id, files: false })
    await client.api.session.revert.commit({ sessionID })
    appendToSessionPrompt(sessionID, restored, renderer.widthMethod, { redoable: false })
    toast.show({ message: "Nothing was sent. Your question is in the prompt again. Other models are in /models.", variant: "info" })
  }
}
