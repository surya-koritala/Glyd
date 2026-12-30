// Glyd's settings for the page that `glyd code --web` opens. They are no plugin's RPC: this program's plugins cannot call them. A request has to come from this
// server's own page, in a browser signed in to it: with the browser's own word that the page is of this very address, and with the word that this server put into the
// page (`GlydPage`), which the page's own part of Glyd sends and no plugin of the page has.
export * as GlydSettings from "./glyd-settings"

import { GlydPage } from "@opencode/util/glyd-page"
import { GlydScreen } from "@opencode/util/glyd-screen"

/** The id under which the page asks. */
export const id = "glyd-settings"

const calls = ["show", "fits", "check", "save", "load", "try", "file", "keep", "back"]

/** Whether the page which asks is this server's own, as the browser says and as the page shows. */
export function own(headers: Readonly<Record<string, string | undefined>>) {
  if (!GlydPage.is(headers["x-glyd-page"])) return false
  const { origin, host } = headers
  const site = headers["sec-fetch-site"]
  if (!origin || !host || !URL.canParse(origin)) return false
  return new URL(origin).host === host && (site === undefined || site === "same-origin")
}

/** The answer to the page's `method`: what Glyd said, or what stands in the way. */
export async function call(headers: Readonly<Record<string, string | undefined>>, method: string, input: unknown, ask = GlydScreen.settings) {
  if (!own(headers)) return { trouble: "Glyd's settings are changed from Glyd Code's own page alone." }
  if (!calls.includes(method)) return { trouble: `Glyd's settings have no ${method}.` }
  return ask({ ...(typeof input === "object" ? input : {}), do: method })
}
