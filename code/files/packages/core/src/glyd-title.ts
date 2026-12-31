// A conversation's title as a model of this computer writes it.
export * as GlydTitle from "./glyd-title.js"

/** What `text` says once its thinking is over: some models think aloud in the answer itself, though thinking is off for a title. Nothing where it only thinks. */
export const said = (text: string) => {
  const over = [...text.matchAll(/<\/(think|thinking|thought)>/gi)].at(-1)
  const after = over === undefined ? text : text.slice(over.index + over[0].length)
  const again = after.search(/<(think|thinking|thought)>/i)
  return again < 0 ? after : after.slice(0, again)
}
