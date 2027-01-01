// A line in a chat that is the person's to read: what was left out of it, and what works otherwise than a project says (glyd-told.ts). It stands in the chat and is no part of what the model
// reads, which would answer it in place of their question.
export * as GlydLine from "./glyd-line.js"

/** What stands in its metadata, by which every way into Glyd Code knows it. */
export const NOTICE = "glyd"
export const is = (message: { readonly type: string; readonly metadata?: { readonly [key: string]: unknown } | undefined }) => message.type === "synthetic" && message.metadata?.["notice"] === NOTICE
