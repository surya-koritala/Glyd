// The model on this computer is the one that a person works with until they choose another (the rule and its reasons: core's glyd-own.ts).

/** Opened by `glyd code`, which gives out the model on this computer. */
export const opened = () => process.env.GLYD_CODE_AGAIN !== undefined

/** Whether a model may be worked with that the person did not choose. */
export const ownModel = (model: { readonly providerID: string }) => !opened() || model.providerID === "glyd"

/** What the window is called that asks before a chat goes to a provider that the project brings (core's files/: glyd-own.ts). Its first answer is No. */
export const THEIRS = "this project's provider"
