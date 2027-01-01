import { afterEach, expect, test } from "bun:test"
import SidebarGlyd from "../src/feature-plugins/sidebar/glyd"

/** What the person is told as Glyd Code opens, with `says` in its environment. */
function opened(says?: string) {
  if (says === undefined) delete process.env.GLYD_CODE_SAYS
  else process.env.GLYD_CODE_SAYS = says
  const shown: { message: string }[] = []
  const context = { ui: { slot: () => () => {}, toast: { show: (toast: { message: string }) => void shown.push(toast) } } }
  void SidebarGlyd.setup(context as never)
  return shown.map((toast) => toast.message)
}
afterEach(() => void delete process.env.GLYD_CODE_SAYS)

test("what glyd code had to tell of this start is told once, and its tools do not have it", () => {
  const lines = ["Chat template (chat_template in your settings) isn't in use: no such file", "This project's instructions are long, so this chat uses 131,072 tokens"]
  expect(opened(JSON.stringify(lines))).toEqual([lines.join("\n")])
  expect(process.env.GLYD_CODE_SAYS).toBeUndefined()
  expect(opened()).toEqual([])
  for (const none of ["", "[]", "{}", "no list", "[1, null]"]) expect(opened(none)).toEqual([])
})
