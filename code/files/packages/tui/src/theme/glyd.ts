// Glyd's colours, Glyd Code's own theme: a file of the form of OpenCode's own (assets/v2/opencode.json, MIT) with the colours of Glyd's site.
import { parseThemeDocument, type ModeDefinition, type ThemeDocument } from "@opencode/theme/tui"
import glyd from "./assets/v2/glyd.json" with { type: "json" }

type BothModes = ThemeDocument & { readonly light: ModeDefinition; readonly dark: ModeDefinition }

/** The blues of a terminal of 256 colours: ones it has. (The nearest it would find itself for the dark ground's blue is a violet.) */
const blues = {
  dark: { "200": "#afafd7", "300": "#8787af", "400": "#5f87ff", "500": "#5f5fd7", "600": "#00005f" },
  light: { "200": "#5f5f87", "300": "#8787af", "400": "#005fd7", "500": "#87afff", "600": "#d7d7ff" },
}
const withFew = {
  ...glyd,
  dark: { ...glyd.dark, hue: { ...glyd.dark.hue, blue: { ...glyd.dark.hue.blue, ...blues.dark } } },
  light: { ...glyd.light, hue: { ...glyd.light.hue, blue: { ...glyd.light.hue.blue, ...blues.light } } },
}

let fewColours = false
const parsed = new Map<boolean, BothModes>()

/** Says whether the terminal has 256 colours only, and whether that is news. */
export function setFewColours(value: boolean) {
  const news = fewColours !== value
  fewColours = value
  return news
}

/** The default theme, "glyd", for the terminal's colours. */
export function getGlydTheme(few = fewColours): BothModes {
  const known = parsed.get(few) ?? (parseThemeDocument(few ? withFew : glyd, "glyd") as BothModes)
  parsed.set(few, known)
  return known
}
