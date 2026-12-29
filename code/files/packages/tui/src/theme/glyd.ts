// Glyd's colours, Glyd Code's own theme: a file of the form of OpenCode's own (assets/v2/opencode.json, MIT) with the colours of Glyd's site.
import { parseThemeDocument, type ModeDefinition, type ThemeDocument } from "@opencode/theme/tui"
import glyd from "./assets/v2/glyd.json" with { type: "json" }

type BothModes = ThemeDocument & { readonly light: ModeDefinition; readonly dark: ModeDefinition }

/** The greens of a terminal of 256 colours: ones it has. They stand under the theme's name "blue", its form's name for the accent. */
const greens = {
  dark: { "200": "#afd7d7", "300": "#5f8787", "400": "#5fd7af", "500": "#00875f", "600": "#005f5f" },
  light: { "200": "#5f8787", "300": "#87afaf", "400": "#00875f", "500": "#5fd7af", "600": "#d7ffd7" },
}
const withFew = {
  ...glyd,
  dark: { ...glyd.dark, hue: { ...glyd.dark.hue, blue: { ...glyd.dark.hue.blue, ...greens.dark } } },
  light: { ...glyd.light, hue: { ...glyd.light.hue, blue: { ...glyd.light.hue.blue, ...greens.light } } },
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
