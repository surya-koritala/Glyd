// Glyd's penguin and the name, for a terminal: pixels of half a character's height, drawn from the outline of docs/img/glyd-mark.svg. Our own file, not OpenCode's.
//
// A pixel is a digit in each table. `cover`: how much of it is drawn, 0 (the background) to 9. `ink`: how much of that is the ink, 0 (the filling) to 9,
// or e, the eye.
import { RGBA } from "@opentui/core"

export type Art = { readonly cover: readonly string[]; readonly ink: readonly string[] }
export type Paint = { readonly ink: RGBA; readonly fill: RGBA }
/** Characters of one look. */
export type Run = { text: string; fg?: RGBA; bg?: RGBA }

const hex = (value: string) => RGBA.fromHex(value)
const eye = hex("#ffffff")
/** The mark's colours and the letters', on a dark ground and on a light one. */
export const paints = {
  dark: { mark: { ink: hex("#7499ff"), fill: hex("#f2f4fa") }, glyd: hex("#f2f4fa"), code: hex("#7499ff") },
  light: { mark: { ink: hex("#2445e6"), fill: hex("#e1e7fa") }, glyd: hex("#141826"), code: hex("#2445e6") },
  icon: { ink: hex("#2445e6"), fill: hex("#ffffff") },
}
/** The same for a terminal of 256 colours: colours it has. (The nearest it would find itself for the dark ground's blue is a violet.) */
export const few: typeof paints = {
  dark: { mark: { ink: hex("#5f87ff"), fill: hex("#ffffff") }, glyd: hex("#ffffff"), code: hex("#5f87ff") },
  light: { mark: { ink: hex("#005fd7"), fill: hex("#d7d7ff") }, glyd: hex("#1c1c1c"), code: hex("#005fd7") },
  icon: { ink: hex("#005fd7"), fill: hex("#ffffff") },
}

const mix = (from: RGBA, to: RGBA, share: number) =>
  RGBA.fromValues(from.r + (to.r - from.r) * share, from.g + (to.g - from.g) * share, from.b + (to.b - from.b) * share)

/**
 * The lines of `art` on `ground`. `soft`: the terminal has 24-bit colour, and an edge's pixel is a mixture; else a pixel is drawn or not, by its half, in
 * one of the two colours.
 */
export function lines(art: Art, paint: Paint, ground: RGBA, soft: boolean): Run[][] {
  const pixel = (row: number, column: number) => {
    const cover = Number(art.cover[row]?.[column] ?? 0) / 9
    if (soft ? cover === 0 : cover < 0.5) return undefined
    const kind = art.ink[row]![column]!
    const share = Number(kind) / 9
    const colour = kind === "e" ? eye : mix(paint.fill, paint.ink, soft ? share : Math.round(share))
    return soft ? mix(ground, colour, cover) : colour
  }
  return Array.from({ length: Math.ceil(art.cover.length / 2) }, (_, line) => {
    const runs: Run[] = []
    for (let column = 0; column < art.cover[0]!.length; column++) {
      const [top, bottom] = [pixel(line * 2, column), pixel(line * 2 + 1, column)]
      const same = top && bottom && top.equals(bottom)
      const next: Run = !top && !bottom ? { text: " " } : same ? { text: "█", fg: top } : top ? { text: "▀", fg: top, bg: bottom } : { text: "▄", fg: bottom }
      const last = runs.at(-1)
      if (last && last.text.at(-1) === next.text && last.fg === next.fg && last.bg === next.bg) last.text += next.text
      else runs.push(next)
    }
    return runs
  })
}

/** `art` as plain characters, for a place that has one colour. */
export const plain = (art: Art) =>
  Array.from({ length: Math.ceil(art.cover.length / 2) }, (_, line) =>
    Array.from(art.cover[0]!, (_, column) => {
      const [top, bottom] = [line * 2, line * 2 + 1].map((row) => Number(art.cover[row]?.[column] ?? 0) > 4)
      return top ? (bottom ? "█" : "▀") : bottom ? "▄" : " "
    }).join(""),
  )

/** The mark, 13 lines high: its outline, the hollow of the mark (chest and belly) filled, and the eye. */
export const whole: Art = {
  cover: [
    "00000006982000000",
    "00000399999920000",
    "00001999999999400",
    "00009999999920000",
    "00009999593000000",
    "00029999970000000",
    "00039999990000000",
    "00069999995000000",
    "00099999999000000",
    "00399999999900000",
    "00999999999900000",
    "00999999999960000",
    "05999999999990000",
    "07999999999990000",
    "09999999979990000",
    "09999999999990000",
    "09999999999990000",
    "19999999999990000",
    "39999999999990000",
    "19999999999990000",
    "09999999999990000",
    "00399999999990000",
    "00002999994980000",
    "00000002469991000",
    "00000069975578400",
    "00000000000000000",
  ],
  ink: [
    "00000099999000000",
    "000009999e9999000",
    "00009999999999900",
    "00009989999999000",
    "00099000099000000",
    "00000000090000000",
    "00000000299000000",
    "00000000999000000",
    "00000000999900000",
    "00000005999900000",
    "00000009999990000",
    "00000029999990000",
    "00000099999990000",
    "00000099999990000",
    "00000099970999000",
    "00000299900999000",
    "91000299800999000",
    "97000099000999000",
    "99000099000999000",
    "99000096000990000",
    "99800000000990000",
    "09800000000990000",
    "00000000001990000",
    "00000000499999000",
    "00000999999999999",
    "00009090000000000",
  ],
}

/** The mark, 9 lines high. */
export const small: Art = {
  cover: [
    "00003984000",
    "00069999980",
    "00099999200",
    "00399980000",
    "00599990000",
    "00999995000",
    "00999999000",
    "06999999500",
    "09999999900",
    "09999999900",
    "09999999900",
    "39999999900",
    "59999999900",
    "49999999900",
    "09999999900",
    "00099998900",
    "00000699940",
    "00000000000",
  ],
  ink: [
    "00009999000",
    "000999e9999",
    "00995899990",
    "00300099000",
    "00000099000",
    "00000299000",
    "00000999900",
    "00000999900",
    "00007999900",
    "00009999900",
    "00009907990",
    "90009907990",
    "90009705990",
    "97007003900",
    "99000000900",
    "00000008900",
    "00007999999",
    "00090990099",
  ],
}

/** The app's icon, 12 lines high: the mark in white on the blue square. */
export const icon: Art = {
  cover: [
    "002689999999999999986200",
    "049999999999999999999940",
    "299999999999999999999992",
    "699999999999999999999996",
    "899999999999999999999998",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "999999999999999999999999",
    "899999999999999999999998",
    "699999999999999999999996",
    "299999999999999999999992",
    "049999999999999999999940",
    "002689999999999999986200",
  ],
  ink: [
    "999999999999999999999999",
    "999999999996699999999999",
    "999999999700101899999999",
    "999999999000000019999999",
    "999999991077004999999999",
    "999999997999199999999999",
    "999999999999099999999999",
    "999999999999009999999999",
    "999999999992006999999999",
    "999999999990000999999999",
    "999999999950000899999999",
    "999999999900000399999999",
    "999999999900000099999999",
    "999999999700190099999999",
    "999999999600980099999999",
    "999996799700990099999999",
    "999996199903990099999999",
    "999997099909990099999999",
    "999999199999990299999999",
    "999999999999990599999999",
    "999999999999700099999999",
    "999999999921233339999999",
    "999999999999999999999999",
    "999999999999999999999999",
  ],
}

/** The name in letters of our own: circles and straight strokes of one thickness. */
export const glyd: Art = {
  cover: [
    "00000000990000000000000099",
    "00000000990000000000000099",
    "00000000990000000000000099",
    "03999990990990009900399999",
    "39999990990596039703999999",
    "99202990990099089309920299",
    "99000990990069599009900099",
    "99202990990019997009920299",
    "39999990990008993003999999",
    "03999990990002990000399999",
    "01000990000004960000000000",
    "69303990000008920000000000",
    "39999930000009900000000000",
    "03999300000000000000000000",
  ],
  ink: [
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
    "99999999999999999999999999",
  ],
}

/** The second word of the name. */
export const code: Art = {
  cover: [
    "000000000000000000009900000000",
    "000000000000000000009900000000",
    "000000000000000000009900000000",
    "039993003999300039999900399930",
    "399999039999930399999903999993",
    "992023099202990992029909920299",
    "990000099000990990009909999999",
    "992023099202990992029909920022",
    "399999039999930399999903999940",
    "039993003999300039999900399910",
    "000000000000000000000000000000",
    "000000000000000000000000000000",
    "000000000000000000000000000000",
    "000000000000000000000000000000",
  ],
  ink: [
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
    "999999999999999999999999999999",
  ],
}
