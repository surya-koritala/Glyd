// A terminal's screen as a person sees it: what a program wrote, put where it goes. Of the control codes it knows those that move the cursor, take text away and
// scroll, which is what a full-screen program draws with; colours and the rest are passed over.
export class Screen {
  private lines: string[][]
  private kept: { lines: string[][]; x: number; y: number } | undefined
  private x = 0
  private y = 0
  private top = 0
  private bottom: number
  private saved = { x: 0, y: 0 }
  private rest = ""
  /** What the program asked its terminal, answered as one does (a pseudo console of Windows answers by itself). */
  private readonly answer: (text: string) => void

  constructor(
    readonly cols: number,
    readonly rows: number,
    answer: (text: string) => void = () => {},
  ) {
    this.lines = this.empty()
    this.bottom = rows - 1
    this.answer = answer
  }

  private empty = () => Array.from({ length: this.rows }, () => this.blank())
  private blank = () => Array.from({ length: this.cols }, () => " ")

  private down() {
    if (this.y !== this.bottom) return void (this.y = Math.min(this.y + 1, this.rows - 1))
    this.lines.splice(this.top, 1)
    this.lines.splice(this.bottom, 0, this.blank())
  }

  write(text: string) {
    // (a code that came in two pieces waits for its second)
    const all = this.rest + text
    this.rest = ""
    let at = 0
    while (at < all.length) {
      const c = all[at]!
      if (c === "\x1b") {
        const code = /^\x1b(?:\[([0-?]*)[ -/]*([@-~])|\][^\x07\x1b]*(?:\x07|\x1b\\)|[P_^X][^\x1b]*\x1b\\|[()*+#%][^]|([0-Z\\^-~]))/.exec(all.slice(at, at + 4096))
        if (!code) {
          if (all.length - at < 4096) this.rest = all.slice(at)
          else at++
          if (this.rest) return
          continue
        }
        at += code[0].length
        if (code[2]) this.control(code[1]!, code[2])
        else if (code[3]) this.escape(code[3])
        continue
      }
      at++
      if (c === "\n") this.down()
      else if (c === "\r") this.x = 0
      else if (c === "\b") this.x = Math.max(0, this.x - 1)
      else if (c === "\t") this.x = Math.min(this.cols - 1, (this.x & ~7) + 8)
      else if (c >= " " && c !== "\x7f") {
        // (one place for each code point: the wide ones that a person reads here are few)
        const point = String.fromCodePoint(all.codePointAt(at - 1)!)
        at += point.length - 1
        if (/^[\u0300-\u036f\u200b-\u200f\ufe00-\ufe0f]/.test(point)) continue
        if (this.x >= this.cols) {
          this.x = 0
          this.down()
        }
        this.lines[this.y]![this.x++] = point
      }
    }
  }

  private escape(code: string) {
    if (code === "7") this.saved = { x: this.x, y: this.y }
    else if (code === "8") [this.x, this.y] = [this.saved.x, this.saved.y]
    else if (code === "M") {
      if (this.y !== this.top) return void (this.y = Math.max(0, this.y - 1))
      this.lines.splice(this.bottom, 1)
      this.lines.splice(this.top, 0, this.blank())
    } else if (code === "D") this.down()
    else if (code === "c") [this.lines, this.x, this.y] = [this.empty(), 0, 0]
  }

  private control(words: string, code: string) {
    if (/^[<=>?]/.test(words)) {
      if (/^\?(?:1049|1047|47)$/.test(words) && code === "h") {
        this.kept ??= { lines: this.lines, x: this.x, y: this.y }
        this.lines = this.empty()
      } else if (/^\?(?:1049|1047|47)$/.test(words) && code === "l" && this.kept) {
        ;({ lines: this.lines, x: this.x, y: this.y } = this.kept)
        this.kept = undefined
      } else if (words === "?" && code === "u") this.answer("\x1b[?0u")
      return
    }
    const given = words.split(";").map((one) => Number.parseInt(one) || 0)
    const n = Math.max(1, given[0]!)
    const line = this.lines[this.y]!
    const clamp = (value: number, most: number) => Math.min(Math.max(0, value), most - 1)
    this.x = Math.min(this.x, this.cols - (code === "m" ? 0 : 1))
    if (code === "H" || code === "f") [this.y, this.x] = [clamp(n - 1, this.rows), clamp((given[1] || 1) - 1, this.cols)]
    else if (code === "A") this.y = clamp(this.y - n, this.rows)
    else if (code === "B" || code === "e") this.y = clamp(this.y + n, this.rows)
    else if (code === "C" || code === "a") this.x = clamp(this.x + n, this.cols)
    else if (code === "D") this.x = clamp(this.x - n, this.cols)
    else if (code === "E" || code === "F") [this.x, this.y] = [0, clamp(this.y + (code === "E" ? n : -n), this.rows)]
    else if (code === "G" || code === "`") this.x = clamp(n - 1, this.cols)
    else if (code === "d") this.y = clamp(n - 1, this.rows)
    else if (code === "K") line.fill(" ", given[0] === 0 ? this.x : 0, given[0] === 1 ? this.x + 1 : this.cols)
    else if (code === "J") {
      if (given[0]! >= 2) this.lines = this.empty()
      else if (given[0] === 1) {
        for (let y = 0; y < this.y; y++) this.lines[y] = this.blank()
        line.fill(" ", 0, this.x + 1)
      } else {
        line.fill(" ", this.x)
        for (let y = this.y + 1; y < this.rows; y++) this.lines[y] = this.blank()
      }
    } else if (code === "X") line.fill(" ", this.x, this.x + n)
    else if (code === "P") this.lines[this.y] = [...line.slice(0, this.x), ...line.slice(this.x + n), ...this.blank()].slice(0, this.cols)
    else if (code === "@") this.lines[this.y] = [...line.slice(0, this.x), ...this.blank().slice(0, n), ...line.slice(this.x)].slice(0, this.cols)
    else if (code === "r") [this.top, this.bottom, this.x, this.y] = [n - 1, (given[1] || this.rows) - 1, 0, 0]
    else if (code === "L" || code === "S" || code === "M" || code === "T") {
      const from = code === "L" || code === "M" ? this.y : this.top
      for (let i = 0; i < Math.min(n, this.rows); i++) {
        const goes = code === "M" || code === "S"
        this.lines.splice(goes ? from : this.bottom, 1)
        this.lines.splice(goes ? this.bottom : from, 0, this.blank())
      }
    } else if (code === "s") this.saved = { x: this.x, y: this.y }
    else if (code === "u") [this.x, this.y] = [this.saved.x, this.saved.y]
    else if (code === "n" && given[0] === 6) this.answer(`\x1b[${this.y + 1};${this.x + 1}R`)
    else if (code === "c") this.answer("\x1b[?62;22c")
  }

  /** The lines of the screen, without the blank ones at the end and the spaces after each. */
  text() {
    return this.lines
      .map((line) => line.join("").trimEnd())
      .join("\n")
      .trimEnd()
  }
}
