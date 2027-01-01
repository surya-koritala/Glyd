import { GlydSpeed } from "../src/glyd-speed"
import { expect, test } from "bun:test"

const status = (made: number, running = 1, state = "writing") => ({ engine: { state, made }, running })

test("the count is of one reply that is being written", () => {
  expect(GlydSpeed.made(status(12))).toBe(12)
  for (const none of [undefined, {}, status(0), status(12, 2), status(12, 1, "idle"), { engine: { state: "writing" }, running: 1 }]) expect(GlydSpeed.made(none)).toBeUndefined()
})

test("the speed is told between tokens, without the wait before them and the tools between", () => {
  const meter = new GlydSpeed.Meter()
  // (four seconds with nothing written, then 100 tokens a second)
  for (const at of [0, 1_000, 2_000, 3_000, 4_000]) expect(meter.take(undefined, at)).toBeUndefined()
  expect(meter.take(40, 5_000)).toBeUndefined()
  expect(meter.take(140, 6_000)).toBe(100)
  expect(meter.take(240, 7_000)).toBe(100)
  // (slower from here on: the last seconds count now, and all of it for the last figure)
  for (const [at, made] of [[8_000, 260], [9_000, 280], [10_000, 300]] as const) meter.take(made, at)
  expect(meter.take(320, 11_000)).toBe(20)
  expect(Math.round(meter.last!)).toBe(47)
  // a tool runs: nothing new, no figure, and the last one stays
  expect(meter.take(320, 12_000)).toBeUndefined()
  expect(Math.round(meter.last!)).toBe(47)
  // (the next step begins anew)
  expect(meter.take(330, 60_000)).toBeUndefined()
  expect(meter.take(380, 61_000)).toBe(50)
  expect(meter.last).toBe(50)
})

test("too few tokens or too short a time tell nothing", () => {
  const meter = new GlydSpeed.Meter()
  meter.take(1, 0)
  expect(meter.take(8, 1_000)).toBeUndefined()
  expect(meter.take(500, 1_010)).toBe((499 * 1_000) / 1_010)
  const quick = new GlydSpeed.Meter()
  quick.take(1, 0)
  expect([quick.take(400, 300), quick.last]).toEqual([undefined, undefined])
  expect([GlydSpeed.words(118.4), GlydSpeed.words(7.42)]).toEqual(["118 tok/s", "7.4 tok/s"])
})
