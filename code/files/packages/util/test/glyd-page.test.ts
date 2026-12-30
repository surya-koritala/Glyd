import { expect, test } from "bun:test"
import { given, is } from "../src/glyd-page"

test("the word is in a page that is opened as one, and in no answer to a script", () => {
  const html = '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<title>x</title>'
  const page = given(html, { "sec-fetch-dest": "document", "sec-fetch-mode": "navigate" })
  const word = /<meta name="glyd-page" content="([^"]+)">/.exec(page ?? "")?.[1]
  expect(word).toHaveLength(43)
  expect([is(word), is(`${word}x`), is(word!.toLowerCase()), is(""), is(undefined)]).toEqual([true, false, false, false, false])
  for (const dest of ["empty", "iframe", "embed", "object", "serviceworker", undefined])
    expect(given(html, { "sec-fetch-dest": dest, "sec-fetch-mode": "navigate" })).toBeUndefined()
  expect(given(html, { "sec-fetch-dest": "document", "sec-fetch-mode": "cors" })).toBeUndefined()
})
