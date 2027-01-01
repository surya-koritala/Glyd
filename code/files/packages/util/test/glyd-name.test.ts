import { expect, test } from "bun:test"
import { plain, plainly } from "../src/glyd-name.js"

test("a model is called by plain words", () => {
  for (const [id, name] of [
    ["qwen4:35b-a3b:kestrel", "Qwen 4 35B, high quality"],
    ["qwen3.8:27b", "Qwen 3.8 27B"],
    ["qwen3.8:flash-next:hummingbird", "Qwen 3.8 Flash Next, smallest"],
    ["glm:5.3-flash", "GLM 5.3 Flash"],
    ["muse-glimmer:1.5-30b:wren", "Muse Glimmer 1.5 30B, small"],
    ["deepseek:v4-flash", "DeepSeek V4 Flash"],
    ["granite4.2:8b:penguin", "Granite 4.2 8B, full quality"],
    ["glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren", "NVIDIA Nemotron 3.5 Lightning 30B, small"],
    ["google/gemma-4-E4B-it", "Gemma 4 E4B"],
    ["gemma-4-e4b-it-Q4_K_M.gguf", "Gemma 4 E4B Q4 K M"],
    ["my-model", "My Model"],
    ["1234", "1234"],
  ] as const)
    expect(plain(id)).toBe(name)
})

test("the level Glyd runs it at goes over the one in its name, and two of one name are told apart", () => {
  expect(plain("qwen4:35b-a3b", "linnet")).toBe("Qwen 4 35B, good quality")
  expect(plain("qwen4:35b-a3b", "as released")).toBe("Qwen 4 35B")
  expect([...plainly([{ id: "qwen4:35b" }, { id: "Qwen/Qwen4-35B-A3B" }, { id: "qwen4:35b:wren" }]).values()]).toEqual([
    "Qwen 4 35B (qwen4:35b)",
    "Qwen 4 35B (Qwen/Qwen4-35B-A3B)",
    "Qwen 4 35B, small",
  ])
})
