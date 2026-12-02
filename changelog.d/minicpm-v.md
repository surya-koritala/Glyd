- MiniCPM-V's text model runs: MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR (`minicpmv4_6`, `minicpmv4_7`, `minicpm_ocr`) are in the Qwen3.5 layout's
  row by their wrapper's model type, dense or with experts, so `glyd fit`, `run` and `serve` take them as they take that layout. Their vision tower and
  the merger into the text model's width are not read: the model reads no images.
- `glyd fit` sizes MiniCPM-V 4.7 as the text model it runs: the 1B's 2.0 GB of bf16 (of 3.1 GB of files) at penguin on one GPU over 32,768 tokens,
  from a laptop's RTX 4060 to an H100; the 35B-A3B's 69.3 GB (of 70.4 GB) at penguin on one H100 or A100 of 80 GB, and on an RTX 4080 SUPER with its
  experts in the computer's memory.
- A small random model of the layout under MiniCPM-OCR's wrapper is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`
  (`minicpm`). On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
