- Unlimited OCR (`unlimited_ocr`, `unlimited-ocr`) is refused by name: its attention keeps the whole prompt beside a window over the tokens it writes,
  and Unlimited-OCR-2's DASH sparse attention picks blocks of keys by a router of its own; neither has a layer kind yet.
- Step5 (`step5_vl`, `step5`) is refused by name: its full layers' sparse attention, an indexer over keys compressed a block, has no layer kind yet.
