- `glyd-engine towercheck` holds a tower layer to twice the CPU reference's own rounding noise (its bf16 rounding points against f32, printed
  beside each layer) where that is larger than the layer kind's bound. MiniCPM-V 4.7's window merge, whose MLP sums four times as long as a plain
  layer's, is within it on the release; every plain layer keeps its bound.
