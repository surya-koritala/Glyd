- `glyd cluster`: while a stage loads its engine again (after the engine stopped), requests are refused at once as not
  ready (503, to be tried again) instead of failing after 10 seconds as lost, and the next request after the load is
  served; the first machine learns at once when a stage stops serving and when it serves again. `join` and `up` no longer
  restart a stage's whole daemon while its engine loads again.
