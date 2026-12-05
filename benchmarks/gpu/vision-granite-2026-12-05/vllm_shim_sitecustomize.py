# vLLM 0.30.0 beside transformers 5.18.0 on this machine: vLLM imports two names of transformers Pixtral model that transformers has since
# renamed or dropped (vLLM LLaVA module imports its Pixtral one, and Granite Vision reuses a helper of the LLaVA module). The renamed class is
# given its old name; the dropped function is given a stand-in that refuses to run (Granite Vision never calls it). Nothing is installed.
try:
    import transformers.models.pixtral.modeling_pixtral as _m
    if not hasattr(_m, "PixtralRotaryEmbedding") and hasattr(_m, "PixtralVisionRotaryEmbedding"):
        _m.PixtralRotaryEmbedding = _m.PixtralVisionRotaryEmbedding
    if not hasattr(_m, "position_ids_in_meshgrid"):
        def _refuse(*a, **k):
            raise RuntimeError("position_ids_in_meshgrid: a stand-in for a name this transformers has no longer")
        _m.position_ids_in_meshgrid = _refuse
except Exception:
    pass
