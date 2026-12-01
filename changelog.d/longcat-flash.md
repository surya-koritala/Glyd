- A LongCat-Flash release (`LongcatFlashForCausalLM`, whose config names no model type) is described: each of its layers is two latent attentions
  and two MLPs, then the shortcut-connected experts, which read the normed input of the layer's first MLP and add their output after its second.
  Its experts include ones that are the identity (a chosen one adds its weight times the input), chosen by one softmax over all of them, and its
  latent attentions scale their normed latents. The CPU reference computes all of it. The engine does not run it yet, and refuses it by the part it
  lacks first, the identity experts.
- LongCat-Flash-Lite and LongCat-Flash-Lite-Sparse are refused by name: their hashed n-gram embedding, averaged with the word embedding, has no
  kind yet.
