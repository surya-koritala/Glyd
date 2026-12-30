//! Descriptions from config.json: whole tiny models against transformers (the config transformers wrote, logits of a prompt), and the
//! released configs of the recent families against their checkpoints' tensor lists.

use super::describe::describe;
use super::reference::model::RefModel;
use super::reference::testing::{assert_close, Fixture};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// The tiny model's description reads exactly the fixture's tensors, and its logits are transformers'.
fn model(case: &str, tol: f32) {
    let f = Fixture::load(case);
    let mut d = describe(&f.j["config"]).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
    let want: BTreeSet<String> = f.j["tensors"].as_object().unwrap().keys().cloned().collect();
    assert_eq!(d.names(), want, "{case}: the weight map");
    // (each shape the description gives is the tensor's: a loader by the kinds and a random model read them)
    for (n, s) in &d.shapes {
        let got: Vec<usize> =
            f.j["tensors"][n]["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        assert_eq!(&got, s, "{case}: the shape of {n}");
    }
    // (transformers in float32: every bf16 rounding point the description gives as the family's release rounds, off: `ModelDesc::f32_arithmetic`)
    d.desc.f32_arithmetic();
    let src = |n: &str| f.j["tensors"].get(n).map(|_| f.tensor(n));
    let mut m = RefModel::load(&d, &src).unwrap();
    let toks: Vec<u32> = f.j["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let got: Vec<f32> = m.forward(&toks, 0).unwrap().concat();
    assert_close(&got, &f.f32s("output"), tol, case);
}

const MODEL_TOL: f32 = 1e-5;

/// The full-size GLM layout's description gives every tensor it names a shape (what a loader by the kinds and a random model of the layout read); `model`
/// holds each to the recorded checkpoint's.
#[test]
fn glm53_model_shapes_every_tensor() {
    let f = Fixture::load("glm53_model");
    let d = describe(&f.j["config"]).unwrap_or_else(|e| panic!("{}", e.msg));
    let missing: Vec<String> = d.names().into_iter().filter(|n| !d.shapes.contains_key(n)).collect();
    assert!(missing.is_empty(), "no shape for {missing:?}");
}

/// The full-size GLM family's shape with an indexer that drops tokens and a layer whose indexer is shared: the recorded fixture's model, its
/// `index_topk` cut to 4 of its prompt's 7 tokens and its second layer's indexer made `shared`. The reference's model lends the first layer's picks
/// to the second (`RefModel::share_into`): each query keeps the same tokens in both, 4 at most; while every token is kept the logits are the
/// recorded ones, and past that they are not. This is NOT a check against transformers: no fixture of this model was recorded
/// (reference/mla.rs says what one takes).
#[test]
fn glm53_model_with_fewer_picks_and_a_shared_layer_runs_on_the_reference() {
    use super::reference::SeqState;
    let f = Fixture::load("glm53_model");
    let mut cfg = f.j["config"].clone();
    cfg["index_topk"] = 4.into();
    cfg["indexer_types"] = serde_json::json!(["full", "shared", "full"]);
    let mut d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    d.desc.f32_arithmetic();
    let src = |n: &str| f.j["tensors"].get(n).map(|_| f.tensor(n));
    let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
    let toks: Vec<u32> = f.j["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let (want, mut got) = (f.f32s("output"), Vec::new());
    let vocab = want.len() / toks.len();
    for (t, &tok) in toks.iter().enumerate() {
        let row = m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("token {t}: {}", e.msg)).concat();
        // (a layer's mixer is its first block: blocks 0, 2 and 4)
        let picks = |b: usize| match m.layers[b].seqs.get(&0) {
            Some(SeqState::Mla(c)) => c.picks.clone(),
            _ => panic!("block {b} has no latent cache"),
        };
        assert_eq!(picks(0), picks(2), "token {t}: the shared layer's picks are the layer's before it");
        assert_eq!((picks(0).len(), picks(4).len()), ((t + 1).min(4), (t + 1).min(4)), "token {t}");
        if t < 4 {
            assert_close(&row, &want[t * vocab..(t + 1) * vocab], MODEL_TOL, &format!("token {t}, every token kept"));
        }
        got.extend(row);
    }
    let apart = got[4 * vocab..].iter().zip(&want[4 * vocab..]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(apart > 1e-4, "the picks dropped no token that mattered: {apart}");
    // (the tokens in one call: a layer runs them all before the next layer, and the shared layer takes each token's own picks, so its rows are the
    // token-by-token ones, bit for bit)
    let whole = RefModel::load(&d, &src).unwrap().forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).concat();
    assert!(whole.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()) && whole.len() == got.len(), "the tokens in one call");
}

/// The glm-looped case's config (tests/fixtures/glm_looped_tiny_manifest.json: GLM-5.3's small config and a looped span by a key of Glyd's own, which a
/// development build alone reads): the small config's description, its blocks and tensors each once, with layers 1 and 2 run twice, the final norm
/// between the passes. The key's other forms and the key on GLM-5.3-Flash's streams are refused in words.
#[cfg(feature = "dev")]
#[test]
fn a_test_models_looped_span_describes_the_glm_layout_with_a_loop() {
    use super::describe::TEST_LOOPED_KEY;
    use super::kinds::{Between, Looped, PassCache};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("glm_looped_tiny_manifest.json")).unwrap()).unwrap();
    let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
    let toy: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("glm_moe_dsa_toy_config.json")).unwrap()).unwrap();
    let (d, once) = (describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg)), describe(&toy).unwrap());
    assert_eq!(d.looped, Some(Looped { blocks: (2, 6), passes: 2, between: Between::FinalNorm, cache: PassCache::Own }));
    assert_eq!((once.looped, d.order().len()), (None, 12));
    assert_eq!(format!("{:?}", (&d.desc, &d.blocks, &d.shapes, d.names())), format!("{:?}", (&once.desc, &once.blocks, &once.shapes, once.names())));
    let mut without = cfg.clone();
    without.as_object_mut().unwrap().remove(TEST_LOOPED_KEY);
    assert_eq!(without, toy, "the small config and the span alone");
    let refused = |span: serde_json::Value, words: &str| {
        let mut c = toy.clone();
        c[TEST_LOOPED_KEY] = span;
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(serde_json::json!({"layers": [1, 3], "passes": 2, "between": "final_norm", "cache": "last"}), "cache is not one of its keys");
    refused(serde_json::json!({"layers": [1, 3], "passes": 2, "between": "gated"}), "between is Some(\"gated\")");
    refused(serde_json::json!({"layers": [1, 5], "passes": 2, "between": "as_is"}), "blocks 2..10 of a model of 8");
    refused(serde_json::json!({"layers": [1, 3], "passes": 1, "between": "as_is"}), "two or more");
    refused(serde_json::json!({"layers": [1], "passes": 2, "between": "as_is"}), "layers is not [first, end]");
    let mut flash: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("glm5_next_toy_config.json")).unwrap()).unwrap();
    flash["text_config"][TEST_LOOPED_KEY] = serde_json::json!({"layers": [0, 2], "passes": 2, "between": "as_is"});
    assert!(describe(&flash).unwrap_err().msg.contains("on residual streams"));
}

/// A release build reads no test model's looped span: the key is one no builder understands there.
#[cfg(not(feature = "dev"))]
#[test]
fn a_release_build_reads_no_test_models_looped_span() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("glm_looped_tiny_manifest.json")).unwrap()).unwrap();
    let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
    let e = describe(&cfg).map(|_| ()).unwrap_err().msg;
    assert!(e.contains("config key glyd_test_looped is not understood by the description builder"), "{e}");
}

/// Looped depth on the CPU reference with the latent attention and experts (`kinds::Looped`, #552): the full-size GLM family's recorded tiny model
/// (three layers: a dense MLP, then two of experts, 8 of which a token takes 2), its `index_topk` cut to 4 of its prompt's 7 tokens so that the picks
/// matter, and its last layer's indexer made `shared`. Each loop by hand, token by token, a latent cache a pass and a layer (each pass's latents and
/// indexer keys its own), the experts and the dense MLP the model's weights, a shared indexer lent the picks its lender made in the same pass:
///  - layers 1 and 2 three times, the final norm between passes: a run of experts whose second layer takes its own pass's picks;
///  - layers 0 and 1 twice, every pass from the final norm of the residual plus that of the run's entry: layer 2, after the run, takes the last pass's
///    picks;
///  - layers 1 and 2 twice, nothing between.
/// The model's logits over the prompt in one call are the hand's to the bit, and token by token too; its weights are held once (`bytes`); its logits are
/// not the model's with no loop. A run that starts at the shared layer is refused in words.
#[test]
fn glm53_model_with_a_looped_run_of_latent_attention_and_experts_on_the_reference() {
    use super::describe::Described;
    use super::kinds::{Between, Body, Ffn, Looped, Mixer, PassCache};
    use super::reference::{ffn, mla, norm::norm};
    let f = Fixture::load("glm53_model");
    let mut cfg = f.j["config"].clone();
    cfg["index_topk"] = 4.into();
    cfg["indexer_types"] = serde_json::json!(["full", "full", "shared"]);
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(matches!(&d.desc.blocks[3].body, Body::Ffn(Ffn::Moe(_))) && matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))));
    let src = |n: &str| f.j["tensors"].get(n).map(|_| f.tensor(n));
    let toks: Vec<u32> = f.j["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let plain = RefModel::load(&d, &src).unwrap().forward(&toks, 0).unwrap();
    let hand = RefModel::load(&d, &src).unwrap();
    let fin = |x: &[f32]| norm(&hand.desc.final_norm, x, Some(&hand.final_norm), None);
    for lp in [
        Looped { blocks: (2, 6), passes: 3, between: Between::FinalNorm, cache: PassCache::Own },
        Looped { blocks: (0, 4), passes: 2, between: Between::FinalNormPlusEntry, cache: PassCache::Own },
        Looped { blocks: (2, 6), passes: 2, between: Between::AsIs, cache: PassCache::Own },
    ] {
        let looped = Described { looped: Some(lp), ..d.clone() };
        let mut m = RefModel::load(&looped, &src).unwrap_or_else(|e| panic!("{lp:?}: {}", e.msg));
        assert_eq!((m.layers.len(), m.bytes()), (lp.run(6), hand.bytes()), "{lp:?}: the weights once");
        let got = m.forward(&toks, 0).unwrap_or_else(|e| panic!("{lp:?}: {}", e.msg));
        // (by hand: a latent cache a pass and a layer, the blocks in the loop's order)
        let mut caches: Vec<Vec<mla::LatentCache>> = (0..lp.passes).map(|_| (0..3).map(|_| mla::LatentCache::default()).collect()).collect();
        for (t, &id) in toks.iter().enumerate() {
            let mut x = hand.embed_row(id as usize);
            let (mut entry, mut picks): (Option<Vec<f32>>, Vec<usize>) = (None, Vec::new());
            for (b, pass) in lp.order(6) {
                let blk = &hand.layers[b];
                if lp.between == Between::FinalNormPlusEntry && b == lp.blocks.0 {
                    let n = fin(&x);
                    let e = entry.get_or_insert_with(|| n.clone());
                    x = n.iter().zip(e.iter()).map(|(a, b)| a + b).collect();
                }
                let h = blk.norm_in(&x);
                let o = match &blk.block.body {
                    Body::Mixer(Mixer::Mla(k)) => {
                        let c = &mut caches[pass][b / 2];
                        if k.indexer.as_ref().is_some_and(|ix| ix.shared) {
                            c.lent.push_back(std::mem::take(&mut picks));
                        }
                        let o = mla::step_with(k, &blk.p, c, None, &h, t as u32).unwrap();
                        picks = c.picks.clone();
                        o
                    }
                    Body::Ffn(Ffn::Mlp(k)) => ffn::mlp(k, &blk.p, "", &h).unwrap(),
                    Body::Ffn(Ffn::Moe(k)) => ffn::moe_banked(k, &blk.p, None, &h, id, None).unwrap().0,
                    o => panic!("{o:?}"),
                };
                x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
                if lp.between == Between::FinalNorm && b + 1 == lp.blocks.1 && pass + 1 < lp.passes {
                    x = fin(&x);
                }
            }
            let want = hand.logits_of(&hand.final_h(&x, None).unwrap()).unwrap();
            assert!(got[t].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{lp:?}: token {t}");
        }
        // (a token at a time: each pass's caches carried from call to call)
        let mut stepped = RefModel::load(&looped, &src).unwrap();
        for (t, &id) in toks.iter().enumerate() {
            assert_eq!(stepped.forward(&[id], t as u32).unwrap()[0], got[t], "{lp:?}: token {t} alone");
        }
        assert!(got.iter().zip(&plain).all(|(a, b)| a != b), "{lp:?}: the model with no loop");
    }
    let run_from_shared = Described { looped: Some(Looped { blocks: (4, 6), passes: 2, between: Between::AsIs, cache: PassCache::Own }), ..d.clone() };
    let e = RefModel::load(&run_from_shared, &src).map(|_| ()).unwrap_err().msg;
    assert!(e.contains(Looped::SHARED_FIRST_NOT_RUN), "{e}");
}

#[test]
fn qwen38_dense_model() {
    model("qwen38_model", MODEL_TOL);
}

#[test]
fn qwen38_moe_model() {
    model("qwen38_moe_model", MODEL_TOL);
}

#[test]
fn gemma4_model() {
    model("gemma4_model", MODEL_TOL);
}

#[test]
fn llama_model() {
    model("llama_model", MODEL_TOL);
}

fn fixture(name: &str) -> serde_json::Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// A config's text model's keys.
fn c_of(c: &serde_json::Value) -> &serde_json::Value {
    c.get("text_config").unwrap_or(c)
}

/// The first layer of the kind `kind` in a config's `layer_types`.
fn first_of_kind(c: &serde_json::Value, kind: &str) -> usize {
    c["layer_types"].as_array().unwrap().iter().position(|t| t == kind).unwrap()
}

/// Every Qwen3.5-architecture release's config describes; the 0.8B and 9B weight maps are their checkpoints' tensors less the vision
/// tower, the draft head's among them (`kinds::MtpInput::Joined`: one full-attention layer and its MLP under `mtp.layers.0`, the front's product and norms, the
/// head's final norm), each at the checkpoint's shape.
#[test]
fn released_qwen_configs() {
    let cfgs = fixture("qwen35_configs.json");
    for (repo, c) in cfgs.as_object().unwrap() {
        let d = describe(c).unwrap_or_else(|e| panic!("{repo}: {}", e.msg));
        let tc = c.get("text_config").unwrap_or(c);
        assert_eq!(d.desc.blocks.len(), 2 * tc["num_hidden_layers"].as_u64().unwrap() as usize, "{repo}");
        assert_eq!(d.mtp_layers, tc["mtp_num_hidden_layers"].as_u64().unwrap_or(0) as usize, "{repo}");
    }
    let tensors = fixture("qwen35_tensors.json");
    for repo in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-9B"] {
        let d = describe(&cfgs[repo]).unwrap();
        let want: BTreeSet<String> = tensors[repo].as_object().unwrap().keys().filter(|n| !n.starts_with("model.visual.")).cloned().collect();
        let head = &d.desc.mtp[0];
        let pn = super::kinds::Norm::rms_plus_one(d.desc.final_norm.eps);
        assert_eq!((head.input, head.norm_embed, head.norm_hidden, head.final_norm), (super::kinds::MtpInput::Joined, pn, pn, pn), "{repo}");
        // (its layer is one of the model's full-attention layers)
        let full = first_of_kind(c_of(&cfgs[repo]), "full_attention");
        assert_eq!(format!("{:?}", head.blocks), format!("{:?}", &d.desc.blocks[2 * full..2 * full + 2]), "{repo}");
        assert_eq!(want.iter().filter(|n| n.starts_with("mtp.")).count(), 15, "{repo}");
        assert_eq!(d.names(), want, "{repo}");
        // (and each tensor's shape as the config makes it is the checkpoint's)
        assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), want, "{repo}: a shape for every tensor");
        for (n, sh) in &d.shapes {
            let got: Vec<usize> = tensors[repo][n][1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(&got, sh, "{repo}: {n}");
        }
    }
}

/// #333: Qwen3.8-2.4T-A95B (`Qwen3_5MoeForCausalLM`, its released config.json in tests/fixtures/qwen35_configs.json) describes with the kinds the library has:
/// the Gated DeltaNet and gated attention of the Qwen3.5 layout, and on every layer a mixture of 512 softmax-routed experts (top 10, renormalised) with the
/// shared expert gated by sigmoid(shared_router x); each tensor's shape said, each expert's matrices and the shared expert's included. It has no other
/// mechanism: what it lacks to run is the Qwen3.5 layout's experts on the executor (its weights, 4.6 TB of bf16, are for a machine of many GPUs).
#[test]
fn qwen38_2_4t_describes_with_the_existing_kinds() {
    use super::kinds::*;
    let cfgs = fixture("qwen35_configs.json");
    let c = &cfgs["Qwen/Qwen3.8-2.4T-A95B"];
    let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
    let n = |k: &str| c[k].as_u64().unwrap() as usize;
    let (layers, hidden) = (n("num_hidden_layers"), n("hidden_size"));
    assert_eq!(d.desc.blocks.len(), 2 * layers);
    for (l, ty) in c["layer_types"].as_array().unwrap().iter().enumerate() {
        match (&d.desc.blocks[2 * l].body, ty.as_str().unwrap()) {
            (Body::Mixer(Mixer::Linear(x)), "linear_attention") => assert_eq!(x.kind, LinearKind::GatedDeltaNet),
            (Body::Mixer(Mixer::Attention(a)), "full_attention") => assert_eq!(a.gate.map(|g| g.from), Some(GateFrom::InQuery)),
            (b, t) => panic!("layer {l} ({t}): {b:?}"),
        }
        let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[2 * l + 1].body else { panic!("layer {l}: {:?}", d.desc.blocks[2 * l + 1].body) };
        assert_eq!((m.experts, m.router.top_k, m.router.score, m.router.renorm, m.shared_gate), (512, 10, RouterScore::Softmax, true, true));
    }
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), d.names(), "a shape for every tensor described");
    let (mi, si) = (n("moe_intermediate_size"), n("shared_expert_intermediate_size"));
    let p = "model.layers.3.mlp.";
    for (t, want) in [
        ("experts.511.gate_proj.weight", vec![mi, hidden]),
        ("experts.0.down_proj.weight", vec![hidden, mi]),
        ("gate.weight", vec![512, hidden]),
        ("shared_expert.up_proj.weight", vec![si, hidden]),
        ("shared_expert_gate.weight", vec![1, hidden]),
    ] {
        assert_eq!(d.shapes.get(&format!("{p}{t}")), Some(&want), "{t}");
    }
}

#[test]
fn released_gemma4_config() {
    use super::kinds::*;
    let d = describe(&fixture("gemma4_12b_config.json")).unwrap();
    assert_eq!(d.desc.blocks.len(), 96);
    let attn = |i: usize| match &d.desc.blocks[2 * i].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        b => panic!("{b:?}"),
    };
    let (s, g) = (attn(0), attn(5));
    assert_eq!((s.head_dim, s.kv_heads, s.window, s.k_eq_v), (256, 8, Some(1024), false));
    assert_eq!((g.head_dim, g.kv_heads, g.window, g.k_eq_v), (512, 1, None, true));
    assert_eq!(g.rope.unwrap(), Rope::proportional(1e6, 512, 0.25));
    // (the scores in f32, as the attention the release's class takes by itself has them, and the rope's products in bf16)
    assert_eq!([(s.rounding, s.scale), (g.rounding, g.scale)], [(AttnRounding::Sdpa, 1.0); 2]);
    // (the release's logits are bf16 from the head's product on, through the soft-cap's three operations)
    assert_eq!((d.desc.head.tied, d.desc.head.softcap, d.desc.head.rounding), (true, Some(30.0), Rounding::Twice));
    assert!(d.head.is_none());
}

/// A config key no builder reads is refused unless its value is null, which sets nothing: gemma-4-31B-it's config (Hub revision 842da37) carries
/// `expert_intermediate_size: null` beside its dense layers, and was refused for that key alone ("config key expert_intermediate_size is not
/// understood by the description builder").
#[test]
fn a_null_key_no_builder_reads_sets_nothing() {
    let release = fixture("gemma4_12b_config.json");
    let mut c = release.clone();
    c["text_config"]["expert_intermediate_size"] = serde_json::Value::Null;
    let (a, b) = (describe(&release).unwrap(), describe(&c).unwrap_or_else(|e| panic!("{}", e.msg)));
    assert_eq!(format!("{:?}", a.desc), format!("{:?}", b.desc));
    c["text_config"]["expert_intermediate_size"] = 4096.into();
    let e = describe(&c).map(|_| ()).unwrap_err().msg;
    assert!(e.contains("config key expert_intermediate_size is not understood by the description builder"), "{e}");
}

/// Gemma 4's config as transformers' class reads it, in the description and in the family's reader (`gemma4::ConfigG4`) alike: a config a newer
/// transformers saved again, with `per_layer_config` in place of `global_head_dim` and `num_global_key_value_heads`, is the release's; with neither the
/// global head is the class's 512; and a `layer_types` that does not end in a full attention, which the class overrides, is refused in words.
#[test]
fn gemma4_config_as_its_class_reads_it() {
    use super::kinds::*;
    use crate::gemma4::ConfigG4;
    let release = fixture("gemma4_12b_config.json");
    let globals = |c: &serde_json::Value| -> Vec<(usize, usize)> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        let all = d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some(a) } else { None });
        all.filter(|a| a.window.is_none()).map(|a| (a.head_dim, a.kv_heads)).collect()
    };
    let family = |c: &serde_json::Value| ConfigG4::parse(&c.to_string(), None, false).map(|g| (g.head_dim, g.global_head_dim, g.kv_heads, g.global_kv_heads));
    let (was, was_family) = (globals(&release), family(&release).unwrap());
    assert!(!was.is_empty() && was.iter().all(|&x| x == (512, 1)));
    assert_eq!(was_family, (256, 512, 8, 1));
    // (saved again: the two keys gone, an entry a full layer)
    let mut saved = release.clone();
    let t = saved["text_config"].as_object_mut().unwrap();
    t.remove("global_head_dim");
    t.remove("num_global_key_value_heads");
    let per: serde_json::Map<String, serde_json::Value> = t["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, x)| x.as_str() == Some("full_attention"))
        .map(|(l, _)| (l.to_string(), serde_json::json!({"head_dim": 512, "num_key_value_heads": 1})))
        .collect();
    let mut bare = saved.clone();
    saved["text_config"]["per_layer_config"] = per.into();
    assert_eq!(globals(&saved), was);
    assert_eq!(family(&saved).unwrap(), was_family);
    // (neither: the class's 512, the sliding layers' key-value heads)
    assert!(globals(&bare).iter().all(|&x| x == (512, 8)));
    assert_eq!(family(&bare).unwrap(), (256, 512, 8, 8));
    bare["text_config"]["head_dim"] = 128.into();
    assert!(globals(&bare).iter().all(|&x| x.0 == 512));
    // (the last layer)
    let mut ends = release.clone();
    let types = ends["text_config"]["layer_types"].as_array_mut().unwrap();
    *types.last_mut().unwrap() = "sliding_attention".into();
    assert!(describe(&ends).err().unwrap().msg.contains("the last of layer_types is not full_attention"));
    assert!(family(&ends).err().unwrap().msg.contains("the last of layer_types is not full_attention"));
}

/// KV sharing and the double-wide MLP (E2B, E4B): the last `num_kv_shared_layers` layers' attentions read the keys and values of the last earlier layer of
/// their type (`Attn::kv_from`, that layer's attention block), name no k, v or k norm (a checkpoint's are left unread), and their MLPs are twice as wide.
#[test]
fn gemma4_kv_sharing_and_the_double_wide_mlp() {
    use super::kinds::*;
    let mut g = fixture("gemma4_12b_config.json");
    let t = &mut g["text_config"];
    let types = [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ];
    t["layer_types"] = serde_json::json!(types);
    (t["num_hidden_layers"], t["num_kv_shared_layers"], t["use_double_wide_mlp"]) = (8.into(), 4.into(), true.into());
    let inter = t["intermediate_size"].as_u64().unwrap() as usize;
    let d = describe(&g).unwrap();
    let from: Vec<Option<usize>> = (0..8)
        .map(|l| match &d.desc.blocks[2 * l].body {
            Body::Mixer(Mixer::Attention(a)) => a.kv_from,
            b => panic!("{b:?}"),
        })
        .collect();
    assert_eq!(from, [None, None, None, None, Some(6), Some(4), Some(6), Some(4)]);
    let p = "model.language_model.layers";
    for l in 0..8 {
        let names: BTreeSet<String> = d.blocks[2 * l].iter().map(|(r, _)| r.clone()).collect();
        assert_eq!(names.contains("k") && names.contains("k_norm"), l < 4, "layer {l}: {names:?}");
        assert_eq!(d.shapes[&format!("{p}.{l}.mlp.gate_proj.weight")][0], if l < 4 { inter } else { 2 * inter }, "layer {l}");
        assert_eq!(d.unread.contains(&format!("{p}.{l}.self_attn.k_proj.")), l >= 4);
    }
    // (the double-wide MLP is on the shared layers alone; with no shared layers there is none)
    g["text_config"]["num_kv_shared_layers"] = 0.into();
    assert!(describe(&g).unwrap().shapes.iter().filter(|(n, _)| n.ends_with("gate_proj.weight")).all(|(_, s)| s[0] == inter));
    // (every layer shared: none makes the keys and values)
    g["text_config"]["num_kv_shared_layers"] = 8.into();
    assert!(describe(&g).is_err());
}

/// A key the builder does not know fails with its name; a setting it does not support says so.
#[test]
fn unknown_keys_are_named() {
    let mut c = fixture("qwen35_configs.json")["Qwen/Qwen3.8-27B"].clone();
    c["text_config"]["attn_logit_softcap"] = 50.0.into();
    let e = describe(&c).unwrap_err().msg;
    assert!(e.contains("attn_logit_softcap"), "{e}");
    let mut g = fixture("gemma4_12b_config.json");
    g["text_config"]["enable_moe_block"] = true.into();
    assert!(describe(&g).unwrap_err().msg.contains("enable_moe_block"));
    let mut g = fixture("gemma4_12b_config.json");
    g["text_config"]["model_type"] = "something_new".into();
    assert!(describe(&g).unwrap_err().msg.contains("something_new"));
}

#[test]
fn glm53_model() {
    model("glm53_model", MODEL_TOL);
}

#[test]
fn glm53_flash_model() {
    model("glm53flash_model", MODEL_TOL);
}

/// GLM-5.3-Flash's released config describes its released checkpoint exactly: every tensor of the language model (the experts from
/// the fixture's runs, the FP8 matrices with their block scales) and of the vision tower, less the MTP layer.
#[test]
fn released_glm53_flash_config() {
    let d = describe(&fixture("glm5_next_config.json")).unwrap();
    let t = fixture("glm5_next_tensors.json");
    let all = names_with_runs(&t);
    let mtp = format!("model.language_model.layers.{}.", d.desc.blocks.len() / 2);
    let want: BTreeSet<String> = all.into_iter().filter(|n| !n.starts_with(&mtp)).collect();
    let got = d.names();
    let missing: Vec<_> = want.difference(&got).take(8).collect();
    let extra: Vec<_> = got.difference(&want).take(8).collect();
    assert!(missing.is_empty() && extra.is_empty(), "not described: {missing:?}; not in the checkpoint: {extra:?}");
    assert_eq!((d.mtp_layers, d.desc.embed.streams), (1, 4));
}

/// Qwen3.8-Flash-Next's released config (tests/fixtures/qwen4x_config.json) describes its released checkpoint (tests/fixtures/qwen4x_tensors.json, the
/// release's safetensors headers) exactly: every tensor, the MTP layer's as the draft head's, the vision tower's; each at the checkpoint's shape where the
/// description gives one.
#[test]
fn released_qwen38_flash_next_config() {
    let d = describe(&fixture("qwen4x_config.json")).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = fixture("qwen4x_tensors.json");
    let tensors = t["tensors"].as_object().unwrap();
    let have: BTreeSet<String> = tensors.keys().cloned().collect();
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    for (n, shape) in &d.shapes {
        let got: Vec<usize> = tensors[n][1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        assert_eq!(&got, shape, "{n}");
    }
}

/// GLM-5.3's released config (`glm_moe_dsa`) describes its released checkpoint exactly: every tensor (the experts from the fixture's runs), its MTP layer
/// as its draft head (DeepSeek-V3's joined form: enorm, hnorm, eh_proj, shared_head.norm, and a latent attention with an indexer of its own and the
/// experts on a plain residual), each at the checkpoint's shape where the description gives one; the FP8 matrices are the ones the checkpoint holds with
/// block scales (the head's too); the indexers' schedule is the config's (a `full` layer every fourth after the first three, `shared` between); the
/// latent attention turns 64 channels of interleaved pairs, its indexer the same first 64 of its keys and queries.
#[test]
fn released_glm53_config() {
    use super::kinds::{Body, Ffn, Mixer, MtpInput, Residual};
    let d = describe(&fixture("glm_moe_dsa_config.json")).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = fixture("glm_moe_dsa_tensors.json");
    let want: BTreeSet<String> = names_with_runs(&t);
    let got = d.names();
    let missing: Vec<_> = want.difference(&got).take(8).collect();
    let extra: Vec<_> = got.difference(&want).take(8).collect();
    assert!(missing.is_empty() && extra.is_empty(), "not described: {missing:?}; not in the checkpoint: {extra:?}");
    let shape = |n: &str| -> Option<Vec<usize>> {
        let s = t["tensors"].get(n).map(|v| v[1].clone()).or_else(|| {
            t["runs"].as_array().unwrap().iter().find_map(|r| {
                let rest = n.strip_prefix(r["prefix"].as_str().unwrap())?;
                r["tensors"].get(rest.split_once('.')?.1).map(|v| v[1].clone())
            })
        })?;
        Some(s.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect())
    };
    for (n, s) in &d.shapes {
        assert_eq!(shape(n).as_ref(), Some(s), "the shape of {n}");
    }
    let scaled: BTreeSet<String> = want.iter().filter_map(|n| n.strip_suffix("_scale_inv").map(str::to_string)).collect();
    let fp8: BTreeSet<String> = d.scales.keys().cloned().collect();
    assert_eq!(fp8, scaled, "the FP8 matrices");
    let mla: Vec<_> = d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Mla(m)) = &b.body { Some(m) } else { None }).collect();
    let shared: Vec<bool> = mla.iter().map(|m| m.indexer.as_ref().unwrap().shared).collect();
    assert_eq!(shared, (0..78).map(|l| l >= 3 && (l - 2) % 4 != 0).collect::<Vec<bool>>());
    let (m, ix) = (mla[0], mla[0].indexer.as_ref().unwrap());
    assert_eq!(
        (m.rope_dim, m.rope.as_ref().map(|r| (r.dim, r.style)), ix.rope, ix.top_k, ix.block),
        (64, Some((64, super::kinds::RopeStyle::Interleaved)), 64, 2048, 1)
    );
    assert_eq!((d.mtp_layers, d.desc.embed.streams, d.desc.head.rounding), (1, 1, super::kinds::Rounding::Once));
    // (the draft head: layer 78's two blocks, its own roles under that layer's name; nothing of the checkpoint left unread)
    let (h, (_, own)) = (&d.desc.mtp[0], &d.mtp[0]);
    assert_eq!((d.desc.mtp.len(), h.input, h.blocks.len()), (1, MtpInput::Joined, 2));
    assert!(matches!(&h.blocks[0].body, Body::Mixer(Mixer::Mla(m)) if m.indexer.as_ref().is_some_and(|i| !i.shared) && m.rope_dim == 64));
    assert!(matches!(&h.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.experts == 256) && h.blocks.iter().all(|b| b.residual == Residual::Add));
    let own: Vec<String> = own.iter().flat_map(|(_, s)| s.names()).collect();
    assert_eq!(
        own,
        ["model.layers.78.eh_proj.weight", "model.layers.78.enorm.weight", "model.layers.78.hnorm.weight", "model.layers.78.shared_head.norm.weight"]
    );
    assert!(d.unread.iter().all(|p| !p.starts_with("model.layers.")), "{:?}", d.unread);
}

/// The indexers' schedule where a config lists no `indexer_types`: transformers' GlmMoeDsaConfig makes it from `index_topk_pattern`, else from
/// `index_topk_freq` and `index_skip_topk_offset`; listed, they are the list (the release lists them and the schedule both).
#[test]
fn glm_indexer_types_follow_the_releases_schedule() {
    use super::kinds::{Body, Mixer};
    let shared = |cfg: &serde_json::Value| -> Vec<bool> {
        let d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Mla(m)) = &b.body { m.indexer.as_ref().map(|x| x.shared) } else { None }).collect()
    };
    let release = fixture("glm_moe_dsa_config.json");
    let mut cfg = release.clone();
    cfg.as_object_mut().unwrap().remove("indexer_types");
    assert_eq!(shared(&cfg), shared(&release));
    cfg["index_topk_pattern"] = "FSF".into();
    cfg["num_hidden_layers"] = 3.into();
    cfg["mlp_layer_types"] = serde_json::json!(["dense", "sparse", "sparse"]);
    assert_eq!(shared(&cfg), [false, true, false]);
    cfg["index_topk_pattern"] = "SFF".into();
    assert!(describe(&cfg).unwrap_err().msg.contains("first layer's indexer is shared"));
}

/// GLM's logits are its bf16 lm_head's output (modeling_glm5_next.py and modeling_glm_moe_dsa.py: `self.lm_head(hidden_states)` of a bf16 model, not
/// cast): the head rounds once, in both layouts.
#[test]
fn glm_heads_round_the_logits_once() {
    for cfg in [fixture("glm5_next_config.json"), Fixture::load("glm53_model").j["config"].clone()] {
        assert_eq!(describe(&cfg).unwrap().desc.head.rounding, super::kinds::Rounding::Once);
    }
}

/// GLM's form flags: the rotary in interleaved pairs (`rope_interleave`, `indexer_rope_interleave`), the pools' keys gated (`index_kpool_compress`) and the
/// open pool's tokens attended to (`index_kpool_always_select_tail`) are the only forms described; a config that says another is refused, the key and the
/// value the engine runs named, where the flag changes what is computed. Where it does not (GLM-5.3-Flash has no rotary; GLM-5.3 keys a token each), the
/// config describes as with the flag true.
#[test]
fn glm_form_flags_of_another_form_are_refused_in_words() {
    let (dsa, flash) = (fixture("glm_moe_dsa_config.json"), fixture("glm5_next_config.json"));
    let refused = |cfg: &serde_json::Value, key: &str| {
        let e = describe(cfg).err().unwrap_or_else(|| panic!("{key} = false described")).msg;
        assert!(e.contains(&format!("{key} = false")) && e.contains(&format!("the engine runs {key} = true")), "{key}: {e}");
    };
    for key in ["rope_interleave", "indexer_rope_interleave"] {
        let mut c = dsa.clone();
        c[key] = false.into();
        refused(&c, key);
        let mut c = flash.clone();
        c["text_config"][key] = false.into();
        assert_eq!(describe(&c).unwrap().desc, describe(&flash).unwrap().desc, "{key}: GLM-5.3-Flash turns nothing");
    }
    for key in ["index_kpool_compress", "index_kpool_always_select_tail"] {
        let mut c = flash.clone();
        c["text_config"][key] = false.into();
        refused(&c, key);
        let mut c = dsa.clone();
        c[key] = false.into();
        assert_eq!(describe(&c).unwrap().desc, describe(&dsa).unwrap().desc, "{key}: GLM-5.3 pools nothing");
    }
}

/// Keys a GLM config leaves out take transformers' defaults, in the description and in GLM-5.3-Flash's own reader alike (`glm::ConfigGlm`): the pools of
/// 16 (Glm5NextTextConfig's `index_kpool`), the forget gate's lower bound by `glm::gate_bound` (-5 where absent; null and no safe gate: no bound, which the
/// reader refuses), the first three layers dense where neither `mlp_layer_types` nor `first_k_dense_replace` is given. The releases set every one.
#[test]
fn glm_keys_left_out_take_transformers_defaults() {
    use super::kinds::{Body, Decay, Ffn, Mixer};
    let flash = fixture("glm5_next_config.json");
    let indexer_block = |cfg: &serde_json::Value| {
        describe(cfg)
            .unwrap()
            .desc
            .blocks
            .iter()
            .find_map(|b| if let Body::Mixer(Mixer::Mla(m)) = &b.body { m.indexer.as_ref().map(|x| x.block) } else { None })
    };
    let reader = |cfg: &serde_json::Value| crate::glm::ConfigGlm::parse(&cfg.to_string(), "c", None);
    let mut c = flash.clone();
    c["text_config"].as_object_mut().unwrap().remove("index_kpool");
    assert_eq!((indexer_block(&flash), indexer_block(&c), reader(&c).unwrap().indexer.kpool), (Some(4), Some(16), 16));
    // (the gate's bound: the description's decay and the reader's bound, or its refusal, for each way a config can say it)
    let decay = |cfg: &serde_json::Value| {
        describe(cfg).unwrap().desc.blocks.iter().find_map(|b| if let Body::Mixer(Mixer::Linear(l)) = &b.body { Some(l.decay) } else { None }).unwrap()
    };
    let block = |f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut c = flash.clone();
        f(c["text_config"]["linear_attn_config"].as_object_mut().unwrap());
        c
    };
    let flat = |v: Option<serde_json::Value>| {
        let mut c = flash.clone();
        let t = c["text_config"].as_object_mut().unwrap();
        t.remove("linear_attn_config");
        // (the block's other numbers as transformers' flat keys)
        for (k, n) in [("linear_num_heads", 64), ("linear_head_dim", 128), ("linear_conv_kernel_dim", 4)] {
            t.insert(k.into(), n.into());
        }
        if let Some(v) = v {
            t.insert("linear_lower_bound".into(), v);
        }
        c
    };
    for (what, cfg, want) in [
        ("the release's -5", flash.clone(), Some(-5.0)),
        (
            "the block without the key",
            block(&|o| {
                o.remove("gate_lower_bound");
            }),
            Some(-5.0),
        ),
        (
            "the block's key null, its safe gate on",
            block(&|o| {
                o.insert("gate_lower_bound".into(), serde_json::Value::Null);
            }),
            Some(-5.0),
        ),
        (
            "the block's -3",
            block(&|o| {
                o.insert("gate_lower_bound".into(), (-3.0).into());
            }),
            Some(-3.0),
        ),
        (
            "the block's key null, its safe gate off",
            block(&|o| {
                o.insert("gate_lower_bound".into(), serde_json::Value::Null);
                o.insert("safe_gate".into(), false.into());
            }),
            None,
        ),
        ("no block, no flat key", flat(None), Some(-5.0)),
        ("no block, the flat key -2", flat(Some((-2.0).into())), Some(-2.0)),
        ("no block, the flat key null", flat(Some(serde_json::Value::Null)), None),
    ] {
        match want {
            Some(b) => {
                assert_eq!(decay(&cfg), Decay::Bounded(b), "{what}");
                assert_eq!(reader(&cfg).unwrap_or_else(|e| panic!("{what}: {}", e.msg)).kda.bound, b, "{what}");
            }
            None => {
                assert_eq!(decay(&cfg), Decay::Softplus, "{what}");
                assert!(reader(&cfg).unwrap_err().msg.contains("without its lower bound"), "{what}");
            }
        }
    }
    // (the feed-forward's schedule with neither key: three dense layers, then experts)
    let mut c = fixture("glm_moe_dsa_config.json");
    c.as_object_mut().unwrap().retain(|k, _| k != "mlp_layer_types" && k != "first_k_dense_replace");
    let dense: Vec<bool> =
        describe(&c).unwrap().desc.blocks.iter().filter_map(|b| if let Body::Ffn(f) = &b.body { Some(matches!(f, Ffn::Mlp(_))) } else { None }).collect();
    assert_eq!(dense, (0..78).map(|l| l < 3).collect::<Vec<bool>>());
}

#[test]
fn deepseek_v4_model() {
    model("dsv4_model", MODEL_TOL);
}

/// The DeepSeek-V4 fixture exercises the compressed entries and the indexer's choice: without them (a window alone) the logits differ.
#[test]
fn deepseek_v4_compression_matters() {
    use super::kinds::{Body, Mixer};
    let f = Fixture::load("dsv4_model");
    let mut d = describe(&f.j["config"]).unwrap();
    let src = |n: &str| f.j["tensors"].get(n).map(|_| f.tensor(n));
    let toks: Vec<u32> = f.j["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let mut keep_all = d.clone();
    for (b, b2) in d.desc.blocks.iter_mut().zip(keep_all.desc.blocks.iter_mut()) {
        if let (Body::Mixer(Mixer::Compressed(c)), Body::Mixer(Mixer::Compressed(c2))) = (&mut b.body, &mut b2.body) {
            c.ratio = 0;
            if let Some(ix) = &mut c2.indexer {
                ix.top_k = 1000;
            }
        }
    }
    let want = f.f32s("output");
    let window_only = RefModel::load(&d, &src).unwrap().forward(&toks, 0).unwrap().concat();
    let every_entry = RefModel::load(&keep_all, &src).unwrap().forward(&toks, 0).unwrap().concat();
    assert!(super::reference::testing::rel(&window_only, &want) > 1e-3);
    assert!(super::reference::testing::rel(&every_entry, &want) > 1e-4);
}

/// Keys a DeepSeek-V4 config leaves out take transformers' DeepseekV4Config defaults (the routed weights times 1.5, the SwiGLU clamp at 10, the first three
/// layers routed by the token): Flash-0731's config, which sets each to that value, describes the same model without them, and the release's hand-written
/// reader (`deepseek_v4::ConfigV4`) reads the same numbers; transformers' flavour with no `mlp_layer_types` routes its first three layers by the token.
#[test]
fn deepseek_v4_keys_left_out_take_transformers_defaults() {
    use super::kinds::{Body, Ffn};
    let h = fixture("headers/DeepSeek-V4-Flash-0731.json");
    let v4: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let mut bare = v4.clone();
    for k in ["routed_scaling_factor", "swiglu_limit", "num_hash_layers"] {
        assert!(bare.as_object_mut().unwrap().remove(k).is_some(), "{k}");
    }
    assert_eq!(describe(&bare).unwrap().desc, describe(&v4).unwrap().desc);
    let read = |c: &serde_json::Value| crate::deepseek_v4::ConfigV4::parse(&c.to_string(), "c", None).unwrap_or_else(|e| panic!("{}", e.msg));
    let (a, b) = (read(&v4), read(&bare));
    assert_eq!((b.hash_layers, b.route_scale, b.swiglu_limit), (a.hash_layers, a.route_scale, a.swiglu_limit));
    let mut c = Fixture::load("dsv4_model").j["config"].clone();
    c.as_object_mut().unwrap().remove("mlp_layer_types");
    let hash: Vec<bool> =
        describe(&c).unwrap().desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.router.hash) } else { None }).collect();
    assert_eq!(hash, [true, true, true]);
}

/// A DeepSeek-V4 layer that compresses by 1 is refused in words, in either flavour (no release has one: vLLM and TensorRT-LLM read a 1 as the window alone,
/// transformers maps 0, 4 and 128 only, and this builder's ratio of 1 is DeepSeek-V4.1's compressor of a token); the ratios listed past the model's layers
/// (the draft layers', which take the window alone) are not read.
#[test]
fn deepseek_v4_a_ratio_of_one_is_refused() {
    let h = fixture("headers/DeepSeek-V4-Flash-0731.json");
    let v4: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let mut c = v4.clone();
    c["compress_ratios"][2] = 1.into();
    let e = describe(&c).unwrap_err().msg;
    assert!(e.contains("layer 2 compresses by 1, which no DeepSeek-V4 layer does"), "{e}");
    let mut c = v4.clone();
    for i in 43..46 {
        c["compress_ratios"][i] = 1.into();
    }
    assert_eq!(describe(&c).unwrap().desc, describe(&v4).unwrap().desc);
    let mut c = Fixture::load("dsv4_model").j["config"].clone();
    c["compress_rates"]["heavily_compressed_attention"] = 1.into();
    let e = describe(&c).unwrap_err().msg;
    assert!(e.contains("layer 2 compresses by 1"), "{e}");
}

/// A checkpoint's tensor names from a fixture that holds a layer's experts as a run.
fn names_with_runs(t: &serde_json::Value) -> BTreeSet<String> {
    let mut all: BTreeSet<String> = t["tensors"].as_object().unwrap().keys().cloned().collect();
    for run in t["runs"].as_array().unwrap() {
        let p = run["prefix"].as_str().unwrap();
        for e in 0..run["count"].as_u64().unwrap() {
            for n in run["tensors"].as_object().unwrap().keys() {
                all.insert(format!("{p}{e}.{n}"));
            }
        }
    }
    all
}

/// Nemotron 3 Super's released config describes its released checkpoint exactly: every tensor of the backbone and the head (the experts
/// from the fixture's runs), less the draft head; and each role's tensor has the shape its kind says.
#[test]
fn released_nemotron_config() {
    use super::describe::Source;
    use super::kinds::*;
    let cfg = fixture("nemotron_h_config.json");
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = fixture("nemotron_h_tensors.json");
    let want: BTreeSet<String> = names_with_runs(&t);
    let got = d.names();
    let missing: Vec<_> = want.difference(&got).take(8).collect();
    let extra: Vec<_> = got.difference(&want).take(8).collect();
    assert!(missing.is_empty() && extra.is_empty(), "not described: {missing:?}; not in the checkpoint: {extra:?}");
    assert_eq!((d.desc.blocks.len(), d.mtp_layers, d.desc.head.tied, d.desc.rope.is_none()), (88, 1, false, true));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Mamba2(_)))), 40);
    assert_eq!(count(&|b| matches!(b, Body::Ffn(Ffn::Moe(_)))), 40);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(_)))), 8);
    // each role's shape, as the kind's roles say, against the checkpoint's
    let shape = |n: &str| -> Vec<usize> {
        let v = match t["tensors"].get(n) {
            Some(v) => v.clone(),
            None => {
                let run = t["runs"].as_array().unwrap().iter().find(|r| n.starts_with(r["prefix"].as_str().unwrap())).unwrap_or_else(|| panic!("{n}"));
                let rest = &n[run["prefix"].as_str().unwrap().len()..];
                run["tensors"][rest.split_once('.').unwrap().1].clone()
            }
        };
        v[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
    };
    let h = d.desc.hidden;
    for (b, roles) in d.desc.blocks.iter().zip(&d.blocks) {
        let of = |role: &str| match &roles.iter().find(|(r, _)| r == role).unwrap_or_else(|| panic!("no role {role}")).1 {
            Source::Tensor(n) => shape(n),
            Source::Experts(e) => [vec![e.len()], shape(&e[0][0])].concat(),
            Source::Rows(_) | Source::RowsOf(..) | Source::Transposed(_) | Source::Deinterleaved(_) => panic!("{role}"),
        };
        assert_eq!(of("norm_in"), [h]);
        match &b.body {
            Body::Mixer(Mixer::Mamba2(m)) => {
                let (inner, cd) = (m.heads * m.head_dim, m.heads * m.head_dim + 2 * m.groups * m.state);
                assert_eq!((inner, cd, m.conv, m.chunk, m.norm_eps), (8192, 10240, 4, 128, 1e-5));
                assert_eq!(of("in"), [inner + cd + m.heads, h]);
                // (the checkpoint's convolution weight has the one input channel of a depthwise convolution as its middle dimension)
                assert_eq!(of("conv"), [cd, 1, m.conv]);
                assert_eq!(of("conv_bias"), [cd]);
                for r in ["a_log", "d", "dt_bias"] {
                    assert_eq!(of(r), [m.heads], "{r}");
                }
                assert_eq!((of("norm"), of("o")), (vec![inner], vec![h, inner]));
            }
            Body::Mixer(Mixer::Attention(a)) => {
                assert!(a.rope.is_none() && a.window.is_none() && !a.bias && a.scale == (128f32).powf(-0.5));
                assert_eq!((of("q"), of("o")), (vec![a.heads * a.head_dim, h], vec![h, a.heads * a.v_head_dim]));
                assert_eq!((of("k"), of("v")), (vec![a.kv_heads * a.head_dim, h], vec![a.kv_heads * a.v_head_dim, h]));
                assert_eq!((a.heads, a.kv_heads, a.head_dim), (32, 2, 128));
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let lat = m.latent.as_ref().unwrap().dim;
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.renorm, r.scale, r.bias, r.score, lat), (512, 22, true, 5.0, true, RouterScore::Sigmoid, 1024));
                assert!(!m.expert.gated && m.expert.act == Act::Relu2 && !m.shared_gate && m.shared == Some(m.expert));
                assert_eq!((of("router"), of("choice_bias")), (vec![m.experts, h], vec![m.experts]));
                assert_eq!((of("latent_down"), of("latent_up")), (vec![lat, h], vec![h, lat]));
                assert_eq!((of("experts_up"), of("experts_down")), (vec![m.experts, 2688, lat], vec![m.experts, lat, 2688]));
                assert_eq!((of("shared_up"), of("shared_down")), (vec![5376, h], vec![h, 5376]));
            }
            b => panic!("{b:?}"),
        }
    }
}

/// The same model from the other ways a Nemotron config is written, and what the builder does not take.
#[test]
fn nemotron_config_variants() {
    use super::kinds::*;
    let cfg = fixture("nemotron_h_config.json");
    let base = describe(&cfg).unwrap();
    // the pattern as a list of types (as transformers' config class holds it; Nemotron 3.5's names too)
    for (m, a) in [("mamba", "attention"), ("linear_attention", "full_attention")] {
        let mut c = cfg.clone();
        let pat = c.as_object_mut().unwrap().remove("hybrid_override_pattern").unwrap();
        c["layers_block_type"] = pat
            .as_str()
            .unwrap()
            .chars()
            .map(|x| {
                if x == 'M' {
                    m
                } else if x == '*' {
                    a
                } else {
                    "moe"
                }
            })
            .collect::<Vec<_>>()
            .into();
        let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(d.desc == base.desc && d.names() == base.names());
    }
    // no latent: the experts read the model's width, and there are no projections around them
    let mut c = cfg.clone();
    c["moe_latent_size"] = serde_json::Value::Null;
    let d = describe(&c).unwrap();
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.latent.is_none()));
    // (its 40 mixtures of experts' two projections each, and its draft head's)
    assert!(!d.names().iter().any(|n| n.contains("latent_proj")) && d.names().len() == base.names().len() - 82);
    // the toy config of the project's GPU check
    let toy = describe(&fixture("nemotron_h_moetoy_config.json")).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((toy.desc.blocks.len(), toy.desc.hidden, toy.mtp_layers), (6, 256, 0));
    // refusals: a key it does not know, a plain-MLP layer, a setting it does not take, layers that do not add up
    let refused = |edit: &dyn Fn(&mut serde_json::Value), says: &str| {
        let mut c = cfg.clone();
        edit(&mut c);
        let e = describe(&c).err().unwrap_or_else(|| panic!("{says}: described")).msg;
        assert!(e.contains(says), "{e}");
    };
    refused(&|c| c["mamba_extra_gate"] = true.into(), "mamba_extra_gate");
    refused(&|c| c["hybrid_override_pattern"] = "M-M*".into(), "'-'");
    refused(&|c| c["num_hidden_layers"] = 87.into(), "88 layers in the pattern");
    refused(&|c| c["use_conv_bias"] = false.into(), "use_conv_bias");
    refused(&|c| c["mamba_ssm_cache_dtype"] = "bfloat16".into(), "mamba_ssm_cache_dtype");
    refused(&|c| c["n_group"] = 4.into(), "n_group");
    refused(&|c| c["sliding_window"] = 4096.into(), "sliding window");
    refused(&|c| c["norm_eps"] = 1e-6.into(), "differ");
    refused(&|c| c["mlp_hidden_act"] = "tanh".into(), "tanh");
}

/// R3a's acceptance on the four checkpoints whose tensors the header fixtures list (tests/fixtures/headers: the Hub's safetensors headers): each released config.json
/// describes, from that file alone, a weight map whose every tensor is in its checkpoint, and that reads every tensor of the checkpoint but the parts the language
/// model does not run (vision and audio towers, their projectors, the next-token-prediction layers it does not use yet).
#[test]
fn released_configs_describe_their_checkpoints_tensors() {
    for (f, convention, mtp) in [
        ("gemma-4-12B-it", "Gemma", 0),
        ("Kimi-K3", "Kimi linear", 0),
        ("DeepSeek-V4-Flash-0731", "DeepSeek (release)", 1),
        ("Qwen3.8-27B", "Hugging Face (Llama-style)", 1),
    ] {
        let h = fixture(&format!("headers/{f}.json"));
        let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
        d.check(&header_names(&h), true).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
        assert_eq!((d.convention, d.mtp_layers), (convention, mtp), "{f}");
    }
}

/// The naming conventions held to every checkpoint index the fixtures have (the Hub's headers above; Qwen3.5 0.8B and 9B and GLM-5.3-Flash's
/// tensor lists): each names exactly the checkpoint's tensors, its quantized matrices' scales with them, less the parts it says it leaves. And the
/// check finds what differs: a tensor the index lacks, and one it has that nothing reads.
#[test]
fn conventions_name_the_checkpoints_tensors_exactly() {
    let q35 = fixture("qwen35_tensors.json");
    let cfgs = fixture("qwen35_configs.json");
    let mut cases: Vec<(String, serde_json::Value, BTreeSet<String>)> = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-9B"]
        .iter()
        .map(|r| (r.to_string(), cfgs[*r].clone(), q35[*r].as_object().unwrap().keys().cloned().collect()))
        .collect();
    cases.push(("GLM-5.3-Flash".into(), fixture("glm5_next_config.json"), names_with_runs(&fixture("glm5_next_tensors.json"))));
    for (what, cfg, have) in &cases {
        let d = describe(cfg).unwrap();
        d.check(have, true).unwrap_or_else(|e| panic!("{what}: {}", e.msg));
        // (a tensor the description reads, gone from the index; a tensor no role reads, added to it)
        let some = d.names().into_iter().find(|n| n.contains("layers.0.")).unwrap();
        let mut less = have.clone();
        less.remove(&some);
        let e = d.check(&less, true).unwrap_err().msg;
        assert!(e.contains(&some) && e.contains(d.convention) && e.contains("not in the checkpoint") && e.contains("1 tensor:"), "{what}: {e}");
        let mut more = have.clone();
        more.insert(some.replace(".weight", ".bias").replace("layers.0.", "layers.0.extra."));
        assert!(d.check(&more, true).unwrap_err().msg.contains("not read by its description"), "{what}");
        assert!(d.check(&more, false).is_ok(), "{what}: a loader's check asks the tensors read alone");
    }
}

/// #333: every header fixture there is (tests/fixtures/headers; `sizes::record_header_fixtures` records the recent releases', #333's among them) describes
/// from its config.json (and, where the config does not say how a checkpoint stores something, its index: `describe_held`) a weight map its checkpoint holds and
/// reads it whole but the parts the language model does not run, or is refused in the words `LACKS` gives: the releases whose mechanisms the layer kinds do not
/// have yet (none now: DeepSeek-V4.1's CSA2, Engram and lagged mHC are kind parameters; Kimi-K3.1's sparse indexer and Qwen3.8-2.4T-A95B's stacked experts are
/// kinds the library has).
#[test]
fn every_recorded_release_describes_or_says_what_it_lacks() {
    const LACKS: &[(&str, &str)] = &[];
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
    // (the headers' records; a `.generic` file beside one is the generic reading's expectation of it)
    let mut files: Vec<String> =
        std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|f| f.ends_with(".json")).collect();
    files.sort();
    assert!(files.len() >= 4, "{files:?}");
    for f in files {
        let name = f.trim_end_matches(".json");
        let h = fixture(&format!("headers/{f}"));
        let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap_or_else(|e| panic!("{f}: its config: {e}"));
        // (each held to its own index: where a config does not say how its checkpoint stores something, the index does; a checkpoint the engine decodes
        // to 16 bits at load, an MLX release's, to the directory it is decoded into)
        let stored: crate::quantized::Tensors =
            header_tensors(&h).into_iter().map(|(n, (d, shape, _))| (n, (d, shape.iter().map(|x| *x as u64).collect()))).collect();
        let (cfg, have) = match crate::quantized::decoded_record(&h, &stored) {
            Some((made, t)) => (made, t.into_keys().collect()),
            None => (cfg, header_names(&h)),
        };
        match (super::describe::describe_held(&cfg, &have), LACKS.iter().find(|l| l.0 == name)) {
            (Ok(d), None) => d.check(&have, true).unwrap_or_else(|e| panic!("{f}: {}", e.msg)),
            (Err(e), Some((_, why))) => assert!(e.msg.contains(why), "{f}: {}", e.msg),
            (Ok(_), Some(_)) => panic!("{f} describes now: take it out of LACKS"),
            (Err(e), None) => panic!("{f}: {}", e.msg),
        }
    }
}

/// Each recorded release of a wrapper whose text model's tensors are under `model.language_model.`, its config cut to its text model's: where the family's
/// builder takes that config alone, the names say the prefix and every tensor the description reads is the release's.
#[test]
fn a_text_config_alone_is_held_to_its_wrappers_names() {
    let headers = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
    let mut seen = Vec::new();
    for f in std::fs::read_dir(headers).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "json")) {
        let name = f.file_stem().unwrap().to_str().unwrap().to_string();
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let Some(cfg) = h["config"].as_str().and_then(|c| serde_json::from_str::<serde_json::Value>(c).ok()) else { continue };
        let Some(mut text) = cfg.get("text_config").filter(|t| t.is_object()).cloned() else { continue };
        let have = header_names(&h);
        if !have.iter().any(|n| n.starts_with("model.language_model.layers.0.")) {
            continue;
        }
        for k in ["quantization_config", "tie_word_embeddings"] {
            if let (Some(v), None) = (cfg.get(k), text.get(k)) {
                text[k] = v.clone();
            }
        }
        let Ok(alone) = describe(&text) else { continue };
        if !alone.embed.starts_with("model.") {
            continue;
        }
        let d = super::describe::describe_held(&text, &have).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert!(d.embed.starts_with("model.language_model."), "{name}: {}", d.embed);
        d.check(&have, false).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        seen.push(name);
    }
    assert!(seen.iter().any(|n| n == "Qwen3.8-27B"), "{seen:?}");
    println!("{seen:?}");
}

/// A loader's check (`describe_dir`) reads a Hub directory's index: a tensor the description reads is named where the index lacks it, a matrix is there in
/// either stored form, and a directory Glyd packed (its glyd.json) is not held to it.
#[test]
fn a_loader_names_a_missing_tensor_from_the_index() {
    let dir = std::env::temp_dir().join(format!("glyd-describe-dir-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Fixture::load("qwen38_model").j["config"].clone();
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let d = describe(&cfg).unwrap();
    let mut names: Vec<String> = d.names().into_iter().collect();
    let index = |names: &[String]| {
        let map: serde_json::Map<String, serde_json::Value> = names.iter().map(|n| (n.clone(), "model-00001.safetensors".into())).collect();
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({ "weight_map": map }).to_string()).unwrap();
    };
    index(&names);
    assert_eq!(super::describe::describe_dir(&dir).unwrap().0.names(), d.names());
    let gone = names.iter().position(|n| n.ends_with("layers.1.mlp.up_proj.weight")).unwrap();
    names[gone] = names[gone].replace(".weight", ".weight_packed");
    index(&names);
    assert!(super::describe::describe_dir(&dir).is_ok(), "a matrix packed as compressed-tensors packs it is there");
    names.remove(gone);
    index(&names);
    let e = super::describe::describe_dir(&dir).unwrap_err().msg;
    assert!(e.contains("config.json") && e.contains("layers.1.mlp.up_proj.weight") && e.contains("1 tensor:"), "{e}");
    std::fs::write(dir.join("glyd.json"), "{}").unwrap();
    assert!(super::describe::describe_dir(&dir).is_ok(), "a packed directory's names are its manifest's");
    let _ = std::fs::remove_dir_all(&dir);
}

/// #333, DSpark: DeepSeek-V4-Flash-0731's released config describes its drafter (`kinds::DSpark`): three of the decoder's layers with the window alone
/// (`n_mtp_layers` unsaid: the format's 3, as its checkpoint's mtp.0 to mtp.2), drafting blocks of 5 from main_x of layers 40 to 42, a Markov head of rank 256 and
/// the noise token 128799; its streams mHC's own (V4's, not lagged).
#[test]
fn deepseek_v4_0731s_dspark_drafter_is_described() {
    use super::kinds::*;
    let h = fixture("headers/DeepSeek-V4-Flash-0731.json");
    let d = describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
    let [head] = &d.desc.mtp[..] else { panic!("{:?}", d.desc.mtp.len()) };
    let ds = head.dspark.as_ref().unwrap();
    assert_eq!((ds.block, ds.noise, ds.targets.clone(), ds.markov_rank, head.blocks.len()), (5, 128_799, vec![40, 41, 42], 256, 6));
    let Body::Mixer(Mixer::Compressed(c)) = &head.blocks[0].body else { panic!() };
    assert_eq!((c.ratio, c.window, c.indexer.is_some(), c.ape, c.q_head_norm), (0, 128, false, true, true));
    assert!(head.blocks.iter().all(|b| matches!(b.residual, Residual::Streams(StreamsP { lagged: false, .. }))));
    // (its tensors mapped: every mtp.* tensor of the checkpoint is a role's or a role's scale, and every role's is in the checkpoint)
    let (names, have) = (d.names(), header_names(&h));
    let drafter: BTreeSet<&String> = have.iter().filter(|n| n.starts_with("mtp.")).collect();
    assert_eq!(drafter.len(), 3 * (29 + 6 * 256) + 10, "three layers of 29 tensors and 256 experts of six, ten of the head");
    assert!(drafter.iter().all(|n| names.contains(*n)), "{:?}", drafter.iter().find(|n| !names.contains(**n)));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let [(blocks, own)] = &d.mtp[..] else { panic!() };
    assert_eq!((blocks.len(), own.len()), (6, 9));
}

/// A DSpark drafter's depth is the config's `n_mtp_layers`, else the format's default (three); a directory is held to its index in every family with the
/// drafter: one whose checkpoint lacks the last draft layer the count reads is refused, its tensors named (DeepSeek-V4-Flash-0731's config, which says no
/// count, and DeepSeek-V4.1's, which says one).
#[test]
fn a_drafters_depth_is_the_configs_else_the_formats_and_a_directory_is_held_to_it() {
    let depth = |d: &super::describe::Described| d.desc.mtp.first().filter(|h| h.dspark.is_some()).map(|h| h.blocks.len() / 2);
    let h = fixture("headers/DeepSeek-V4-Flash-0731.json");
    let v4: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert!(v4.get("n_mtp_layers").is_none() && v4.get("dspark_block_size").is_some());
    assert_eq!(depth(&describe(&v4).unwrap()), Some(3));
    let mut said = v4.clone();
    said["n_mtp_layers"] = 2.into();
    assert_eq!(depth(&describe(&said).unwrap()), Some(2));
    let dir = std::env::temp_dir().join(format!("glyd-describe-draft-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (what, cfg) in [("DeepSeek-V4", v4), ("DeepSeek-V4.1", fixture("deepseek_v41_config.json"))] {
        let d = describe(&cfg).unwrap();
        let n = depth(&d).unwrap_or_else(|| panic!("{what}: no drafter"));
        let last = format!("mtp.{}.", n - 1);
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let index = |keep: &dyn Fn(&String) -> bool| {
            let map: serde_json::Map<String, serde_json::Value> =
                d.names().into_iter().filter(|n| keep(n)).map(|n| (n, "model-00001.safetensors".into())).collect();
            std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({ "weight_map": map }).to_string()).unwrap();
        };
        index(&|_| true);
        assert_eq!(depth(&super::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{what}: {}", e.msg)).0), Some(n), "{what}");
        index(&|name| !name.contains(&last));
        let e = super::describe::describe_dir(&dir).unwrap_err().msg;
        assert!(e.contains("config.json") && e.contains("not in the checkpoint") && e.contains(&last), "{what}: {e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every tensor of a header fixture by name: its dtype, shape and bytes.
fn header_tensors(h: &serde_json::Value) -> std::collections::BTreeMap<String, (String, Vec<usize>, u64)> {
    let mut out = std::collections::BTreeMap::new();
    for g in h["groups"].as_array().unwrap() {
        let (mask, dtype, bytes) = (g["mask"].as_str().unwrap(), g["dtype"].as_str().unwrap(), g["bytes"].as_u64().unwrap());
        let shape: Vec<usize> = g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let layers: Vec<String> = g["layers"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap().to_string()).collect();
        let experts: Vec<String> = (0..g["experts"].as_u64().unwrap()).map(|e| e.to_string()).collect();
        for l in if mask.contains("{L}") { layers } else { vec![String::new()] } {
            for e in if mask.contains("{E}") { experts.clone() } else { vec![String::new()] } {
                out.insert(mask.replace("{L}", &l).replace("{E}", &e), (dtype.to_string(), shape.clone(), bytes));
            }
        }
    }
    out
}

/// Every tensor name of a header fixture: its groups' masks with each of their layers ({L}) and experts ({E}).
fn header_names(h: &serde_json::Value) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for g in h["groups"].as_array().unwrap() {
        let mask = g["mask"].as_str().unwrap();
        let layers: Vec<String> = g["layers"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap().to_string()).collect();
        let experts: Vec<String> = (0..g["experts"].as_u64().unwrap()).map(|e| e.to_string()).collect();
        let ls = if mask.contains("{L}") { layers } else { vec![String::new()] };
        let es = if mask.contains("{E}") { experts } else { vec![String::new()] };
        for l in &ls {
            for e in &es {
                out.insert(mask.replace("{L}", l).replace("{E}", e));
            }
        }
    }
    out
}

/// #333: DeepSeek-V4.1-Flash's weight map, described from its released config alone, is its safetensors index (DeepSeek-V4.1-Flash-1017's file headers,
/// recorded by ranges from the Hub with no token and no weight read: 96,085 tensors in 48 files, 510,286,023,000 bytes, the index's total; the first
/// V4.1-Flash's index names the same tensors). Every tensor the description reads is there, at the shape the description sizes it by (FP4 experts two
/// values a byte), each quantized one with its scales; and every tensor there is read but the vision tower, its aligner, the image delimiters and the
/// routers' image-token biases (`names::DEEPSEEK_V41`'s unread parts): the decoder's 40 layers, the Engram tables of layers 1 and 14, and the three DSpark
/// layers of 128 experts.
#[test]
fn deepseek_v41_flashs_weight_map_is_its_index() {
    let h = fixture("headers/DeepSeek-V4.1-Flash-1017.json");
    assert_eq!((h["repo"].as_str(), h["index_total_size"].as_u64()), (Some("deepseek-ai/DeepSeek-V4.1-Flash-1017"), Some(510_286_023_000)));
    let d = describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
    let have = header_names(&h);
    assert_eq!(have.len(), 96_085);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let names = d.names();
    let left: Vec<&String> = have.iter().filter(|n| !names.contains(*n)).collect();
    let tower = |n: &str| n.starts_with("vision.") || n.starts_with("aligner.") || n.starts_with("image_") || n.ends_with(".ffn.gate.bias_vl");
    assert!(left.iter().all(|n| tower(n)), "{:?}", left.iter().find(|n| !tower(n)));
    assert_eq!(left.iter().filter(|n| n.ends_with(".ffn.gate.bias_vl")).count(), 43);
    // (each tensor's shape: the header's groups by mask, layer and expert)
    let mut shape = std::collections::BTreeMap::new();
    for g in h["groups"].as_array().unwrap() {
        let sh: Vec<usize> = g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let mask = g["mask"].as_str().unwrap().to_string();
        let ls: Vec<String> = g["layers"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap().to_string()).collect();
        for l in if mask.contains("{L}") { ls } else { vec![String::new()] } {
            for e in 0..g["experts"].as_u64().unwrap().max(1) {
                shape.insert(mask.replace("{L}", &l).replace("{E}", &e.to_string()), (g["dtype"].as_str().unwrap().to_string(), sh.clone()));
            }
        }
    }
    let mut sized = 0;
    for (n, want) in &d.shapes {
        let (dtype, got) = &shape[n];
        let want = if dtype == "I8" { vec![want[0], want[1] / 2] } else { want.clone() };
        assert_eq!(got, &want, "{n} ({dtype})");
        sized += 1;
    }
    // (every tensor read is sized but the scales, each beside its matrix)
    assert_eq!(sized + d.scales.len(), names.len());
    for (w, sc) in &d.scales {
        assert!(have.contains(w) && have.contains(sc), "{w}: {sc}");
    }
    // (the Engram tables: FP8 rows of 256 with a scale a run of 32, the primes past 16,000,000 counted)
    for (l, rows) in [(1, 384_006_168usize), (14, 384_016_682)] {
        assert_eq!(shape[&format!("layers.{l}.engram.embed.weight")], ("F8_E4M3".to_string(), vec![rows, 256]));
        assert_eq!(shape[&format!("layers.{l}.engram.embed.scale")], ("F8_E8M0".to_string(), vec![rows, 8]));
    }
}

/// Kimi-K3's norm epsilons are the release's own model file's: the latent attention's two latent norms are built with no epsilon and take the norm
/// class's default, 1e-6, whatever `rms_norm_eps` says (the reference engines give them the config's); the delta attention's output norm is given
/// `rms_norm_eps`. Held on the released config (1e-5) and on one whose `rms_norm_eps` is another number: the latents' stay at 1e-6, the delta
/// attention's follows the config, and the GPU operation's epsilon is the description's.
#[test]
fn kimis_latent_norms_are_at_the_releases_epsilon_whatever_the_configs() {
    use super::kinds::*;
    let h = fixture("headers/Kimi-K3.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert_eq!(base["text_config"]["rms_norm_eps"].as_f64(), Some(1e-5));
    assert_eq!(crate::kimi::LATENT_NORM_EPS, 1e-6);
    for model_eps in [1e-5f64, 3e-5] {
        let mut c = base.clone();
        c["text_config"]["rms_norm_eps"] = model_eps.into();
        let d = describe(&c).unwrap();
        let (mut latent, mut delta) = (0, 0);
        for b in &d.desc.blocks {
            match &b.body {
                Body::Mixer(Mixer::Mla(m)) => {
                    assert_eq!((m.q_norm.eps, m.kv_norm.eps), (1e-6, 1e-6), "rms_norm_eps {model_eps}");
                    latent += 1;
                }
                Body::Mixer(Mixer::Linear(l)) => {
                    assert_eq!(l.norm_eps, model_eps as f32);
                    delta += 1;
                }
                _ => {}
            }
        }
        assert_eq!((latent, delta), (24, 69));
        let op = crate::dynamic::kimi::latent(&crate::kimi::ConfigKimi::parse(&c.to_string(), "c", None).unwrap());
        assert_eq!(op.eps, 1e-6);
    }
}

/// #333, Kimi-K3.1: its sparse attention (`text_config.dsa_config`, the keys of vLLM's `KimiLinearDSAConfig`; the release's own, at its own numbers, is held to
/// its index by `kimi_k31_pros_weight_map_is_its_index`) on Kimi-K3's released config: each latent attention layer it names takes the sparse attention's indexer of a key a token in the gated form, its
/// keys RMS-normed at the model's eps (LayerNorm-ed with a bias where `index_k_norm_type` says so), and reads the indexer's tensors; the delta attention layers
/// are as they were. What is not described is refused: an indexer rotary, picks shared across layers, a layer that is no latent attention.
#[test]
fn kimi_k31s_sparse_attention_is_the_gated_indexer_with_its_key_norm() {
    use super::kinds::*;
    let h = fixture("headers/Kimi-K3.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let full: Vec<u64> = base["text_config"]["linear_attn_config"]["full_attn_layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    let eps = base["text_config"]["rms_norm_eps"].as_f64().unwrap() as f32;
    let with = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = base.clone();
        c["text_config"]["dsa_config"] = serde_json::json!({"dsa_layers": full, "index_topk": 2048, "index_head_dim": 64, "index_num_heads": 16,
            "index_rope_dim": 0, "index_k_norm_type": "rmsnorm", "indexer_use_fp8": false, "index_topk_freq": 1, "index_skip_topk_offset": 1});
        edit(&mut c["text_config"]["dsa_config"]);
        describe(&c)
    };
    let plain = describe(&base).unwrap();
    for (norm, kind) in [("rmsnorm", NormKind::Rms), ("layernorm", NormKind::Layer)] {
        let d = with(&|x| x["index_k_norm_type"] = norm.into()).unwrap_or_else(|e| panic!("{norm}: {}", e.msg));
        let mut latent = 0;
        for (b, was) in d.desc.blocks.iter().zip(&plain.desc.blocks) {
            match (&b.body, &was.body) {
                (Body::Mixer(Mixer::Mla(m)), Body::Mixer(Mixer::Mla(w))) => {
                    let ix = m.indexer.as_ref().unwrap();
                    assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.shared), (16, 64, 2048, 1, false));
                    assert_eq!(ix.form, IndexForm::Gated { key: Norm { kind, ..Norm::rms(eps) } }, "{norm}");
                    assert_eq!(Mla { indexer: None, ..m.clone() }, *w, "the latent attention otherwise as Kimi-K3's");
                    latent += 1;
                }
                (x, y) => assert_eq!(x, y),
            }
        }
        assert_eq!(latent, full.len());
        let names = d.names();
        let l = full[0] - 1;
        for t in ["wq_b.weight", "wk.weight", "weights_proj.weight", "k_norm.weight"] {
            assert!(names.contains(&format!("language_model.model.layers.{l}.self_attn.indexer.{t}")), "{norm}: {t}");
        }
        assert_eq!(names.contains(&format!("language_model.model.layers.{l}.self_attn.indexer.k_norm.bias")), kind == NormKind::Layer, "{norm}");
        assert_eq!(names.len(), plain.names().len() + full.len() * if kind == NormKind::Layer { 5 } else { 4 }, "{norm}");
    }
    for (edit, want) in [
        (&(|x: &mut serde_json::Value| x["index_rope_dim"] = 64.into()) as &dyn Fn(&mut serde_json::Value), "index_rope_dim"),
        (&|x: &mut serde_json::Value| x["index_topk_freq"] = 2.into(), "index_topk_freq"),
        (&|x: &mut serde_json::Value| x["dsa_layers"] = serde_json::json!([1]), "layer 1"),
        (&|x: &mut serde_json::Value| x["index_k_norm_type"] = "l2".into(), "rmsnorm or layernorm"),
        (&|x: &mut serde_json::Value| x["index_share"] = true.into(), "index_share"),
    ] {
        let e = with(edit).unwrap_err().msg;
        assert!(e.contains(want), "{want}: {e}");
    }
}

/// Kimi-K3's matrices' shapes as the builder makes them from the config are the released checkpoint's (the header fixture's index): each layer's delta
/// attention's (q, k, v, the full-rank gate, the forget gate's two, beta, o), its latent attention's (q_a, q_b, the gate, kv_a, kv_b, o), the dense MLP's,
/// the router's, the latent's two projections and the shared experts' three, the embedding and the head, and every routed expert's three, whose codes as
/// released are two to a byte (a matrix of `[rows, cols]` is stored `[rows, cols / 2]`, its scales beside it): every matrix of the text model. The lowering
/// to the executor sizes every product by them and names its tensors with them; the planner sizes an expert by them (src/plan.rs `MoeShape`).
#[test]
fn kimi_k3s_matrices_shapes_are_the_released_checkpoints() {
    let h = fixture("headers/Kimi-K3.json");
    let d = describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
    let mut header = std::collections::BTreeMap::new();
    for g in h["groups"].as_array().unwrap() {
        let (mask, shape) = (g["mask"].as_str().unwrap(), g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<_>>());
        let layers: Vec<u64> = g["layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        let experts = g["experts"].as_u64().unwrap() as usize;
        if layers.is_empty() {
            header.insert(mask.to_string(), shape);
        } else if !mask.contains("{E}") {
            header.extend(layers.iter().map(|l| (mask.replace("{L}", &l.to_string()), shape.clone())));
        } else {
            for l in &layers {
                let m = mask.replace("{L}", &l.to_string());
                header.extend((0..experts).map(|e| (m.replace("{E}", &e.to_string()), shape.clone())));
            }
        }
    }
    let mut packed = 0;
    for (n, sh) in &d.shapes {
        let stored = match d.scales.contains_key(n) {
            true => {
                packed += 1;
                vec![sh[0], sh[1] / 2]
            }
            false => sh.clone(),
        };
        assert_eq!(header.get(n), Some(&stored), "{n}");
    }
    assert_eq!(packed, 92 * 896 * 3, "every routed expert's three matrices");
    let scales: std::collections::BTreeSet<&String> = d.scales.values().collect();
    let matrices = header.iter().filter(|(n, s)| s.len() == 2 && s[0] > 1 && n.starts_with("language_model.") && !scales.contains(n));
    let unsaid: Vec<&String> = matrices.filter(|(n, _)| !d.shapes.contains_key(*n)).map(|x| x.0).collect();
    assert!(unsaid.is_empty(), "matrices of the text model with no shape said: {unsaid:?}");
}

/// Kimi-K3's experts as released (MXFP4 in groups of 32): each expert matrix is its packed codes and its scales; a quantization the description does not read is
/// refused with what differs, never read as bf16.
#[test]
fn kimi_k3s_packed_experts_are_named_and_other_packings_refused() {
    let h = fixture("headers/Kimi-K3.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap();
    let w = "language_model.model.layers.1.block_sparse_moe.experts.7.w2.weight_packed";
    assert_eq!(d.scales.get(w).map(String::as_str), Some("language_model.model.layers.1.block_sparse_moe.experts.7.w2.weight_scale"));
    assert_eq!(d.scales.len(), 92 * 896 * 3, "the routed experts' matrices alone are packed");
    let refused = |edit: &dyn Fn(&mut serde_json::Value), want: &str| {
        let mut c = cfg.clone();
        edit(&mut c["text_config"]["quantization_config"]);
        let e = describe(&c).unwrap_err().msg;
        assert!(e.contains("quantization_config") && e.contains(want), "{e}");
    };
    refused(&|q| q["config_groups"]["group_0"]["weights"]["group_size"] = 16.into(), "groups of 32");
    refused(&|q| q["format"] = "nvfp4-pack-quantized".into(), "nvfp4");
    refused(&|q| q["ignore"] = serde_json::json!(["re:.*self_attn.*", "re:.*lm_head.*"]), "shared_experts");
}

/// Kimi-K3's layout's tensor at its place in a layer (or in the model), as a config's numbers make it: its dtype and shape. The experts' codes are two to a byte
/// and their scales a byte a group of 32. None for a name the layout has no tensor of.
fn kimi_tensor(c: &serde_json::Value, name: &str) -> Option<(&'static str, Vec<usize>)> {
    let t = &c["text_config"];
    let n = |k: &str| t[k].as_u64().unwrap() as usize;
    let (d, ne, lat, mi, inter, heads) =
        (n("hidden_size"), n("num_experts"), n("routed_expert_hidden_size"), n("moe_intermediate_size"), n("intermediate_size"), n("num_attention_heads"));
    let la = &t["linear_attn_config"];
    let (kh, kd, conv) = (la["num_heads"].as_u64()? as usize, la["head_dim"].as_u64()? as usize, la["short_conv_kernel_size"].as_u64()? as usize);
    let (qd, ql, kvl, vh) = (kh * kd, n("q_lora_rank"), n("kv_lora_rank"), n("v_head_dim"));
    let (nope, rope, shared) = (n("qk_nope_head_dim"), n("qk_rope_head_dim"), n("num_shared_experts") * mi);
    let (b, f, u) = ("BF16", "F32", "U8");
    let rest = name.strip_prefix("language_model.")?;
    let (layer, rest) = match rest.strip_prefix("model.layers.") {
        Some(r) => {
            let (l, r) = r.split_once('.')?;
            (Some(l.parse::<usize>().ok()?), r)
        }
        None => (None, rest),
    };
    let latent = layer.is_some_and(|l| la["full_attn_layers"].as_array().unwrap().iter().any(|x| x.as_u64() == Some(l as u64 + 1)));
    let big = if latent { heads * vh } else { qd };
    if let Some(r) = rest.strip_prefix("block_sparse_moe.experts.") {
        let (matrix, what) = r.split_once('.')?.1.split_once('.')?;
        let (rows, cols) = if matrix == "w2" { (lat, mi) } else { (mi, lat) };
        return match what {
            "weight_packed" => Some((u, vec![rows, cols / 2])),
            "weight_scale" => Some((u, vec![rows, cols / 32])),
            _ => None,
        };
    }
    Some(match rest {
        "lm_head.weight" | "model.embed_tokens.weight" => (b, vec![n("vocab_size"), d]),
        "model.norm.weight" | "model.output_attn_res_norm.weight" => (b, vec![d]),
        "model.output_attn_res_proj.weight" => (b, vec![1, d]),
        "input_layernorm.weight" | "post_attention_layernorm.weight" | "mlp_res_norm.weight" | "self_attention_res_norm.weight" => (b, vec![d]),
        "mlp_res_proj.weight" | "self_attention_res_proj.weight" => (b, vec![1, d]),
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => (b, vec![inter, d]),
        "mlp.down_proj.weight" => (b, vec![d, inter]),
        "block_sparse_moe.gate.weight" => (b, vec![ne, d]),
        "block_sparse_moe.gate.e_score_correction_bias" => (f, vec![ne]),
        "block_sparse_moe.routed_expert_down_proj.weight" => (b, vec![lat, d]),
        "block_sparse_moe.routed_expert_up_proj.weight" => (b, vec![d, lat]),
        "block_sparse_moe.routed_expert_norm.weight" => (b, vec![lat]),
        "block_sparse_moe.shared_experts.gate_proj.weight" | "block_sparse_moe.shared_experts.up_proj.weight" => (b, vec![shared, d]),
        "block_sparse_moe.shared_experts.down_proj.weight" => (b, vec![d, shared]),
        // (the delta attention's and the latent attention's, which both have a g_proj and an o_proj)
        "self_attn.q_proj.weight" | "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => (b, vec![qd, d]),
        "self_attn.g_proj.weight" => (b, vec![big, d]),
        "self_attn.o_proj.weight" => (b, vec![d, big]),
        "self_attn.b_proj.weight" => (b, vec![kh, d]),
        "self_attn.f_a_proj.weight" => (b, vec![kd, d]),
        "self_attn.f_b_proj.weight" => (b, vec![qd, kd]),
        "self_attn.dt_bias" => (f, vec![qd]),
        // (as released: the delta heads' size, not the heads' number, which the loader reads the first of)
        "self_attn.A_log" | "self_attn.o_norm.weight" => (f, vec![kd]),
        "self_attn.q_conv1d.weight" | "self_attn.k_conv1d.weight" | "self_attn.v_conv1d.weight" => (f, vec![qd, 1, conv]),
        "self_attn.q_a_proj.weight" => (b, vec![ql, d]),
        "self_attn.q_a_layernorm.weight" => (b, vec![ql]),
        "self_attn.q_b_proj.weight" => (b, vec![heads * (nope + rope), ql]),
        "self_attn.kv_a_proj_with_mqa.weight" => (b, vec![kvl + rope, d]),
        "self_attn.kv_a_layernorm.weight" => (b, vec![kvl]),
        "self_attn.kv_b_proj.weight" => (b, vec![heads * (nope + vh), kvl]),
        // (the sparse attention's indexer, where the config has one)
        "self_attn.indexer.wq_b.weight" => {
            (b, vec![t["dsa_config"]["index_num_heads"].as_u64()? as usize * t["dsa_config"]["index_head_dim"].as_u64()? as usize, ql])
        }
        "self_attn.indexer.wk.weight" => (b, vec![t["dsa_config"]["index_head_dim"].as_u64()? as usize, d]),
        "self_attn.indexer.weights_proj.weight" => (b, vec![t["dsa_config"]["index_num_heads"].as_u64()? as usize, d]),
        "self_attn.indexer.k_norm.weight" | "self_attn.indexer.k_norm.bias" => (b, vec![t["dsa_config"]["index_head_dim"].as_u64()? as usize]),
        _ => return None,
    })
}

/// What Kimi-K3's image tower is in its releases (`describe::kimi_tower`), Kimi-K3's and Kimi-K3.1-Pro's the same: 27 layers 1,024 wide of 12 heads over
/// 1,536 and 4,096 neurons of the tanh GELU, no bias, RMS norms at f32's epsilon (the class is built with none), patches of 14 pixels with no bias, a table
/// of 64 x 64 places read bilinearly, and the projector: an RMS norm of the rows, a block of 2 x 2 of them through 4,096 GELU neurons into the text's 7,168,
/// and an RMS norm at 1e-5 after. The kernels run it. A checkpoint of the text model alone has none, and another tower's settings are refused by name.
#[test]
fn kimi_k3s_image_tower_is_its_releases() {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerLayer, TowerMixer, TowerOut};
    let config = |name: &str| -> serde_json::Value { serde_json::from_str(fixture(name)["config"].as_str().unwrap()).unwrap() };
    let (cfg, newer) = (config("headers/Kimi-K3.json"), config("headers/Kimi-K3.1-Pro.json"));
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!((t.hidden, t.patches), (1024, Patches { channels: 3, patch: 14, frames: 1, merge: 2, frame_major: false, channel_last: false }));
    assert_eq!(t.embed, PatchEmbed::LinearEdgeTable { side: 64, eps: None, class: false });
    let mixer = TowerMixer::Slim { heads: 12, width: 1536, act: Act::GeluTanh, theta: 10_000.0 };
    assert_eq!(t.layers, vec![TowerLayer { mixer, inter: 4096, eps: f32::EPSILON }; 27]);
    let projector = Projector {
        norm_eps: 0.0,
        hidden: 4096,
        act: Act::Gelu,
        out: 7168,
        bias: false,
        merged_norm: None,
        merging: false,
        post_norm: None,
        post_rms: Some(f32::EPSILON),
        bare: true,
        out_rms: Some(1e-5),
    };
    assert_eq!(t.projector, TowerOut::Mlp(projector));
    let splice = Splice { image_token: 163_605, place: "<|media_pad|>", positions: ImagePositions::Sequence, marks: None, after_norm: false };
    assert_eq!((t.splice, t.tiles.is_none(), t.slices.is_none(), t.crops.is_none()), (splice, true, true, true));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len()), (6, 27));
    assert_eq!(roles.tensor(None, "out_norm").unwrap(), "mm_projector.post_norm.weight");
    assert_eq!(roles.tensor(Some(26), "qkv").unwrap(), "vision_tower.encoder.blocks.26.wqkv.weight");
    assert_eq!((&d.shapes["vision_tower.encoder.blocks.0.wqkv.weight"], &d.shapes["mm_projector.proj.2.weight"]), (&vec![4608, 1024], &vec![7168, 4096]));
    let n = describe(&newer).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((&n.tower, format!("{:?}", n.vision)), (&d.tower, format!("{:?}", d.vision)));
    // (its text model's tensors alone)
    let text: BTreeSet<String> = d.names().into_iter().filter(|n| n.starts_with("language_model.")).collect();
    let alone = super::describe::describe_held(&cfg, &text).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(alone.tower.is_none() && alone.vision.is_none() && alone.names().iter().all(|n| text.contains(n)));
    let refused = |key: &str, x: serde_json::Value, want: &str| {
        let mut c = cfg.clone();
        c["vision_config"][key] = x;
        let e = describe(&c).err().unwrap_or_else(|| panic!("{key}: described")).msg;
        assert!(e.contains(want), "{key}: {e}");
    };
    refused("norm_type", "layernorm".into(), "norm_type");
    refused("attn_bias", true.into(), "attn_bias");
    refused("init_pos_emb_width", 32.into(), "init_pos_emb_width");
    refused("merge_kernel_size", serde_json::json!([2, 1]), "merge_kernel_size");
    refused("text_hidden_size", 4096.into(), "text_hidden_size");
    refused("qkv_hidden_size", 1000.into(), "not a tower of this kind");
    // (a key nobody knows leaves the text model, which reads no images)
    text_alone_by(&cfg, "use_deepstack");
    let mut c = cfg.clone();
    c["media_placeholder_token_id"] = 163_840.into();
    assert!(describe(&c).unwrap_err().msg.contains("one of the vocabulary's 163840"));
}

/// #333, Kimi-K3.1-Pro (released 2026-11-02; wrapper model type `kimi_k31`, text model Kimi-K3's `kimi_linear`): its released config.json describes, by its
/// keys alone, a weight map that is its safetensors index (497,340 tensors in 96 files, 1,561,217,377,280 bytes, the index's total: its file headers recorded
/// by ranges, no weight read). Every tensor the description reads is there at the dtype and shape the config's numbers make it, and every tensor there is read,
/// the image tower's and its projector's 168 among them (`kimi_k3s_image_tower_is_its_releases`). It differs from Kimi-K3 (headers/Kimi-K3.json) in 120 tensors, the
/// sparse indexer's five (wq_b, wk, weights_proj, a key norm's weight and bias) on each of the 24 latent attention layers, and in nothing else: the
/// description is Kimi-K3's but for `dsa_config`, whose keys are the indexer's heads (32 of 128), keys (LayerNorm-ed, with a bias), 2,048 picks, no rotary and
/// no shared picks.
#[test]
fn kimi_k31_pros_weight_map_is_its_index() {
    use super::kinds::*;
    let (h, h3) = (fixture("headers/Kimi-K3.1-Pro.json"), fixture("headers/Kimi-K3.json"));
    assert_eq!(h["repo"].as_str(), Some("moonshotai/Kimi-K3.1-Pro"));
    let (cfg, cfg3): (serde_json::Value, serde_json::Value) =
        (serde_json::from_str(h["config"].as_str().unwrap()).unwrap(), serde_json::from_str(h3["config"].as_str().unwrap()).unwrap());
    assert_eq!((cfg["model_type"].as_str(), cfg3["model_type"].as_str()), (Some("kimi_k31"), Some("kimi_k3")));
    let (d, d3) = (describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg)), describe(&cfg3).unwrap());
    let (t, t3) = (header_tensors(&h), header_tensors(&h3));
    let have: BTreeSet<String> = t.keys().cloned().collect();
    assert_eq!((t.len(), t3.len()), (497_340, 497_220));
    assert_eq!(
        t.values().map(|x| x.2).sum::<u64>(),
        1_561_217_377_280,
        "the index's total size (its metadata, read by a range request: the 59 MB index is over the recorder's text limit)"
    );
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (nothing left: the text model's, and the image tower's 27 blocks of six tensors and its three, and the projector's three)
    let names = d.names();
    let left: Vec<&String> = have.iter().filter(|n| !names.contains(*n)).collect();
    assert!(left.is_empty() && d.unread.is_empty(), "{left:?}, {:?}", d.unread);
    let seeing = names.iter().filter(|n| n.starts_with("vision_tower.") || n.starts_with("mm_projector.")).count();
    assert_eq!((names.len(), seeing, d.mtp_layers, d.scales.len()), (497_340, 27 * 6 + 3 + 3, 0, 92 * 896 * 3));
    // (every tensor read at its dtype and shape: the config's numbers, and the description's where it says them)
    for n in &names {
        let (dtype, shape, _) = &t[n];
        match kimi_tensor(&cfg, n) {
            Some(want) => assert_eq!((dtype.as_str(), shape), (want.0, &want.1), "{n}"),
            // (the image tower's: bf16, its shape the description's below)
            None => assert!(!n.starts_with("language_model.") && dtype == "BF16" && d.shapes.contains_key(n), "{n}: no tensor of the layout has this name"),
        }
        // (a routed expert's matrix: its codes two to a byte, `[rows, cols / 2]`)
        if let Some(s) = d.shapes.get(n) {
            let stored = if d.scales.contains_key(n) { vec![s[0], s[1] / 2] } else { s.clone() };
            assert_eq!(&stored, shape, "{n}: the description's shape");
        }
    }
    // (against Kimi-K3: the tensors it adds, each of the 24 latent attention layers' indexer, and the rest the same at the same dtype and shape)
    let full: Vec<usize> =
        cfg["text_config"]["linear_attn_config"]["full_attn_layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize - 1).collect();
    assert_eq!((full.len(), cfg["text_config"]["dsa_config"]["dsa_layers"].as_array().unwrap().len()), (24, 24));
    let added: BTreeSet<&String> = have.iter().filter(|n| !t3.contains_key(*n)).collect();
    let want: BTreeSet<String> = full
        .iter()
        .flat_map(|l| {
            ["wq_b.weight", "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"]
                .map(|x| format!("language_model.model.layers.{l}.self_attn.indexer.{x}"))
        })
        .collect();
    assert_eq!(added, want.iter().collect::<BTreeSet<_>>());
    assert!(t3.keys().all(|n| t.contains_key(n)) && t3.iter().all(|(n, v)| &t[n] == v), "the other tensors are Kimi-K3's");
    let names3 = d3.names();
    assert_eq!(names.iter().filter(|n| !names3.contains(*n)).collect::<BTreeSet<_>>(), want.iter().collect::<BTreeSet<_>>());
    assert!(names3.iter().all(|n| names.contains(n)));
    // (the description: Kimi-K3's but for the indexer on the layers `dsa_config` names; the config's other differences (the wrapper's name, the ignore list's two
    // more entries for tensors that are bf16 in both) leave it as it was)
    let mut plain = cfg.clone();
    plain["text_config"].as_object_mut().unwrap().remove("dsa_config");
    let p = describe(&plain).unwrap();
    assert!(p.desc == d3.desc && p.names() == d3.names() && p.shapes == d3.shapes && p.scales == d3.scales, "without dsa_config it is Kimi-K3's");
    let ix = Indexer {
        heads: 32,
        head_dim: 128,
        top_k: 2048,
        block: 1,
        shared: false,
        form: IndexForm::Gated { key: Norm { kind: NormKind::Layer, ..Norm::rms(cfg["text_config"]["rms_norm_eps"].as_f64().unwrap() as f32) } },
        rope: 0,
        rope_style: None,
        q_in: None,
        pos_scale: false,
        rope_tail: false,
        key_eps_other: None,
    };
    let mut latent = 0;
    for (b, was) in d.desc.blocks.iter().zip(&d3.desc.blocks) {
        match (&b.body, &was.body) {
            (Body::Mixer(Mixer::Mla(m)), Body::Mixer(Mixer::Mla(w))) => {
                assert_eq!((m.indexer.as_ref(), &Mla { indexer: None, ..m.clone() }), (Some(&ix), w));
                latent += 1;
            }
            (x, y) => assert_eq!(x, y),
        }
    }
    assert_eq!(latent, 24);
}

/// #333, Qwen3.8-2.4T-A95B's weight map, described from its released config.json (the Qwen3.5 layout with experts, `Qwen3_5MoeForCausalLM`), is its safetensors
/// index (its 213 files' headers, recorded by ranges with no weight read: 1,609 tensors, 4,892,365,451,008 bytes, the index's total). The config does not
/// say how a checkpoint stores the experts: the description's form for one with no index names each expert's three matrices a tensor (as the layout's earlier
/// releases are saved), and this release holds each layer's 512 experts as two stacked tensors (`mlp.experts.gate_up_proj` [512, 4096, 8192] and
/// `down_proj` [512, 8192, 2048], transformers' own form), so a description held to its index (`describe_held`, which a directory's loader is given) names those.
/// Every tensor it reads is there at the shape it says, and every tensor there is read, the draft head's 19 too (`mtp.*`: its front's norms and product
/// and one full-attention layer with its 512 experts stacked as the model's are).
#[test]
fn qwen38_2_4ts_weight_map_is_its_index() {
    use super::describe::{describe_held, Source};
    let h = fixture("headers/Qwen3.8-2.4T-A95B.json");
    assert_eq!((h["repo"].as_str(), h["index_total_size"].as_u64()), (Some("Qwen/Qwen3.8-2.4T-A95B"), Some(4_892_365_451_008)));
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let (t, have) = (header_tensors(&h), header_names(&h));
    assert_eq!((t.len(), t.values().map(|x| x.2).sum::<u64>()), (1609, 4_892_365_451_008));
    assert!(t.values().all(|x| x.0 == "BF16"));
    // (the config alone: each expert's matrices a tensor, 92 layers of 512 experts of three, none of which the checkpoint has)
    let alone = describe(&cfg).unwrap();
    let e = alone.check(&have, true).unwrap_err().msg;
    assert!(e.contains(&format!("{} tensors", 93 * 512 * 3)), "{e}");
    let d = describe_held(&cfg, &have).unwrap_or_else(|e| panic!("{}", e.msg));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.desc.blocks, alone.desc.blocks, "the same kinds, the experts' stored form apart");
    let names = d.names();
    assert_eq!((names.len(), names.iter().filter(|n| n.starts_with("mtp.")).count()), (1609, 19));
    assert!(have.iter().all(|n| names.contains(n)));
    assert_eq!((d.mtp_layers, d.desc.mtp.len()), (1, 1));
    // (every tensor read at its shape: a shape said for each, and the header's)
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), names, "a shape for every tensor described");
    for (n, s) in &d.shapes {
        assert_eq!(&t[n].1, s, "{n}");
    }
    let role = |l: usize, r: &str| match d.blocks[2 * l + 1].iter().find(|(x, _)| x == r) {
        Some((_, Source::Tensor(n))) => n.clone(),
        other => panic!("layer {l} {r}: {other:?}"),
    };
    assert_eq!(role(91, "experts_gate_up"), "model.layers.91.mlp.experts.gate_up_proj");
    assert_eq!((d.shapes[&role(0, "experts_gate_up")].clone(), d.shapes[&role(0, "experts_down")].clone()), (vec![512, 4096, 8192], vec![512, 8192, 2048]));
    // (a directory is held to its own index: this release's names read stacked, a per-expert checkpoint's (the random case of the layout) per expert, a directory
    // with no index as the config alone says)
    let dir = std::env::temp_dir().join(format!("glyd-describe-stored-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let held = |cfg: &serde_json::Value, names: &BTreeSet<String>| {
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let map: serde_json::Map<String, serde_json::Value> = names.iter().map(|n| (n.clone(), "model-00001.safetensors".into())).collect();
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({ "weight_map": map }).to_string()).unwrap();
        super::describe::describe_dir(&dir).map(|x| x.0)
    };
    let from_dir = held(&cfg, &have).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((from_dir.names(), from_dir.shapes), (names, d.shapes.clone()));
    let tiny = fixture("qwen35moe_tiny_config.json");
    let per_expert = describe(&tiny).unwrap();
    let from_dir = held(&tiny, &per_expert.names()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(from_dir.names() == per_expert.names() && from_dir.shapes == per_expert.shapes);
    assert!(matches!(from_dir.blocks[1].iter().find(|(r, _)| r == "experts_gate_up"), Some((_, Source::Experts(e))) if e.len() == 32));
    let _ = std::fs::remove_dir_all(&dir);
}

/// #333, Qwen3.8-2.4T-A95B's stacked experts as the lossy route's packer reads them (`stacked_rows`): each of the 92 layers' and the draft head's 512 experts' three matrices the
/// config alone names (the names its save gives them) is its rows of the layer's stacked tensor in its recorded headers, gate then up then the next expert,
/// every row of the 93 x 2 stacked tensors one matrix's; the release's lossy plan reads each from those rows (`pack::plan`). A description held
/// to a checkpoint of a tensor an expert's matrix gives none, and one whose experts do not cover the stacked tensor's rows is refused.
#[test]
fn qwen38_2_4ts_stacked_experts_are_rows_of_its_tensors() {
    use super::describe::{describe_held, stacked_rows};
    let h = fixture("headers/Qwen3.8-2.4T-A95B.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let (t, have) = (header_tensors(&h), header_names(&h));
    let (alone, held) = (describe(&cfg).unwrap(), describe_held(&cfg, &have).unwrap());
    let rows = stacked_rows(&alone, &held).unwrap();
    assert_eq!(rows.len(), 93 * 512 * 3);
    assert_eq!(rows["mtp.layers.0.mlp.experts.1.gate_proj.weight"], ("mtp.layers.0.mlp.experts.gate_up_proj".to_string(), 4096, 6144));
    let at = |n: &str| rows[n].clone();
    let gu = "model.layers.7.mlp.experts.gate_up_proj".to_string();
    assert_eq!(at("model.layers.7.mlp.experts.0.gate_proj.weight"), (gu.clone(), 0, 2048));
    assert_eq!(at("model.layers.7.mlp.experts.0.up_proj.weight"), (gu.clone(), 2048, 4096));
    assert_eq!(at("model.layers.7.mlp.experts.511.up_proj.weight"), (gu, 511 * 4096 + 2048, 512 * 4096));
    assert_eq!(at("model.layers.91.mlp.experts.300.down_proj.weight"), ("model.layers.91.mlp.experts.down_proj".into(), 300 * 8192, 301 * 8192));
    // (every row of every stacked tensor one matrix's)
    let mut covered: std::collections::BTreeMap<&str, usize> = Default::default();
    for (tensor, a, b) in rows.values() {
        *covered.entry(tensor.as_str()).or_default() += b - a;
    }
    // (the draft head's layer's two stacks after the 92 layers')
    assert_eq!(covered.len(), 93 * 2);
    for (n, r) in covered {
        assert_eq!(r as u64, t[n].1[0] as u64 * t[n].1[1] as u64, "{n}");
    }
    // (a checkpoint of a tensor an expert's matrix: none; a stacked tensor the experts do not cover: refused)
    assert!(stacked_rows(&alone, &alone).unwrap().is_empty());
    let mut short = held.clone();
    short.shapes.insert("model.layers.0.mlp.experts.down_proj".into(), vec![512, 8192 + 64, 2048]);
    assert!(stacked_rows(&alone, &short).unwrap_err().msg.contains("expert 0's matrices take 8192 of its 8256 rows"));
    let qwen35 = crate::support::row(crate::support::Family::Qwen35).saves.unwrap();
    let mc = crate::runtime::config::ModelConfig::from_value(&cfg).unwrap();
    let plan = crate::pack::plan(&mc, glyd_gpu::save::Layout::Int6, &qwen35, Some(&held), &|_| false, &|_| None).unwrap();
    assert!(plan.contains(
        r#"{"linear": ["model.layers.7.mlp.experts.511.gate_proj", "model.layers.7.mlp.experts.511.up_proj"], "from": [{"tensor": "model.layers.7.mlp.experts.gate_up_proj", "rows": [2093056, 2095104]}, {"tensor": "model.layers.7.mlp.experts.gate_up_proj", "rows": [2095104, 2097152]}]}"#
    ));
    assert!(!plan.contains(r#""from": ["model.layers.7.mlp.experts.511.gate_proj""#));
}

/// Every config of tests/fixtures describes from its own file, the toy and tiny ones as the released (Ibis's Qwen3.8-Flash-Next too: 48 layers of two blocks, and
/// the n-gram embedding's block before its second layer).
#[test]
fn every_fixture_config_describes() {
    for (f, blocks) in [
        ("gemma4_12b_config.json", 96),
        ("glm5_next_config.json", 90),
        ("glm5_next_tiny_config.json", 10),
        ("glm5_next_toy_config.json", 16),
        ("nemotron_h_config.json", 88),
        ("nemotron_h_moetoy_config.json", 6),
        ("qwen4x_config.json", 97),
    ] {
        let d = describe(&fixture(f)).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
        assert_eq!(d.desc.blocks.len(), blocks, "{f}");
    }
    for (repo, c) in fixture("qwen35_configs.json").as_object().unwrap() {
        describe(c).unwrap_or_else(|e| panic!("{repo}: {}", e.msg));
    }
}

/// Each fixture config's description, from its config.json alone, is the one recorded in tests/fixtures/descriptions.json (its blocks, its tensors and the
/// digests of its kinds and weight map), and a config that is refused is refused with the words recorded: a change to the builder that changes any
/// fixture's description fails here, by name. GLYD_BLESS_DESCRIPTIONS=1 writes the record anew (for a change meant to alter one).
#[test]
fn fixture_descriptions_are_unchanged() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/descriptions.json");
    // (each config's record: its description's digests, and what the planner and the refusals read of the same file, `addfamily::record_of`)
    let now: serde_json::Map<String, serde_json::Value> = crate::addfamily::fixture_configs(&crate::addfamily::tree())
        .unwrap()
        .into_iter()
        .map(|(name, cfg)| (name, crate::addfamily::record_of(&cfg)))
        .collect();
    if std::env::var_os("GLYD_BLESS_DESCRIPTIONS").is_some() {
        std::fs::write(&path, serde_json::to_string_pretty(&now).unwrap() + "\n").unwrap();
        return;
    }
    let was: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for (name, e) in &now {
        assert_eq!(was.get(name), Some(e), "{name}: its description is not the one recorded (tests/fixtures/descriptions.json)");
    }
    let gone: Vec<_> = was.keys().filter(|k| !now.contains_key(*k)).collect();
    assert!(gone.is_empty(), "recorded, and no fixture now: {gone:?}");
    // (every config describes)
    let refused: Vec<_> = now.iter().filter(|(_, e)| e.get("refused").is_some()).map(|(n, _)| n.as_str()).collect();
    assert!(refused.is_empty(), "{refused:?}");
}

/// No fixture's description names an attention in f32, and none with a rotary names f32 cos and sin: every family's readers run in bf16 and hold the
/// products, the probabilities, the output and the rotary's cos and sin in it, as the executor does, and a reference that rounds less is one a release's
/// own tensors fail on the rounding alone (Granite 4.2's did, five attention blocks past the layer check's bound). `ModelDesc::f32_arithmetic` is how a
/// transformers fixture in float32 is read; a builder names its readers' rounding points.
#[test]
fn no_fixture_description_names_an_f32_attention() {
    use super::kinds::{AttnRounding, Body, Mixer};
    let (mut seen, mut turned) = (0, 0);
    for (name, cfg) in crate::addfamily::fixture_configs(&crate::addfamily::tree()).unwrap() {
        let Ok(d) = describe(&cfg) else { continue };
        for (i, b) in d.desc.blocks.iter().chain(d.desc.mtp.iter().flat_map(|m| m.blocks.iter())).enumerate() {
            if let Body::Mixer(Mixer::Attention(a)) = &b.body {
                assert_ne!(a.rounding, AttnRounding::F32, "{name}: block {i}'s attention is the f32 function");
                assert!(a.rope.is_none() || a.rounding != AttnRounding::Flash, "{name}: block {i}'s attention has a rotary and f32 cos and sin");
                seen += 1;
                turned += a.rope.is_some() as usize;
            }
        }
    }
    assert!(seen > 1000 && turned > 500, "{seen} attentions, {turned} with a rotary");
}

/// Nemotron 3's released configs (Nano, 3.5 Lightning) say `moe_shared_expert_overlap: true`, a schedule of the shared experts beside the exchange between GPUs,
/// not arithmetic: the description is the same whichever it says.
#[test]
fn nemotron_h_shared_expert_overlap_is_read_either_way() {
    let mut cfg = fixture("nemotron_h_config.json");
    let off = format!("{:#?}", describe(&cfg).unwrap().desc);
    cfg["moe_shared_expert_overlap"] = serde_json::Value::Bool(true);
    let on = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(format!("{:#?}", on.desc), off);
}

/// Nemotron 3.5 Lightning's released config (the recorded header, tests/fixtures/headers/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.json) says
/// `mtp_layers_block_type` (["attention", "moe"]: the layers of its multi-token-prediction head, one step of `num_nextn_predict_layers` 1). The head refused it for that
/// key. It describes: 52 layers (23 Mamba-2, 6 attention, 23 mixtures of experts with no latent) and its draft head of the joined form (an attention and a mixture of experts of the
/// model's kinds, the front in its first layer, the final norm in its last), every tensor of the checkpoint read at the shape the config makes it. The key absent and the older
/// string form say the same head; a head of a layer kind this does not run is counted and left by name, the model described all the same.
#[test]
fn nemotron_3_5_lightning_describes_with_its_draft_head() {
    use super::kinds::*;
    let h = fixture("headers/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert_eq!(cfg["mtp_layers_block_type"], serde_json::json!(["attention", "moe"]));
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    assert_eq!(d.desc.blocks.len(), 52);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Mamba2(_)))), 23);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(_)))), 6);
    assert_eq!(count(&|b| matches!(b, Body::Ffn(Ffn::Moe(m)) if m.experts == 128 && m.latent.is_none())), 23);
    // (the head: its blocks two of the model's own kinds, its norms the model's)
    let [head] = &d.desc.mtp[..] else { panic!("{}", d.desc.mtp.len()) };
    assert_eq!((d.mtp_layers, d.mtp.len(), head.input, head.blocks.len()), (1, 1, MtpInput::Joined, 2));
    assert_eq!((head.norm_embed, head.norm_hidden, head.final_norm), (d.desc.final_norm, d.desc.final_norm, d.desc.final_norm));
    let like = |b: &Block| d.desc.blocks.iter().any(|x| format!("{x:?}") == format!("{b:?}"));
    assert!(like(&head.blocks[0]) && like(&head.blocks[1]));
    assert!(matches!(head.blocks[0].body, Body::Mixer(Mixer::Attention(_))) && matches!(head.blocks[1].body, Body::Ffn(Ffn::Moe(_))));
    let have = header_names(&h);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let (names, draft): (Vec<&String>, Vec<&String>) = have.iter().partition(|n| !n.starts_with("mtp."));
    assert_eq!(
        draft.len(),
        4 + 2 * 128 + 2 + 2 + 4 + 2,
        "the head's tensors: eh_proj, enorm, hnorm, final_layernorm; 128 experts of two; the router's two; the shared expert's two; q k v o; two norms"
    );
    assert!(draft.iter().chain(&names).all(|n| d.names().contains(*n)));
    // (each tensor read, at the header's shape)
    let mut shape = std::collections::BTreeMap::new();
    for g in h["groups"].as_array().unwrap() {
        let sh: Vec<usize> = g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let mask = g["mask"].as_str().unwrap().to_string();
        let ls: Vec<String> = g["layers"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap().to_string()).collect();
        for l in if mask.contains("{L}") { ls } else { vec![String::new()] } {
            for e in 0..g["experts"].as_u64().unwrap().max(1) {
                shape.insert(mask.replace("{L}", &l).replace("{E}", &e.to_string()), sh.clone());
            }
        }
    }
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), d.names(), "a shape for every tensor described");
    for (n, want) in &d.shapes {
        assert_eq!(&shape[n], want, "{n}");
    }
    // (the head the key lists, the family's own where it is absent; the model's layers whatever it says)
    let same = format!("{:?}", (&d.desc, &d.blocks, &d.shapes, d.mtp_layers));
    for edit in [
        |c: &mut serde_json::Value| drop(c.as_object_mut().unwrap().remove("mtp_layers_block_type")),
        |c: &mut serde_json::Value| {
            c.as_object_mut().unwrap().remove("mtp_layers_block_type");
            c["mtp_hybrid_override_pattern"] = "*E".into();
        },
    ] {
        let mut c = cfg.clone();
        edit(&mut c);
        let e = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{:?}", (&e.desc, &e.blocks, &e.shapes, e.mtp_layers)), same);
    }
    let mut c = cfg.clone();
    c["mtp_layers_block_type"] = serde_json::json!(["linear_attention", "mlp"]);
    let e = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((e.mtp_layers, e.desc.mtp.len(), e.mtp.len(), e.unread.as_slice()), (1, 0, 0, &["mtp.".to_string()][..]));
    assert_eq!(format!("{:?}", (&e.desc.blocks, &e.blocks)), format!("{:?}", (&d.desc.blocks, &d.blocks)));
    assert!(e.shapes.keys().all(|n| !n.starts_with("mtp.")));
    e.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// Nemotron 3.5 Super-VL's release (the recorded header, tests/fixtures/headers/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.json) describes as its text
/// model alone under the omni wrapper: the config under `llm_config`, 88 layers (40 Mamba-2, 8 attention, 40 of 512 experts in a latent of 1024, 22 a
/// token), each tensor under `language_model.` at the header's shape; and its RADIO tower (`describe::radio_tower`): 32 layers of 16 heads over 1,280
/// with q, k and v one product, a table of 128 x 128 rows, ten rows before the patches, the final LayerNorm (its text model has a draft layer), the
/// projector of 20,480 into the text's 4,096 with relu2, every tensor at the header's shape, its text model's draft head's too. Left by name: the tower's video product,
/// its pixels' normalization and the summary's indices. The description is the one the text model's own config gives but for the names. An audio
/// encoder, a text model of another type, a tower of SwiGLU MLPs, a layer scale and a pixel shuffle other than v2 are refused; a wrapper's key nobody
/// knows is named.
#[test]
fn nemotron_super_vl_describes_its_text_model_under_the_wrapper() {
    use super::kinds::{Body, Ffn, Mixer};
    let h = fixture("headers/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied), (88, 4096, 131072, false));
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Mamba2(_)))), 40);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(a)) if a.rope.is_none() && a.heads == 32 && a.kv_heads == 2)), 8);
    let latent = |m: &super::kinds::Moe| m.latent.as_ref().map(|l| l.dim);
    assert_eq!(count(&|b| matches!(b, Body::Ffn(Ffn::Moe(m)) if m.experts == 512 && m.router.top_k == 22 && latent(m) == Some(1024))), 40);
    assert!(d.desc.vision.is_none(), "its tower is one of stages");
    let left: Vec<String> = ["language_model.mtp."].into_iter().chain(super::names::part::RADIO_UNREAD.iter().copied()).map(String::from).collect();
    assert_eq!((d.mtp_layers, d.desc.mtp.len(), d.unread.as_slice()), (1, 1, &left[..]));
    {
        use super::kinds::{Act, ImagePositions, PatchEmbed, Shuffle, TowerMixer, TowerOut};
        let t = d.tower.as_ref().expect("its tower is described");
        assert_eq!((t.hidden, t.layers.len(), t.patches.patch, t.patches.merge, t.patches.dim()), (1280, 32, 16, 2, 768));
        assert_eq!(t.embed, PatchEmbed::LinearCropTable { side: 128, prefix: 10 });
        assert!(t
            .layers
            .iter()
            .all(|l| l.mixer == TowerMixer::Windowed { heads: 16, act: Act::Gelu, theta: 0.0, window: 0 } && l.inter == 5120 && l.eps == 1e-6));
        assert_eq!(t.projector, TowerOut::Shuffle(Shuffle { norm_eps: Some(1e-6), rms_eps: 1e-5, hidden: 20480, act: Act::Relu2, out: 4096 }));
        assert_eq!(
            (t.splice.image_token, t.splice.place, t.splice.positions, t.splice.marks),
            (18, "<image>", ImagePositions::Sequence, Some(["<img>", "</img>"]))
        );
        crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
        let roles = d.vision.as_ref().unwrap();
        assert_eq!(roles.tensor(Some(31), "qkv").unwrap(), "vision_model.radio_model.model.blocks.31.attn.qkv.weight");
        assert_eq!(roles.own.len() + roles.blocks.iter().map(Vec::len).sum::<usize>(), 8 + 32 * 12);
    }
    assert_eq!((d.embed.as_str(), d.head.as_deref()), ("language_model.backbone.embeddings.weight", Some("language_model.lm_head.weight")));
    assert_eq!(d.final_norm, "language_model.backbone.norm_f.weight");
    let have = header_names(&h);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let parts = |p: &str| have.iter().filter(|n| n.starts_with(p)).count();
    assert_eq!((parts("language_model.mtp."), parts("vision_model."), parts("vision_projector."), parts("mlp1.")), (1040, 391, 2, 3));
    // (of the tower's 396 tensors, all but the four that compute nothing for an image are read)
    assert_eq!(have.iter().filter(|n| left[1..].iter().any(|p| n.starts_with(p.as_str()))).count(), 4);
    let named = d.names();
    assert!(have.iter().all(|n| named.contains(n) || left.iter().any(|p| n.starts_with(p.as_str()))));
    let held = header_tensors(&h);
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), named, "a shape for every tensor described");
    for (n, want) in &d.shapes {
        assert_eq!(&held[n].1, want, "{n}");
    }
    // (the text model's own config describes the same blocks: the wrapper changes the names and nothing else)
    let mut alone = cfg["llm_config"].clone();
    alone["num_hidden_layers"] = 88.into();
    let a = describe(&alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(format!("{:?}", a.desc), format!("{:?}", d.desc));
    assert_eq!(a.embed, "backbone.embeddings.weight");
    // (transformers' key for the text model reads as the release's)
    let mut renamed = cfg.clone();
    let llm = renamed.as_object_mut().unwrap().remove("llm_config").unwrap();
    renamed["text_config"] = llm;
    assert_eq!(format!("{:?}", describe(&renamed).unwrap().desc), format!("{:?}", d.desc));
    let refused = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = cfg.clone();
        edit(&mut c);
        describe(&c).unwrap_err().msg
    };
    let audio = refused(&|c| c["sound_config"] = serde_json::json!({"model_type": "parakeet_encoder"}));
    assert_eq!(audio, format!("nemotron_h_omni: {}", super::describe::NEMOTRON_OMNI_AUDIO_NOT_READ));
    assert!(refused(&|c| c["image_grid"] = 3.into()).contains("image_grid"));
    assert!(refused(&|c| c["vision_config"]["use_swiglu_ffn"] = true.into()).contains("use_swiglu_ffn"));
    assert!(refused(&|c| c["vision_config"]["layerscale_value"] = 0.1.into()).contains("layerscale_value"));
    assert!(refused(&|c| c["ps_version"] = "v1".into()).contains("ps_version"));
    assert!(refused(&|c| c["vision_config"]["model_type"] = "siglip".into()).contains("model_type"));
    text_alone_by(&cfg, "patch_drop");
    // (a release whose text model has no draft layer and that says no final norm, Bolt's: no LayerNorm before the pixel shuffle)
    let mut bolt = cfg.clone();
    bolt["vision_final_layernorm"] = false.into();
    let t = describe(&bolt).unwrap().tower.unwrap();
    assert_eq!(t.projector.shuffle().map(|s| s.norm_eps), Some(None));
}

/// Nemotron 3.5 Bolt's released config (tests/fixtures/nemotron_bolt_config.json: the omni wrapper over a puzzle text model) describes with each
/// mixture-of-experts layer its own: of its 88 layers the 40 of experts hold 240, 304, 368, 432 or 496 of them, 1536 to 2560 wide, 9 a token, as its
/// `block_configs` say a layer, and the description names exactly the experts each layer has (the counts by width are the release's checkpoint's, as
/// intake read its headers: 240 of 1536, 3024 of 2048, 5072 of 2304, 5488 of 2560, each an up and a down). It is the Nemotron-H family's, and
/// nothing of it is refused by a part: every level but hummingbird takes each layer by its own numbers. A layer's dict that is of another type than the pattern's, or sets a key that is not read a
/// layer, is refused by name; a plain `nemotron_h` config does not read `block_configs`.
#[test]
fn nemotron_bolt_describes_each_layers_own_experts() {
    use super::kinds::{Body, Ffn, Mixer};
    let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nemotron_bolt_config.json")).unwrap();
    let cfg: serde_json::Value = serde_json::from_str(&text).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.mtp_layers), (88, 4096, 131072, 0));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    assert_eq!((count(&|b| matches!(b, Body::Mixer(Mixer::Mamba2(_)))), count(&|b| matches!(b, Body::Mixer(Mixer::Attention(_))))), (40, 8));
    // (each layer of experts: its count and its experts' width as its dict says, 9 a token, in a latent of 1024, the shared expert 5376 wide)
    let dicts = cfg["llm_config"]["block_configs"].as_array().unwrap();
    let (mut by_count, mut by_width) = (std::collections::BTreeMap::new(), std::collections::BTreeMap::new());
    for (l, (b, roles)) in d.desc.blocks.iter().zip(&d.blocks).enumerate() {
        let Body::Ffn(Ffn::Moe(m)) = &b.body else { continue };
        let (want, inter) = (dicts[l]["n_routed_experts"].as_u64().unwrap() as usize, dicts[l]["moe_intermediate_size"].as_u64().unwrap() as usize);
        assert_eq!((m.experts, m.router.top_k, m.latent.as_ref().map(|x| x.dim), m.router.scale), (want, 9, Some(1024), 5.0), "layer {l}");
        let names = |role: &str| roles.iter().find(|(r, _)| r == role).map(|(_, s)| s.names()).unwrap();
        let (up, down) = (names("experts_up"), names("experts_down"));
        assert_eq!((up.len(), down.len()), (want, want), "layer {l}");
        assert!(up.iter().all(|n| d.shapes[n] == [inter, 1024]) && down.iter().all(|n| d.shapes[n] == [1024, inter]), "layer {l}");
        assert_eq!(up[want - 1], format!("language_model.backbone.layers.{l}.mixer.experts.{}.up_proj.weight", want - 1));
        assert_eq!(d.shapes[&names("shared_up")[0]], [5376, 4096], "layer {l}");
        assert_eq!((d.shapes[&names("router")[0]].clone(), d.shapes[&names("choice_bias")[0]].clone()), (vec![want, 4096], vec![want]), "layer {l}");
        *by_count.entry(want).or_insert(0) += 1;
        *by_width.entry(inter).or_insert(0) += want;
    }
    assert_eq!(by_count.into_iter().collect::<Vec<_>>(), [(240, 12), (304, 6), (368, 9), (432, 10), (496, 3)]);
    assert_eq!(by_width.into_iter().collect::<Vec<_>>(), [(1536, 240), (2048, 3024), (2304, 5072), (2560, 5488)]);
    assert_eq!(d.unread.len(), 4);
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), d.names(), "a shape for every tensor described");
    // (the family's, under the wrapper and alone, and no part of it is refused)
    assert_eq!(crate::runtime::config::ModelConfig::from_value(&cfg).unwrap().family(), Some(crate::support::Family::NemotronH));
    assert_eq!(crate::dynamic::split::not_run(&d), None);
    assert!(crate::support::family(&text, "Bolt").is_ok());
    assert_eq!(crate::runtime::config::ModelConfig::from_value(&cfg["llm_config"]).unwrap().family(), Some(crate::support::Family::NemotronH));
    // (the text model's config alone, under its own names)
    let mut alone = cfg["llm_config"].clone();
    let a = describe(&alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((format!("{:?}", a.desc) == format!("{:?}", d.desc), a.embed.as_str()), (true, "backbone.embeddings.weight"));
    let refused = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = alone.clone();
        edit(&mut c);
        describe(&c).unwrap_err().msg
    };
    assert!(refused(&|c| c["block_configs"][0]["block_type"] = "moe".into()).contains("block_configs[0] is a layer 'E', where the pattern has 'M'"));
    assert!(refused(&|c| c["block_configs"][1]["moe_latent_size"] = 512.into()).contains("block_configs[1] sets moe_latent_size"));
    assert!(refused(&|c| c["block_configs"][0]["n_routed_experts"] = 8.into()).contains("block_configs[0] sets n_routed_experts for a layer 'M'"));
    assert!(refused(&|c| drop(c["block_configs"].as_array_mut().unwrap().pop())).contains("87 block_configs for 88 layers"));
    assert!(refused(&|c| c["block_configs"][1]["num_experts_per_tok"] = 999.into()).contains("layer 1: 999 experts a token of 240"));
    assert!(refused(&|c| c["scoring_func"] = "softmax".into()).contains("scoring_func"));
    // (a plain config's layers are all the config's own: it needs the three keys, and a list of dicts is a key it does not understand)
    alone["model_type"] = "nemotron_h".into();
    assert!(describe(&alone).unwrap_err().msg.contains("no n_routed_experts"));
    (alone["n_routed_experts"], alone["num_experts_per_tok"], alone["moe_intermediate_size"]) = (240.into(), 9.into(), 2048.into());
    assert!(describe(&alone).unwrap_err().msg.contains("block_configs"));
}

/// The tiny Qwen3.8-Flash-Next of tests/fixtures/qwen4x_tiny_manifest.json (the tensors transformers saved for that config: Ibis's random model of the `qwen4x`
/// logits case is made from it): its config describes exactly those tensors, each at its saved shape.
#[test]
fn ibis_tiny_config_describes_its_tensors() {
    let m = fixture("qwen4x_tiny_manifest.json");
    let cfg: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let saved: std::collections::BTreeMap<String, Vec<usize>> = m["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t[0].as_str().unwrap().to_string(), t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()))
        .collect();
    assert_eq!(d.names(), saved.keys().cloned().collect::<BTreeSet<_>>());
    assert_eq!(d.shapes, saved, "each tensor's shape as the config makes it");
    // (8 layers of two blocks, the n-gram embedding's before the second; four streams; the head's collapse is the final mixer)
    use super::kinds::*;
    assert_eq!((d.desc.blocks.len(), d.desc.embed.streams, d.desc.head.collapse, d.mtp_layers), (17, 4, Collapse::GatedMix, 0));
    let Body::Ngram(n) = &d.desc.blocks[2].body else { panic!("{:?}", d.desc.blocks[2].body) };
    assert_eq!((n.order, n.heads, n.dim, n.base, n.seed, n.index, n.eos, n.conv, n.dilation), (3, 8, 256, 1000, 1234, 0, 2000, 4, 3));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[7].body else { panic!("{:?}", d.desc.blocks[7].body) };
    let ix = a.indexer.as_ref().unwrap();
    assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, a.rope.as_ref().unwrap().dim), (4, 128, 8, 4, 64));
    assert!(d
        .desc
        .blocks
        .iter()
        .all(|b| matches!(b.residual, Residual::GatedStreams(GatedStreamsP { streams: 4, lowrank: 64 })) || matches!(b.body, Body::Ngram(_))));
}

/// Qwen4's release (tests/fixtures/headers/Qwen4-35B-A3B.json, `qwen4_moe`) is the preview's layers at the release's counts: 40 layers of 2,048, the
/// n-gram embedding's block before the second; 16 query heads of 256 over 2; the Gated DeltaNet's 16 key heads and 32 value heads of 128; 256 experts, 8 a
/// token, of 512 neurons beside a shared one of 512; four streams mixed at a rank of 256; an indexer of 4 heads of 128 keeping 2,048 tokens in pools of 4;
/// the n-gram table's 16 tables of 128 values in 128 shards padded to 512 rows; a draft head of one layer; the preview's vision tower, its rows 2,048 wide.
/// Every tensor of the checkpoint is read, each at its shape. Its class (`Qwen4MoeTextConfig`) turns the indexer on where a config leaves its keys out (4 heads
/// of 256 keeping 2,048 tokens in pools of 4), reads the draft head's own count and types, and refuses a draft layer of another type; the preview's class
/// knows neither key. The engine's own reading of the config (`ConfigQx`) is the description's.
#[test]
fn qwen4_release_is_the_previews_layers_at_its_counts() {
    use super::kinds::*;
    let h = fixture("headers/Qwen4-35B-A3B.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have: std::collections::BTreeMap<String, Vec<usize>> =
        table.rows.iter().map(|r| (r.name.clone(), r.shape.iter().map(|&x| x as usize).collect())).collect();
    assert_eq!(d.names(), have.keys().cloned().collect::<BTreeSet<_>>(), "every tensor of the checkpoint read, none it lacks");
    for (n, s) in &d.shapes {
        assert_eq!(have.get(n), Some(s), "the shape of {n}");
    }
    assert!(d.unread.is_empty() && d.convention == "Qwen4", "{:?} {}", d.unread, d.convention);
    assert_eq!((d.desc.blocks.len(), d.mtp_layers, d.desc.hidden, d.desc.vocab, d.desc.embed.streams), (81, 1, 2048, 248320, 4));
    let Body::Ngram(n) = &d.desc.blocks[2].body else { panic!("{:?}", d.desc.blocks[2].body) };
    assert_eq!((n.order, n.heads, n.dim, n.base, n.index, n.eos, n.conv, n.dilation, n.table), (3, 8, 2048, 10_000_000, 0, 248044, 4, 3, TableAt::Host));
    let rows: usize = d.shapes.iter().filter(|(n, _)| n.contains("ngram_embedding.shard_")).map(|(_, s)| s[0]).sum();
    assert_eq!((rows, rows % 512), (128 * 1_250_028, 0));
    let Body::Mixer(Mixer::Linear(l)) = &d.desc.blocks[0].body else { panic!("{:?}", d.desc.blocks[0].body) };
    assert_eq!((l.k_heads, l.v_heads, l.k_dim, l.v_dim, l.conv, l.gate_act), (16, 32, 128, 128, 4, Act::Sigmoid));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[7].body else { panic!("{:?}", d.desc.blocks[7].body) };
    let ix = a.indexer.as_ref().unwrap();
    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.rope.as_ref().unwrap().dim), (16, 2, 256, 64));
    assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block), (4, 128, 2048, 4));
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[1].body else { panic!("{:?}", d.desc.blocks[1].body) };
    assert_eq!(
        (m.experts, m.router.top_k, m.shared_gate, d.shapes["model.language_model.layers.0.mlp.experts.down_proj"].clone()),
        (256, 8, true, vec![256, 2048, 512])
    );
    assert!(d
        .desc
        .blocks
        .iter()
        .all(|b| matches!(b.residual, Residual::GatedStreams(GatedStreamsP { streams: 4, lowrank: 256 })) || matches!(b.body, Body::Ngram(_))));
    let v = d.desc.vision.as_ref().expect("the release's vision tower");
    assert_eq!((v.blocks, v.hidden, v.heads, v.inter, v.merge, v.out, v.table, v.image_token), (27, 1152, 16, 4304, 2, 2048, 48, 248056));
    assert_eq!(d.desc.mtp[0].input, MtpInput::Streams);
    let c = crate::qwen4x::ConfigQx::parse(&cfg.to_string(), "x", None).unwrap();
    assert_eq!((c.family, c.layers, c.nv, c.experts, c.top_k, c.hc_rank, c.ix_dim), ("Qwen4", 40, 32, 256, 8, 256, 128));
    crate::qwen4x::ConfigQx::agrees(c, &d).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the release's class: the indexer on where its keys are left out, the draft head's own keys)
    let edited = |f: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut x = cfg.clone();
        f(x["text_config"].as_object_mut().unwrap());
        describe(&x)
    };
    let ixk = ["indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio"];
    let d = edited(&|t| ixk.iter().for_each(|k| _ = t.remove(*k))).unwrap();
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[7].body else { panic!() };
    let ix = a.indexer.as_ref().unwrap();
    assert_eq!(
        (ix.heads, ix.head_dim, ix.top_k, ix.block, d.shapes["model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"].clone()),
        (4, 256, 2048, 4, vec![5 * 256, 2048])
    );
    assert_eq!(edited(&|t| _ = t.insert("num_mtp_layers".into(), 0.into())).unwrap().mtp_layers, 0);
    let two = edited(&|t| {
        t.insert("num_mtp_layers".into(), 2.into());
        t.insert("mtp_layer_types".into(), serde_json::json!(["full_attention", "indexed_attention"]));
    });
    assert_eq!(two.unwrap().mtp_layers, 2);
    let e = edited(&|t| _ = t.insert("mtp_layer_types".into(), serde_json::json!(["linear_attention"]))).unwrap_err().msg;
    assert!(e.contains("mtp_layer_types") && e.contains("indexed attentions"), "{e}");
    // (its FP8 release, Qwen/Qwen4-35B-A3B-FP8: the same config with its quantization_config (fp8, blocks of 128 x 128): refused by the part no reader
    // takes, its n-gram table's one scale)
    let mut fp8 = cfg.clone();
    fp8["quantization_config"] = serde_json::json!({"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]});
    let e = describe(&fp8).unwrap_err().msg;
    assert!(e.contains(super::describe::QWEN4_FP8_NOT_READ) && e.contains("ngram_embedding.weight_scale"), "{e}");
    // (the preview's class knows neither key)
    let mut preview = fixture("qwen4x_config.json");
    preview["text_config"]["num_mtp_layers"] = 1.into();
    assert!(describe(&preview).unwrap_err().msg.contains("num_mtp_layers"));
}

/// The vision tower kind of a multimodal config (`describe::with_tower`): the language model alone (`language_model_only`) and a config with no tower describe
/// none; a tower whose features go into the text's layers (deepstack), a text rotary whose M-RoPE sections are not interleaved, an image token outside the
/// vocabulary and rows of another width than the text's are refused in words, each naming what it is. A key the builder does not know leaves the text model.
#[test]
fn a_vision_tower_is_described_or_refused_in_words() {
    let rel = fixture("qwen4x_config.json");
    let edited = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = rel.clone();
        f(&mut c);
        describe(&c)
    };
    let d = edited(&|c| c["language_model_only"] = true.into()).unwrap();
    assert!(d.desc.vision.is_none() && d.vision.is_none() && d.unread == ["model.visual."]);
    let d = edited(&|c| {
        c.as_object_mut().unwrap().remove("vision_config");
    })
    .unwrap();
    assert!(d.desc.vision.is_none());
    for (f, words) in [
        (
            Box::new(|c: &mut serde_json::Value| c["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([5, 11]))
                as Box<dyn Fn(&mut serde_json::Value)>,
            "deepstack",
        ),
        (Box::new(|c: &mut serde_json::Value| c["text_config"]["rope_parameters"]["mrope_interleaved"] = false.into()), "interleaved M-RoPE"),
        (Box::new(|c: &mut serde_json::Value| c["image_token_id"] = 300_000.into()), "image_token_id"),
        (Box::new(|c: &mut serde_json::Value| c["vision_config"]["out_hidden_size"] = 2048.into()), "out_hidden_size 2048"),
        (Box::new(|c: &mut serde_json::Value| c["vision_config"]["num_position_embeddings"] = 2000.into()), "a square table"),
    ] {
        let e = edited(&*f).err().unwrap_or_else(|| panic!("{words}: described")).msg;
        assert!(e.contains(words), "{words}: {e}");
    }
    text_alone_by(&rel, "window_size");
}

/// Ibis's released config (tests/fixtures/qwen4x_config.json) describes every tensor Ibis's engine loads (src/qwen4x.rs: each layer's matrices, the gated
/// residuals' and the final mixer's, the n-gram embedding's products; the MTP layer's, its front's and its final mixer's as the draft head) and the vision
/// tower as the release's own engine read it (src/vision.rs: 27 blocks of 16 heads over 1,152, 4,304 neurons, a 48 x 48 position table, patches of 3 x 2 x
/// 16 x 16 merged 2 x 2 into rows of 2,560, image token 248,056), nothing left; and what it does not take is refused in words.
#[test]
fn ibis_released_config() {
    use super::kinds::*;
    let cfg = fixture("qwen4x_config.json");
    let d = describe(&cfg).unwrap();
    let c = crate::qwen4x::ConfigQx::parse(&cfg.to_string(), "x", None).unwrap();
    let names = d.names();
    let mut loads: Vec<String> = vec!["lm_head.weight".into(), format!("{}embed_tokens.weight", c.prefix)];
    let pack = |p: crate::qwen35::Pack35| p.parts.into_iter().map(|x| x.0).collect::<Vec<_>>();
    for l in 0..c.layers {
        loads.extend(c.layer_packs(l).into_iter().flat_map(pack));
        for g in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let m = format!("{}.{g}", c.layer_name(l));
            loads.extend(c.gr_packs(&m).into_iter().flat_map(pack));
            loads.extend([format!("{m}.hc_norm.weight"), format!("{m}.block_inject_weight.weight")]);
        }
    }
    loads.extend(c.gr_packs(&c.mixer_name(false)).into_iter().flat_map(pack));
    loads.extend(c.ple_pack().into_iter().flat_map(pack));
    // (the draft head: the MTP layer's matrices, norms and gated residuals as a layer's, its front, its own final mixer)
    let head = c.layer_name(c.layers);
    let packs = c.layer_packs(c.layers);
    loads.extend(packs.into_iter().flat_map(pack));
    for g in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let m = format!("{head}.{g}");
        loads.extend(c.gr_packs(&m).into_iter().flat_map(pack));
        loads.extend([format!("{m}.hc_norm.weight"), format!("{m}.block_inject_weight.weight")]);
    }
    for n in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"] {
        loads.push(format!("{head}.self_attn.{n}.weight"));
    }
    loads.extend(c.gr_packs(&c.mixer_name(true)).into_iter().flat_map(pack));
    for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "fc_embedding", "fc_hidden", "hyper_connection_mixer.hc_norm"] {
        loads.push(format!("mtp.{n}.weight"));
    }
    let missing: Vec<&String> = loads.iter().filter(|n| !names.contains(*n)).collect();
    assert!(missing.is_empty(), "{missing:?}");
    assert_eq!((d.desc.blocks.len(), d.mtp_layers, d.desc.hidden, d.desc.vocab), (97, 1, 2560, 248320));
    assert!(d.unread.is_empty(), "{:?}", d.unread);
    let v = d.desc.vision.as_ref().expect("the release's vision tower");
    assert_eq!(
        (v.blocks, v.hidden, v.heads, v.head_dim(), v.inter, v.act, v.patch_dim(), v.merge, v.out, v.table, v.theta, v.image_token),
        (27, 1152, 16, 72, 4304, Act::GeluTanh, 1536, 2, 2560, 48, 10_000.0, 248056)
    );
    let roles = d.vision.as_ref().unwrap();
    assert_eq!((roles.own.len(), roles.blocks.len(), roles.tensor(Some(26), "qkv").unwrap()), (9, 27, "model.visual.blocks.26.attn.qkv.weight"));
    assert_eq!(names.iter().filter(|n| n.starts_with("model.visual.")).count(), 9 + 27 * 12);
    // (the head: one indexed attention and its experts on the model's four streams, its front of two products and its own mixer)
    let h = &d.desc.mtp[0];
    assert_eq!((h.blocks.len(), h.input, d.mtp.len(), d.mtp[0].0.len()), (2, MtpInput::Streams, 1, 2));
    assert!(matches!(&h.blocks[0].body, Body::Mixer(Mixer::Attention(a)) if a.indexer.is_some()) && matches!(h.blocks[1].body, Body::Ffn(Ffn::Moe(_))));
    assert_eq!((d.shapes["mtp.pre_fc_norm_hidden.weight"].clone(), d.shapes["mtp.fc_hidden.weight"].clone()), (vec![4 * 2560], vec![2560, 2560]));
    // (the n-gram table: 128 shards of the 16 tables' rows padded to 128)
    let shards = names.iter().filter(|n| n.contains("ngram_embedding.shard_")).count();
    let rows: usize = d.shapes.iter().filter(|(n, _)| n.contains("ngram_embedding.shard_")).map(|(_, s)| s[0]).sum();
    assert_eq!((shards, rows % 128, d.shapes[&format!("{}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", c.prefix)][1]), (128, 0, 160));
    let refused = |edit: &dyn Fn(&mut serde_json::Value), says: &str| {
        let mut x = cfg.clone();
        edit(&mut x["text_config"]);
        let e = describe(&x).err().unwrap_or_else(|| panic!("{says}: described")).msg;
        assert!(e.contains(says), "{e}");
    };
    refused(&|t| t["indexer_kv_heads"] = 2.into(), "indexer_kv_heads");
    refused(&|t| t["mtp"]["layer_types"] = serde_json::json!(["linear_attention"]), "MTP layer of type linear_attention");
    refused(&|t| t["mtp"]["mtp_use_hidden_state_from_layer"] = 40.into(), "hidden state of a layer before the last");
    refused(&|t| t["indexer_budget"] = 2049.into(), "pools of 4");
    refused(&|t| _ = t.as_object_mut().unwrap().remove("indexer_head_dim"), "some are missing");
    refused(&|t| t["ple_layer_ids"] = serde_json::json!([4]), "ple_layer_ids 4");
    refused(&|t| t["hc_count"] = 1.into(), "1 streams");
    refused(&|t| t["number_of_conv_states"] = 1.into(), "number_of_conv_states");
    refused(&|t| t["qk_norm_type"] = "layer".into(), "qk_norm_type");
    refused(&|t| t["ngram_vocab_size_base"] = (1u64 << 50).into(), "an n-gram embedding");
    refused(&|t| t["heads_per_ngram"] = u64::MAX.into(), "an n-gram embedding");
    // (no n-gram layer: no eos needed, one conv state)
    let mut x = cfg.clone();
    x["text_config"]["ple_layer_ids"] = serde_json::json!([]);
    let plain = describe(&x).unwrap();
    assert!(plain.desc.blocks.len() == 96 && !plain.desc.blocks.iter().any(|b| matches!(b.body, Body::Ngram(_))));
}

/// Ibis's model from its config.json alone, on the CPU reference of the layer kinds, against Ibis's own engine: the random tiny Qwen3.8-Flash-Next of the `qwen4x`
/// logits case (src/logits.rs `qwen4x_random`) and the rows its engine recorded on an RTX 4080 SUPER at kestrel (tests/fixtures/qwen4x_ibis_rows.json.gz, that engine's
/// record: no logits case reads it, as the family is held to this reference and not to that engine's bits), where the random
/// model's experts are on the six-bit grid kestrel holds them on and the engine's other matrices are lossless: the engine runs this model's weights, its activations
/// bf16. The two implementations share no code. The prompt of 24 and the 12 decode steps (the prompt of 150 takes 50 s more here, and measured KL 4.0e-5): KL mean 8.5e-6, max 5.0e-5, the
/// best token 6 of 6 where it leads clearly, the largest logit difference 0.097 (measured 2026-11-23). It counts: with the indexer keeping every token the KL mean is
/// 1.8e-4 and the best token 4 of 6; with the n-gram hash's seed off by one, 1.1e-2 and 0 of 6.
#[cfg(feature = "dev")]
#[test]
fn ibis_model_on_the_reference_against_ibis_engine() {
    use super::kinds::{Body, Mixer};
    use super::reference::model::checkpoint_tensor;
    use crate::logits::{compare, Bound, Fixture};
    let dir = std::env::temp_dir().join(format!("glyd-qwen4x-ref-{}", std::process::id()));
    crate::logits::qwen4x_random(&dir).unwrap();
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
    let mut fx = Fixture::read(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4x_ibis_rows.json.gz")).unwrap();
    // (the long prompt's row left out)
    fx.rows.pop();
    fx.long.clear();
    let src = |n: &str| checkpoint_tensor(&ck, n);
    let run = |d: &super::describe::Described| {
        let mut m = RefModel::load(d, &src).unwrap();
        let mut rows = vec![m.forward(&fx.prompt, 0).unwrap().pop().unwrap()];
        for (i, &t) in fx.decode.iter().enumerate() {
            rows.push(m.forward(&[t], (fx.prompt.len() + i) as u32).unwrap().pop().unwrap());
        }
        rows
    };
    let v = compare(&fx, &Bound::Kl { mean: 5e-5, max: 2e-4, top1: 1.0 }, &run(&d));
    assert!(v.ok && v.max_dlogit < 0.2, "KL mean {:.3e} max {:.3e}, largest logit difference {:.4}: {:?}", v.mean_kl, v.max_kl, v.max_dlogit, v.notes);
    let mut every = d.clone();
    for b in every.desc.blocks.iter_mut() {
        if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
            a.indexer.as_mut().unwrap().top_k = 1 << 20;
        }
    }
    let w = compare(&fx, &Bound::Kl { mean: 5e-5, max: 2e-4, top1: 1.0 }, &run(&every));
    assert!(w.mean_kl > 1e-4, "the indexer's picks do not show: KL mean {:.3e}", w.mean_kl);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A DeepSeek-V4.1 config of the release's keys (vLLM's and llama.cpp's readings of it: `compress_ratios`, the kv, index and candidate sources,
/// the Engram keys), its values small and made up for the test (the release's own config.json is #333's to record). Layers 0 and 1 the window
/// alone; 2 and 3 ratio 2 (both sources 2); 4 to 7 ratio 1 (kv sources 4 and 6, index sources 4, 5 and 6, the candidate source 4); Engram before
/// layers 1 and 5; one draft layer.
fn v41_config() -> serde_json::Value {
    let n = super::kinds::Ngram {
        order: 3,
        heads: 1,
        dim: 8,
        base: 11,
        vocab: 24,
        seed: 0,
        index: 0,
        eos: 0,
        streams: 2,
        conv: 0,
        dilation: 1,
        norm: super::kinds::Norm::rms(1e-6),
        form: super::kinds::NgramForm::Engram,
        table: Default::default(),
    };
    let rows: Vec<u64> = (0..2).map(|i| super::reference::ngram::tables(&super::kinds::Ngram { index: i, ..n }).0.iter().sum()).collect();
    let mut c: serde_json::Value = serde_json::from_str(
        r#"{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32], "activation_scheme": "dynamic", "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"},
        "vision_config": {"num_hidden_layers": 2},
        "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 8, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8, "qk_rope_head_dim": 4, "q_lora_rank": 12,
            "o_lora_rank": 4, "o_groups": 2, "sliding_window": 3, "index_n_heads": 2, "index_head_dim": 8, "index_topk": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1, "moe_intermediate_size": 6, "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": true, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0, "gate_temp": 1.0, "num_hash_layers": 0,
            "hc_mult": 2, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "rope_theta": 10000.0, "compress_rope_theta": 160000.0,
            "rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64, "beta_fast": 32, "beta_slow": 1},
            "max_position_embeddings": 256, "compress_ratios": [0, 0, 2, 2, 1, 1, 1, 1, 0],
            "kv_source_layer_ids": [2, 4, 6], "index_source_layer_ids": [2, 4, 5, 6],
            "candidate_source_layer_id": 4, "candidate_block_size": 2, "candidate_topk_blocks": 1,
            "engram_layer_ids": [1, 5], "engram_max_ngram_size": 3, "engram_n_heads": 1, "engram_head_dim": 4, "engram_vocab_size": 11,
            "engram_compressed_vocab_size": 24, "engram_pad_token_id": 0,
            "num_nextn_predict_layers": 1, "dspark_block_size": 5, "dspark_noise_token_id": 31, "dspark_target_layer_ids": [5, 6, 7],
            "dspark_markov_rank": 4, "dspark_n_routed_experts": 3, "dspark_num_experts_per_tok": 1}}"#,
    )
    .unwrap();
    c["text_config"]["engram_num_embeddings"] = serde_json::json!(rows);
    c
}

/// #333, DeepSeek-V4.1 describes with the kinds there are, through V4.1's three parameters: CSA2's sharing (each compressing layer's entries and
/// picks from the most recent source at or below it, the candidate blocks from layer 4 to the index sources after it), lagged mHC (the head's
/// collapse the last block's weights), Engram before layers 1 and 5 (numpy's multipliers seeded by 10007 times the layer); the weight map reads the
/// sources' compressors and indexers alone, each quantized matrix with its scale, and leaves the drafter, the vision tower and the image tokens'
/// router bias. What it does not describe is refused.
#[test]
fn deepseek_v41_describes_with_csa2_lagged_mhc_and_engram() {
    use super::kinds::*;
    let cfg = v41_config();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.mtp_layers, d.desc.head.collapse), (2 * 8 + 2, 1, Collapse::LastPre));
    let comp = |b: usize| match &d.desc.blocks[b].body {
        Body::Mixer(Mixer::Compressed(c)) => c.clone(),
        x => panic!("block {b}: {x:?}"),
    };
    // (blocks: 0 attn, 1 moe, 2 engram, 3 attn of layer 1, 4 moe, then layers 2-4 two blocks each, 11 engram, 12 attn of layer 5, ...)
    let attn = [0usize, 3, 5, 7, 9, 12, 14, 16];
    for (l, &b) in attn.iter().enumerate() {
        let c = comp(b);
        assert!(!c.ape && !c.q_head_norm && matches!(d.desc.blocks[b].residual, Residual::Streams(StreamsP { lagged: true, .. })), "layer {l}");
        assert_eq!(c.ratio, [0, 0, 2, 2, 1, 1, 1, 1][l], "layer {l}");
    }
    let share = |l: usize| comp(attn[l]).share;
    assert_eq!(share(0), None);
    assert_eq!(share(2), Some(CompShare { entries: None, picks: None, candidates: None, publish: None }));
    assert_eq!(share(3), Some(CompShare { entries: Some(attn[2]), picks: Some(attn[2]), candidates: None, publish: None }));
    assert_eq!(share(4), Some(CompShare { entries: None, picks: None, candidates: None, publish: Some((2, 1)) }));
    assert_eq!(share(5), Some(CompShare { entries: Some(attn[4]), picks: None, candidates: Some(attn[4]), publish: None }));
    assert_eq!(share(6), Some(CompShare { entries: None, picks: None, candidates: Some(attn[4]), publish: None }));
    assert_eq!(share(7), Some(CompShare { entries: Some(attn[6]), picks: Some(attn[6]), candidates: None, publish: None }));
    for (b, layer, place) in [(2usize, 1u64, 0usize), (11, 5, 1)] {
        let Body::Ngram(n) = &d.desc.blocks[b].body else { panic!("block {b}: {:?}", d.desc.blocks[b].body) };
        assert_eq!((n.form, n.seed, n.index, n.conv, n.streams, n.vocab), (NgramForm::Engram, 10007 * layer, place, 0, 2, 24));
    }
    let names = d.names();
    let has = |n: &str| names.contains(n);
    assert!(has("layers.2.attn.compressor.wgate.weight") && !has("layers.6.attn.compressor.wgate.weight") && has("layers.6.attn.compressor.wkv.weight"));
    assert!(!has("layers.3.attn.compressor.wkv.weight") && !has("layers.3.attn.indexer.wq_b.weight"));
    assert!(has("layers.5.attn.indexer.wq_b.weight") && !has("layers.5.attn.indexer.wk.weight") && has("layers.4.attn.indexer.wk.weight"));
    assert!(has("layers.1.engram.embed.weight") && has("layers.5.engram.wkv.weight") && !has("hc_head_fn"));
    assert_eq!(d.scales.get("layers.1.engram.embed.weight").map(String::as_str), Some("layers.1.engram.embed.scale"));
    assert_eq!(d.scales.get("layers.0.ffn.experts.3.w2.weight").map(String::as_str), Some("layers.0.ffn.experts.3.w2.scale"));
    let mut ck: BTreeSet<String> = names.iter().cloned().chain(d.scales.values().cloned()).collect();
    ck.extend(["layers.3.ffn.gate.bias_vl", "mtp.0.attn.wq_a.weight", "vision.blocks.0.w.weight", "aligner.w.weight"].map(String::from));
    d.check(&ck, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let refused = |edit: &dyn Fn(&mut serde_json::Value), want: &str| {
        let mut c = cfg.clone();
        edit(&mut c["text_config"]);
        let e = describe(&c).unwrap_err().msg;
        assert!(e.contains(want), "{want}: {e}");
    };
    // (its DSpark drafter: one layer of the window's attention and its own experts, on the lagged streams)
    let [h] = &d.desc.mtp[..] else { panic!("{:?}", d.desc.mtp) };
    let ds = h.dspark.as_ref().unwrap();
    assert_eq!((ds.block, ds.noise, ds.targets.clone(), ds.markov_rank, h.blocks.len()), (5, 31, vec![5, 6, 7], 4, 2));
    let (Body::Mixer(Mixer::Compressed(c)), Body::Ffn(Ffn::Moe(m))) = (&h.blocks[0].body, &h.blocks[1].body) else { panic!("{:?}", h.blocks) };
    assert_eq!((c.ratio, c.indexer.is_some(), c.share, m.experts, m.router.top_k), (0, false, None, 3, 1));
    assert!(matches!(h.blocks[0].residual, Residual::Streams(StreamsP { lagged: true, .. })));
    refused(&|t| t["compress_ratios"][2] = 4.into(), "compress_ratios");
    refused(&|t| t["gate_temp"] = 0.0.into(), "gate temperature");
    let mut hot = cfg.clone();
    hot["text_config"]["gate_temp"] = 2.0.into();
    let Body::Ffn(Ffn::Moe(m)) = &describe(&hot).unwrap().desc.blocks[1].body else { panic!() };
    assert_eq!(m.router.logit_scale, 0.5, "the logits over the gate temperature");
    refused(&|t| t["kv_source_layer_ids"] = serde_json::json!([2, 6]), "layer 4");
    refused(&|t| t["candidate_source_layer_id"] = 2.into(), "the candidate source 2");
    refused(&|t| t["engram_num_embeddings"][1] = 7.into(), "engram_num_embeddings");
}

/// DeepSeek-V4.1's sharing layouts past the release's are refused when described, in words that name the layer and its source, never computed: a source
/// of another ratio, and an index source that keeps no entries of its own whose kv source is no index source (its indexer keys would be read from a layer
/// that keeps none; before, such a layout described and failed when run).
#[test]
fn deepseek_v41_share_layouts_not_described_are_refused_in_words() {
    let with = |kv: serde_json::Value, idx: serde_json::Value| {
        let mut c = v41_config();
        c["text_config"]["kv_source_layer_ids"] = kv;
        c["text_config"]["index_source_layer_ids"] = idx;
        describe(&c).map(|_| ()).map_err(|e| e.msg)
    };
    use serde_json::json;
    assert_eq!(with(json!([2, 4, 6]), json!([2, 4, 5, 6])), Ok(()));
    let e = with(json!([2, 4, 6]), json!([2, 4, 5, 7])).unwrap_err();
    assert!(e.contains("index source 7 takes its entries from kv source 6, which is not in index_source_layer_ids"), "{e}");
    let e = with(json!([2, 6]), json!([2, 4, 5, 6])).unwrap_err();
    assert!(e.contains("layer 4 compresses by 1, and its source in kv_source_layer_ids, layer 2 (the most recent at or below it), by 2"), "{e}");
    let e = with(json!([3, 4, 6]), json!([2, 4, 5, 6])).unwrap_err();
    assert!(e.contains("layer 2 compresses by 2, and kv_source_layer_ids [3, 4, 6] has no layer at or below it"), "{e}");
}

/// DeepSeek-V4.1-Flash's configuration as published (tests/fixtures/deepseek_v41_config.json: the release's config.json, DeepSeek-V4.1-Flash-1017's, which
/// is the first DeepSeek-V4.1-Flash's byte for byte; its rms_norm_eps 1e-20, its inference code's norm_eps too): 40 layers (2 window-only, 18 of ratio 2, 20
/// of ratio 1), kv sources 2, 8, 14 and 20, index sources those and 24 to 36, the candidate source 20; Engram before layers 1 and 14, whose tables are the
/// primes past 16,000,000 that engram_num_embeddings counts (384,006,168 and 384,016,682 rows); three DSpark layers of 128 experts.
#[test]
fn deepseek_v41_flashs_published_config_describes() {
    use super::kinds::*;
    let d = describe(&fixture("deepseek_v41_config.json")).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.desc.blocks.len(), 2 * 40 + 2);
    assert_eq!(d.desc.final_norm.eps, 1e-20);
    // (the release's rounding points: its RMSNorms' outputs rounded once, the streams' too; Engram's gate in fp32; the head's product in fp32)
    assert_eq!(
        (d.desc.final_norm.rounding, d.desc.blocks[0].norm_in.rounding, d.desc.blocks[1].norm_in.rounding),
        (Rounding::Once, Rounding::Once, Rounding::Once)
    );
    assert_eq!((d.desc.blocks[2].norm_in.rounding, d.desc.head.rounding), (Rounding::F32, Rounding::F32));
    assert!(
        matches!(d.desc.blocks[2].body, Body::Ngram(_))
            && matches!(d.desc.blocks[0].residual, Residual::Streams(StreamsP { rounding: Rounding::Once, lagged: true, .. }))
    );
    assert_eq!(d.fp8_block, Some(32));
    // (the release's file: the header fixture's config, recorded from the Hub)
    let h = fixture("headers/DeepSeek-V4.1-Flash-1017.json");
    assert_eq!(serde_json::from_str::<serde_json::Value>(h["config"].as_str().unwrap()).unwrap(), fixture("deepseek_v41_config.json"));
    // (the block of each layer's attention: two blocks a layer, Engram's before layers 1 and 14)
    let attn = |l: usize| 2 * l + (l >= 1) as usize + (l >= 14) as usize;
    let comp = |l: usize| match &d.desc.blocks[attn(l)].body {
        Body::Mixer(Mixer::Compressed(c)) => c.clone(),
        x => panic!("layer {l}: {x:?}"),
    };
    let sh = |l: usize| comp(l).share.unwrap();
    assert_eq!(comp(0).share, None);
    assert_eq!((sh(2).entries, sh(2).picks), (None, None));
    assert_eq!((sh(13).entries, sh(13).picks, comp(13).ratio), (Some(attn(8)), Some(attn(8)), 2));
    assert_eq!((sh(20).entries, sh(20).picks, sh(20).publish, comp(20).ratio), (None, None, Some((8, 2048)), 1));
    assert_eq!((sh(24).entries, sh(24).picks, sh(24).candidates), (Some(attn(20)), None, Some(attn(20))));
    assert_eq!((sh(39).entries, sh(39).picks, sh(39).candidates), (Some(attn(20)), Some(attn(36)), None));
    for (l, place) in [(1usize, 0usize), (14, 1)] {
        let Body::Ngram(n) = &d.desc.blocks[attn(l) - 1].body else { panic!("layer {l}") };
        assert_eq!((n.order, n.heads, n.dim, n.vocab, n.seed, n.index, n.eos), (4, 8, 3 * 8 * 256, 99_092, 10007 * l as u64, place, 2));
    }
    let [h] = &d.desc.mtp[..] else { panic!() };
    let Body::Ffn(Ffn::Moe(m)) = &h.blocks[1].body else { panic!() };
    assert_eq!((h.blocks.len(), m.experts, m.router.top_k, h.dspark.as_ref().unwrap().targets.clone()), (6, 128, 3, vec![37, 38, 39]));
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[1].body else { panic!() };
    assert_eq!((m.experts, m.router.top_k, m.router.logit_scale, m.router.scale, m.expert.clamp), (384, 6, 1.0, 1.5, Some(super::kinds::Clamp::Gate(10.0))));
}

/// DeepSeek-V4.1's Engram keys that are no model's are refused by name, on the path a user's config.json takes: a list of layers that is not one (it was read as
/// no Engram layers, and the model described without them), an entry that is not a layer, an order under 2 (it underflowed), no heads or no head width (a
/// division by zero), a vocabulary past any model's (the builder would keep finding primes).
#[test]
fn deepseek_v41s_engram_keys_that_are_no_models_are_refused() {
    let with = |key: &str, v: serde_json::Value| {
        let mut c = v41_config();
        let tc = if c.get("text_config").is_some() { &mut c["text_config"] } else { &mut c };
        assert!(tc.get(key).is_some(), "{key} is a key of the fixture");
        tc[key] = v;
        describe(&c).err().unwrap_or_else(|| panic!("{key}: described")).msg
    };
    for (key, v, says) in [
        ("engram_layer_ids", serde_json::json!("1, 5"), "engram_layer_ids"),
        ("engram_layer_ids", serde_json::json!([1, "five"]), "engram_layer_ids"),
        ("engram_max_ngram_size", serde_json::json!(0), "engram_max_ngram_size 0"),
        ("engram_max_ngram_size", serde_json::json!(1), "engram_max_ngram_size 1"),
        ("engram_max_ngram_size", serde_json::json!(65), "engram_max_ngram_size 65"),
        ("engram_n_heads", serde_json::json!(0), "engram_n_heads 0"),
        ("engram_head_dim", serde_json::json!(0), "engram_head_dim 0"),
        ("engram_vocab_size", serde_json::json!(1u64 << 41), "engram_vocab_size"),
        ("engram_compressed_vocab_size", serde_json::json!(0), "engram_compressed_vocab_size 0"),
    ] {
        let e = with(key, v.clone());
        assert!(e.contains(says), "{key} = {v}: {e}");
    }
}

/// A smoke test, with no expected value: the tiny DeepSeek-V4.1 of `v41_config`, its tensors made at random by role, runs on the CPU reference as a model
/// (CSA2's parts shared from block to block, the mHC weights handed on, Engram's tables read through a compressed vocabulary), the same tokens give the same
/// logits twice, and every one is finite. It would pass with those parts wired wrongly end to end: what holds each part's values is its own test by hand
/// (`reference::comp`, `reference::ngram`, the streams' in `reference`), and nothing here holds the whole model's logits to another implementation's.
#[test]
fn deepseek_v41s_tiny_model_runs_on_the_reference() {
    use super::describe::Source;
    use super::reference::testing::fill;
    let d = describe(&v41_config()).unwrap();
    let (h, n, i, e) = (16usize, 2usize, 6usize, 4usize);
    let shape = |role: &str, b: usize| -> Vec<usize> {
        let engram = matches!(d.desc.blocks[b].body, super::kinds::Body::Ngram(_));
        match role {
            "norm_in" if engram => vec![n * h],
            "norm_in" => vec![h],
            "q_a" => vec![12, h],
            "q_a_norm" => vec![12],
            "q_b" | "idx_q_b" => vec![16, 12],
            "kv" if engram => vec![(n + 1) * h, 8],
            "kv" | "comp_kv" | "comp_gate" | "idx_k" => vec![8, if role == "idx_k" { 8 } else { h }],
            "kv_norm" | "comp_norm" | "idx_k_norm" => vec![8],
            "o_a" => vec![8, 8],
            "o_b" => vec![h, 8],
            "sinks" => vec![2],
            "idx_weights" => vec![2, h],
            "hc_fn" => vec![(2 + n) * n, n * h],
            "hc_base" => vec![(2 + n) * n],
            "hc_scale" => vec![3],
            "router" => vec![e, h],
            "choice_bias" => vec![e],
            "experts_gate_up" | "shared_gate" | "shared_up" => vec![i, h],
            "experts_down" | "shared_down" => vec![h, i],
            "ngram" => vec![0, 4],
            "norm_key" => vec![n * h],
            r => panic!("no shape for role {r}"),
        }
    };
    let mut t: std::collections::HashMap<String, (Vec<usize>, Vec<f32>)> = std::collections::HashMap::new();
    for (b, roles) in d.blocks.iter().enumerate() {
        for (role, src) in roles {
            let names = match src {
                Source::Tensor(x) | Source::RowsOf(x, _) | Source::Transposed(x) | Source::Deinterleaved(x) => vec![x.clone()],
                Source::Rows(v) => v.clone(),
                Source::Experts(v) => v.iter().flatten().cloned().collect(),
            };
            for x in names {
                let mut s = shape(role, b);
                if role == "ngram" {
                    let super::kinds::Body::Ngram(ng) = &d.desc.blocks[b].body else { unreachable!() };
                    s[0] = super::reference::ngram::tables(ng).0.iter().sum::<u64>() as usize;
                }
                let (lo, hi) = if role.contains("norm") { (0.5, 1.5) } else { (-0.4, 0.4) };
                let v = fill(&format!("v41.{x}"), s.iter().product(), lo, hi);
                t.insert(x, (s, v));
            }
        }
    }
    t.insert(d.embed.clone(), (vec![32, h], fill("v41.embed", 32 * h, -1.0, 1.0)));
    t.insert(d.head.clone().unwrap(), (vec![32, h], fill("v41.head", 32 * h, -0.5, 0.5)));
    t.insert(d.final_norm.clone(), (vec![h], fill("v41.norm", h, 0.5, 1.5)));
    let src = |x: &str| t.get(x).cloned();
    let run = || {
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the compressed vocabulary's map, the loader's from the tokenizer: 32 ids onto 24)
        for b in [2, 11] {
            m.layers[b].p.put("ngram_map", &[32], (0..32).map(|x| (x % 24) as f32).collect());
        }
        let tokens: Vec<u32> = (0..12).map(|x| (x * 5 + 3) % 32).collect();
        m.forward(&tokens, 0).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert!(a.len() == 12 && a.iter().flatten().all(|v| v.is_finite()));
}

/// #549, Domyn Edge: the released Domyn-Edge-Base (its recorded header) describes as its two sorts of layers: 12 over the whole context with no positions
/// and heads 256 wide, 24 with rotary positions, heads 64 wide and a window of 1,025 (the query's own position and 1,024 before it); every layer's queries
/// normed with no weight and its keys with one, each part between two norms; the head is the embedding. Every shape the description gives is the
/// checkpoint's, and the checkpoint is read whole.
#[test]
fn domyn_edge_base_describes_its_two_sorts_of_layers() {
    use super::kinds::{Body, Ffn, Mixer, NormWeight};
    let h = fixture("headers/Domyn-Edge-Base.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_none(), d.desc.hidden), (72, true, true, 2560));
    let (mut whole, mut windowed) = (0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_some(), "block {i}: a norm after the part");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.bias, a.sinks), (32, 8, false, false), "block {i}");
                assert_eq!((a.q_norm.unwrap().weight, a.k_norm.unwrap().weight), (NormWeight::None, NormWeight::Plain), "block {i}");
                assert_eq!(a.scale, (a.head_dim as f32).powf(-0.5), "block {i}");
                match (a.head_dim, a.window, a.rope.is_some()) {
                    (256, None, false) => whole += 1,
                    (64, Some(1025), true) => windowed += 1,
                    other => panic!("block {i}: {other:?}"),
                }
            }
            Body::Ffn(Ffn::Mlp(_)) => {}
            _ => panic!("block {i} is neither attention nor an MLP"),
        }
    }
    assert_eq!((whole, windowed), (12, 24));
    // (every tensor read has the checkpoint's shape, and no q norm is read: it has no weight)
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!(d.names().len(), have.len());
    assert!(!d.names().iter().any(|n| n.contains("q_norm")));
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// A small config of the Domyn Edge layout: `sorts` gives each layer as (whole context: head 8, no positions) or (windowed: head 4, rotary, `left` keys
/// before the query's own).
fn domyn_tiny(sorts: &[bool], left: i64) -> serde_json::Value {
    let per = |whole: serde_json::Value, windowed: serde_json::Value| -> Vec<serde_json::Value> {
        sorts.iter().map(|&w| if w { whole.clone() } else { windowed.clone() }).collect()
    };
    serde_json::json!({
        "architectures": ["DomynEdgeForCausalLM"], "model_type": "domynedge", "hidden_size": 32, "num_hidden_layers": sorts.len(), "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 48, "hidden_act": "silu", "rms_norm_eps": 1e-6, "tie_word_embeddings": true,
        "max_position_embeddings": 4096, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "sliding_window": left + 1,
        "position_layers": per("nope".into(), "rope".into()),
        "window_sizes": per(serde_json::json!([-1, 0]), serde_json::json!([left, 0])),
        "head_sizes": per(8.into(), 4.into()),
        "layer_types": per("full_attention".into(), "sliding_attention".into()),
    })
}

/// A setting of the Domyn Edge layout the builder does not know is refused in words that name the list, the layer and the value, and a list of another
/// length than the layers is refused.
#[test]
fn domyn_edge_refuses_what_it_does_not_know() {
    let ok = domyn_tiny(&[true, false], 2);
    describe(&ok).unwrap_or_else(|e| panic!("{}", e.msg));
    let with = |path: &str, i: usize, v: serde_json::Value| {
        let mut c = ok.clone();
        c[path][i] = v;
        describe(&c).err().map(|e| e.msg).unwrap_or_default()
    };
    let e = with("position_layers", 1, "learned".into());
    assert!(e.contains("position_layers[1]") && e.contains("learned"), "{e}");
    let e = with("window_sizes", 1, serde_json::json!([2, 1]));
    assert!(e.contains("window_sizes[1]") && e.contains("[2,1]"), "{e}");
    let e = with("layer_types", 0, "sliding_attention".into());
    assert!(e.contains("layer_types[0]") && e.contains("does not agree"), "{e}");
    let e = with("window_sizes", 1, serde_json::json!([5, 0]));
    assert!(e.contains("a window of 6") && e.contains("sliding_window says 3"), "{e}");
    let mut short = ok.clone();
    short["head_sizes"] = serde_json::json!([8]);
    let e = describe(&short).unwrap_err().msg;
    assert!(e.contains("head_sizes has 1 entries for 2 layers"), "{e}");
    let mut more = ok.clone();
    more["new_gate"] = true.into();
    more["other_width"] = 3.into();
    let e = describe(&more).unwrap_err().msg;
    assert!(e.contains("config keys new_gate, other_width are not understood"), "{e}");
}

/// The Domyn Edge layout on the CPU reference, a random model of each small config (every tensor of the shape its description gives): it runs, a token at
/// a time gives the rows a whole prompt gives, and the window is the layout's. With every layer windowed to the query's own position and 2 before it, two
/// layers see 4 positions back: the last row of a prompt of six does not change, to the bit, when the first token does, and it changes when the second
/// does. With one layer over the whole context it changes with the first token too.
#[test]
fn domyn_edge_on_the_reference_keeps_its_windows() {
    let run = |cfg: &serde_json::Value, toks: &[u32]| -> Vec<Vec<f32>> {
        let d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
            let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
            let norm = n.contains("norm");
            let v = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    if norm {
                        1.0 + 0.2 * u
                    } else {
                        0.6 * u
                    }
                })
                .collect();
            Some((shape, v))
        };
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let (a, first, second): ([u32; 6], [u32; 6], [u32; 6]) = ([5, 9, 13, 17, 21, 25], [44, 9, 13, 17, 21, 25], [5, 50, 13, 17, 21, 25]);
    let windowed = domyn_tiny(&[false, false], 2);
    let rows = run(&windowed, &a);
    assert_eq!((rows.len(), rows[5].len()), (6, 61));
    assert!(rows.iter().flatten().all(|x| x.is_finite()) && rows[5].iter().any(|&x| x != rows[5][0]), "finite, and not one value");
    assert_eq!(rows[5], run(&windowed, &first)[5], "four positions back is as far as two windowed layers see");
    assert_ne!(rows[5], run(&windowed, &second)[5], "the second token is inside the two layers' reach");
    let mixed = domyn_tiny(&[false, true], 2);
    assert_ne!(run(&mixed, &a)[5], run(&mixed, &first)[5], "a layer over the whole context sees the first token");
    // (a wider window is another answer: the window is read, not ignored)
    assert_ne!(rows[5], run(&domyn_tiny(&[false, false], 4), &a)[5]);
}

/// #549, Granite Swash: the released granite-swash-2b (its recorded header) describes as 24 layers of Llama-style parts with Granite's multipliers (the
/// embedding x 12, each part's output x 0.28, the scores x 1/128, the logits / 10), a sink a head on every layer, and a window of 128 on the layers its
/// `layer_types` calls sliding; every shape is the checkpoint's and the checkpoint is read whole, its sinks among the tensors read.
#[test]
fn granite_swash_2b_describes_its_multipliers_windows_and_sinks() {
    use super::kinds::{Body, Ffn, Mixer, Residual};
    let h = fixture("headers/granite-swash-2b.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale), (48, true, 12.0, 0.1));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert_eq!(b.residual, Residual::AddScaled(0.28), "block {i}");
        assert!(b.norm_out.is_none(), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.sinks, a.scale, a.rope.is_some()), (20, 4, 128, true, 0.0078125, true), "block {i}");
                assert_eq!(a.window, (types[i / 2] == "sliding_attention").then_some(128), "layer {}", i / 2);
                assert!(a.q_norm.is_none() && a.k_norm.is_none());
            }
            Body::Ffn(Ffn::Mlp(_)) => {}
            _ => panic!("block {i}"),
        }
    }
    assert!(types.contains(&"full_attention") && types.contains(&"sliding_attention"));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!(d.names().iter().filter(|n| n.ends_with("self_attn.sinks")).count(), 24);
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// #632, Granite Swash's mixture of experts: the released granite-swash-3b-a600m (its recorded header) describes as 28 layers of the dense layout's
/// attention (20 query and 4 key heads of 64, a sink a head, a window of 128 where `layer_types` says sliding) and in each layer 48 experts of 512 (the
/// router's best 4 weighed by the softmax over them alone), stacked a layer as stored, beside a shared MLP of 1,280 added in full, whose gate and up are
/// the two halves of the rows of one stored matrix: two roles, each a range of `input_linear`'s rows, which the description holds to its 2,560 rows,
/// each read once. Every shape is the checkpoint's and the checkpoint is read whole.
#[test]
fn granite_swash_moe_describes_its_experts_and_shared_mlp_of_one_matrix() {
    use super::describe::Source;
    use super::kinds::{Body, Ffn, Mixer, Residual, RouterScore};
    let h = fixture("headers/granite-swash-3b-a600m.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale, d.desc.final_norm.eps), (56, true, 12.0, 0.2, 1e-5));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert_eq!((&b.residual, b.norm_out.is_none()), (&Residual::AddScaled(0.26), true), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.sinks, a.scale), (20, 4, 64, true, 0.015625), "block {i}");
                assert_eq!(a.window, (types[i / 2] == "sliding_attention").then_some(128), "layer {}", i / 2);
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!((m.experts, m.router.top_k, m.router.score, m.router.renorm, m.router.bias), (48, 4, RouterScore::SoftmaxChosen, false, false));
                assert!(m.shared.is_some() && !m.shared_gate && !m.shared_average && m.latent.is_none(), "block {i}");
            }
            _ => panic!("block {i}"),
        }
    }
    let w = "model.layers.3.shared_mlp.input_linear.weight".to_string();
    let role = |r: &str| d.blocks[7].iter().find(|(x, _)| x == r).map(|(_, s)| s.clone());
    assert_eq!(
        (role("shared_gate"), role("shared_up")),
        (Some(Source::RowsOf(w.clone(), vec![(0, 1280)])), Some(Source::RowsOf(w.clone(), vec![(1280, 2560)])))
    );
    assert_eq!(role("experts_gate_up"), Some(Source::Tensor("model.layers.3.block_sparse_moe.experts.gate_up_proj".into())));
    assert_eq!(super::describe::rows_whole(&[&role("shared_gate").unwrap(), &role("shared_up").unwrap()]), Some(w));
    assert!(d.experts_stacked());
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!(d.names().len(), have.len());
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the config class's defaults where a config is silent: eps 1e-6, a head of its own, 8 experts, 2 a token, no shared MLP)
    let mut quiet = cfg.clone();
    for k in ["rms_norm_eps", "tie_word_embeddings", "num_local_experts", "num_experts_per_tok", "shared_intermediate_size"] {
        quiet.as_object_mut().unwrap().remove(k);
    }
    let q = describe(&quiet).unwrap_or_else(|e| panic!("{}", e.msg));
    let Body::Ffn(Ffn::Moe(m)) = &q.desc.blocks[1].body else { panic!() };
    assert_eq!((q.desc.final_norm.eps, q.desc.head.tied, m.experts, m.router.top_k, m.shared.is_some()), (1e-6, false, 8, 2, false));
    assert!(q.blocks[1].iter().all(|(r, _)| !r.starts_with("shared_")));
}

/// A tensor read by ranges of its rows (`Source::RowsOf`) is held to its rows by the description's check: each row read once and none left out. Granite
/// Swash's shared MLP's gate and up, cut so that they overlap, leave a row between them, end short of the matrix's last row, or beside a role that reads
/// the matrix whole, are each refused, the tensor named.
#[test]
fn rows_of_a_tensor_are_each_read_once() {
    use super::describe::Source;
    let h = fixture("headers/granite-swash-3b-a600m.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let have = header_names(&h);
    let w = "model.layers.0.shared_mlp.input_linear.weight";
    let cut = |gate: (usize, usize), up: (usize, usize), whole: bool| {
        let mut d = describe(&cfg).unwrap();
        for (r, s) in d.blocks[1].iter_mut() {
            match r.as_str() {
                "shared_gate" => *s = Source::RowsOf(w.into(), vec![gate]),
                "shared_up" => *s = Source::RowsOf(w.into(), vec![up]),
                _ => {}
            }
        }
        if whole {
            d.blocks[1].push(("extra".into(), Source::Tensor(w.into())));
        }
        d.check(&have, true).map_err(|e| e.msg)
    };
    assert_eq!(cut((0, 1280), (1280, 2560), false), Ok(()));
    for (gate, up, whole, word) in [
        ((0, 1281), (1280, 2560), false, "rows 1280..2560 read again"),
        ((0, 1279), (1280, 2560), false, "rows 1279..1280 read by no range"),
        ((0, 1280), (1280, 2559), false, "rows 0..2559 of its 2560"),
        ((0, 1280), (1280, 1280), false, "a range of no rows"),
        ((0, 1280), (1280, 2560), true, "read whole by one role"),
    ] {
        let e = cut(gate, up, whole).unwrap_err();
        assert!(e.contains(word) && e.contains(w), "{gate:?} {up:?} {whole}: {e}");
    }
}

/// Ergo as released (Ergo-bf16, its recorded header) describes as 64 layers, each an attention then a feed-forward between two norms and added by its gate
/// a channel with no floor: 64 query heads over 8 of 128 cut from the one stored `wqkv` (the query heads' rows, the key heads', the value heads'), the
/// queries and keys normed with a weight; every fourth layer (the 4th, 8th, ..) over the whole context with no positions, the others over 512 positions
/// with the rotary of 1e6 in interleaved pairs; the first layer's MLP dense (32,768, relu(x)^2, no gate), the other 63 layers' 256 experts of 4,096 by
/// sigmoid scores and a choice bias, 8 a token, times 2 sqrt(2), each expert's output normed by its own weight, a shared expert of 8,192 normed so. The
/// router, the shared expert and every routed expert's matrices are stored turned; every shape is the checkpoint's and the checkpoint is read whole.
#[test]
fn ergo_describes_from_its_released_header() {
    use super::describe::Source;
    use super::kinds::*;
    let h = fixture("headers/Ergo-bf16.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.convention), (128, false, 8192, 262_144, "Ergo"));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("tok_embeddings.weight", "norm.weight", Some("output.weight")));
    assert!(d.scales.is_empty() && d.experts_stacked() && d.unread.is_empty());
    let rope = Rope { style: RopeStyle::Interleaved, ..Rope::plain(1e6, 128) };
    let gate = Residual::Gated(GateP { temperature: 1.0, unfloored: true, merged: false });
    let (mut global, mut experts) = (0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        assert_eq!((&b.residual, b.norm_out.map(|n| (n.weight, n.eps, n.rounding))), (&gate, Some((NormWeight::Plain, 1e-12, Rounding::F32))), "block {i}");
        assert_eq!((b.norm_in.weight, b.norm_in.rounding), (NormWeight::Plain, Rounding::Once), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let full = (l + 1) % 4 == 0;
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.bias, a.sinks, a.scale), (64, 8, 128, false, false, 128f32.powf(-0.5)), "block {i}");
                assert_eq!((a.window, a.rope.clone()), if full { (None, None) } else { (Some(512), Some(rope.clone())) }, "block {i}");
                assert_eq!(a.q_norm.map(|n| (n.weight, n.rounding)), Some((NormWeight::Plain, Rounding::Once)));
                assert_eq!(a.q_norm, a.k_norm);
                global += full as usize;
            }
            Body::Ffn(Ffn::Mlp(m)) => assert_eq!((i, m.act, m.gated), (1, Act::Relu2, false), "the first layer's MLP alone is dense"),
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.score, r.bias, r.renorm, r.scale), (256, 8, RouterScore::Sigmoid, true, true, 8f32.sqrt()), "block {i}");
                assert_eq!((m.expert.act, m.expert.gated, m.shared, m.latent.is_none()), (Act::Relu2, false, Some(m.expert), true), "block {i}");
                assert_eq!(m.out_norm.map(|n| (n.weight, n.rounding)), Some((NormWeight::Plain, Rounding::Once)), "block {i}");
                experts += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((global, experts), (16, 63));
    // (q, k and v: rows of the one matrix; the router, the shared expert and the routed experts' stacks stored turned)
    let role = |b: usize, r: &str| d.blocks[b].iter().find(|(x, _)| x == r).map(|(_, s)| s.clone()).unwrap_or_else(|| panic!("block {b}: no {r}"));
    let w = "layers.5.attention.wqkv.weight".to_string();
    assert_eq!([role(10, "q"), role(10, "k"), role(10, "v")], [(0, 8192), (8192, 9216), (9216, 10240)].map(|c| Source::RowsOf(w.clone(), vec![c])));
    for (r, n) in [
        ("router", "gate_kernel"),
        ("experts_up", "up_proj"),
        ("experts_down", "down_proj"),
        ("shared_up", "shared_up_proj"),
        ("shared_down", "shared_down_proj"),
    ] {
        assert_eq!(role(11, r), Source::Transposed(format!("layers.5.feed_forward.{n}")), "{r}");
    }
    assert_eq!(role(11, "expert_out_norm"), Source::Tensor("layers.5.feed_forward.expert_output_norm.scale".into()));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!((d.names().len(), have.len()), (1149, 1149));
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// Ergo's MXFP8 release (its recorded header): the bf16 release's description, its routed experts stacked as [experts, out, in] (not turned) in FP8
/// E4M3 with a byte's scale a run of 32 of a row beside each (`up_proj_scale` [256, 4096, 256], `down_proj_scale` [256, 8192, 128]), named as their
/// scales; every other matrix as the bf16 release holds it. Every shape is the checkpoint's and the checkpoint is read whole, its scales among them.
#[test]
fn ergo_mxfp8_names_its_experts_scales() {
    use super::describe::Source;
    let h = fixture("headers/Ergo-mxfp8.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let bf: serde_json::Value = serde_json::from_str(fixture("headers/Ergo-bf16.json")["config"].as_str().unwrap()).unwrap();
    assert_eq!(format!("{:?}", d.desc), format!("{:?}", describe(&bf).unwrap().desc), "one model: the stored form alone differs");
    assert_eq!(d.scales.len(), 2 * 63);
    let up = "layers.9.feed_forward.up_proj".to_string();
    assert_eq!(d.scales.get(&up), Some(&format!("{up}_scale")));
    let role = |r: &str| d.blocks[19].iter().find(|(x, _)| x == r).map(|(_, s)| s.clone()).unwrap();
    assert_eq!((role("experts_up"), role("router")), (Source::Tensor(up), Source::Transposed("layers.9.feed_forward.gate_kernel".into())));
    let tensors = header_tensors(&h);
    for (w, sc) in &d.scales {
        assert_eq!((tensors[w].0.as_str(), tensors[sc].0.as_str()), ("F8_E4M3", "U8"), "{w}");
        let (shape, grid) = (&tensors[w].1, &tensors[sc].1);
        assert_eq!(grid, &vec![shape[0], shape[1], shape[2] / 32], "{w}");
    }
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&header_names(&h), true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// Ergo's router is held in bf16, as the model's own code and the engines that serve it compute it (`Router::rounded`: its fp32 matrix rounded
/// before the product, the chosen weights rounded): said by the release's description, the MXFP8 release's and the small model's, and in the
/// description's text; no other family's router is (Inkling's here).
#[test]
fn ergos_router_is_held_in_bf16() {
    use super::kinds::{Body, Ffn};
    let routers = |c: &serde_json::Value| -> Vec<bool> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.router.rounded) } else { None }).collect()
    };
    let config = |name: &str| -> serde_json::Value { serde_json::from_str(fixture(name)["config"].as_str().unwrap()).unwrap() };
    for name in ["headers/Ergo-bf16.json", "headers/Ergo-mxfp8.json", "ergo_tiny_manifest.json"] {
        let r = routers(&config(name));
        assert!(!r.is_empty() && r.iter().all(|&x| x), "{name}");
        assert!(format!("{:?}", describe(&config(name)).unwrap().desc).contains("rounded: true"), "{name}");
    }
    let other = routers(&config("headers/Inkling-Small.json"));
    assert!(!other.is_empty() && other.iter().all(|&x| !x));
}

/// A small config of the Ergo layout (`keys` over it): 4 layers 64 wide, heads of 16, a window of 3, every second layer over the whole context.
fn ergo_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "first_dense_intermediate_size": 96, "num_dense_blocks": 1,
        "moe_intermediate_size": 32, "intermediate_size": 32, "shared_intermediate_size": 48, "num_experts": 8, "num_experts_per_tok": 2,
        "moe_routed_scaling_factor": 2.0, "moe_routing_method": "sigmoid_topk", "moe_expert_output_rms_norm": true, "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek", "global_attention_every_n_layers": 2, "global_attention_scale": null, "local_attention_window": 3,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 4096, "source_tp_size": 1, "model_flavor": "tiny",
        "tie_word_embeddings": false,
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The Ergo configuration class's defaults where a config is silent (a window of 512, every fourth layer over the whole context, a routed scale of
/// sqrt(8), the base 1e6), `global_attention_scale` the full layers' scores' factor, `layer_types` and `mlp_layer_types` read where they are said; and
/// what the family's readers do not compute, or compute apart, refused by name.
#[test]
fn ergo_defaults_and_refusals() {
    use super::kinds::{Body, Ffn, Mixer};
    let attn = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        _ => panic!(),
    };
    let mut quiet = ergo_tiny(serde_json::json!({}));
    for k in ["local_attention_window", "global_attention_every_n_layers", "moe_routed_scaling_factor", "rope_theta"] {
        quiet.as_object_mut().unwrap().remove(k);
    }
    let q = describe(&quiet).unwrap_or_else(|e| panic!("{}", e.msg));
    let Body::Ffn(Ffn::Moe(m)) = &q.desc.blocks[3].body else { panic!() };
    assert_eq!((attn(&q, 0).window, attn(&q, 3).window, m.router.scale), (Some(512), None, 8f32.sqrt()));
    assert_eq!(attn(&q, 0).rope.map(|r| r.theta), Some(1e6));
    let d = describe(&ergo_tiny(serde_json::json!({"global_attention_scale": 2.0}))).unwrap();
    assert_eq!((attn(&d, 0).scale, attn(&d, 1).scale), (0.25, 0.5));
    let d = describe(&ergo_tiny(serde_json::json!({
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "mlp_layer_types": ["dense", "dense", "sparse", "sparse"],
    })))
    .unwrap();
    assert_eq!((attn(&d, 0).window, attn(&d, 1).window), (None, Some(3)));
    assert!(matches!(d.desc.blocks[3].body, Body::Ffn(Ffn::Mlp(_))) && matches!(d.desc.blocks[5].body, Body::Ffn(Ffn::Moe(_))));
    for (keys, word) in [
        (serde_json::json!({"head_dim": 32}), "head_dim 32"),
        (serde_json::json!({"moe_routing_method": "softmax_topk"}), "moe_routing_method"),
        (serde_json::json!({"moe_latent_size": 16}), "moe_latent_size"),
        (serde_json::json!({"moe_expert_output_rms_norm": false}), "moe_expert_output_rms_norm"),
        (serde_json::json!({"source_tp_size": 4}), "source_tp_size"),
        (serde_json::json!({"tie_word_embeddings": true}), "no reader of the family ties"),
        (serde_json::json!({"local_attention_window": 3, "sliding_window": 5}), "one setting"),
        (serde_json::json!({"layer_types": ["full_attention"]}), "layer_types has 1 entries for 4 layers"),
        (
            serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 1e4}, "full_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "full layers",
        ),
        (serde_json::json!({"quantization_config": {"quant_method": "mxfp4", "weight_block_size": [1, 32]}}), "where the release names none"),
        (serde_json::json!({"quantization_config": {"quant_method": "mxfp4", "activation_scheme": "dynamic"}}), "activation_scheme"),
        (serde_json::json!({"quantization_config": {"quant_method": "nvfp4"}}), "where the description reads mxfp8"),
        (serde_json::json!({"new_gate": true}), "config key new_gate is not understood"),
    ] {
        let e = describe(&ergo_tiny(keys)).unwrap_err().msg;
        assert!(e.contains(word), "{word}: {e}");
    }
}

/// Ergo's MXFP4 release's header as `glyd-engine intake` read it (Amazon-FMR/Ergo: its tensors' names, types and shapes and its config's
/// `quantization_config`; no file of that reading is among the recorded headers): the MXFP8 release's recorded header with each routed experts' stack
/// U8 at half its last dimension (`up_proj` [256, 4096, 4096], `down_proj` [256, 8192, 2048]: 4-bit codes two a byte), the scales as they are
/// (`up_proj_scale` [256, 4096, 256], `down_proj_scale` [256, 8192, 128]) and `quantization_config` the method alone. Its repo, config and groups.
pub(crate) fn ergo_mxfp4_header() -> serde_json::Value {
    let h = fixture("headers/Ergo-mxfp8.json");
    let mut cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    cfg["quantization_config"] = serde_json::json!({"quant_method": "mxfp4"});
    let mut groups = h["groups"].clone();
    let mut stacks = 0;
    for g in groups.as_array_mut().unwrap() {
        let mask = g["mask"].as_str().unwrap();
        if mask.ends_with(".up_proj") || mask.ends_with(".down_proj") {
            assert_eq!(g["dtype"], "F8_E4M3", "{mask}");
            let (cols, bytes) = (g["shape"][2].as_u64().unwrap(), g["bytes"].as_u64().unwrap());
            (g["dtype"], g["shape"][2], g["bytes"]) = ("U8".into(), (cols / 2).into(), (bytes / 2).into());
            stacks += 1;
        }
    }
    assert_eq!(stacks, 2);
    serde_json::json!({"repo": "Amazon-FMR/Ergo", "config": cfg.to_string(), "groups": groups})
}

/// Ergo's MXFP4 release (`ergo_mxfp4_header`): the bf16 release's description, its routed experts stacked as [experts, out, in] (not turned) in
/// 4-bit codes two a byte (U8 [experts, out, in / 2]) with a byte's scale a run of 32 of a row beside each (`X_scale`, [experts, out, in / 32]), named
/// as their scales. The description gives each stack its matrices' shape, twice the bytes of a row; every other shape is the checkpoint's, the
/// checkpoint is read whole, and its tensors come to the 583.0 GiB its intake read.
#[test]
fn ergo_mxfp4_names_its_experts_codes_and_scales() {
    use super::describe::Source;
    let h = ergo_mxfp4_header();
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let bf: serde_json::Value = serde_json::from_str(fixture("headers/Ergo-bf16.json")["config"].as_str().unwrap()).unwrap();
    assert_eq!(format!("{:?}", d.desc), format!("{:?}", describe(&bf).unwrap().desc), "one model: the stored form alone differs");
    assert_eq!(d.scales.len(), 2 * 63);
    let up = "layers.9.feed_forward.up_proj".to_string();
    assert_eq!(d.scales.get(&up), Some(&format!("{up}_scale")));
    let role = |r: &str| d.blocks[19].iter().find(|(x, _)| x == r).map(|(_, s)| s.clone()).unwrap();
    assert_eq!((role("experts_up"), role("router")), (Source::Tensor(up.clone()), Source::Transposed("layers.9.feed_forward.gate_kernel".into())));
    let tensors = header_tensors(&h);
    assert_eq!((tensors[&up].1.clone(), tensors[&format!("{up}_scale")].1.clone()), (vec![256, 4096, 4096], vec![256, 4096, 256]));
    assert_eq!(tensors["layers.9.feed_forward.down_proj"].1, [256, 8192, 2048]);
    for (w, sc) in &d.scales {
        assert_eq!((tensors[w].0.as_str(), tensors[sc].0.as_str()), ("U8", "U8"), "{w}");
        let (shape, grid) = (&tensors[w].1, &tensors[sc].1);
        assert_eq!(grid, &vec![shape[0], shape[1], shape[2] / 16], "{w}");
        assert_eq!(d.shapes[w], [shape[0], shape[1], shape[2] * 2], "{w}: the matrices' shape, two values a byte");
    }
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for r in table.rows.iter().filter(|r| !d.scales.contains_key(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    assert_eq!(table.rows.len(), 1275);
    let gib = table.rows.iter().map(|r| r.bytes).sum::<u64>() as f64 / (1u64 << 30) as f64;
    assert_eq!(format!("{gib:.1}"), "583.0");
    d.check(&header_names(&h), true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the method alone, on the small config too)
    let small = describe(&ergo_tiny(serde_json::json!({"quantization_config": {"quant_method": "mxfp4"}}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((small.scales.len(), small.shapes["layers.1.feed_forward.up_proj"].clone()), (2 * 3, vec![8, 32, 64]));
}

/// Ergo's DSpark draft model (Amazon-FMR/Ergo-dspark, a `DSparkDraftModel` of `qwen3` layers) is refused alone, from its config (the keys that say
/// what it is, small), as a drafter released apart from the model it drafts for, whatever its layers' type, in the words `glyd run` and `glyd fit`
/// give it too; and described beside such a model.
#[test]
fn ergos_dspark_release_is_refused_alone() {
    let drafter = serde_json::json!({
        "architectures": ["DSparkDraftModel"], "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "vocab_size": 61, "max_position_embeddings": 4096, "block_size": 8,
        "markov_rank": 16, "enable_confidence_head": true, "num_target_layers": 4, "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {"projector_type": "dspark", "target_layer_ids": [1, 2], "markov_rank": 16, "mask_token_id": 4},
    });
    let alone = super::describe::block_drafter_alone("qwen3", "DSparkDraftModel");
    assert_eq!(describe(&drafter).unwrap_err().msg, alone);
    let run = crate::cli::supported("Ergo-dspark", &drafter.to_string()).map(|_| ()).unwrap_err().what;
    assert_eq!(run, format!("Ergo-dspark: {alone}"));
    let mut whole = drafter.clone();
    (whole["rms_norm_eps"], whole["rope_theta"]) = (serde_json::json!(1e-6), serde_json::json!(10000.0));
    let c = super::config::ModelConfig::from_value(&whole).unwrap();
    let t = super::drafter::Target { hidden: 64, vocab: 61, layers: 4 };
    let d = super::drafter::describe_drafter(&c, t, None).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.form().block, d.form().guesses(), super::drafter::guesses_of(&c)), (8, 8, Some(8)));
    // (a model of the same layers that drafts for none describes)
    let mut plain = drafter.clone();
    for k in ["block_size", "markov_rank", "enable_confidence_head", "num_target_layers", "dflash_config"] {
        plain.as_object_mut().unwrap().remove(k);
    }
    plain["architectures"] = serde_json::json!(["Qwen3ForCausalLM"]);
    describe(&plain).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// The Ergo layout on the CPU reference, a random model of its small config (every tensor at the shape its description gives, stored as the release
/// stores it: the router, the shared expert and the routed experts turned): it runs, and the windows are the layout's. With every layer windowed to
/// the query's own position and 2 before it, four layers see 8 positions back: the last row of a prompt of ten does not change, to the bit, when the
/// first token does, and it changes when the third does. With every second layer over the whole context it changes with the first token too.
#[test]
fn ergo_on_the_reference_keeps_its_windows() {
    let run = |cfg: &serde_json::Value, toks: &[u32]| -> Vec<f32> {
        let d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
            let norm = n.contains("norm");
            let v = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    if norm {
                        1.0 + 0.2 * u
                    } else {
                        0.6 * u
                    }
                })
                .collect();
            Some((shape, v))
        };
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).pop().unwrap()
    };
    let a: Vec<u32> = (0..10).map(|i| (i * 7 + 3) % 61).collect();
    let (mut first, mut third) = (a.clone(), a.clone());
    (first[0], third[2]) = (50, 50);
    let windowed = ergo_tiny(serde_json::json!({"global_attention_every_n_layers": 100}));
    let row = run(&windowed, &a);
    assert!(row.len() == 61 && row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != row[0]), "finite, and not one value");
    assert_eq!(row, run(&windowed, &first), "eight positions back is as far as four windowed layers see");
    assert_ne!(row, run(&windowed, &third), "the third token is inside their reach");
    let mixed = ergo_tiny(serde_json::json!({}));
    assert_ne!(run(&mixed, &a), run(&mixed, &first), "a layer over the whole context sees the first token");
}

/// #550, dots3.note's text model: the released dots3-note-prev (its recorded header) describes as 46 layers of the latent attention, 13 over the whole
/// context through GLM-5's indexer (128 heads over latents of 1,024 and 512, heads of 128 + 64, values of 128) and 33 sliding over 513 positions (64 heads
/// over latents of 1,024 and 1,024, heads of 192 + 64), each sort with its own base (8e7, 5e4), both latents scaled after their norms, the shared key part
/// normed before its rotary, a sigmoid gate a head; a dense first layer, then 256 experts of 1,536 by sigmoid scores and a choice bias, 8 a token, beside
/// one shared expert. Every tensor of the text model is read at its shape, each once; the encoders and the draft layer are left by name.
#[test]
fn dots3_note_describes_its_two_sorts_of_latent_attention() {
    use super::kinds::{Body, Ffn, GateFrom, Mixer, RouterScore};
    let h = fixture("headers/dots3-note-prev.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_some()), (92, false, true));
    let (mut indexed, mut sliding, mut experts) = (0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        match &b.body {
            Body::Mixer(Mixer::Mla(m)) => {
                let swa = types[i / 2] == "sliding_attention";
                let want = if swa { (64, 1024, 192, None, 50_000.0) } else { (128, 512, 128, Some(2048), 80_000_000.0) };
                let r = m.rope.as_ref().unwrap();
                assert_eq!((m.heads, m.kv_lora, m.nope, m.indexer.as_ref().map(|x| x.top_k), r.theta), want, "block {i}");
                assert_eq!((m.q_lora, m.rope_dim, m.v_dim, m.window, r.dim), (Some(1024), 64, 128, swa.then_some(513), 64), "block {i}");
                assert_eq!(m.lora_scales, Some((5f32.sqrt(), (5120.0f64 / m.kv_lora as f64).sqrt() as f32)), "block {i}");
                assert!(m.k_rope_norm.is_some() && m.gate.is_some_and(|g| g.from == GateFrom::Head), "block {i}");
                assert_eq!(m.scale, ((m.nope + 64) as f32).powf(-0.5), "block {i}");
                (indexed, sliding) = (indexed + !swa as usize, sliding + swa as usize);
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!(
                    (m.experts, m.router.top_k, m.router.score, m.router.bias, m.router.renorm, m.shared.is_some()),
                    (256, 8, RouterScore::Sigmoid, true, true, true)
                );
                experts += 1;
            }
            Body::Ffn(Ffn::Mlp(_)) => assert_eq!(i, 1, "the first layer's MLP alone is dense"),
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((indexed, sliding, experts), (13, 33, 45));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    let read = d.names();
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.unread.iter().any(|u| u == "model.layers.46.") && d.unread.iter().any(|u| u == "audio_encoder."));
    // its vision encoder (transformers' `Dots3NoteVisionModel`): 42 layers of 24 heads over 1,536, the last 17 with 4 to 64 experts of 2,112, two a patch
    let t = d.tower.as_ref().expect("its tower");
    let fused = |experts: Option<usize>| super::kinds::TowerLayer {
        mixer: super::kinds::TowerMixer::Fused {
            heads: 24,
            theta: 10_000.0,
            experts: experts.map(|count| super::kinds::TowerExperts { count, picks: 2, scale: 1.0 }),
        },
        inter: if experts.is_some() { 2112 } else { 4224 },
        eps: 1e-5,
    };
    let counts = (1..=16).map(|i| Some(4 * i)).chain([Some(64)]);
    assert_eq!(t.layers, vec![None; 25].into_iter().chain(counts).map(fused).collect::<Vec<_>>());
    assert_eq!((t.hidden, t.patches.patch, t.patches.frames, t.patches.merge, t.embed), (1536, 14, 1, 2, super::kinds::PatchEmbed::BiasRms { eps: 1e-5 }));
    let super::kinds::TowerOut::Mlp(p) = &t.projector else { panic!("{:?}", t.projector) };
    assert_eq!((p.norm_eps, p.post_rms, p.hidden, p.out, p.bias, p.act), (1e-6, Some(1e-5), 6144, 5120, true, super::kinds::Act::Gelu));
    assert_eq!((t.splice.image_token, t.splice.place), (151_660, "<|img|><|imgpad|><|endofimg|>"));
    let encoder: Vec<&String> = have.iter().filter(|n| n.starts_with("vision_encoder.")).collect();
    assert_eq!(encoder.len(), 10 + 25 * 9 + 17 * 8 + 3 * 608);
    assert!(encoder.iter().all(|n| read.contains(n.as_str())), "every tensor of the encoder is read");
    // (what the encoder's class always does, said otherwise, is refused by name; a config with no encoder, or files without it, is the text model alone)
    for (key, value) in [
        ("router_scoring_func", serde_json::json!("softmax")),
        ("adapter_type", serde_json::json!("linear")),
        ("use_bias", serde_json::json!(true)),
        ("temporal_patch_size", serde_json::json!(2)),
        ("pyramid_num_routed", serde_json::json!([4])),
    ] {
        let mut c = cfg.clone();
        c["vision_config"][key] = value;
        assert!(describe(&c).unwrap_err().msg.contains(key), "{key}");
    }
    // (a key nobody knows leaves the text model, which reads no images)
    text_alone_by(&cfg, "another_key");
    let mut c = cfg.clone();
    c["vision_config"] = serde_json::Value::Null;
    let text = describe(&c).unwrap();
    assert!(text.tower.is_none() && text.unread.iter().any(|u| u == "vision_encoder."));
    // (what the class always does, said otherwise, is refused by name)
    for (key, value) in [("attention_gate_type", serde_json::json!("elementwise")), ("apply_mla_qkv_lora_rescale", serde_json::json!(false))] {
        let mut c = cfg.clone();
        c[key] = value;
        assert!(describe(&c).unwrap_err().msg.contains(key), "{key}");
    }
}

/// Hy4's vision-language release by its recorded header (tencent/Hy4, 2026-10-29: the wrapper `hy_v4_vl` over a `hy_v4` text model in `text_config`,
/// its top level repeating 44 of the text model's keys and holding its drafter's `dfly_*` keys) describes as its text model: the first release's 78
/// layers, 1,979 tensors read at the checkpoint's shapes, its vision tower's 649 beside them (`vit.`), its drafter (`model.dfly_layers.`) left by name. It was refused
/// on the repeated keys (#557). A repeated key that says another value than `text_config`'s is refused by name.
#[test]
fn hy4s_vision_language_release_describes_its_text_model() {
    let h = fixture("headers/Hy4.json");
    let text = h["config"].as_str().unwrap();
    let c: serde_json::Value = serde_json::from_str(text).unwrap();
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the text model's 1,979 tensors and its vision tower's 649, `hy4s_vision_tower_is_described_from_its_config`)
    assert_eq!((d.desc.blocks.len(), d.desc.embed.streams, d.names().len()), (156, 4, 1979 + 649));
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let left: Vec<&String> = have.iter().filter(|n| !d.names().contains(*n)).collect();
    assert!(left.iter().all(|n| n.starts_with("model.dfly_layers.")), "{left:?}");
    assert_eq!(left.len(), 2710 - 1979 - 649);
    assert_eq!(crate::support::family(text, "Hy4").unwrap(), crate::support::Family::Hunyuan);
    let mut other = c.clone();
    other["hidden_size"] = 4096.into();
    let e = describe(&other).map(|_| ()).unwrap_err().msg;
    assert!(e.contains("hidden_size is 4096 at the top and 6144 in text_config"), "{e}");
}

/// Hy4's vision tower by the release's recorded header (tencent/Hy4, `hy_v4_vl`): 40 layers of 16 heads of 96 over the whole image with no rotary, an
/// MLP of 6,144, the patch stage of patches of 16 with a bias and the table of 128 x 128 rows after the dropped one resized by (size + 0.1) / 128,
/// blocks of 2 x 2, the merger into the text's 6,144 with its line end; the image's pad token 120,120 at M-RoPE positions of rows x (columns + 1).
/// Every one of its 649 tensors is read at the release's shape, and the kernels take it. Refused in words: a 2-D rotary, a norm after the merger.
/// With no vision_config the tower is left by name, as before.
#[test]
fn hy4s_vision_tower_is_described_from_its_config() {
    use super::kinds::{Act, ImagePositions, Merger, PatchEmbed, Patches, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/Hy4.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1536, Patches { channels: 3, patch: 16, frames: 1, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::BiasTable { side: 128 })
    );
    let layer = TowerLayer { mixer: TowerMixer::Windowed { heads: 16, act: Act::Gelu, theta: 0.0, window: 0 }, inter: 6144, eps: 1e-5 };
    assert_eq!(t.layers, vec![layer; 40]);
    assert_eq!(t.projector, TowerOut::Merger(Merger { norm_eps: 1e-5, hidden: 6144, act: Act::Gelu, out: 6144 }));
    assert_eq!((t.splice.image_token, t.splice.positions, t.splice.marks), (120_120, ImagePositions::Rows, None));
    assert!(t.tiles.is_none() && t.slices.is_none() && t.head_dim() == 96);
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    let named: std::collections::BTreeSet<String> = roles
        .own
        .iter()
        .chain(roles.blocks.iter().flatten())
        .map(|(_, s)| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let released: std::collections::BTreeSet<String> = table.rows.iter().filter(|r| r.name.starts_with("vit.")).map(|r| r.name.clone()).collect();
    assert_eq!((named.len(), &named), (649, &released));
    for r in table.rows.iter().filter(|r| released.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!((d.shapes.get(&r.name), r.dtype.as_str()), (Some(&want), "BF16"), "{}", r.name);
    }
    assert!(!d.unread.iter().any(|u| u == "vit."), "{:?}", d.unread);
    let refused = |key: &str, v: serde_json::Value, words: &str| {
        let mut c = base.clone();
        c["vision_config"][key] = v;
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused("use_2d_rope", true.into(), "use_2d_rope = true");
    refused("perceive_post_norm", true.into(), "perceive_post_norm = true");
    refused("out_hidden_size", 4096.into(), "out_hidden_size 4096");
    let mut text_alone = base.clone();
    text_alone.as_object_mut().unwrap().remove("vision_config");
    let d = describe(&text_alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.tower.is_none() && d.unread.contains(&"vit.".to_string()));
}

/// Hy4's first release by its recorded header (tencent/Hy4-preview, `hy_v4`): 78 layers of the latent attention and a feed-forward on four streams that
/// do not mix, no norm after a block, a dense MLP in layer 0 and experts with no latent in the others; the indexer a key a token whose trailing
/// channels turn, on the layers `indexer_types` calls full, the others taking the picks of the last one before them and holding no indexer tensor; the
/// key norm's epsilon the config's (transformers'), with vLLM's named beside it since the two differ. Every tensor is read but the draft layer's,
/// every shape the checkpoint's; every lowering refuses the model by the indexer's rotary, and its family is Hunyuan's. A config whose epsilon is
/// 1e-6 names no other; one that sets a key of Hy4 Flash's, or whose first layer shares, is refused in words.
#[test]
fn hy4s_first_release_describes_its_indexer_of_a_key_a_token() {
    use super::kinds::{Body, IndexForm, Indexer, Mixer, NormKind, Residual};
    let h = fixture("headers/Hy4-preview.json");
    let text = h["config"].as_str().unwrap();
    let c: serde_json::Value = serde_json::from_str(text).unwrap();
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let types: Vec<&str> = c["indexer_types"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), types.len(), d.desc.embed.streams), (156, 78, 4));
    for (l, ty) in types.iter().enumerate() {
        let (a, f) = (&d.desc.blocks[2 * l], &d.desc.blocks[2 * l + 1]);
        let Body::Mixer(Mixer::Mla(m)) = &a.body else { panic!("layer {l}: {:?}", a.body) };
        let ix = m.indexer.as_ref().expect("an indexer");
        let IndexForm::Gated { key } = ix.form else { panic!("layer {l}: {:?}", ix.form) };
        assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.rope, ix.rope_tail), (32, 128, 2048, 1, 64, true), "layer {l}");
        assert_eq!((ix.shared, key.kind, key.eps, ix.key_eps_other), (*ty == "shared", NormKind::Layer, 1e-5, Some(1e-6)), "layer {l}");
        assert_eq!((m.heads, m.nope, m.rope_dim, m.v_dim, m.window, m.sinks), (64, 192, 64, 256, None, true), "layer {l}");
        assert!(a.norm_out.is_none() && f.norm_out.is_none() && matches!(a.residual, Residual::Streams(s) if s.apart == Some(2.0)), "layer {l}");
        assert_eq!(matches!(f.body, Body::Ffn(super::kinds::Ffn::Mlp(_))), l == 0, "layer {l}");
        assert_eq!(d.blocks[2 * l].iter().filter(|(r, _)| r.starts_with("indexer_")).count(), if *ty == "full" { 5 } else { 0 }, "layer {l}");
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(have.iter().filter(|n| !d.names().contains(*n)).all(|n| n.starts_with("model.mtp_layers.")));
    assert_eq!(crate::dynamic::split::not_run(&d), Some(Indexer::ROPE_TAIL_NOT_RUN));
    // (the lowering of the latent attention on streams that do not mix runs it, no other)
    assert_eq!(crate::dynamic::split::not_run_except(&d, crate::dynamic::split::STREAMS_RUNS), None);
    assert_eq!(crate::dynamic::split::not_run_except(&d, crate::dynamic::split::PLAIN_RUNS), Some(Indexer::ROPE_TAIL_NOT_RUN));
    crate::dynamic::split::loader(&d).map(|_| ()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(crate::support::family(text, "Hy4-preview").unwrap(), crate::support::Family::Hunyuan);
    // (the small model, whose epsilon is the one both readers norm the keys at)
    let tiny: serde_json::Value = serde_json::from_str(fixture("hy4_tiny_manifest.json")["config"].as_str().unwrap()).unwrap();
    let with = |keys: serde_json::Value| {
        let mut c = tiny.clone();
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        describe(&c)
    };
    let picks = |d: &super::describe::Described| -> Vec<(bool, Option<f32>)> {
        let ix = |b: &super::kinds::Block| match &b.body {
            Body::Mixer(Mixer::Mla(m)) => m.indexer.as_ref().map(|ix| (ix.shared, ix.key_eps_other)),
            _ => None,
        };
        d.desc.blocks.iter().filter_map(ix).collect()
    };
    let t = with(serde_json::json!({})).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(picks(&t), [(false, None), (false, None), (true, None), (true, None)]);
    assert_eq!(t.unread, ["vit.", "model.mtp_layers."]);
    // (unsaid, the class's own: layer 0 and every fourth layer from layer 1 pick for themselves)
    let unsaid = with(serde_json::json!({"indexer_types": null})).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(picks(&unsaid), picks(&t));
    assert_eq!(picks(&with(serde_json::json!({"rms_norm_eps": 1e-5})).unwrap())[0], (false, Some(1e-6)));
    let refused = |keys: serde_json::Value, words: &str| {
        let e = with(keys).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(serde_json::json!({"indexer_types": ["shared", "full", "full", "full"]}), "layer 0's indexer is shared");
    refused(serde_json::json!({"indexer_types": ["full", "half", "full", "full"]}), "only full and shared");
    refused(serde_json::json!({"use_compressed_indexer": true}), "a key of Hy4 Flash's");
    refused(serde_json::json!({"engram_layer_ids": [2]}), "a key of Hy4 Flash's");
    refused(serde_json::json!({"layer_types": vec!["sliding_attention"; 4]}), "which is Hy4 Flash's");
}

/// NeoMME (its class's defaults, its shape's keys) is refused as an encoder that reads both ways, with the parts of its layers no kind holds.
#[test]
fn neomme_is_refused_as_an_encoder() {
    let cfg = serde_json::json!({
        "architectures": ["NeoMMEForMaskedLM"], "model_type": "neomme", "hidden_size": 1024, "embedding_rank": 256, "num_hidden_layers": 17,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 64, "intermediate_size": 3584, "hidden_act": "relu2", "sliding_window": 256,
        "vocab_size": 131072,
    });
    let e = describe(&cfg).unwrap_err().msg;
    assert_eq!(e, format!("neomme: {}", super::describe::NEOMME_ENCODER_NOT_DESCRIBED));
    assert!(e.contains("reads the tokens after a token") && e.contains("`lambdas`"), "{e}");
}

/// Granite Switch (granite-switch-4.1-8b's config, its shape's keys) is refused by the part no layer kind holds: the control-token LoRA switch.
#[test]
fn granite_switch_is_refused_by_its_switch() {
    let cfg = serde_json::json!({
        "architectures": ["GraniteSwitchForCausalLM"], "model_type": "granite_switch", "hidden_size": 4096, "num_hidden_layers": 42,
        "num_attention_heads": 32, "num_key_value_heads": 8, "num_adapters": 2, "adapter_token_ids": [100352, 100353], "control_token_gain": 15.0,
        "lora_target_modules": ["o_proj", "qkv_proj", "shared_input_linear", "shared_output_linear"], "vocab_size": 100355,
    });
    let e = describe(&cfg).unwrap_err().msg;
    assert_eq!(e, format!("granite_switch: {}", super::describe::GRANITE_SWITCH_NOT_DESCRIBED));
    assert!(e.contains("control-token LoRA switch"), "{e}");
}

/// The dense Granite layout (`granite`): the released Granite 4.2 (3B, 8B, 30B) and granite-4.1-8b-llmon-preview (their recorded headers) describe as
/// Llama's layers with Granite's multipliers as each config says them. Granite 4.2's are all 1 but the scores' (1/64 for the 3B's heads of 64, 1/128 for
/// heads of 128), so its parts are added plainly; the LLMON preview's are the embedding x 12, each part's output x 0.22, the scores x 1/128, the logits
/// / 16. Every layer has the rotary over the whole head at the config's base; the head is its own; every shape is the checkpoint's and the checkpoint is
/// read whole.
#[test]
fn granite_releases_describe_their_multipliers() {
    use super::kinds::{Body, Ffn, Mixer, Residual};
    for (name, layers, heads, hd, embed, residual, scale, logits, theta) in [
        ("granite-4.2-3b", 40, 40, 64, 1.0, Residual::Add, 0.015625, 1.0, 1e7),
        ("granite-4.2-8b", 40, 32, 128, 1.0, Residual::Add, 0.0078125, 1.0, 1e7),
        ("granite-4.2-30b", 64, 32, 128, 1.0, Residual::Add, 0.0078125, 1.0, 5e7),
        ("granite-4.1-8b-llmon-preview", 40, 32, 128, 12.0, Residual::AddScaled(0.22), 0.0078125, 1.0 / 16.0, 1e7),
    ] {
        let h = fixture(&format!("headers/{name}.json"));
        let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale), (2 * layers, false, embed, logits), "{name}");
        assert_eq!((d.desc.final_norm.eps, d.head.as_deref(), d.convention), (1e-5, Some("lm_head.weight"), "Hugging Face (Llama-style)"), "{name}");
        for (i, b) in d.desc.blocks.iter().enumerate() {
            assert_eq!((&b.residual, b.norm_out.is_none()), (&residual, true), "{name}: block {i}");
            match &b.body {
                Body::Mixer(Mixer::Attention(a)) => {
                    let r = a.rope.as_ref().unwrap();
                    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.scale, a.window, a.sinks, a.bias), (heads, 8, hd, scale, None, false, false), "{name}");
                    assert_eq!((r.theta, r.dim, &r.scaling), (theta, hd, &super::kinds::RopeScaling::None), "{name}");
                    assert!(a.q_norm.is_none() && a.k_norm.is_none(), "{name}");
                }
                Body::Ffn(Ffn::Mlp(m)) => assert!(m.gated && !m.bias, "{name}"),
                _ => panic!("{name}: block {i}"),
            }
        }
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let have = header_names(&h);
        assert_eq!(d.names().len(), have.len(), "{name}");
        for r in &table.rows {
            let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
            assert_eq!(d.shapes.get(&r.name), Some(&want), "{name}: {}", r.name);
        }
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
    }
}

/// Granite Speech's text model: granite-speech-5.0-2b (its recorded header) describes as 40 layers of the dense Granite layout under the release's names
/// (`language_model.model.`, the head `language_model.lm_head`, its own): the embedding x 12, each part x 0.22, the scores x 1/128, the logits / 8 (the
/// text model's own class's divisor), 16 query heads over 4 of 128 and the yarn rotary of its text config (factor 4 over 4,096 positions, base 1e4). Every
/// tensor it reads is the checkpoint's at its shape; the rest are the speech encoder's, the projector's and the two of the encoder's projection onto the
/// vocabulary (`weight`, `bias`), left by name.
#[test]
fn granite_speech_describes_its_text_model_and_leaves_its_encoder() {
    use super::kinds::{Body, Mixer, Residual, RopeScaling};
    let h = fixture("headers/granite-speech-5.0-2b.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale), (80, false, 12.0, 0.125));
    assert_eq!(
        (d.embed.as_str(), d.head.as_deref(), d.convention),
        ("language_model.model.embed_tokens.weight", Some("language_model.lm_head.weight"), "Granite Speech")
    );
    assert!(d.desc.blocks.iter().all(|b| b.residual == Residual::AddScaled(0.22)));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!() };
    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.scale), (16, 4, 128, 0.0078125));
    let r = a.rope.as_ref().unwrap();
    assert!(r.theta == 1e4 && r.dim == 128 && matches!(r.scaling, RopeScaling::Yarn { factor: 4.0, original_max: 4096, .. }), "{r:?}");
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let (have, read) = (header_names(&h), d.names());
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
    assert!(left.iter().any(|n| *n == "weight") && left.iter().any(|n| *n == "bias"), "{left:?}");
    assert!(left.iter().all(|n| n.starts_with("encoder.") || n.starts_with("projector.") || ["weight", "bias"].contains(&n.as_str())), "{left:?}");
    assert_eq!(read.len(), 2 + 40 * 9 + 1);
}

/// Granite Docling's text model: granite-docling-v2-500m and -2b (their recorded headers) describe as the dense Granite layout under the release's names
/// (`model.text_model.`), the head the embedding: the 500M's 28 layers of 16 query heads over 4 of 64, its parts x 0.263, the scores x 1/64, the logits /
/// 4; the 2B's 24 layers of heads of 128, x 0.22, 1/128, / 8; both the embedding x 12 and the rotary at base 1e7. Every tensor read is the checkpoint's at
/// its shape. The tower beside it: SigLIP 2's layers over tiles of 512 pixels, the connector's rows into the text's width and before its layers 1, 2 and 3,
/// by two routes and a router (the 500M's) or by one (the 2B's). The rest are the three draft layers' (`mtp.`) and the 2B's copy of the tied head
/// (`lm_head`), left by name.
#[test]
fn granite_docling_describes_its_text_model_its_tower_and_its_routes() {
    use super::kinds::{Body, Mixer, Residual};
    for (name, blocks, hd, residual, scale, logits, router) in
        [("granite-docling-v2-500m", 56, 64, 0.263, 0.015625, 0.25, true), ("granite-docling-v2-2b", 48, 128, 0.22, 0.0078125, 0.125, false)]
    {
        let h = fixture(&format!("headers/{name}.json"));
        let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!(
            (d.desc.blocks.len(), d.desc.head.tied, d.head.is_none(), d.desc.embed.scale, d.desc.head.scale),
            (blocks, true, true, 12.0, logits),
            "{name}"
        );
        assert_eq!((d.embed.as_str(), d.convention), ("model.text_model.embed_tokens.weight", "Granite Docling"), "{name}");
        assert!(d.desc.blocks.iter().all(|b| b.residual == Residual::AddScaled(residual)), "{name}");
        let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!() };
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.scale, a.rope.as_ref().unwrap().theta), (16, 4, hd, scale, 1e7), "{name}");
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let (have, read) = (header_names(&h), d.names());
        for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
            let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
            assert_eq!(d.shapes.get(&r.name), Some(&want), "{name}: {}", r.name);
        }
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
        let parts = ["mtp.layers.", "lm_head.weight"];
        assert!(left.iter().all(|n| parts.iter().any(|p| n.starts_with(p))), "{name}: {left:?}");
        let seen = |p: &str| left.iter().any(|n| n.starts_with(p));
        assert_eq!(parts.map(seen), [true, !router], "{name}");
        assert_eq!(left.iter().filter(|n| n.ends_with(".eh_proj.weight")).count(), 3, "{name}: its three draft layers");
        // (its tower: tiles of 512 pixels, the 500M release's 12 layers and two routes with a router, the 2B's 27 layers and one route)
        use super::kinds::{Act, ImagePositions, PageRouter, PatchEmbed, Patches, RouteTap, Routes, Splice, TowerLayer, TowerMixer, TowerOut};
        let t = d.tower.as_ref().expect("its tower");
        let (hidden, heads, inter, layers, out, taps) = if router { (768, 12, 3072, 12, 1024, [4, 8, 11]) } else { (1152, 16, 4304, 27, 2048, [9, 17, 25]) };
        assert_eq!((t.hidden, t.patches), (hidden, Patches { channels: 3, patch: 16, frames: 1, merge: 1, frame_major: false, channel_last: false }), "{name}");
        assert_eq!(t.embed, PatchEmbed::BiasPositions { side: 32 }, "{name}");
        assert_eq!(t.layers, vec![TowerLayer { mixer: TowerMixer::Plain { heads, act: Act::GeluTanh }, inter, eps: 1e-6 }; layers], "{name}");
        let taps: Vec<RouteTap> = taps.iter().enumerate().map(|(i, &after)| RouteTap { after, layer: i + 1 }).collect();
        let (block, fine, picks) = if router { (4, Some(2), Some(PageRouter { hidden: 128, threshold: 0.4 })) } else { (2, None, None) };
        let want = Routes { norm_eps: 1e-6, eps: 1e-5, block, fine, router: picks, scale: 12.0, out, taps };
        assert_eq!(t.projector, TowerOut::Routes(want), "{name}");
        assert_eq!(t.splice, Splice { image_token: 100_337, place: "<image>", positions: ImagePositions::Sequence, marks: None, after_norm: false }, "{name}");
        assert_eq!((t.sets(), t.set_layers(), t.tiles.as_ref().map(|x| x.side)), (4, Some(vec![0, 1, 2, 3]), Some(512)), "{name}");
        crate::tower::takes(t).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let roles = d.vision.as_ref().expect("its roles");
        assert_eq!(roles.tensor(None, "coarse.1.up").unwrap(), "model.vision_model.connector.coarse.deepstack_mergers.1.linear_1.weight", "{name}");
    }
}

/// Granite Vision's text model: granite-vision-5.0-4b (its recorded header) describes as 40 layers of the dense Granite layout under the release's names
/// (`model.language_model.`), the head the embedding: 40 query heads over 8 of 64, the embedding x 12, each part x 0.22, the scores x 1/64, the logits /
/// 10, the rotary over the whole head at base 1e7. Every tensor read is the checkpoint's at its shape. Its tower is one of tiles: tiles of 384 pixels
/// in the release's 27 grids, patches of 16 with a bias and a learned row a place, 27 plain layers of 16 heads and 4,304 neurons, and eight window
/// projectors of 4 x 4 queries a window of 8 x 8 (18 heads, 3,072 neurons) into the text's 2,560: four of the mean after layers 9, 15, 21 and 27 for
/// the text's layers 9, 6, 3 and 0, four of a corner after layer 27 for layers 12, 15, 18 and 21. What is left by name is the tower's pooling head
/// and its last norm, which no feature passes.
#[test]
fn granite_vision_describes_its_text_model_its_tower_and_its_projectors() {
    use super::kinds::{Body, Mixer, Residual, RopeScaling};
    let h = fixture("headers/granite-vision-5.0-4b.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_none(), d.desc.embed.scale, d.desc.head.scale), (80, true, true, 12.0, 0.1));
    assert_eq!((d.embed.as_str(), d.convention, d.desc.final_norm.eps), ("model.language_model.embed_tokens.weight", "Granite Vision", 1e-5));
    assert!(d.desc.blocks.iter().all(|b| b.residual == Residual::AddScaled(0.22) && b.norm_out.is_none()));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!() };
    let r = a.rope.as_ref().unwrap();
    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.scale, a.window, a.sinks, a.bias), (40, 8, 64, 0.015625, None, false, false));
    assert_eq!((r.theta, r.dim, &r.scaling), (1e7, 64, &RopeScaling::None));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let (have, read) = (header_names(&h), d.names());
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(read.len(), 1 + 40 * 9 + 1 + (3 + 27 * 16) + 1 + 8 * 34);
    let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
    let parts = ["model.vision_tower.vision_model.head.", "model.vision_tower.vision_model.post_layernorm."];
    assert!(left.iter().all(|n| parts.iter().any(|p| n.starts_with(p))), "{left:?}");
    assert_eq!(parts.map(|p| left.iter().filter(|n| n.starts_with(p)).count()), [11, 2]);
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Pick, Splice, Tap, TowerLayer, TowerMixer, TowerOut, Windows};
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1152, Patches { channels: 3, patch: 16, frames: 1, merge: 1, frame_major: false, channel_last: false }, PatchEmbed::BiasPositions { side: 24 })
    );
    assert_eq!(t.layers, vec![TowerLayer { mixer: TowerMixer::Plain { heads: 16, act: Act::GeluTanh }, inter: 4304, eps: 1e-6 }; 27]);
    let tiles = t.tiles.as_ref().expect("its tiles");
    assert_eq!((tiles.side, tiles.grids.len(), tiles.grids[0], tiles.grids[26]), (384, 27, (384, 384), (3840, 384)));
    let mean = |after, layer| Tap { after, pick: Pick::Mean, layer };
    let corner = |i, layer| Tap { after: 27, pick: Pick::Corner(i), layer };
    let taps = vec![mean(9, 9), mean(15, 6), mean(21, 3), mean(27, 0), corner(0, 12), corner(1, 15), corner(2, 18), corner(3, 21)];
    assert_eq!(
        t.projector,
        TowerOut::Windows(Windows { norm_eps: 1e-6, window: 8, queries: 4, heads: 18, inter: 3072, act: Act::Gelu, eps: 1e-12, out: 2560, taps })
    );
    assert_eq!(t.splice, Splice { image_token: 100_266, place: "<image>\n", positions: ImagePositions::Sequence, marks: None, after_norm: false });
    assert_eq!((t.sets(), t.tile_rows()), (8, Some((24, 12))));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    // (its tower's tensors at the shapes the checkpoint holds them)
    let roles = d.vision.as_ref().expect("its roles");
    for (role, shape) in
        [("patch", vec![1152, 3, 16, 16]), ("pos", vec![576, 1152]), ("newline", vec![2560]), ("p4.query", vec![1, 16, 1152]), ("p7.out", vec![2560, 1152])]
    {
        assert_eq!(d.shapes.get(roles.tensor(None, role).unwrap()), Some(&shape), "{role}");
    }
    assert_eq!(roles.tensor(None, "p3.cross_k").unwrap(), "model.layerwise_projectors.3.qformer.encoder.layer.0.crossattention.attention.key.weight");
    assert_eq!(roles.tensor(None, "p4.places").unwrap(), "model.spatial_projectors.0.image_positions");
    assert_eq!(roles.tensor(Some(26), "up").unwrap(), "model.vision_tower.vision_model.encoder.layers.26.mlp.fc1.weight");
}

/// What Granite Vision's tower builder does not take is refused in words, and a config that says no tower of the kind is the text model alone:
/// the feature selection that drops a first row, a Q-Former of two layers, a window its queries do not divide, a tap past the tower's layers, two
/// sets of rows for one layer of the text model, a grid that is not whole tiles. A key of the tower's config no reader knows leaves the text model. Fewer corners than
/// four leave the others' projectors unread.
#[test]
fn granite_vision_tower_refusals() {
    let h = fixture("headers/granite-vision-5.0-4b.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let with = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = base.clone();
        f(&mut c);
        describe(&c).map_err(|e| e.msg)
    };
    for (e, word) in [
        (with(&|c| c["vision_feature_select_strategy"] = "default".into()), "only \"full\" is supported"),
        (with(&|c| c["qformer_config"]["num_hidden_layers"] = 2.into()), "only one layer"),
        (with(&|c| c["downsample_rate"] = "3/8".into()), "the queries a window"),
        (with(&|c| c["deepstack_layer_map"][0][0] = (-29).into()), "of a tower of 27 layers"),
        (with(&|c| c["spatial_target_layers"][0] = 9.into()), "one set a layer"),
        (with(&|c| c["deepstack_layer_map"][0][1] = 40.into()), "of a model of 40 layers"),
        (with(&|c| c["image_grid_pinpoints"][3] = serde_json::json!([384, 400])), "whole tiles of 384"),
        (with(&|c| c["image_token_index"] = 200_000.into()), "one of the vocabulary's"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {:?}", e.map(|_| ()));
    }
    text_alone_by(&base, "zz_pool");
    // (no deepstack map, or a tower of another kind: the text model alone, its tower left by name)
    for f in [&(|c: &mut serde_json::Value| c["deepstack_layer_map"] = serde_json::Value::Null) as &dyn Fn(&mut serde_json::Value), &|c| {
        c["vision_config"]["model_type"] = "clip_vision_model".into()
    }] {
        let d = with(f).unwrap_or_else(|e| panic!("{e}"));
        assert!(d.tower.is_none() && d.vision.is_none() && d.unread.contains(&"model.vision_tower.".to_string()), "{:?}", d.unread);
    }
    let d = with(&|c| c["spatial_target_layers"] = serde_json::json!([12, 15])).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d.tower.as_ref().map(|t| t.sets()), Some(6));
    assert!(d.unread.contains(&"model.spatial_projectors.2.".to_string()) && d.unread.contains(&"model.spatial_projectors.3.".to_string()), "{:?}", d.unread);
}

/// Granite Vision's text model's defaults are its class's, Granite4VisionTextConfig's, which are GraniteConfig's: a config that says nothing of its text
/// model is 32 layers 4,096 wide over a vocabulary of 32,000, its norms' eps 1e-6, its head its own (`lm_head`), every multiplier 1. A text model of
/// another type, and a key of the wrapper's that neither the image's path nor the text model has, are refused by name.
#[test]
fn granite_vision_defaults_are_its_text_config_classs() {
    use super::kinds::Residual;
    let vision = |text: serde_json::Value, more: serde_json::Value| {
        let mut c = serde_json::json!({"model_type": "granite4_vision", "text_config": text, "vision_config": {}, "qformer_config": {}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        describe(&c).map_err(|e| e.msg)
    };
    let d = vision(serde_json::json!({"model_type": "granite4_vision_text"}), serde_json::json!({})).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.final_norm.eps, d.desc.head.tied), (64, 4096, 32_000, 1e-6, false));
    assert_eq!((d.desc.embed.scale, &d.desc.blocks[0].residual, d.desc.head.scale, d.head.as_deref()), (1.0, &Residual::Add, 1.0, Some("lm_head.weight")));
    assert_eq!(d.shapes["model.language_model.layers.0.mlp.up_proj.weight"], vec![11_008, 4096]);
    for (e, word) in [
        (vision(serde_json::json!({"model_type": "granite"}), serde_json::json!({})).map(|_| ()), "a granite4_vision_text model"),
        (vision(serde_json::json!({"model_type": "granite4_vision_text"}), serde_json::json!({"zz_image_mode": 1})).map(|_| ()), "config key zz_image_mode"),
        (vision(serde_json::json!({"model_type": "granite4_vision_text", "mlp_bias": true}), serde_json::json!({})).map(|_| ()), "mlp_bias"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {e:?}");
    }
}

/// A small config of the dense Granite layout (`granite`) with `keys` over the class's defaults.
fn granite_dense_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 48, "hidden_act": "silu", "max_position_embeddings": 4096, "rope_theta": 10000.0,
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The dense Granite layout's classes' defaults are the description's where a config is silent: GraniteConfig's (`granite`, Granite Speech's text model)
/// norms' eps 1e-6, the head its own, every multiplier 1 (plain adds); GraniteDoclingTextConfig's (`granite_docling_text`) the 500M release's shape and
/// multipliers, eps 1e-5 and the head the embedding. What the builders do not know, or a text model of another type in a wrapper, is refused by name.
#[test]
fn granite_dense_defaults_are_its_config_classes() {
    use super::kinds::{Body, Mixer, Residual};
    let attn = |d: &super::describe::Described| match &d.desc.blocks[0].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        _ => panic!(),
    };
    let d = describe(&granite_dense_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.final_norm.eps, d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale), (1e-6, false, 1.0, 1.0));
    assert_eq!((&d.desc.blocks[0].residual, attn(&d).scale, attn(&d).head_dim, attn(&d).kv_heads), (&Residual::Add, 1.0, 8, 2));
    let docling = serde_json::json!({"model_type": "granite_docling", "text_config": {"model_type": "granite_docling_text"}, "vision_config": {}});
    let d = describe(&docling).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.final_norm.eps, d.desc.head.tied), (56, 1024, 133_800, 1e-5, true));
    assert_eq!((d.desc.embed.scale, &d.desc.blocks[0].residual, attn(&d).scale, d.desc.head.scale), (12.0, &Residual::AddScaled(0.263), 0.015625, 0.25));
    assert_eq!(
        (attn(&d).heads, attn(&d).kv_heads, attn(&d).head_dim, d.shapes["model.text_model.layers.0.mlp.up_proj.weight"].clone()),
        (16, 4, 64, vec![2048, 1024])
    );
    let speech = |text: serde_json::Value, more: serde_json::Value| {
        let mut c = serde_json::json!({"model_type": "granite_speech", "text_config": text, "encoder_config": {}, "projector_config": {}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        describe(&c).map_err(|e| e.msg)
    };
    let d = speech(granite_dense_tiny(serde_json::json!({})), serde_json::json!({"has_lora_adapter": true})).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((d.head.as_deref(), d.desc.head.tied), (Some("language_model.lm_head.weight"), false));
    for (e, word) in [
        (describe(&granite_dense_tiny(serde_json::json!({"attention_bias": true}))).map(|_| ()).map_err(|e| e.msg), "attention_bias"),
        (describe(&granite_dense_tiny(serde_json::json!({"mlp_bias": true}))).map(|_| ()).map_err(|e| e.msg), "mlp_bias"),
        (describe(&granite_dense_tiny(serde_json::json!({"logits_scaling": 0}))).map(|_| ()).map_err(|e| e.msg), "logits_scaling = 0"),
        (describe(&granite_dense_tiny(serde_json::json!({"num_key_value_heads": 3}))).map(|_| ()).map_err(|e| e.msg), "not whole heads a key head"),
        (
            describe(&granite_dense_tiny(serde_json::json!({"layer_types": ["full_attention", "full_attention"]}))).map(|_| ()).map_err(|e| e.msg),
            "config key layer_types",
        ),
        (
            describe(&granite_dense_tiny(serde_json::json!({"quantization_config": {"quant_method": "fp8"}}))).map(|_| ()).map_err(|e| e.msg),
            "quantization_config",
        ),
        (speech(granite_dense_tiny(serde_json::json!({"model_type": "llama"})), serde_json::json!({})).map(|_| ()), "a granite model"),
        (speech(granite_dense_tiny(serde_json::json!({})), serde_json::json!({"lora_rank": 8})).map(|_| ()), "config key lora_rank"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {e:?}");
    }
}

/// The dense Granite layout is Granite Swash's with no window and no sink: one small config read by both builders (Swash's every layer over the whole
/// context) gives the same layers once Swash's sinks are taken out, and the same tensors but the sinks. Both layouts' attentions name the rounding
/// points of their bf16 readers (`AttnRounding::FlashTable`: the dense release's tensors were held to them).
#[test]
fn dense_granite_is_granite_swash_with_no_window_and_no_sink() {
    let keys = serde_json::json!({
        "embedding_multiplier": 4.0, "residual_multiplier": 0.5, "attention_multiplier": 0.25, "logits_scaling": 2.0, "rms_norm_eps": 1e-5,
        "tie_word_embeddings": true,
    });
    let dense = describe(&granite_dense_tiny(keys.clone())).unwrap_or_else(|e| panic!("{}", e.msg));
    let mut swash = keys;
    swash["layer_types"] = serde_json::json!(["full_attention", "full_attention"]);
    let mut swa = describe(&granite_tiny(swash)).unwrap_or_else(|e| panic!("{}", e.msg));
    for b in swa.desc.blocks.iter_mut() {
        if let super::kinds::Body::Mixer(super::kinds::Mixer::Attention(a)) = &mut b.body {
            assert!(a.sinks && a.window.is_none() && a.rounding == super::kinds::AttnRounding::FlashTable);
            a.sinks = false;
        }
    }
    assert_eq!(format!("{:?}", dense.desc), format!("{:?}", swa.desc));
    let without: std::collections::BTreeSet<String> = swa.names().into_iter().filter(|n| !n.ends_with(".sinks")).collect();
    assert_eq!(dense.names(), without);
}

/// A small config of the dense Granite Swash layout with `keys` over the class's defaults.
fn granite_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["GraniteSWAForCausalLM"], "model_type": "granite_swa", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 48, "hidden_act": "silu", "max_position_embeddings": 4096, "rope_theta": 10000.0,
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The Granite Swash config class's defaults are the description's where a config is silent: norms' eps 1e-5, the head tied, every multiplier 1, a window
/// of 128 on every layer but each fourth from the first, the model's rotary on every layer. A `layer_rope_theta` gives a layer its own base, and none at 0.
/// What the builder does not know is refused by name.
#[test]
fn granite_swash_defaults_are_its_config_classs() {
    use super::kinds::{Body, Mixer, Residual};
    let attn = |d: &super::describe::Described, layer: usize| match &d.desc.blocks[2 * layer].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        _ => panic!(),
    };
    let d = describe(&granite_tiny(serde_json::json!({"num_hidden_layers": 5}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.final_norm.eps, d.desc.head.tied, d.desc.embed.scale, d.desc.head.scale), (1e-5, true, 1.0, 1.0));
    assert_eq!(d.desc.blocks[0].residual, Residual::Add);
    assert_eq!((0..5).map(|l| attn(&d, l).window).collect::<Vec<_>>(), [None, Some(128), Some(128), Some(128), None]);
    assert_eq!((attn(&d, 0).scale, attn(&d, 0).kv_heads), (1.0, 2));
    let d = describe(&granite_tiny(serde_json::json!({"layer_rope_theta": [0, 500.0]}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(attn(&d, 0).rope.is_none() && attn(&d, 1).rope.is_some() && attn(&d, 1).rope != describe(&granite_tiny(serde_json::json!({}))).unwrap().desc.rope);
    for (keys, word) in [
        (serde_json::json!({"attention_bias": true}), "attention_bias"),
        (serde_json::json!({"layer_types": ["full_attention", "global"]}), "layer_types[1]"),
        (serde_json::json!({"layer_types": ["full_attention"]}), "layer_types has 1 entries for 2 layers"),
        (serde_json::json!({"logits_scaling": 0}), "logits_scaling = 0"),
        (serde_json::json!({"num_attention_heads": 5}), "heads of one width"),
        (serde_json::json!({"shared_intermediate_size": 8}), "config key shared_intermediate_size is not understood"),
    ] {
        let e = describe(&granite_tiny(keys)).unwrap_err().msg;
        assert!(e.contains(word), "{word}: {e}");
    }
}

/// The dense Granite Swash layout on the CPU reference, a random model of each small config. The logits are divided by `logits_scaling`: by 4 they are
/// half of what they are by 2, to the bit. A sink takes part in the softmax: with every sink far below the scores the answer is the one of a model with
/// no sinks at all, and with the sinks at the scores' size it is another. A window of 3 on both layers leaves the last row of six unchanged, to the bit,
/// when the first token changes.
#[test]
fn granite_swash_on_the_reference_scales_sinks_and_windows() {
    let run = |cfg: &serde_json::Value, sink: f32, sinks: bool, toks: &[u32]| -> Vec<f32> {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        if !sinks {
            for b in d.desc.blocks.iter_mut() {
                if let super::kinds::Body::Mixer(super::kinds::Mixer::Attention(a)) = &mut b.body {
                    a.sinks = false;
                }
            }
        }
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            if n.ends_with(".sinks") {
                return Some((shape, vec![sink; len]));
            }
            let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
            let norm = n.contains("norm");
            let v = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    if norm {
                        1.0 + 0.2 * u
                    } else {
                        0.6 * u
                    }
                })
                .collect();
            Some((shape, v))
        };
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).pop().unwrap()
    };
    let (a, first): ([u32; 6], [u32; 6]) = ([5, 9, 13, 17, 21, 25], [44, 9, 13, 17, 21, 25]);
    let base = serde_json::json!({"embedding_multiplier": 4.0, "residual_multiplier": 0.5, "attention_multiplier": 0.25, "layer_types": ["full_attention", "full_attention"]});
    let with = |more: serde_json::Value| {
        let mut k = base.clone();
        k.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        granite_tiny(k)
    };
    let by2 = run(&with(serde_json::json!({"logits_scaling": 2.0})), 0.0, true, &a);
    let by4 = run(&with(serde_json::json!({"logits_scaling": 4.0})), 0.0, true, &a);
    assert!(by2.iter().all(|x| x.is_finite()) && by2.iter().any(|&x| x != by2[0]));
    assert_eq!(by4, by2.iter().map(|x| x / 2.0).collect::<Vec<f32>>(), "the logits over logits_scaling");
    let c = with(serde_json::json!({"logits_scaling": 2.0}));
    assert_eq!(run(&c, -1e9, true, &a), run(&c, 0.0, false, &a), "a sink far below the scores is no sink");
    assert_ne!(by2, run(&c, 0.0, false, &a), "a sink at the scores' size takes its share of the softmax");
    let windowed = with(serde_json::json!({"layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 3}));
    assert_eq!(run(&windowed, 0.0, true, &a), run(&windowed, 0.0, true, &first), "two layers of three positions see four back");
    assert_ne!(run(&c, 0.0, true, &a), run(&c, 0.0, true, &first), "the whole context sees the first token");
}

/// #549, Mellum 2: the released Mellum2.1-12B-A2.5B-Instruct (its recorded header) describes as 28 layers of Qwen3-style attention (32 query and 4
/// key heads of 128, queries and keys normed with a weight) over the whole context or a window of 1,024 as `layer_types` says, each sort with its own
/// rotary (yarn on the full layers, plain on the sliding ones), and a mixture of 64 experts a layer: the softmax of the router's logits, the best 8
/// divided by their sum, no shared expert. Every shape is the checkpoint's and the checkpoint is read whole.
#[test]
fn mellum_21_describes_its_layer_types_rotaries_and_experts() {
    use super::kinds::{Body, Ffn, Mixer, RouterScore};
    let h = fixture("headers/Mellum2.1-12B-A2.5B-Instruct.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_some()), (56, false, true));
    let (mut full, mut sliding) = (None, None);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.sinks, a.bias), (32, 4, 128, false, false), "block {i}");
                assert!(a.q_norm.is_some() && a.k_norm.is_some(), "block {i}");
                let is_sliding = types[i / 2] == "sliding_attention";
                assert_eq!(a.window, is_sliding.then_some(1024), "layer {}", i / 2);
                let seen = if is_sliding { &mut sliding } else { &mut full };
                assert!(seen.is_none() || *seen == a.rope, "one rotary a layer type");
                *seen = a.rope.clone();
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!((m.experts, m.router.top_k, m.router.renorm, m.router.score == RouterScore::Softmax), (64, 8, true, true), "block {i}");
                assert!(m.shared.is_none() && !m.shared_gate && m.latent.is_none(), "block {i}");
            }
            _ => panic!("block {i}"),
        }
    }
    assert!(full.is_some() && sliding.is_some() && full != sliding, "the full layers' rotary is not the sliding layers'");
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!(d.names().len(), have.len());
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// A small config of the Mellum layout with `keys` over the class's defaults.
fn mellum_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["MellumForCausalLM"], "model_type": "mellum", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "moe_intermediate_size": 16, "num_experts": 6,
        "num_experts_per_tok": 2, "max_position_embeddings": 4096,
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The Mellum config class's defaults are the description's where a config is silent (every layer full attention and experts, the head not tied, the
/// class's two rotaries), a "dense" layer is a gated MLP of `intermediate_size`, the draft layers are counted under either of their keys, and what the
/// builder does not know is refused by name.
#[test]
fn mellum_defaults_are_its_config_classs() {
    use super::kinds::{Body, Ffn, Mixer};
    let d = describe(&mellum_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(!d.desc.head.tied && d.desc.final_norm.eps == 1e-6);
    assert!(d.desc.blocks.iter().step_by(2).all(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.window.is_none())));
    assert!(d.desc.blocks.iter().skip(1).step_by(2).all(|b| matches!(&b.body, Body::Ffn(Ffn::Moe(m)) if m.router.renorm && m.router.top_k == 2)));
    let d =
        describe(&mellum_tiny(serde_json::json!({"mlp_layer_types": ["dense", "sparse"], "layer_types": ["sliding_attention", "full_attention"]}))).unwrap();
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))) && matches!(&d.desc.blocks[3].body, Body::Ffn(Ffn::Moe(_))));
    assert!(matches!(&d.desc.blocks[0].body, Body::Mixer(Mixer::Attention(a)) if a.window == Some(1024)));
    assert!(
        d.names().iter().any(|n| n.ends_with("layers.0.mlp.gate_proj.weight"))
            && d.names().iter().any(|n| n.ends_with("layers.1.mlp.experts.5.down_proj.weight"))
    );
    for key in ["num_mtp_layers", "num_nextn_predict_layers"] {
        assert_eq!(describe(&mellum_tiny(serde_json::json!({key: 1}))).unwrap().mtp_layers, 1, "{key}");
    }
    for (keys, word) in [
        (serde_json::json!({"attention_bias": true}), "attention_bias"),
        (serde_json::json!({"layer_types": ["full_attention", "global"]}), "layer_types[1]"),
        (serde_json::json!({"mlp_layer_types": ["sparse", "latent"]}), "mlp_layer_types[1]"),
        (serde_json::json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e4}}), "is not a layer type"),
        (
            serde_json::json!({"layer_types": ["sliding_attention", "full_attention"], "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "has no sliding_attention",
        ),
        (serde_json::json!({"shared_expert_intermediate_size": 8}), "config key shared_expert_intermediate_size is not understood"),
    ] {
        let e = describe(&mellum_tiny(keys)).unwrap_err().msg;
        assert!(e.contains(word), "{word}: {e}");
    }
}

/// The Mellum layout on the CPU reference, a random model of each small config: it runs; the experts kept a token count (two of six is not three of
/// six); a dense layer is another model than a sparse one; and two layers windowed to three positions do not see a token five back, to the bit, while
/// full layers do.
#[test]
fn mellum_on_the_reference_routes_and_windows() {
    let run = |cfg: &serde_json::Value, toks: &[u32]| -> Vec<f32> {
        let d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
            let norm = n.contains("norm");
            let v = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    if norm {
                        1.0 + 0.2 * u
                    } else {
                        0.6 * u
                    }
                })
                .collect();
            Some((shape, v))
        };
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).pop().unwrap()
    };
    let (a, first): ([u32; 6], [u32; 6]) = ([5, 9, 13, 17, 21, 25], [44, 9, 13, 17, 21, 25]);
    let base = mellum_tiny(serde_json::json!({}));
    let row = run(&base, &a);
    assert!(row.len() == 61 && row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != row[0]));
    assert_ne!(row, run(&mellum_tiny(serde_json::json!({"num_experts_per_tok": 3})), &a), "three experts a token is another answer than two");
    assert_ne!(row, run(&mellum_tiny(serde_json::json!({"mlp_layer_types": ["dense", "sparse"]})), &a), "a dense layer is another model");
    assert_ne!(row, run(&base, &first), "full layers see the first token");
    let windowed = mellum_tiny(serde_json::json!({"layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 3}));
    assert_eq!(run(&windowed, &a), run(&windowed, &first), "two layers of three positions see four back");
}

/// MiMo V2: the released MiMo-V2.6-Flash-RL (its recorded header) describes as 48 layers of two sorts as `hybrid_layer_pattern` says: 9 over the whole
/// context (64 query heads over 4 key heads, a rotary of base 10,000,000) and 39 sliding (8 key heads, the query's own position and 128 before it, a sink
/// a head, base 10,000); queries and keys 192 wide and values 128, the first 64 channels of a head rotated, every value times 0.707. The first layer's
/// feed-forward is a gated MLP and the other 47 are 256 experts routed by a sigmoid with a choice bias, the best 8 divided by their sum, no shared
/// expert. Its three draft layers are draft heads, each a sliding attention and a dense MLP. The fused query, key and value matrix is cut a shard at a
/// time; every shape is the checkpoint's (an expert's 4-bit matrix two values a byte), every FP8 tensor of the header has its scales named and no other
/// has, and the checkpoint is read whole but the audio encoder, the speech embeddings and the vision tower.
#[test]
fn mimo_v26_flash_describes_its_two_sorts_of_layers_experts_and_draft_heads() {
    use super::describe::Source;
    use super::kinds::{Body, Ffn, Mixer, MtpInput, RouterScore};
    let h = fixture("headers/MiMo-V2.6-Flash-RL.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let pattern: Vec<u64> = cfg["hybrid_layer_pattern"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.final_norm.eps, d.desc.embed.scale, d.fp8_block), (96, false, 1e-6, 1.0, Some(128)));
    let (mut full, mut sliding, mut dense, mut sparse) = (0, 0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_none(), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let swa = pattern[i / 2] == 1;
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim), (64, if swa { 8 } else { 4 }, 192, 128), "layer {}", i / 2);
                assert_eq!((a.window, a.sinks, a.v_scale, a.bias), (swa.then_some(129), swa, 0.707, false), "layer {}", i / 2);
                assert!(a.q_norm.is_none() && a.k_norm.is_none() && a.gate.is_none(), "layer {}", i / 2);
                let r = a.rope.as_ref().unwrap();
                assert_eq!((r.theta, r.dim), (if swa { 1e4 } else { 1e7 }, 64), "layer {}", i / 2);
                *if swa { &mut sliding } else { &mut full } += 1;
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(i == 1 && m.gated && !m.bias, "block {i}");
                dense += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!((m.experts, m.router.top_k, m.router.renorm, m.router.bias, m.router.scale), (256, 8, true, true, 1.0), "block {i}");
                assert!(m.router.score == RouterScore::Sigmoid && m.router.groups.is_none() && m.shared.is_none() && m.latent.is_none(), "block {i}");
                sparse += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((full, sliding, dense, sparse), (9, 39, 1, 47));
    // (the draft layers: three heads of the joined form, each a sliding layer's attention and a dense MLP)
    assert_eq!((d.desc.mtp.len(), d.mtp.len(), d.mtp_layers), (3, 3, 3));
    for head in &d.desc.mtp {
        assert!(head.input == MtpInput::Joined && head.dspark.is_none() && head.blocks.len() == 2);
        assert!(matches!(&head.blocks[0].body, Body::Mixer(Mixer::Attention(a)) if a.window == Some(129) && a.sinks && a.kv_heads == 8 && a.v_scale == 0.707));
        assert!(matches!(&head.blocks[1].body, Body::Ffn(Ffn::Mlp(_))));
    }
    assert!(d.names().contains("model.mtp.layers.2.eh_proj.weight") && d.names().contains("model.mtp.layers.0.pre_mlp_layernorm.weight"));
    // (the fused matrix, a shard at a time: 16 query heads, then the shard's key heads, then its value heads; a sliding layer's shard holds two of each)
    let cut = |block: usize, role: &str| match &d.blocks[block].iter().find(|(r, _)| r == role).unwrap().1 {
        Source::RowsOf(n, rows) => (n.clone(), rows.clone()),
        other => panic!("{role}: {other:?}"),
    };
    let qkv = |l: usize| format!("model.layers.{l}.self_attn.qkv_proj.weight");
    assert_eq!(cut(0, "q"), (qkv(0), vec![(0, 3072), (3392, 6464), (6784, 9856), (10176, 13248)]));
    assert_eq!(cut(0, "k"), (qkv(0), vec![(3072, 3264), (6464, 6656), (9856, 10048), (13248, 13440)]));
    assert_eq!(cut(0, "v"), (qkv(0), vec![(3264, 3392), (6656, 6784), (10048, 10176), (13440, 13568)]));
    assert_eq!(cut(2, "k"), (qkv(1), vec![(3072, 3456), (6784, 7168), (10496, 10880), (14208, 14592)]));
    assert_eq!(cut(2, "v").1[3], (14592, 14848));
    // every tensor the description reads, at the checkpoint's shape and in the stored format the description says
    let have = header_names(&h);
    let tensors = header_tensors(&h);
    let (mut fp8, mut fp4, mut sinks) = (0, 0, 0);
    let scale_names: BTreeSet<&String> = d.scales.values().collect();
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        match (dtype.as_str(), d.scales.get(&n)) {
            ("F8_E4M3", Some(s)) => {
                assert_eq!((s, d.shapes.get(&n)), (&format!("{n}_scale_inv"), Some(shape)), "{n}");
                fp8 += 1;
            }
            // (an expert's matrix: two 4-bit values a byte along a row, a byte's scale a run of 32)
            ("U8", Some(s)) if n.ends_with(".weight") => {
                let want = &d.shapes[&n];
                assert_eq!((s, shape), (&format!("{n}_scale"), &vec![want[0], want[1] / 2]), "{n}");
                assert_eq!(tensors[s].1, [want[0], want[1] / 32], "{s}");
                fp4 += 1;
            }
            (_, None) if scale_names.contains(&n) => {}
            (_, None) => {
                assert!(dtype == "BF16" || n.ends_with("e_score_correction_bias"), "{n}: {dtype} with no scales named");
                assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
                sinks += n.ends_with("attention_sink_bias") as usize;
            }
            (t, s) => panic!("{n}: {t}, scales {s:?}"),
        }
    }
    // (48 + 3 fused matrices and the three matrices of the dense MLPs of layer 0 and the draft layers; 47 layers of 256 experts of three matrices)
    assert_eq!((fp8, fp4, sinks), (51 + 4 * 3, 47 * 256 * 3, 39 + 3));
    // (a fused matrix's scales start again at every shard: 4 shards of ceil(3,392 / 128) rows of blocks, where the whole matrix's rows are 106 blocks)
    assert_eq!(tensors["model.layers.0.self_attn.qkv_proj.weight_scale_inv"].1, [4 * 27, 32]);
    assert_eq!(d.unread, ["audio_encoder.", "speech_embeddings.", "visual."]);
    assert!(have.iter().any(|n| n.starts_with("visual.")) && !d.names().iter().any(|n| n.starts_with("visual.") || n.starts_with("audio_encoder.")));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// A small config of the MiMo V2 layout with `keys` over it: two layers, the first over the whole context with a dense MLP, the second sliding with
/// experts; queries and keys of 8 and values of 4, the fused matrix in two shards.
fn mimo_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 61,
        "layernorm_epsilon": 1e-6, "hidden_act": "silu", "max_position_embeddings": 4096, "attention_projection_layout": "fused_qkv",
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "v_head_dim": 4, "rope_theta": 10000.0,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 4, "swa_head_dim": 8, "swa_v_head_dim": 4, "swa_rope_theta": 100.0,
        "partial_rotary_factor": 0.5, "hybrid_layer_pattern": [0, 1], "sliding_window_size": 2, "add_swa_attention_sink_bias": true,
        "attention_value_scale": 0.5, "moe_layer_freq": [0, 1], "intermediate_size": 48, "moe_intermediate_size": 16, "n_routed_experts": 6,
        "num_experts_per_tok": 2, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The MiMo V2 builder reads a config as the release's code does: a window of `sliding_window_size` and the query's own position, a sink where a
/// sort's key says, values as wide as the head and not scaled where unsaid, a matrix a product where the layout is "split" or unsaid, no draft heads
/// unless counted, a quantization_config's formats named as scales; and what it does not know is refused by name.
#[test]
fn mimo_v2_reads_its_config_as_the_releases_code_does() {
    use super::describe::Source;
    use super::kinds::{Body, Ffn, Mixer};
    let attn = |d: &super::describe::Described, layer: usize| match &d.desc.blocks[2 * layer].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        _ => panic!(),
    };
    let d = describe(&mimo_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let (a, b) = (attn(&d, 0), attn(&d, 1));
    assert_eq!((a.window, a.sinks, a.kv_heads, a.v_head_dim, a.v_scale), (None, false, 2, 4, 0.5));
    assert_eq!((b.window, b.sinks, b.kv_heads, b.v_head_dim, b.v_scale), (Some(3), true, 4, 4, 0.5));
    assert_eq!((a.rope.as_ref().unwrap().theta, b.rope.as_ref().unwrap().theta, a.rope.as_ref().unwrap().dim), (1e4, 100.0, 4));
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))) && matches!(&d.desc.blocks[3].body, Body::Ffn(Ffn::Moe(m)) if m.experts == 6));
    assert!(d.desc.mtp.is_empty() && d.scales.is_empty() && d.fp8_block.is_none());
    // (two shards of 2 query heads, a key head and a value head on the first layer: 16 + 8 + 4 rows each)
    assert_eq!(d.shapes["model.layers.0.self_attn.qkv_proj.weight"], [56, 32]);
    assert!(matches!(&d.blocks[0].iter().find(|(r, _)| r == "k").unwrap().1, Source::RowsOf(_, rows) if rows[..] == [(16, 24), (44, 52)]));
    assert_eq!(d.shapes["model.layers.1.self_attn.attention_sink_bias"], [4]);
    // (unsaid: the values as wide as the head and not scaled, a matrix a product, no sinks)
    let mut plain = mimo_tiny(serde_json::json!({}));
    for key in ["v_head_dim", "swa_v_head_dim", "attention_value_scale", "attention_projection_layout", "add_swa_attention_sink_bias"] {
        plain.as_object_mut().unwrap().remove(key);
    }
    let p = describe(&plain).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((attn(&p, 1).v_head_dim, attn(&p, 1).v_scale, attn(&p, 1).sinks), (8, 1.0, false));
    assert_eq!(p.shapes["model.layers.1.self_attn.v_proj.weight"], [32, 32]);
    assert!(!p.names().iter().any(|n| n.contains("qkv_proj") || n.contains("attention_sink_bias")));
    // (a draft layer is a head of the sliding sort; a quantization_config names the FP8 matrices' scales and the experts', and leaves out what it lists)
    let quant = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "store_dtype": "mxfp4", "mxfp4_block_size": 32,
        "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj", "model.decoder.self_attn.o_proj"]});
    let q = describe(&mimo_tiny(serde_json::json!({"num_nextn_predict_layers": 1, "quantization_config": quant}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((q.desc.mtp.len(), q.fp8_block), (1, Some(128)));
    assert!(matches!(&q.desc.mtp[0].blocks[0].body, Body::Mixer(Mixer::Attention(a)) if a.window == Some(3) && a.sinks && a.kv_heads == 4));
    let scale = |n: &str| q.scales.get(n).map(String::as_str);
    assert_eq!(scale("model.layers.0.self_attn.qkv_proj.weight"), Some("model.layers.0.self_attn.qkv_proj.weight_scale_inv"));
    assert_eq!(scale("model.layers.1.mlp.experts.5.up_proj.weight"), Some("model.layers.1.mlp.experts.5.up_proj.weight_scale"));
    assert_eq!(scale("model.mtp.layers.0.mlp.down_proj.weight"), Some("model.mtp.layers.0.mlp.down_proj.weight_scale_inv"));
    assert_eq!(scale("model.layers.1.self_attn.o_proj.weight"), Some("model.layers.1.self_attn.o_proj.weight_scale_inv"));
    for left in ["model.layers.0.self_attn.o_proj.weight", "model.mtp.layers.0.self_attn.o_proj.weight", "model.layers.1.mlp.gate.weight", "lm_head.weight"] {
        assert_eq!(scale(left), None, "{left}");
    }
    let quant_with = |key: &str, v: serde_json::Value| {
        let mut q = quant.clone();
        q[key] = v;
        serde_json::json!({"quantization_config": q})
    };
    for (keys, word) in [
        (serde_json::json!({"attention_bias": true}), "attention_bias"),
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act"),
        (serde_json::json!({"hybrid_layer_pattern": [0, 2]}), "hybrid_layer_pattern[1] = 2"),
        (serde_json::json!({"hybrid_layer_pattern": [0]}), "hybrid_layer_pattern has 1 entries for 2 layers"),
        (serde_json::json!({"moe_layer_freq": 1}), "no list moe_layer_freq"),
        (serde_json::json!({"attention_projection_layout": "fused_kv"}), "attention_projection_layout fused_kv"),
        (serde_json::json!({"swa_num_key_value_heads": 1}), "a fused qkv_proj of 2 shards"),
        (serde_json::json!({"swa_num_key_value_heads": 3}), "not a whole number of heads a key head"),
        (serde_json::json!({"swa_head_dim": null}), "no swa_head_dim"),
        (serde_json::json!({"sliding_window_size": null}), "no sliding_window_size"),
        (serde_json::json!({"sliding_window": 5}), "sliding_window = 5"),
        (serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0}}), "rope_parameters.rope_type yarn"),
        (serde_json::json!({"rope_parameters": {"rope_type": "default", "rope_theta": 500.0}}), "rope_parameters.rope_theta = 500.0"),
        (serde_json::json!({"scoring_func": "softmax"}), "scoring_func"),
        (serde_json::json!({"topk_method": "greedy"}), "topk_method"),
        (serde_json::json!({"moe_router_dtype": "float16"}), "moe_router_dtype float16"),
        (serde_json::json!({"n_shared_experts": 1}), "n_shared_experts"),
        (serde_json::json!({"routed_scaling_factor": 2.5}), "routed_scaling_factor = 2.5"),
        (serde_json::json!({"hybrid_block_size": 8}), "hybrid_block_size"),
        (serde_json::json!({"attention_value_scale": 0.0}), "attention_value_scale"),
        (serde_json::json!({"rms_norm_eps": 1e-5}), "config key rms_norm_eps is not understood"),
        (serde_json::json!({"layernorm_epsilon": null}), "no layernorm_epsilon"),
        (quant_with("fmt", "e5m2".into()), "where the description reads fp8 e4m3"),
        (quant_with("weight_block_size", serde_json::Value::Null), "weight_block_size"),
        (quant_with("store_dtype", "nvfp4".into()), "store_dtype"),
        (quant_with("mxfp4_block_size", 16.into()), "mxfp4_block_size"),
        (quant_with("kv_cache_scheme", "static".into()), "config key kv_cache_scheme is not understood"),
    ] {
        let e = describe(&mimo_tiny(keys)).unwrap_err().msg;
        assert!(e.contains(word), "{word}: {e}");
    }
    // (the release writes `sliding_window` as the size; transformers' earlier class means the size and the query's own position by it)
    for w in [2, 3] {
        assert_eq!(attn(&describe(&mimo_tiny(serde_json::json!({"sliding_window": w}))).unwrap(), 1).window, Some(3));
    }
}

/// The MiMo V2 layout on the CPU reference, a random model of each small config (values half as wide as the queries and keys, the fused matrix in
/// two shards). The values' factor is read: at 0.5 the answer is not the one at 1, and it is, to the bit, the one of a model at 1 whose `o_proj` is
/// halved (the product is linear in the values, and a half is exact: the fold the release's loader makes). A sink takes part in the softmax: far
/// below the scores it is no sink, at the scores' size it is another answer. The fused matrix is its shards' rows: a model of a matrix a product,
/// given the rows the description cuts, answers the same to the bit. Two sliding layers of the query's own position and 2 before it do not see a
/// token five back, and a layer over the whole context does.
#[test]
fn mimo_v2_on_the_reference_scales_values_keeps_sinks_and_cuts_the_fused_matrix() {
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let norm = n.contains("norm");
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if norm {
                    1.0 + 0.2 * u
                } else {
                    0.6 * u
                }
            })
            .collect()
    }
    // (`sink`: every sink's value, None a model with no sinks; `o_x`: a factor on every `o_proj`)
    let run = |cfg: &serde_json::Value, sink: Option<f32>, o_x: f32, toks: &[u32]| -> Vec<f32> {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        if sink.is_none() {
            for b in d.desc.blocks.iter_mut() {
                if let super::kinds::Body::Mixer(super::kinds::Mixer::Attention(a)) = &mut b.body {
                    a.sinks = false;
                }
            }
        }
        let fused = describe(&mimo_tiny(serde_json::json!({"hybrid_layer_pattern": cfg["hybrid_layer_pattern"]}))).unwrap();
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            if n.ends_with(".attention_sink_bias") {
                return Some((shape, vec![sink.unwrap_or(0.0); len]));
            }
            // (a split layout's product: its rows of the fused matrix the same layer of the fused layout holds, shard by shard)
            if let Some((at, part)) = n.strip_suffix("_proj.weight").and_then(|x| x.rsplit_once(".self_attn.")).filter(|(_, p)| ["q", "k", "v"].contains(p)) {
                let whole = format!("{at}.self_attn.qkv_proj.weight");
                let rows = fused.shapes[&whole][0];
                let w = draw(&whole, rows * 32);
                // (two shards; a shard's rows are its 2 query heads', then its keys', then its values', the keys twice as wide as the values)
                let rest = rows / 2 - 16;
                let (q, k, v) = (16, 2 * rest / 3, rest / 3);
                let (from, many) = match part {
                    "q" => (0, q),
                    "k" => (q, k),
                    _ => (q + k, v),
                };
                let cut: Vec<f32> = (0..2).flat_map(|i| w[(i * rows / 2 + from) * 32..(i * rows / 2 + from + many) * 32].to_vec()).collect();
                assert_eq!(cut.len(), len, "{n}");
                return Some((shape, cut));
            }
            let x = if n.ends_with(".o_proj.weight") { o_x } else { 1.0 };
            Some((shape, draw(n, len).into_iter().map(|v| v * x).collect()))
        };
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).pop().unwrap()
    };
    let (a, first): ([u32; 6], [u32; 6]) = ([5, 9, 13, 17, 21, 25], [44, 9, 13, 17, 21, 25]);
    let base = mimo_tiny(serde_json::json!({}));
    let row = run(&base, Some(0.0), 1.0, &a);
    assert!(row.len() == 61 && row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != row[0]));
    // the values' factor
    let unscaled = mimo_tiny(serde_json::json!({"attention_value_scale": 1.0}));
    assert_ne!(row, run(&unscaled, Some(0.0), 1.0, &a), "values times 0.5 are another answer than values as they are");
    assert_eq!(row, run(&unscaled, Some(0.0), 0.5, &a), "values times 0.5 are o_proj times 0.5");
    // the sinks (the second layer's)
    assert_eq!(run(&base, Some(-1e9), 1.0, &a), run(&base, None, 1.0, &a), "a sink far below the scores is no sink");
    assert_ne!(row, run(&base, None, 1.0, &a), "a sink at the scores' size takes its share of the softmax");
    // the fused matrix, shard by shard
    assert_eq!(
        row,
        run(&mimo_tiny(serde_json::json!({"attention_projection_layout": "split"})), Some(0.0), 1.0, &a),
        "a matrix a product, of the fused one's rows"
    );
    // the window
    assert_ne!(row, run(&base, Some(0.0), 1.0, &first), "a layer over the whole context sees the first token");
    let windowed = mimo_tiny(serde_json::json!({"hybrid_layer_pattern": [1, 1]}));
    assert_eq!(run(&windowed, Some(0.0), 1.0, &a), run(&windowed, Some(0.0), 1.0, &first), "two layers of three positions see four back");
    assert_ne!(
        run(&windowed, Some(0.0), 1.0, &a),
        run(&mimo_tiny(serde_json::json!({"hybrid_layer_pattern": [1, 1], "sliding_window_size": 5})), Some(0.0), 1.0, &a)
    );
}

/// LFM: the released LFM3-1.7B (its recorded header) describes as 24 layers of a mixer and the gated MLP, each part between two norms: 13 gated short
/// convolutions of 7 taps with no biases, 6 attentions over the whole context and 5 with a window of 256; every attention 16 heads over 4 of 128, its
/// queries and keys normed with a weight, its output gated a head; the full layers' rotary the release's reading of "default" with a partial factor of
/// 0.5 (the whole head paired, the first 32 of the 64 pairs turning, exponents over 128, base 1,000,000), the sliding layers' plain at 10,000. The head
/// is the embedding, the last norm the checkpoint's `embedding_norm`. Every shape the description gives is the checkpoint's, and it is read whole.
#[test]
fn lfm3_describes_its_three_sorts_of_layers() {
    use super::kinds::{Act, Body, Ffn, GateFrom, Mixer, NormWeight, OutGate, Rope, ShortConv};
    let h = fixture("headers/LFM3-1.7B.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_none(), d.desc.hidden, d.desc.vocab), (48, true, true, 2048, 128_000));
    assert_eq!((d.final_norm.as_str(), d.desc.final_norm.eps, d.desc.embed.norm), ("model.embedding_norm.weight", 1e-5, None));
    let (mut conv, mut full, mut sliding) = (Vec::new(), Vec::new(), Vec::new());
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_some() && b.norm_in.eps == 1e-5, "block {i}: a norm before the part and one after");
        match &b.body {
            Body::Mixer(Mixer::ShortConv(c)) => {
                assert_eq!((*c, c.state(2048)), (ShortConv { taps: 7, bias: false }, 6 * 2048), "block {i}");
                conv.push(i / 2);
            }
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.bias, a.sinks), (16, 4, 128, 128, false, false), "block {i}");
                assert_eq!((a.q_norm.unwrap().weight, a.k_norm.unwrap().weight, a.v_norm), (NormWeight::Plain, NormWeight::Plain, None), "block {i}");
                assert_eq!(a.gate, Some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None }), "block {i}");
                assert_eq!(a.scale, 128f32.powf(-0.5), "block {i}");
                let r = a.rope.clone().unwrap();
                match a.window {
                    None => {
                        assert_eq!(r, Rope::proportional(1e6, 128, 0.5), "block {i}");
                        assert_eq!((r.dim, r.freqs, r.freq_dim), (128, 32, 128), "block {i}");
                        full.push(i / 2);
                    }
                    Some(256) => {
                        assert_eq!(r, Rope::plain(1e4, 128), "block {i}");
                        sliding.push(i / 2);
                    }
                    w => panic!("block {i}: a window of {w:?}"),
                }
            }
            Body::Ffn(Ffn::Mlp(m)) => assert!(i % 2 == 1 && m.gated && m.act == Act::Silu && !m.bias, "block {i}"),
            _ => panic!("block {i} is no kind of the layout"),
        }
    }
    assert_eq!((conv.len(), full, sliding), (13, vec![2, 6, 10, 14, 18, 22], vec![4, 8, 12, 16, 20]));
    assert_eq!(conv, [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]);
    // (every tensor read has the checkpoint's shape: the convolution's [2048, 1, 7], its input product's [6144, 2048], a gate's [16, 2048])
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!((d.names().len(), have.len()), (286, 286));
    for r in &table.rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    for (n, s) in [("conv.conv", vec![2048, 1, 7]), ("conv.in_proj", vec![6144, 2048]), ("conv.out_proj", vec![2048, 2048])] {
        assert_eq!(d.shapes.get(&format!("model.layers.0.{n}.weight")), Some(&s), "{n}");
    }
    assert_eq!(d.shapes.get("model.layers.2.self_attn.gate_proj.weight"), Some(&vec![16, 2048]));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// LFM3-VL's release (the recorded header, tests/fixtures/headers/LFM3-VL-2B.json) describes as its text model under the wrapper and its vision tower:
/// the blocks an `lfm3` config of its own gives (24 layers of 2048: 13 gated short convolutions, 6 attentions over the whole context and 5 windowed to
/// 256, the head the embedding), each tensor under `model.language_model.` at the header's shape; the tower a `kinds::TowerDesc` of 14 layers over 1024
/// (8 gated convolutions of 3 x 3 taps, 6 attentions of 16 heads to 8), patches of 16 x 16 pixels two frames deep in blocks of 2 x 2, a projector of
/// 4096 neurons into the text's 2048, the image's rows at their places in the sequence. Every tensor of the release is read, each at the header's
/// shape, and nothing is left by name. With no `vision_config` the text model alone is described and the tower left. A text model of another type is
/// refused, a wrapper's key nobody knows is named, and so are a tower's layer of another sort and a projector of other blocks than the tower's.
#[test]
fn lfm3_vl_describes_its_text_model_under_the_wrapper() {
    use super::kinds::{Body, Mixer};
    let h = fixture("headers/LFM3-VL-2B.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.head.is_none(), d.desc.hidden, d.desc.vocab), (48, true, true, 2048, 128_000));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::ShortConv(c)) if c.taps == 7 && !c.bias)), 13);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(a)) if a.window.is_none())), 6);
    assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(a)) if a.window == Some(256))), 5);
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerMixer};
    assert!(d.desc.vision.is_none() && d.unread.is_empty(), "the tower is one of stages, and nothing is left: {:?}", d.unread);
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1024, Patches { channels: 3, patch: 16, frames: 2, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::LinearRms { eps: 1e-5 })
    );
    let sorts: String = t.layers.iter().map(|l| if matches!(l.mixer, TowerMixer::GatedConv { kernel: 3 }) { 'c' } else { 'a' }).collect();
    assert_eq!(sorts, "ccacacacacacac");
    assert!(t.layers.iter().all(|l| l.inter == 2560 && l.eps == 1e-5));
    assert!(t.layers.iter().any(|l| l.mixer == TowerMixer::Attention { heads: 16, kv_heads: 8, theta: 1e6 }));
    assert_eq!(
        t.projector,
        super::kinds::TowerOut::Mlp(Projector {
            norm_eps: 1e-6,
            hidden: 4096,
            act: Act::Gelu,
            out: 2048,
            bias: true,
            merged_norm: None,
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        })
    );
    assert!(t.tiles.is_none());
    assert_eq!(
        t.splice,
        Splice { image_token: 125_030, place: "<|vision_start|><|image|><|vision_end|>", positions: ImagePositions::Sequence, marks: None, after_norm: false }
    );
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(crate::tower::lower(t, d.vision.as_ref().unwrap()).unwrap().len(), 1 + 5 * 14 + 1);
    // (with no vision_config: the text model alone, the tower and its projector left by name)
    let mut bare = cfg.clone();
    bare.as_object_mut().unwrap().remove("vision_config");
    let b = describe(&bare).unwrap_or_else(|e| panic!("{}", e.msg));
    let left = ["model.vision_tower.", "model.multi_modal_projector."].map(String::from);
    assert!(b.tower.is_none() && b.vision.is_none());
    assert_eq!((b.unread.as_slice(), b.names().len()), (&left[..], 286));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str()), ("model.language_model.embed_tokens.weight", "model.language_model.embedding_norm.weight"));
    // (the text model's own config describes the same blocks: the wrapper changes the names and nothing else)
    let mut alone = cfg["text_config"].clone();
    alone["architectures"] = serde_json::json!(["Lfm3ForCausalLM"]);
    let a = describe(&alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(format!("{:?}", a.desc), format!("{:?}", d.desc));
    assert_eq!(a.embed, "model.embed_tokens.weight");
    let (have, held, named) = (header_names(&h), header_tensors(&h), d.names());
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let parts = |p: &str| have.iter().filter(|n| n.starts_with(p)).count();
    assert_eq!((named.len(), parts("model.vision_tower."), parts("model.multi_modal_projector."), have.len()), (424, 132, 6, 424));
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), named, "a shape for every tensor described");
    for (n, want) in &d.shapes {
        assert_eq!(&held[n].1, want, "{n}");
    }
    let refused = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = cfg.clone();
        edit(&mut c);
        describe(&c).unwrap_err().msg
    };
    assert!(refused(&|c| c["text_config"]["model_type"] = "lfm2".into()).contains("where its text_config is an lfm3 model"));
    assert!(refused(&|c| c["image_grid"] = 3.into()).contains("image_grid"));
    assert!(refused(&|c| c["vision_config"]["layer_types"][0] = "sliding_attention".into()).contains("where a tower's layers are conv or full_attention"));
    assert!(refused(&|c| c["downsample_factor"] = 3.into()).contains("where the tower's blocks are 2 patches a side"));
    text_alone_by(&cfg, "deepstack");
}

/// A small config of the LFM layout: heads of 8 (4 over 2), a convolution of 3 taps, the layers' sorts as given, and `keys` over them.
fn lfm_tiny(sorts: &[&str], keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3", "hidden_size": 32, "num_hidden_layers": sorts.len(), "vocab_size": 61,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "norm_eps": 1e-5, "tie_word_embeddings": true,
        "max_position_embeddings": 4096, "conv_L_cache": 3, "conv_bias": false, "sliding_window": 3, "use_sandwich_norm": true, "layer_types": sorts,
        "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}},
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The LFM builder reads its config as the release's code does: what a config leaves unsaid is the class's (the layers' sorts by their number, the two
/// rotaries, a window of 256, 7 taps, the gate and the second norms on, the head tied); a rotary written "proportional" is the one written "default"
/// with the same partial factor; each switch takes away what it names and its tensors with it; and what the builder does not take is refused in words
/// that name the key and the value.
#[test]
fn lfm3_reads_its_config_as_the_releases_code_does() {
    use super::kinds::{Body, Mixer, Rope};
    let ok = lfm_tiny(&["conv", "full_attention", "sliding_attention"], serde_json::json!({}));
    let base = describe(&ok).unwrap_or_else(|e| panic!("{}", e.msg));
    let attn = |d: &super::describe::Described, b: usize| match &d.desc.blocks[b].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        other => panic!("block {b}: {other:?}"),
    };
    assert_eq!((attn(&base, 2).rope, attn(&base, 4).rope, attn(&base, 4).window), (Some(Rope::proportional(1e6, 8, 0.5)), Some(Rope::plain(1e4, 8)), Some(3)));
    // (a text model's MLX checkpoint carries an empty tower's config, which says nothing; one that says something is refused)
    let with = |v: serde_json::Value| {
        let mut c = ok.clone();
        c["vision_config"] = v;
        describe(&c)
    };
    assert_eq!(with(serde_json::json!({})).unwrap_or_else(|e| panic!("{}", e.msg)).desc.blocks.len(), base.desc.blocks.len());
    assert!(with(serde_json::json!({"hidden_size": 8})).err().unwrap().msg.contains("config key vision_config is not understood"));
    // (the class's own: only the model type and the sizes that keep it small said)
    let bare = serde_json::json!({"model_type": "lfm3", "hidden_size": 32, "num_hidden_layers": 9, "vocab_size": 61, "intermediate_size": 48});
    let d = describe(&bare).unwrap_or_else(|e| panic!("{}", e.msg));
    let sorts: Vec<&str> = (0..9)
        .map(|l| match &d.desc.blocks[2 * l].body {
            Body::Mixer(Mixer::ShortConv(c)) => {
                assert_eq!((c.taps, c.bias), (7, false));
                "conv"
            }
            Body::Mixer(Mixer::Attention(a)) if a.window == Some(256) => "sliding",
            Body::Mixer(Mixer::Attention(a)) if a.window.is_none() => "full",
            other => panic!("layer {l}: {other:?}"),
        })
        .collect();
    assert_eq!(sorts, ["conv", "conv", "full", "conv", "sliding", "conv", "full", "conv", "sliding"]);
    let (f, s) = (attn(&d, 4), attn(&d, 8));
    assert_eq!((f.heads, f.kv_heads, f.head_dim, f.gate.is_some(), d.desc.head.tied, d.desc.final_norm.eps), (16, 4, 2, true, true, 1e-5));
    assert_eq!((f.rope, s.rope), (Some(Rope::proportional(1e6, 2, 0.5)), Some(Rope::plain(1e4, 2))));
    assert!(d.desc.blocks.iter().all(|b| b.norm_out.is_some()));
    // ("proportional" written out is the same description)
    let mut prop = ok.clone();
    prop["rope_parameters"]["full_attention"]["rope_type"] = "proportional".into();
    assert_eq!(describe(&prop).unwrap().desc, base.desc);
    // (the switches: no gate, no second norms, biases on the convolution's parts, an untied head; the older tie key over the newer)
    let off = describe(&lfm_tiny(&["conv", "full_attention"], serde_json::json!({"use_attention_gate": false, "use_sandwich_norm": false}))).unwrap();
    assert!(attn(&off, 2).gate.is_none() && off.desc.blocks.iter().all(|b| b.norm_out.is_none()));
    assert!(!off.names().iter().any(|n| n.contains("gate_proj") || n.contains("post_")), "{:?}", off.names());
    let biased = describe(&lfm_tiny(&["conv"], serde_json::json!({"conv_bias": true, "tie_word_embeddings": false}))).unwrap();
    assert!(matches!(biased.desc.blocks[0].body, Body::Mixer(Mixer::ShortConv(c)) if c.bias && c.taps == 3));
    for n in ["conv.in_proj.bias", "conv.conv.bias", "conv.out_proj.bias"] {
        assert!(biased.shapes.contains_key(&format!("model.layers.0.{n}")), "{n}");
    }
    assert_eq!(biased.head.as_deref(), Some("lm_head.weight"));
    assert!(!describe(&lfm_tiny(&["conv"], serde_json::json!({"tie_embedding": false}))).unwrap().desc.head.tied);
    // (the refusals)
    let refused = |sorts: &[&str], keys: serde_json::Value| describe(&lfm_tiny(sorts, keys)).err().map(|e| e.msg).unwrap_or_default();
    let all = ["conv", "full_attention", "sliding_attention"];
    let e = refused(&["conv", "mamba"], serde_json::json!({}));
    assert!(e.contains("layer_types[1]") && e.contains("mamba") && e.contains("conv, full_attention or sliding_attention"), "{e}");
    let e = refused(&all, serde_json::json!({"layer_types": ["conv"]}));
    assert!(e.contains("layer_types has 1 entries for 3 layers"), "{e}");
    let e = refused(&all, serde_json::json!({"rope_parameters": {"full_attention": {"rope_theta": 1e6}}}));
    assert!(e.contains("rope_parameters has no sliding_attention"), "{e}");
    let e = refused(&all, serde_json::json!({"rope_parameters": {"conv": {"rope_theta": 1e6}}}));
    assert!(e.contains("rope_parameters.conv is not an attention layer type"), "{e}");
    let yarn = serde_json::json!({"rope_type": "yarn", "rope_theta": 1e6, "partial_rotary_factor": 0.5, "factor": 2.0, "original_max_position_embeddings": 64});
    let e = refused(&all, serde_json::json!({"rope_parameters": {"full_attention": yarn, "sliding_attention": {"rope_theta": 1e4}}}));
    assert!(e.contains("rope_parameters.full_attention") && e.contains("rope_type yarn with partial_rotary_factor 0.5"), "{e}");
    let e = refused(
        &all,
        serde_json::json!({"rope_parameters": {"full_attention": {"rope_type": "dynamic", "rope_theta": 1e6, "factor": 2.0}, "sliding_attention": {"rope_theta": 1e4}}}),
    );
    assert!(e.contains("rope_type dynamic is not supported"), "{e}");
    let e = refused(&all, serde_json::json!({"sliding_window": null}));
    assert!(e.contains("sliding_window = null"), "{e}");
    describe(&lfm_tiny(&["conv", "full_attention"], serde_json::json!({"sliding_window": null}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let e = refused(&all, serde_json::json!({"attention_bias": true}));
    assert!(e.contains("attention_bias = true is not supported"), "{e}");
    let e = refused(&all, serde_json::json!({"conv_L_cache": 0}));
    assert!(e.contains("conv_L_cache = 0"), "{e}");
    let e = refused(&all, serde_json::json!({"rms_norm_eps": 1e-6}));
    assert!(e.contains("norm_eps") && e.contains("rms_norm_eps") && e.contains("differ"), "{e}");
    let e = refused(&all, serde_json::json!({"num_key_value_heads": 3}));
    assert!(e.contains("4 query heads to 3 KV heads"), "{e}");
    let e = refused(&all, serde_json::json!({"block_ffn_dim_multiplier": 1.0, "hidden_act": "gelu"}));
    assert!(e.contains("config keys block_ffn_dim_multiplier, hidden_act are not understood"), "{e}");
}

/// The LFM layout on the CPU reference, a random model of each small config (every tensor of the shape its description gives). The convolution is causal
/// and remembers exactly its taps: with two conv layers of 3 taps a row reads 4 tokens back, so the last row of a prompt of seven does not change, to the
/// bit, when the second token does, and changes when the third does; no row changes when a later token does. A prompt at once and the same prompt a token
/// at a time (the convolutions' states and the attentions' caches kept between the calls) are the same bits, in a model of all three sorts of layers.
/// The gate a head changes the answer, the second norms change it, and a convolution of other taps is another answer.
#[test]
fn lfm3_on_the_reference_is_causal_keeps_its_taps_and_steps_as_it_prompts() {
    let load = |cfg: &serde_json::Value| -> RefModel {
        let d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
            let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
            let norm = n.contains("norm");
            let v = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                    if norm {
                        1.0 + 0.2 * u
                    } else {
                        0.6 * u
                    }
                })
                .collect();
            Some((shape, v))
        };
        RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let run = |cfg: &serde_json::Value, toks: &[u32]| load(cfg).forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    let none = serde_json::json!({});
    let a: [u32; 7] = [5, 9, 13, 17, 21, 25, 29];
    let with = |i: usize, t: u32| {
        let mut b = a;
        b[i] = t;
        b
    };
    // (the taps' memory: two conv layers of 3 taps reach 2 + 2 tokens back and no further)
    let convs = lfm_tiny(&["conv", "conv"], none.clone());
    let rows = run(&convs, &a);
    assert_eq!((rows.len(), rows[6].len()), (7, 61));
    assert!(rows.iter().flatten().all(|x| x.is_finite()) && rows[6].iter().any(|&x| x != rows[6][0]), "finite, and not one value");
    assert_eq!(rows[6], run(&convs, &with(1, 44))[6], "five tokens back is past two layers of three taps");
    assert_ne!(rows[6], run(&convs, &with(2, 44))[6], "four tokens back is inside them");
    let one = lfm_tiny(&["conv"], none.clone());
    let r1 = run(&one, &a);
    assert_eq!(r1[6], run(&one, &with(3, 44))[6], "three tokens back is past one layer of three taps");
    assert_ne!(r1[6], run(&one, &with(4, 44))[6]);
    // (other taps, another answer; one tap reads its own token alone)
    assert_ne!(r1[6], run(&lfm_tiny(&["conv"], serde_json::json!({"conv_L_cache": 5})), &a)[6]);
    let single = lfm_tiny(&["conv"], serde_json::json!({"conv_L_cache": 1}));
    assert_eq!(run(&single, &a)[6], run(&single, &with(5, 44))[6]);
    // (causal: a later token changes no earlier row, in a model of all three sorts; and a row over the whole context sees the first token)
    let sorts = ["conv", "full_attention", "conv", "sliding_attention"];
    let mixed = lfm_tiny(&sorts, none.clone());
    let rows = run(&mixed, &a);
    let later = run(&mixed, &with(6, 44));
    assert_eq!(rows[..6], later[..6], "a later token changes no earlier row");
    assert_ne!(rows[6], later[6]);
    assert_ne!(rows[6], run(&mixed, &with(0, 44))[6], "a layer over the whole context sees the first token");
    // (a prompt at once, then two more tokens; and every token alone, in order: the same bits)
    let mut m = load(&mixed);
    let mut by_step = Vec::new();
    for (t, &tok) in a.iter().enumerate() {
        by_step.extend(m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg)));
    }
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&mixed);
    let mut parts = m.forward(&a[..5], 0).unwrap();
    parts.extend(m.forward(&a[5..], 5).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // (the gate a head and the second norms are read, not ignored)
    assert_ne!(rows[6], run(&lfm_tiny(&sorts, serde_json::json!({"use_attention_gate": false})), &a)[6], "the gate changes the answer");
    assert_ne!(rows[6], run(&lfm_tiny(&sorts, serde_json::json!({"use_sandwich_norm": false})), &a)[6], "the second norms change it");
    assert_ne!(rows[6], run(&lfm_tiny(&sorts, serde_json::json!({"conv_bias": true})), &a)[6], "the convolution's biases change it");
}

/// Ling: the released Ling-3.2-air (its recorded header) describes as 42 layers on a plain residual. Its mixers are 35 Kimi delta attentions (32 heads of
/// 128, a convolution of 4 taps a product, the bounded decay at -5, a sigmoid-gated norm) and 7 latent attentions, the last layer of every six (32
/// heads, a latent of 512, 128 + 64 query channels of which the 64 turn in interleaved pairs at 6,000,000, values of 128, a sigmoid gate of one value a
/// head). Its first two feed-forwards are gated MLPs and the other 40 are 512 experts in 8 groups of which 4 are kept, the best 8 divided by their sum
/// and times 2.5, beside a shared MLP; the experts' SwiGLU limit holds the activated gate, 4 on the last seven layers, and the shared MLP's 5 then 7 on
/// the last eight. Its draft layer is a draft head of a latent attention and experts with no limit. Every shape is the checkpoint's, every FP8 tensor
/// of the header has its scales named and no other has, and the checkpoint is read whole, with the vision tower and its projector.
#[test]
fn ling_3_2_air_describes_its_two_mixers_its_experts_and_its_draft_head() {
    use super::kinds::{Act, Body, Clamp, Decay, Ffn, GateFrom, LinearKind, Mixer, MtpInput, OutGate, Rope, RopeStyle, RouterScore};
    let h = fixture("headers/Ling-3.2-air.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.final_norm.eps, d.desc.embed.scale, d.fp8_block), (84, false, 1e-6, 1.0, Some(128)));
    assert_eq!((d.desc.hidden, d.desc.vocab, d.convention), (2560, 157184, "Ling"));
    // (beside the tower the rotary says the images' sections: the first 24 angles the row's and the column's in turn, the last 8 the temporal one's)
    let rope = Rope { style: RopeStyle::Interleaved, mrope: Some([8, 12, 12]), alternate: true, ..Rope::plain(6e6, 64) };
    assert_eq!(d.desc.rope, Some(rope.clone()));
    assert_eq!([0, 1, 22, 23, 24, 31].map(|i| rope.mrope_axis(i)), [1, 2, 1, 2, 0, 0]);
    let gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None });
    let (mut delta, mut latent, mut dense, mut sparse) = (0, 0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        assert!(b.norm_out.is_none() && b.residual == super::kinds::Residual::Add, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Linear(x)) => {
                assert!(l % 6 != 5, "layer {l}");
                assert_eq!((x.kind, x.k_heads, x.v_heads, x.k_dim, x.v_dim, x.conv), (LinearKind::KimiDelta, 32, 32, 128, 128, 4), "layer {l}");
                assert_eq!((x.decay, x.gate_act, x.norm_eps), (Decay::Bounded(-5.0), Act::Sigmoid, 1e-6), "layer {l}");
                delta += 1;
            }
            Body::Mixer(Mixer::Mla(x)) => {
                assert!(l % 6 == 5, "layer {l}");
                assert_eq!((x.heads, x.q_lora, x.kv_lora, x.nope, x.rope_dim, x.v_dim), (32, None, 512, 128, 64, 128), "layer {l}");
                assert_eq!((x.rope.as_ref(), x.gate, x.scale, x.kv_norm.eps), (Some(&rope), gate, 192f32.powf(-0.5), 1e-6), "layer {l}");
                assert!(x.indexer.is_none(), "layer {l}");
                latent += 1;
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(l < 2 && m.gated && !m.bias && m.act == Act::Silu && m.clamp.is_none(), "layer {l}");
                dense += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.groups, r.renorm, r.bias, r.scale), (512, 8, Some((8, 4)), true, true, 2.5), "layer {l}");
                assert!(r.score == RouterScore::Sigmoid && !r.hash && m.latent.is_none() && !m.shared_gate, "layer {l}");
                // (the limits a layer, as the config's two lists say them)
                let limit = |key: &str| cfg["text_config"][key][l].as_f64().filter(|x| *x != 0.0).map(|x| Clamp::Activated(x as f32));
                assert_eq!(
                    (m.expert.clamp, m.shared.unwrap().clamp),
                    (limit("expert_swiglu_limit_list"), limit("share_expert_swiglu_limit_list")),
                    "layer {l}"
                );
                assert_eq!(m.expert.clamp, (l >= 35).then_some(Clamp::Activated(4.0)), "layer {l}");
                assert_eq!(m.shared.unwrap().clamp, (l >= 34).then_some(Clamp::Activated(if l >= 40 { 7.0 } else { 5.0 })), "layer {l}");
                sparse += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((delta, latent, dense, sparse), (35, 7, 2, 40));
    // (the draft layer: one head of the joined form, a latent attention with its gate a head and the experts, past the limit lists)
    assert_eq!((d.desc.mtp.len(), d.mtp.len(), d.mtp_layers), (1, 1, 1));
    let head = &d.desc.mtp[0];
    assert!(head.input == MtpInput::Joined && head.dspark.is_none() && head.blocks.len() == 2);
    assert!(matches!(&head.blocks[0].body, Body::Mixer(Mixer::Mla(x)) if x.gate == gate && x.heads == 32));
    assert!(matches!(&head.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.expert.clamp.is_none() && m.shared.unwrap().clamp.is_none() && m.experts == 512));
    for n in ["model.layers.42.eh_proj.weight", "model.layers.42.final_layernorm.weight", "model.layers.42.attention.g_proj.weight"] {
        assert!(d.names().contains(n), "{n}");
    }
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("model.word_embeddings.weight", "model.norm.weight", Some("lm_head.weight")));
    // every tensor the description reads, at the checkpoint's shape and in the stored format the description says
    let have = header_names(&h);
    let tensors = header_tensors(&h);
    let scale_names: BTreeSet<&String> = d.scales.values().collect();
    let (mut fp8, mut plain) = (0, 0);
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        match (dtype.as_str(), d.scales.get(&n)) {
            // (an FP8 matrix: its scales a block of 128 x 128, the last row and column of blocks what is left)
            ("F8_E4M3", Some(s)) => {
                assert_eq!((s, d.shapes.get(&n)), (&format!("{n}_scale_inv"), Some(shape)), "{n}");
                assert_eq!(tensors[s].1, [shape[0].div_ceil(128), shape[1].div_ceil(128)], "{s}");
                fp8 += 1;
            }
            (_, None) if scale_names.contains(&n) => {}
            (_, None) => {
                // (not FP8: the bf16 tensors, and the fp32 ones the release keeps so: the choice biases, A_log, dt_bias)
                let fp32 = n.ends_with("expert_bias") || n.ends_with("A_log") || n.ends_with("dt_bias");
                assert_eq!(dtype, if fp32 { "F32" } else { "BF16" }, "{n}: with no scales named");
                assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
                plain += 1;
            }
            (t, s) => panic!("{n}: {t}, scales {s:?}"),
        }
    }
    // (35 delta attentions of six FP8 products and 7 latent attentions of four, the draft layer's of five with its gate; two dense MLPs and 41 shared
    // ones of three matrices; 41 layers of 512 experts of three)
    assert_eq!(fp8, 35 * 6 + 7 * 4 + 5 + 2 * 3 + 41 * 3 + 41 * 512 * 3);
    assert_eq!(d.names().len(), 2 * fp8 + plain);
    // (as released, bf16: the model's latent attentions' gates and every delta attention's beta, the routers, a draft head's joined product)
    for n in
        ["model.layers.5.attention.g_proj.weight", "model.layers.0.attention.b_proj.weight", "model.layers.2.mlp.gate.weight", "model.layers.42.eh_proj.weight"]
    {
        assert!(!d.scales.contains_key(n) && tensors[n].0 == "BF16", "{n}");
    }
    assert_eq!(tensors["model.layers.42.attention.g_proj.weight"].0, "F8_E4M3");
    assert_eq!(d.shapes["model.layers.5.attention.g_proj.weight"], [32, 2560]);
    assert_eq!(d.shapes["model.layers.0.attention.k_conv1d.weight"], [4096, 1, 4]);
    // (the tower: the Qwen-VL one, its merger a LayerNorm and the projector's two products, the text's width between them; an image's positions about its own)
    let v = d.desc.vision.as_ref().expect("its tower");
    assert_eq!((v.blocks, v.hidden, v.heads, v.inter, v.act, v.patch, v.frames, v.merge, v.table), (27, 1152, 16, 4304, Act::GeluTanh, 16, 2, 2, 48));
    assert_eq!((v.mid, v.out, v.centred, v.image_token, v.sets()), (2560, 2560, true, 157_157, 1));
    let own = d.vision.as_ref().unwrap();
    assert_eq!((own.tensor(None, "merge_up").unwrap(), own.tensor(None, "merge_down_bias").unwrap()), ("linear_proj.0.weight", "linear_proj.2.bias"));
    assert_eq!((d.shapes["linear_proj.0.weight"].as_slice(), d.shapes["linear_proj.2.weight"].as_slice()), (&[2560, 4608][..], &[2560, 2560][..]));
    assert!(crate::vision::Tower::takes(v).is_ok() && d.unread.is_empty(), "{:?}", d.unread);
    assert_eq!(d.names().iter().filter(|n| n.starts_with("model.visual.") || n.starts_with("linear_proj.")).count(), 27 * 12 + 9);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (a conversion of the text model alone, no tower among its tensors: the text model as it was described before the tower was read, its rotary plain)
    let text: BTreeSet<String> = have.iter().filter(|n| !n.starts_with("model.visual.") && !n.starts_with("linear_proj.")).cloned().collect();
    let t = super::describe::describe_held(&cfg, &text).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(t.desc.vision.is_none() && t.vision.is_none());
    assert_eq!(
        (t.desc.rope.clone(), t.unread.clone()),
        (Some(Rope { mrope: None, alternate: false, ..rope.clone() }), vec!["model.visual.".to_string(), "linear_proj.".to_string()])
    );
    // (a tower whose merger has products of its own, or a config that says no sections: refused by name)
    let refused = |f: &dyn Fn(&mut serde_json::Value), why: &str| {
        let mut c = cfg.clone();
        f(&mut c);
        let e = describe(&c).err().unwrap_or_else(|| panic!("not refused: {why}")).msg;
        assert!(e.contains(why), "{why}: {e}");
    };
    refused(&|c| c["vision_config"]["disable_merger_proj"] = false.into(), "disable_merger_proj is not true");
    refused(&|c| drop(c["text_config"].as_object_mut().unwrap().remove("mrope_section")), "no mrope_section");
    // (its layers have a loader of the dynamic route, the latent attention's with plain residuals, and lower whole: each of the 35 delta layers' two
    // states a sequence (4,096 channels of q, k and v each, their last three inputs in bf16; 32 heads of 128 x 128 in fp32), a ring of latents for each of
    // the 7 latent layers, 40 blocks of experts; every matrix and small tensor the operations index is one of the description's)
    assert!(crate::dynamic::split::loader(&d).is_ok());
    let low = crate::dynamic::split::lowered_described(&d, 42, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(low.states, [3 * 3 * 4096 * 2, 32 * 128 * 128 * 4].repeat(35));
    assert_eq!((low.rings.len(), low.rings[0].d, low.ropes.len()), (7, 512 + 64, 1));
    assert_eq!(low.layers.iter().flatten().filter(|o| matches!(o, crate::dynamic::Op::Moe(_))).count(), 40);
    let names = d.names();
    assert!(low.mats.iter().flat_map(|it| &it.members).chain(low.small.iter()).flat_map(|s| s.split('|')).all(|n| names.contains(n)));
}

/// Ling-3.2-air after its repository gained the wrapper's YaRN extension on 2026-12-07 (its second recorded header, beside the first): `rope_scaling` (yarn,
/// a factor of 4 over the text model's 262,144 positions, its base) and a `max_position_embeddings` of 1,048,576, both at the top level of the wrapper, and
/// nothing else changed (the same files). The release was refused ("rope_scaling not understood") from then on. The text model reads neither (its rotary is
/// made from the text config, whose own `rope_scaling` is null), so the description is the first header's, block for block, with the plain rotary; any other
/// `rope_scaling` at the wrapper is refused by name, and so is the text model's own.
#[test]
fn ling_3_2_air_with_the_wrappers_yarn_describes_as_before() {
    let config = |name: &str| -> serde_json::Value { serde_json::from_str(fixture(name)["config"].as_str().unwrap()).unwrap() };
    let (was, now) = (config("headers/Ling-3.2-air.json"), config("headers/Ling-3.2-air-yarn.json"));
    // (the second header is what it says: the wrapper's two keys, and the text model's as they were)
    assert!(was.get("rope_scaling").is_none() && was.get("max_position_embeddings").is_none());
    assert_eq!(
        (now["rope_scaling"]["rope_type"].as_str(), now["rope_scaling"]["factor"].as_f64(), now["max_position_embeddings"].as_u64()),
        (Some("yarn"), Some(4.0), Some(1_048_576))
    );
    assert_eq!(now["text_config"], was["text_config"]);
    assert_eq!(now["text_config"]["max_position_embeddings"].as_u64(), Some(262_144));
    let first = describe(&was).unwrap_or_else(|e| panic!("{}", e.msg));
    let second = describe(&now).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(second.desc.blocks == first.desc.blocks && second.desc.rope == first.desc.rope && second.desc.mtp == first.desc.mtp);
    assert_eq!((second.names(), &second.shapes, &second.scales), (first.names(), &first.shapes, &first.scales));
    assert_eq!(second.desc.rope.as_ref().map(|r| r.style), Some(super::kinds::RopeStyle::Interleaved));
    // (the first release's own config has no such key, an explicit null is none, and the legacy `type` for `rope_type` is the same form)
    let edited = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = now.clone();
        f(&mut c);
        describe(&c)
    };
    assert!(edited(&|c| c["rope_scaling"] = serde_json::Value::Null).is_ok());
    assert!(edited(&|c| drop(c.as_object_mut().unwrap().remove("rope_scaling"))).is_ok());
    assert!(edited(&|c| {
        let m = c["rope_scaling"].as_object_mut().unwrap();
        let t = m.remove("rope_type").unwrap();
        m.insert("type".into(), t);
    })
    .is_ok());
    // (any other form is refused by name, each for its own reason)
    let refused = |f: &dyn Fn(&mut serde_json::Value), why: &str| {
        let e = edited(f).err().unwrap_or_else(|| panic!("not refused: {why}")).msg;
        assert!(e.contains("rope_scaling") && e.contains(why), "{why}: {e}");
    };
    refused(&|c| c["rope_scaling"]["rope_type"] = "linear".into(), "only yarn");
    refused(&|c| c["rope_scaling"]["rope_type"] = "dynamic".into(), "only yarn");
    refused(&|c| c["rope_scaling"]["factor"] = 1.0.into(), "its factor");
    refused(&|c| drop(c["rope_scaling"].as_object_mut().unwrap().remove("factor")), "its factor");
    refused(&|c| c["rope_scaling"]["original_max_position_embeddings"] = 131_072.into(), "original_max_position_embeddings is not the text model's 262144");
    refused(&|c| drop(c["rope_scaling"].as_object_mut().unwrap().remove("original_max_position_embeddings")), "no original_max_position_embeddings");
    refused(&|c| c["rope_scaling"]["rope_theta"] = 600_000.into(), "its rope_theta");
    refused(&|c| c["max_position_embeddings"] = 524_288.into(), "the wrapper's max_position_embeddings");
    refused(&|c| c["rope_scaling"]["mscale_all_dim"] = 1.0.into(), "its key mscale_all_dim");
    refused(&|c| c["rope_scaling"] = "yarn".into(), "not an object");
    // (the text model's own is not set aside: the release's rotary would read it, and this description does not apply it)
    let own = edited(&|c| c["text_config"]["rope_scaling"] = c["rope_scaling"].clone()).err().unwrap().msg;
    assert!(own.contains("rope_scaling"), "{own}");
}

/// Ling-3.0-tiny as released (its recorded header): its config writes eight keys that no code reads, the release's own, vLLM's, SGLang's and llama.cpp's
/// included, each off as released (nGPT, a norm after the up product, a norm on the values, the router's input scaled, the delta attention in a low rank
/// or with key heads of its own count, a draft layer of delta attention) and the query's width, which the release's class makes of its two parts.
/// Read so, it is the Ling layout the builder has: 24 layers of 1,536, in groups of 4 (18 Kimi delta attentions and 6 latent attentions of 16 heads with
/// a query latent of 256), the first feed-forward a dense MLP and the other 23 of 128 experts, every tensor read. Each key at another value is refused by
/// name.
#[test]
fn ling_3_0_tiny_describes_its_switched_off_keys_read() {
    use super::kinds::{Body, Ffn, Mixer};
    let h = fixture("headers/Ling-3.0-tiny.json");
    let c = release_config("Ling-3.0-tiny");
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
    let (delta, latent) = (count(&|b| matches!(b, Body::Mixer(Mixer::Linear(_)))), count(&|b| matches!(b, Body::Mixer(Mixer::Mla(_)))));
    let (dense, moe) = (count(&|b| matches!(b, Body::Ffn(Ffn::Mlp(_)))), count(&|b| matches!(b, Body::Ffn(Ffn::Moe(_)))));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, delta, latent, dense, moe), (48, 1536, 18, 6, 1, 23));
    let Some(Body::Mixer(Mixer::Mla(m))) = d.desc.blocks.iter().map(|b| &b.body).find(|b| matches!(b, Body::Mixer(Mixer::Mla(_)))) else { panic!() };
    assert_eq!((m.heads, m.q_lora, m.kv_lora, m.nope, m.rope_dim, m.v_dim), (16, Some(256), 512, 128, 64, 128));
    let have = header_names(&h);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.names().len(), have.len()), (9283, 9283));
    for (key, v) in [
        ("use_nGPT", serde_json::json!(true)),
        ("up_proj_norm", serde_json::json!(true)),
        ("value_norm", serde_json::json!(true)),
        ("scale_router_input", serde_json::json!(true)),
        ("use_kda_lora", serde_json::json!(true)),
        ("mtp_use_kda", serde_json::json!(true)),
        ("num_kv_heads_for_linear_attn", serde_json::json!(4)),
    ] {
        let mut keys = serde_json::Map::new();
        keys.insert(key.into(), v.clone());
        refused_in(&config_with(&c, serde_json::Value::Object(keys)), &format!("{key} = {v} is not supported"));
    }
    refused_in(&config_with(&c, serde_json::json!({"qk_head_dim": 128})), "qk_head_dim = 128 beside qk_nope_head_dim + qk_rope_head_dim = 192");
    // (absent, each is the layout's: the earlier releases write none of them)
    let none = config_with(
        &c,
        serde_json::json!({"use_nGPT": null, "up_proj_norm": null, "value_norm": null, "scale_router_input": null, "use_kda_lora": null,
            "mtp_use_kda": null, "num_kv_heads_for_linear_attn": null, "qk_head_dim": null}),
    );
    assert_eq!(described_text(&none), described_text(&c));
}

/// A small config of the Ling layout in its wrapper, with no tower, and `keys` over its text config: five layers in groups of two (layers 1 and 3 latent attentions,
/// and layer 4, past the last whole group), the first layer's feed-forward dense and the others 8 experts in 2 groups; a limit on the activated gate
/// on the last two layers.
fn ling_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut text = serde_json::json!({
        "model_type": "bailing_hybrid", "hidden_size": 32, "num_hidden_layers": 5, "vocab_size": 61, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "short_conv_kernel_size": 3, "layer_group_size": 2,
        "no_kda_lora": true, "kda_safe_gate": true, "kda_lower_bound": -5.0,
        "q_lora_rank": null, "kv_lora_rank": 12, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 6, "rope_theta": 6000000,
        "mrope_section": [0, 1, 1], "partial_rotary_factor": 0.5, "use_mla_nope": false, "gated_attention_proj_granularity_type": "head_wise",
    });
    // (the feed-forward's keys, and the earlier attention's that the layout does not read)
    let ffn = serde_json::json!({
        "intermediate_size": 48, "first_k_dense_replace": 1, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
        "moe_shared_expert_intermediate_size": 16, "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        "score_function": "sigmoid", "router_dtype": "fp32", "moe_router_enable_expert_bias": true,
        "expert_swiglu_limit_list": [0, 0, 0, 0.05, 0.05], "share_expert_swiglu_limit_list": [0, 0, 0, 0.02, 0.04],
        "use_qk_norm": true, "group_norm_size": 1, "linear_silu": true, "rotary_dim": 64,
    });
    for more in [ffn, keys] {
        text.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    }
    serde_json::json!({
        "architectures": ["BailingMoeV3VLForConditionalGeneration"], "model_type": "bailing_moe_v3_vl", "tie_word_embeddings": false, "norm_query_embeds": false,
        "image_token_id": 60, "vision_config": null, "text_config": text,
    })
}

/// The Ling builder reads a config as the release's code does: the latent attentions the last layer of each group and every layer past the last whole
/// group; a gate a head or a channel; the queries one product or a low rank; the bounded decay or the softplus one; a limit a layer where its list has
/// one that is not 0; draft layers as heads past the lists; a quantization_config's FP8 matrices named with their scales. A key whose default the
/// release's code and transformers' give differently is asked for, and what the builder does not know is refused by name.
#[test]
fn ling_reads_its_config_as_the_releases_code_does() {
    use super::describe::Source;
    use super::kinds::{Body, Clamp, Decay, Ffn, GateFrom, Mixer};
    let ok = |keys: serde_json::Value| describe(&ling_tiny(keys)).unwrap_or_else(|e| panic!("{}", e.msg));
    let d = ok(serde_json::json!({}));
    let sorts: Vec<bool> = d.desc.blocks.iter().step_by(2).map(|b| matches!(b.body, Body::Mixer(Mixer::Mla(_)))).collect();
    assert_eq!(sorts, [false, true, false, true, true], "the last of each group of two, and the layer past the last whole group");
    assert!(matches!(&d.desc.blocks[0].body, Body::Mixer(Mixer::Linear(x)) if x.decay == Decay::Bounded(-5.0) && (x.k_heads, x.k_dim, x.conv) == (2, 8, 3)));
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.clamp.is_none()));
    let moe = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l + 1].body {
        Body::Ffn(Ffn::Moe(m)) => m.clone(),
        b => panic!("layer {l}: {b:?}"),
    };
    assert_eq!(
        (moe(&d, 2).expert.clamp, moe(&d, 3).expert.clamp, moe(&d, 4).shared.unwrap().clamp),
        (None, Some(Clamp::Activated(0.05)), Some(Clamp::Activated(0.04)))
    );
    assert_eq!((moe(&d, 1).router.groups, moe(&d, 1).router.renorm, moe(&d, 1).router.scale), (Some((2, 1)), true, 2.5));
    assert_eq!(d.shapes["model.layers.1.attention.g_proj.weight"], [2, 32]);
    assert_eq!(d.shapes["model.layers.0.attention.g_proj.weight"], [16, 32]);
    assert_eq!(d.shapes["model.layers.1.attention.q_proj.weight"], [24, 32]);
    assert!(d.desc.mtp.is_empty() && d.scales.is_empty() && d.fp8_block.is_none() && d.desc.rope.as_ref().unwrap().mrope.is_none());
    assert!(
        matches!(&d.blocks[0].iter().find(|(r, _)| r == "conv").unwrap().1, Source::Rows(v) if v.len() == 3 && v[1] == "model.layers.0.attention.k_conv1d.weight")
    );
    // (the text model alone, with no wrapper: the same description)
    let alone = describe(&ling_tiny(serde_json::json!({}))["text_config"]).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((format!("{:?}", alone.desc), alone.names()), (format!("{:?}", d.desc), d.names()));
    // (a gate a channel; the queries in a low rank; the softplus decay; one expert a token is not divided by itself; whole groups alone)
    let wide = ok(serde_json::json!({"gated_attention_proj_granularity_type": "element_wise"}));
    assert!(matches!(&wide.desc.blocks[2].body, Body::Mixer(Mixer::Mla(x)) if x.gate.unwrap().from == GateFrom::Own));
    assert_eq!(wide.shapes["model.layers.1.attention.g_proj.weight"], [12, 32]);
    let low = ok(serde_json::json!({"q_lora_rank": 10}));
    assert!(matches!(&low.desc.blocks[2].body, Body::Mixer(Mixer::Mla(x)) if x.q_lora == Some(10)));
    assert_eq!(
        (low.shapes["model.layers.1.attention.q_b_proj.weight"].clone(), low.shapes["model.layers.1.attention.q_a_layernorm.weight"].clone()),
        (vec![24, 10], vec![10])
    );
    assert!(!low.names().contains("model.layers.1.attention.q_proj.weight") && !d.names().iter().any(|n| n.contains("q_a_proj")));
    assert!(matches!(&ok(serde_json::json!({"kda_safe_gate": false})).desc.blocks[0].body, Body::Mixer(Mixer::Linear(x)) if x.decay == Decay::Softplus));
    assert!(!moe(&ok(serde_json::json!({"num_experts_per_tok": 1})), 1).router.renorm);
    assert_eq!(
        ok(serde_json::json!({"num_hidden_layers": 4})).desc.blocks.iter().step_by(2).filter(|b| matches!(b.body, Body::Mixer(Mixer::Mla(_)))).count(),
        2
    );
    // (lists shorter than the layers, and nulls: no limit there; a draft layer is a head past the lists, a latent attention and the experts)
    let short = ok(serde_json::json!({"expert_swiglu_limit_list": [null, 3], "share_expert_swiglu_limit_list": null, "num_nextn_predict_layers": 2}));
    assert_eq!((moe(&short, 1).expert.clamp, moe(&short, 2).expert.clamp, moe(&short, 4).shared.unwrap().clamp), (Some(Clamp::Activated(3.0)), None, None));
    assert_eq!((short.desc.mtp.len(), short.mtp.len(), short.mtp_layers), (2, 2, 2));
    assert!(
        matches!(&short.desc.mtp[1].blocks[0].body, Body::Mixer(Mixer::Mla(_)))
            && matches!(&short.desc.mtp[1].blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.expert.clamp.is_none())
    );
    assert!(short.names().contains("model.layers.6.final_layernorm.weight") && short.shapes["model.layers.5.eh_proj.weight"] == [32, 64]);
    // (a quantization_config names the FP8 products' scales and leaves out what it lists; the convolutions, the routers' biases and a head's own roles have none)
    let quant = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic",
        "modules_to_not_convert": ["model.visual", "lm_head", "model.word_embeddings", "model.layers.0.attention.b_proj", "model.layers.1.attention.g_proj",
            "model.layers.1.mlp.gate"]});
    let mut q = ling_tiny(serde_json::json!({"num_nextn_predict_layers": 1}));
    q["quantization_config"] = quant.clone();
    let q = describe(&q).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(q.fp8_block, Some(128));
    for held in [
        "model.layers.0.attention.f_proj.weight",
        "model.layers.0.attention.g_proj.weight",
        "model.layers.2.attention.b_proj.weight",
        "model.layers.1.attention.dense.weight",
        "model.layers.3.attention.g_proj.weight",
        "model.layers.5.attention.g_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.4.mlp.experts.7.down_proj.weight",
    ] {
        assert_eq!(q.scales.get(held), Some(&format!("{held}_scale_inv")), "{held}");
    }
    for left in [
        "model.layers.0.attention.b_proj.weight",
        "model.layers.1.attention.g_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.2.mlp.gate.weight",
        "model.layers.0.attention.q_conv1d.weight",
        "model.layers.0.attention.o_norm.weight",
        "model.layers.5.eh_proj.weight",
        "model.word_embeddings.weight",
        "lm_head.weight",
    ] {
        assert!(q.names().contains(left) && !q.scales.contains_key(left), "{left}");
    }
    let refused = |c: serde_json::Value| describe(&c).err().map(|e| e.msg).unwrap_or_default();
    for (keys, word) in [
        (serde_json::json!({"layer_group_size": null}), "no layer_group_size"),
        (serde_json::json!({"layer_group_size": 0}), "layer_group_size = 0"),
        (serde_json::json!({"first_k_dense_replace": null}), "no first_k_dense_replace"),
        (serde_json::json!({"routed_scaling_factor": null}), "no routed_scaling_factor"),
        (serde_json::json!({"rope_theta": null}), "no rope_theta"),
        (serde_json::json!({"kda_safe_gate": null}), "no kda_safe_gate"),
        (serde_json::json!({"kda_lower_bound": null}), "kda_lower_bound = None"),
        (serde_json::json!({"kda_lower_bound": 5.0}), "kda_lower_bound = Some(5.0)"),
        (serde_json::json!({"gated_attention_proj_granularity_type": null}), "no gated_attention_proj_granularity_type"),
        (serde_json::json!({"gated_attention_proj_granularity_type": "group_wise"}), "gated_attention_proj_granularity_type group_wise"),
        (serde_json::json!({"no_kda_lora": false}), "no_kda_lora is not true"),
        (serde_json::json!({"no_kda_lora": null}), "no_kda_lora is not true"),
        (serde_json::json!({"use_mla_nope": true}), "use_mla_nope"),
        (serde_json::json!({"rope_interleave": false}), "rope_interleave"),
        (serde_json::json!({"rope_scaling": {"type": "yarn", "factor": 4.0}}), "rope_scaling"),
        (serde_json::json!({"num_key_value_heads": 1}), "num_key_value_heads"),
        (serde_json::json!({"qk_rope_head_dim": 3}), "qk_rope_head_dim = 3"),
        (serde_json::json!({"mrope_section": [1, 1, 1]}), "mrope_section = [1,1,1]"),
        (serde_json::json!({"mrope_section": [0, 2, 0]}), "mrope_section"),
        (serde_json::json!({"router_dtype": "bf16"}), "router_dtype"),
        (serde_json::json!({"score_function": "softmax"}), "score_function"),
        (serde_json::json!({"moe_router_enable_expert_bias": false}), "moe_router_enable_expert_bias"),
        (serde_json::json!({"norm_topk_prob": false}), "norm_topk_prob"),
        (serde_json::json!({"n_group": 3}), "n_group = 3"),
        (serde_json::json!({"topk_group": 3}), "topk_group = 3"),
        (serde_json::json!({"num_shared_experts": 0}), "num_shared_experts = 0"),
        (serde_json::json!({"expert_swiglu_limit_list": [0, -1]}), "expert_swiglu_limit_list[1] = -1"),
        (serde_json::json!({"share_expert_swiglu_limit_list": 5}), "share_expert_swiglu_limit_list = 5"),
        (serde_json::json!({"use_bias": true}), "use_bias"),
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act"),
        (serde_json::json!({"use_nGPT": true}), "use_nGPT = true is not supported (only false)"),
        (serde_json::json!({"zz_new": false, "zz_newer": 1}), "config keys zz_new, zz_newer are not understood"),
        (serde_json::json!({"layer_types": ["full_attention"]}), "config key layer_types is not understood"),
    ] {
        let e = refused(ling_tiny(keys));
        assert!(e.contains(word), "{word}: {e}");
    }
    // (the wrapper's own keys; a quantization of another format)
    for (key, v, word) in [
        ("norm_query_embeds", serde_json::json!(true), "norm_query_embeds = true"),
        ("audio_config", serde_json::json!({}), "config key audio_config is not understood"),
        ("quantization_config", serde_json::json!({"quant_method": "fp8", "fmt": "e4m3"}), "weight_block_size"),
        ("quantization_config", serde_json::json!({"quant_method": "awq", "weight_block_size": [128, 128]}), "quantization awq"),
    ] {
        let mut c = ling_tiny(serde_json::json!({}));
        c[key] = v;
        let e = refused(c);
        assert!(e.contains(word), "{word}: {e}");
    }
    // (no delta attention, no key of it asked: groups of one are latent attentions throughout)
    let all = ok(serde_json::json!({"layer_group_size": 1, "kda_safe_gate": null, "no_kda_lora": null}));
    assert!(all.desc.blocks.iter().step_by(2).all(|b| matches!(b.body, Body::Mixer(Mixer::Mla(_)))));
}

/// The Ling layout on the CPU reference, a random model of each small config (every tensor of the shape its description gives). A prompt at once and
/// the same prompt a token at a time (the delta attentions' states and convolutions and the latent attentions' caches kept between the calls) are the
/// same bits, and a later token changes no earlier row. The gate a head is read: with every `g_proj` of the latent attentions at zero each head's gate
/// is a half, and the answer is, to the bit, the one of the model with no gate whose `dense` is halved. The limits are read, and on the activated gate:
/// a limit that bites is another answer than none, a limit far above the activations is none, to the bit, and the same limit held on the gate before
/// its activation (another family's form) is another answer. The decay's two forms differ.
#[test]
fn ling_on_the_reference_steps_as_it_prompts_gates_a_head_and_limits_the_activated_gate() {
    use super::kinds::{Body, Clamp, Ffn, Mixer};
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let norm = n.contains("norm");
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if norm {
                    1.0 + 0.2 * u
                } else {
                    0.6 * u
                }
            })
            .collect()
    }
    // (`edit`: a change to the description before it is loaded; `gate`: a value for every latent attention's `g_proj`, None as drawn; `dense_x`: a
    // factor on every latent attention's output product)
    let load = |cfg: &serde_json::Value, edit: &dyn Fn(&mut super::kinds::ModelDesc), gate: Option<f32>, dense_x: f32| -> RefModel {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d.desc);
        let latent: BTreeSet<String> = d
            .desc
            .blocks
            .iter()
            .zip(&d.blocks)
            .filter(|(b, _)| matches!(b.body, Body::Mixer(Mixer::Mla(_))))
            .flat_map(|(_, r)| r.iter().filter(|(role, _)| role == "g").flat_map(|(_, s)| s.names()))
            .collect();
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            let v = match gate {
                Some(g) if latent.contains(n) => vec![g; len],
                _ => draw(n, len),
            };
            let x = if n.ends_with(".attention.dense.weight") { dense_x } else { 1.0 };
            Some((shape, v.into_iter().map(|v| v * x).collect()))
        };
        RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let same = |_: &mut super::kinds::ModelDesc| {};
    let run = |cfg: &serde_json::Value, toks: &[u32]| load(cfg, &same, None, 1.0).forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    let a: [u32; 7] = [5, 9, 13, 17, 21, 25, 29];
    let base = ling_tiny(serde_json::json!({}));
    let rows = run(&base, &a);
    assert_eq!((rows.len(), rows[6].len()), (7, 61));
    assert!(rows.iter().flatten().all(|x| x.is_finite()) && rows[6].iter().any(|&x| x != rows[6][0]), "finite, and not one value");
    // (causal, and the whole context is seen: the states and the caches carry the first token to the last row)
    let mut later = a;
    later[6] = 44;
    assert_eq!(rows[..6], run(&base, &later)[..6], "a later token changes no earlier row");
    let mut first = a;
    first[0] = 44;
    assert_ne!(rows[6], run(&base, &first)[6], "the last row reads the first token");
    // (a token at a time, and a prompt then its next tokens: the same bits)
    let mut m = load(&base, &same, None, 1.0);
    let mut by_step = Vec::new();
    for (t, &tok) in a.iter().enumerate() {
        by_step.extend(m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg)));
    }
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&base, &same, None, 1.0);
    let mut parts = m.forward(&a[..4], 0).unwrap();
    parts.extend(m.forward(&a[4..], 4).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // the gate a head
    let ungated = |d: &mut super::kinds::ModelDesc| {
        for b in d.blocks.iter_mut() {
            if let Body::Mixer(Mixer::Mla(x)) = &mut b.body {
                x.gate = None;
            }
        }
    };
    let halved = load(&base, &same, Some(0.0), 1.0).forward(&a, 0).unwrap();
    assert_eq!(halved, load(&base, &ungated, None, 0.5).forward(&a, 0).unwrap(), "gates of a half are the output product halved");
    assert_ne!(rows[6], halved[6], "the gate as drawn is not a half");
    assert_ne!(rows[6], run(&ling_tiny(serde_json::json!({"gated_attention_proj_granularity_type": "element_wise"})), &a)[6]);
    // the limits, on the activated gate
    let none = ling_tiny(serde_json::json!({"expert_swiglu_limit_list": null, "share_expert_swiglu_limit_list": null}));
    let free = run(&none, &a);
    assert_ne!(rows[6], free[6], "a limit that bites is another answer");
    assert_eq!(
        free,
        run(&ling_tiny(serde_json::json!({"expert_swiglu_limit_list": [1e9, 1e9, 1e9, 1e9, 1e9], "share_expert_swiglu_limit_list": [0, 1e9]})), &a)
    );
    assert_ne!(free[6], run(&ling_tiny(serde_json::json!({"share_expert_swiglu_limit_list": null})), &a)[6], "the routed experts' limit alone bites");
    assert_ne!(free[6], run(&ling_tiny(serde_json::json!({"expert_swiglu_limit_list": null})), &a)[6], "the shared MLP's limit alone bites");
    let before = |d: &mut super::kinds::ModelDesc| {
        for b in d.blocks.iter_mut() {
            if let Body::Ffn(Ffn::Moe(m)) = &mut b.body {
                m.expert.clamp = m.expert.clamp.map(|c| Clamp::Gate(c.limit()));
                m.shared = m.shared.map(|s| super::kinds::Mlp { clamp: s.clamp.map(|c| Clamp::Gate(c.limit())), ..s });
            }
        }
    };
    assert_ne!(rows[6], load(&base, &before, None, 1.0).forward(&a, 0).unwrap()[6], "the gate held before its activation is another function");
    // the decay's two forms
    assert_ne!(rows[6], run(&ling_tiny(serde_json::json!({"kda_safe_gate": false})), &a)[6]);
}

/// ERNIE 5.5's config as released (its text model's keys: the release is text in, text out), with `keys` over them.
fn ernie_config(keys: serde_json::Value) -> serde_json::Value {
    let mut ratios = vec![128; 43];
    for l in [7, 14, 21, 28, 35, 42] {
        ratios[l] = -2;
    }
    let mut c = serde_json::Map::new();
    for part in [
        serde_json::json!({
            "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe", "torch_dtype": "bfloat16", "transformers_version": "4.46.1",
            "use_cache": true, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "max_position_embeddings": 1048576,
            "hidden_size": 4096, "num_hidden_layers": 43, "vocab_size": 201216, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
            "hidden_act": "situ", "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0, "gated_linear_unit": true, "attention_bias": false,
            "use_bias": false, "compress_ratios": ratios, "sliding_window": 128, "compress_rope_theta": 160000.0, "csa_dense_mode": true,
            "experimental_attention_variant": "dsv4_hybrid", "use_mla": false, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
            "qk_nope_head_dim": 448, "qk_rope_head_dim": 64, "qk_pos_emb_head_dim": 64, "v_head_dim": 512, "kv_lora_rank": 512, "q_lora_rank": 1024,
        }),
        serde_json::json!({
            "o_lora_rank": 1024, "o_groups": 8, "use_qk_norm": true, "qk_norm_type": "per_head", "use_attn_merger": true, "use_vha_attention": true,
            "use_gated_attn": true, "gated_attn_act": "sigmoid", "gated_attn_use_q_lora": true, "add_full_attention_sink_bias": true,
            "hybrid_mla_attention": "mqa_dsa", "hybrid_mla_num_attention_heads": 64, "hybrid_mla_num_key_value_heads": 64, "hybrid_mla_q_lora_rank": 1024,
            "hybrid_mla_kv_lora_rank": 512, "hybrid_mla_qk_nope_head_dim": 192, "hybrid_mla_qk_rope_head_dim": 64, "hybrid_mla_v_head_dim": 256,
            "mqa_split_kv_b_proj": true, "index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048, "use_fast_hadamard": true,
            "rope_theta": 8000000, "rotary_base": 8000000, "rotary_percent": 1.0, "rope_type": "rope", "rope_interleave": true, "hca_rope_type": "yarn",
            "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 65536, "type": "yarn"},
        }),
        serde_json::json!({
            "enable_hyper_connections": true, "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20,
            "first_k_dense_replace": 1, "intermediate_size": 14336, "moe_intermediate_size": 2048, "moe_latent_size": 2048, "latent_moe_use_norm": true,
            "moe_layer_freq": 1, "moe_group_experts": false, "moe_shared_expert_gate": false, "moe_split_feature_routing": true,
            "moe_token_dispatcher_type": "deepep", "n_routed_experts": 512, "n_shared_experts": 1, "num_experts_per_tok": 10, "n_group": 1, "topk_group": 1,
            "norm_topk_prob": true, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "routed_scaling_factor": 3.0,
            "routed_scaling_factor_learnable": true, "multimax": "lm_head", "num_nextn_predict_layers": 0, "use_dense_mtp": false,
            "mtp_shared_last_layer": true, "dspark_block_size": 7, "dspark_markov_rank": 256, "dspark_noise_token_id": 1024,
            "dspark_target_layer_ids": [40, 41, 42],
        }),
        keys,
    ] {
        c.extend(part.as_object().unwrap().clone());
    }
    serde_json::Value::Object(c)
}

/// ERNIE 5.5's released config describes: every key of it read, 37 layers of the compressed attention and 6 of the latent one (each with its gate from
/// the query latent and its heads' mix; the latent ones with sinks, their window beside the indexer's picks and the indexer's own pairing), a dense
/// feed-forward on the first layer and experts in a latent on the rest (two routers, a scale an expert), four residual streams whose norm has its
/// epsilon outside the root, the corrected logits, a drafter of three stages whose targets are read after their layers. The counts are the config's:
/// a model of other layers says its own, and one with no drafter's keys has none. The executor's loader lowers it whole without the drafter, which
/// drafting is refused with by name.
#[test]
fn ernie_5_5s_released_config_is_read_and_described_part_by_part() {
    use super::describe::keys_named;
    use super::kinds::{Act, Body, Collapse, Ffn, GateFrom, IndexForm, Mixer, OutGate, Residual, RopeScaling, RopeStyle, Rounding, RouterScore};
    let c = ernie_config(serde_json::json!({}));
    assert_eq!(c.as_object().unwrap().len(), 97, "every key of the release's config.json");
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.convention, d.mtp_layers), (86, 4096, 201216, "ERNIE", 0));
    let gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::Latent, norm: None });
    let (mut comp, mut latent, mut dense, mut sparse) = (0, 0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        let Residual::Streams(s) = b.residual else { panic!("block {i}") };
        assert_eq!((s.streams, s.sinkhorn_iters, s.eps, s.norm_eps, s.rounding, s.lagged, s.eps_outside), (4, 20, 1e-6, 1e-6, Rounding::Once, false, true));
        assert!(b.norm_out.is_none() && b.norm_in == super::kinds::Norm::rms(1e-6), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Compressed(x)) => {
                assert!(l % 7 != 0 || l == 0, "layer {l}");
                assert_eq!((x.heads, x.head_dim, x.q_lora, x.o_groups, x.o_lora, x.window, x.ratio, x.overlap), (64, 512, 1024, 8, 1024, 128, 128, false));
                assert!(x.indexer.is_none() && x.ape && x.q_head_norm && x.share.is_none() && x.gate == gate && x.head_mix == 16, "layer {l}");
                assert_eq!((x.rope.theta, x.rope.dim, x.rope.style), (160_000.0, 64, RopeStyle::Interleaved), "layer {l}");
                assert!(
                    matches!(x.rope.scaling, RopeScaling::Yarn { factor, original_max: 65536, attention_factor: Some(a), .. } if factor == 16.0 && a == 1.0)
                );
                comp += 1;
            }
            Body::Mixer(Mixer::Mla(x)) => {
                assert!(l % 7 == 0 && l > 0, "layer {l}");
                assert_eq!((x.heads, x.q_lora, x.kv_lora, x.nope, x.rope_dim, x.v_dim), (64, Some(1024), 512, 192, 64, 256), "layer {l}");
                assert_eq!((x.gate, x.scale, x.head_mix, x.sinks, x.window), (gate, 256f32.powf(-0.5), 16, true, Some(128)), "layer {l}");
                let r = x.rope.as_ref().unwrap();
                assert_eq!((r.theta, r.dim, r.style, &r.scaling), (8e6, 64, RopeStyle::Interleaved, &RopeScaling::None), "layer {l}");
                let ix = x.indexer.as_ref().unwrap();
                assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.shared, ix.rope), (64, 128, 2048, 1, false, 64), "layer {l}");
                assert_eq!((ix.form, ix.rope_style), (IndexForm::LAYER_KEYS, Some(RopeStyle::Half)), "layer {l}");
                latent += 1;
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(l == 0 && m.gated && !m.bias && m.clamp.is_none() && m.act == Act::Situ { beta: 4.0, linear: 25.0 }, "layer {l}");
                dense += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.routers, r.expert_scale, r.bias, r.renorm, r.scale), (512, 10, 2, true, true, true, 1.0), "layer {l}");
                assert!(r.score == RouterScore::Sigmoid && !r.hash && r.groups.is_none() && !m.shared_gate && m.shared == Some(m.expert), "layer {l}");
                assert_eq!(m.expert.act, Act::Situ { beta: 4.0, linear: 25.0 }, "layer {l}");
                let lt = m.latent.as_ref().unwrap();
                assert!(lt.dim == 2048 && lt.norm_in.is_none() && lt.expert_norm.is_none() && lt.norm_out == Some(super::kinds::Norm::rms(1e-6)), "layer {l}");
                sparse += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((comp, latent, dense, sparse), (37, 6, 1, 42));
    let h = d.desc.head;
    assert!(!h.tied && h.correction && h.rounding == Rounding::Twice && h.softcap.is_none() && h.scale == 1.0);
    assert_eq!(h.collapse, Collapse::Weighted { eps: 1e-6, norm_eps: 1e-6 });
    assert_eq!(d.desc.embed.streams, 4);
    // (the drafter: three stages of the window alone with the compressing layers' rotary and the experts, its targets read after their layers)
    assert_eq!((d.desc.mtp.len(), d.mtp.len()), (1, 1));
    let head = &d.desc.mtp[0];
    let ds = head.dspark.as_ref().unwrap();
    assert_eq!(
        (ds.block, ds.noise, ds.targets.clone(), ds.markov_rank, ds.confidence, ds.after, head.blocks.len()),
        (7, 1024, vec![40, 41, 42], 256, true, true, 6)
    );
    for (i, b) in head.blocks.iter().enumerate() {
        match &b.body {
            Body::Mixer(Mixer::Compressed(x)) => {
                assert!(i % 2 == 0 && x.ratio == 0 && x.window == 128 && x.gate == gate && x.head_mix == 16 && x.rope.theta == 160_000.0, "draft block {i}")
            }
            Body::Ffn(Ffn::Moe(m)) => assert!(i % 2 == 1 && m.router.routers == 2 && m.router.expert_scale && m.experts == 512, "draft block {i}"),
            b => panic!("draft block {i}: {b:?}"),
        }
    }
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("model.embed_tokens.weight", "model.norm.weight", Some("lm_head.weight")));
    assert!(d.scales.is_empty() && d.fp8_block.is_none() && d.unread.is_empty());
    // (the counts are the config's: a model of other layers says its own)
    let small = describe(&ernie_config(serde_json::json!({
        "num_hidden_layers": 3, "compress_ratios": [128, -2, -2], "first_k_dense_replace": 2, "dspark_target_layer_ids": [2], "n_routed_experts": 16,
    })))
    .unwrap_or_else(|e| panic!("{}", e.msg));
    let sorts: Vec<&str> = small
        .desc
        .blocks
        .iter()
        .map(|b| match &b.body {
            Body::Mixer(Mixer::Compressed(_)) => "compressed",
            Body::Mixer(Mixer::Mla(_)) => "latent",
            Body::Ffn(Ffn::Mlp(_)) => "dense",
            Body::Ffn(Ffn::Moe(m)) if m.experts == 16 => "experts",
            b => panic!("{b:?}"),
        })
        .collect();
    assert_eq!(sorts, ["compressed", "dense", "latent", "dense", "latent", "experts"]);
    assert_eq!(small.desc.mtp[0].blocks.len(), 2, "a drafter of one stage");
    // (no drafter: the keys of one are not asked for)
    let mut bare = ernie_config(serde_json::json!({}));
    for key in ["dspark_block_size", "dspark_markov_rank", "dspark_noise_token_id", "dspark_target_layer_ids"] {
        bare.as_object_mut().unwrap().remove(key);
    }
    let bare = describe(&bare).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(bare.desc.mtp.is_empty() && bare.mtp.is_empty() && !bare.names().iter().any(|n| n.starts_with("model.mtp.")));
    // (what the builder itself still refuses: a form the reader does not compute, in words)
    for (keys, want) in [
        (serde_json::json!({"index_topk": 128}), "index_topk = 128 is not above sliding_window (128)"),
        (serde_json::json!({"num_attention_heads": 62, "o_groups": 2}), "62 and 64 heads, where the heads' mix has a rank of a quarter of them"),
    ] {
        let e = describe(&ernie_config(keys.clone())).expect_err("refused").msg;
        assert!(e.starts_with("ernie5_5_moe: ") && e.contains(want) && keys_named(&e).is_empty(), "{keys}: {e}");
    }
    // (run without its drafter: its lowering (src/dynamic/ernie.rs) has its loader and lowers the 43 layers whole; drafting with the drafter is refused by
    // the part's name, `lower::draft_head`)
    assert!(crate::dynamic::split::loader(&d).is_ok());
    let x = crate::dynamic::split::lowered_described(&d, 43, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(x.layers.len(), 43);
    assert!(super::kinds::DSpark::CORRECTED_NOT_RUN.ends_with("which the executor does not run yet"));
}

/// ERNIE-5.5-Flash-Preview's released header: the description reads every one of its 70,826 tensors, the drafter's too, each at the shape the
/// checkpoint stores it in and in the type it is released in; the matrices stored transposed, the scalars stored apart and the two routers are named
/// by their source's form.
#[test]
fn ernie_5_5_flash_preview_describes_its_whole_checkpoint() {
    use super::describe::Source;
    let h = fixture("headers/ERNIE-5.5-Flash-Preview-BF16.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert_eq!(cfg, ernie_config(serde_json::json!({})), "the release's config is the one the tests of the builder read");
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let (have, tensors) = (header_names(&h), header_tensors(&h));
    assert_eq!((have.len(), d.names().len()), (70_826, 70_826));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let fp32 = |n: &str| {
        let ends = ["e_score_correction_bias", "attn_sink", "compressor.ape"];
        n.contains("hyper_connection.") || n.contains("mhc_contract.") || n.contains("block_sparse_moe.gate.") || ends.iter().any(|e| n.ends_with(e))
    };
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
        assert_eq!(dtype, if fp32(&n) { "F32" } else { "BF16" }, "{n}");
    }
    let role = |b: usize, r: &str| d.blocks[b].iter().find(|(x, _)| x == r).unwrap_or_else(|| panic!("block {b}: no {r}")).1.clone();
    assert_eq!(role(0, "hc_fn"), Source::Transposed("model.layers.0.self_attention_hyper_connection.mapping_proj.weight".into()));
    assert_eq!(d.shapes["model.layers.0.self_attention_hyper_connection.mapping_proj.weight"], [16384, 24]);
    let alphas = ["alpha_pre", "alpha_post", "alpha_res"].map(|a| format!("model.layers.3.mlp_hyper_connection.{a}")).to_vec();
    assert_eq!(role(7, "hc_scale"), Source::Rows(alphas));
    let routers = ["weight", "weight_1"].map(|w| format!("model.layers.3.block_sparse_moe.gate.{w}")).to_vec();
    assert_eq!(role(7, "router"), Source::Rows(routers));
    assert_eq!(role(7, "expert_scale"), Source::Tensor("model.layers.3.block_sparse_moe.gate.routed_scaling_factor_param".into()));
    assert_eq!(role(14, "sinks"), Source::Tensor("model.layers.7.self_attn.core_attention.softmax_offset".into()));
    assert_eq!(role(12, "sinks"), Source::Tensor("model.layers.6.self_attn.core_attention.attn_sink".into()));
    assert_eq!(role(12, "o_a"), Source::Tensor("model.layers.6.self_attn.linear_o_group_proj".into()));
    assert_eq!(
        (d.shapes["model.layers.6.self_attn.gate_proj.weight"].clone(), d.shapes["model.layers.7.self_attn.gate_proj.weight"].clone()),
        (vec![8192, 1024], vec![16384, 1024])
    );
    let extra = |r: &str| d.extra.iter().find(|(x, _)| x == r).unwrap().1.clone();
    assert_eq!(extra("out_hc_fn"), Source::Transposed("model.mhc_contract.hc_head_fn".into()));
    assert_eq!(extra("logit_ranges"), Source::Tensor("model.lm_head.multimax_ranges".into()));
    let (stages, own) = &d.mtp[0];
    assert_eq!(stages.len(), 6);
    let own_of = |r: &str| own.iter().find(|(x, _)| x == r).unwrap().1.clone();
    assert_eq!(own_of("markov_embed"), Source::Transposed("model.mtp.markov_head.markov_w1.weight".into()));
    assert_eq!(d.shapes["model.mtp.markov_head.markov_w1.weight"], [256, 201216]);
    assert_eq!(own_of("main_proj"), Source::Tensor("model.mtp.feature_projection.weight".into()));
    assert_eq!(d.shapes["model.mtp.feature_projection.weight"], [4096, 12288]);
    assert!(stages[4].iter().any(|(r, s)| r == "kv" && *s == Source::Tensor("model.mtp.2.self_attn.linear_kv_proj.weight".into())));
    assert!(!stages[4].iter().any(|(r, _)| r.starts_with("comp_")), "a stage's attention is the window's: no compressor");
}

/// The ERNIE builder holds each key to what its reader computes: a setting of another form is refused by its key before the parts are, a key nobody
/// knows by its name, and a list of ratios that is not the layers', a ratio that is no sort of layer, or a width that is not the form's in words.
#[test]
fn ernie_5_5_holds_every_key_to_the_form_its_reader_computes() {
    use super::describe::keys_named;
    let refusal = |keys: serde_json::Value| describe(&ernie_config(keys)).expect_err("refused").msg;
    for (keys, want) in [
        (serde_json::json!({"hidden_act": "silu"}), "hidden_act = \"silu\" is not supported (only \"situ\")"),
        (serde_json::json!({"multimax": "none"}), "multimax = \"none\" is not supported"),
        (serde_json::json!({"moe_split_feature_routing": false}), "moe_split_feature_routing = false is not supported"),
        (serde_json::json!({"routed_scaling_factor_learnable": false}), "routed_scaling_factor_learnable = false is not supported"),
        (serde_json::json!({"latent_moe_use_norm": false}), "latent_moe_use_norm = false is not supported"),
        (serde_json::json!({"n_group": 2}), "n_group = 2 is not supported"),
        (serde_json::json!({"use_gated_attn": false}), "use_gated_attn = false is not supported"),
        (serde_json::json!({"gated_attn_act": "silu"}), "gated_attn_act = \"silu\" is not supported"),
        (serde_json::json!({"use_vha_attention": false}), "use_vha_attention = false is not supported"),
        (serde_json::json!({"add_full_attention_sink_bias": false}), "add_full_attention_sink_bias = false is not supported"),
        (serde_json::json!({"enable_hyper_connections": false}), "enable_hyper_connections = false is not supported"),
        (serde_json::json!({"scoring_func": "softmax"}), "scoring_func = \"softmax\" is not supported"),
        (serde_json::json!({"rope_interleave": false}), "rope_interleave = false is not supported"),
        (serde_json::json!({"use_mla": true}), "use_mla = true is not supported"),
        (serde_json::json!({"csa_dense_mode": false}), "csa_dense_mode = false is not supported"),
        (serde_json::json!({"num_key_value_heads": 8}), "num_key_value_heads = 8 is not supported (only 1)"),
        (serde_json::json!({"tie_word_embeddings": true}), "tie_word_embeddings = true is not supported"),
        (serde_json::json!({"qk_nope_head_dim": 400}), "qk_nope_head_dim = 400 is not supported (only 448, head_dim less qk_rope_head_dim"),
        (serde_json::json!({"v_head_dim": 256}), "v_head_dim = 256 is not supported (only 512, head_dim: the keys are the values)"),
        (serde_json::json!({"kv_lora_rank": 256}), "kv_lora_rank = 256 is not supported (only 512"),
        (serde_json::json!({"rotary_base": 10000}), "rotary_base is not rope_theta (8000000)"),
        (serde_json::json!({"rotary_percent": 0.5}), "rotary_percent is not supported (only 1.0)"),
        (serde_json::json!({"rope_scaling": {"type": "linear", "factor": 2.0}}), "rope_scaling of type linear is not supported (only yarn)"),
        (serde_json::json!({"hybrid_mla_num_key_value_heads": 1}), "hybrid_mla_num_key_value_heads is not supported (only hybrid_mla_num_attention_heads, 64)"),
        (serde_json::json!({"compress_ratios": [128, -2]}), "2 compress_ratios for 43 layers"),
        (serde_json::json!({"num_hidden_layers": 2, "compress_ratios": [128, 4], "dspark_target_layer_ids": [1]}), "layer 1 has compress ratio 4 (only 128"),
        (serde_json::json!({"num_nextn_predict_layers": 1}), "num_nextn_predict_layers = 1 is not supported (only 0"),
        (serde_json::json!({"num_nextn_predict_layers": null}), "num_nextn_predict_layers = 1 is not supported (only 0"),
        (serde_json::json!({"num_experts_per_tok": 600}), "600 of 512 experts a token"),
        (serde_json::json!({"activation_situ_beta": 0.0}), "activation_situ_beta = 0"),
        (serde_json::json!({"dspark_target_layer_ids": [40, 41, 43]}), "dspark_target_layer_ids names layer 43 of 43"),
        (serde_json::json!({"dspark_markov_rank": null}), "a DSpark drafter without its dspark_block_size, dspark_markov_rank"),
        (serde_json::json!({"hc_sinkhorn_iters": null}), "no hc_sinkhorn_iters"),
        (serde_json::json!({"index_topk": null}), "no index_topk"),
    ] {
        let e = refusal(keys.clone());
        assert!(e.starts_with("ernie5_5_moe: ") && e.contains(want), "{keys}: {e}");
        assert!(!e.contains("its config is read"), "{keys}: refused at the key, before the parts: {e}");
    }
    // (a key no builder knows is named, with every other one, before the parts are)
    let e = refusal(serde_json::json!({"attn_merger_rank": 16, "vha_rank": 16}));
    assert_eq!(keys_named(&e), ["attn_merger_rank", "vha_rank"], "{e}");
}

/// A small config of the ERNIE layout with `keys` over it: three layers of hidden 32 on two residual streams, the first and the last of the compressed
/// attention (4 heads of 8, a window of 4, compressing by 128) and the second a latent attention (4 heads, an indexer keeping 6 tokens before the
/// window); a dense feed-forward on the first layer and 8 experts in a latent of 12 on the others; a drafter of two stages.
fn ernie_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = ernie_config(serde_json::json!({
        "hidden_size": 32, "num_hidden_layers": 3, "vocab_size": 61, "compress_ratios": [128, -2, 128], "sliding_window": 4,
        "num_attention_heads": 4, "head_dim": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "qk_pos_emb_head_dim": 4, "v_head_dim": 8, "kv_lora_rank": 8,
        "q_lora_rank": 12, "o_lora_rank": 6, "o_groups": 2,
        "hybrid_mla_num_attention_heads": 4, "hybrid_mla_num_key_value_heads": 4, "hybrid_mla_q_lora_rank": 10, "hybrid_mla_kv_lora_rank": 12,
        "hybrid_mla_qk_nope_head_dim": 4, "hybrid_mla_qk_rope_head_dim": 4, "hybrid_mla_v_head_dim": 6,
        "index_n_heads": 2, "index_head_dim": 8, "index_topk": 6,
        "hc_mult": 2, "first_k_dense_replace": 1, "intermediate_size": 48, "moe_intermediate_size": 16, "moe_latent_size": 12,
        "n_routed_experts": 8, "num_experts_per_tok": 2,
        "dspark_block_size": 3, "dspark_markov_rank": 4, "dspark_noise_token_id": 60, "dspark_target_layer_ids": [1, 2],
    }));
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The ERNIE layout on the CPU reference: a random model of the small config, every tensor of the shape its description gives and in the form the
/// checkpoint stores it (the mixing matrices transposed, the three scales apart, the two routers apart). Over a prompt of 135 tokens, past the first
/// closed window of 128 and past the latent layer's window and picks: a prompt at once, a token at a time and a prompt then its next tokens are the same
/// bits, and a later token changes no earlier row; the compressed layers each hold their one entry and the latent layer's last query reads its six picks
/// and its window of four. Each part is read, to the bit where a value of it is the layer without it: gates of zero are the output products halved; a
/// mix whose V is zero, sinks far below the scores, a correction whose factors are zero and scales of one are the description without the part; and the
/// window, the second router and the place of the norm's epsilon each change the answer. The drafter loads and drafts its block, its base logits bf16.
#[test]
fn ernie_on_the_reference_runs_both_sorts_of_layer_and_reads_each_part() {
    use super::describe::Described;
    use super::kinds::{Body, Ffn, Mixer, Residual};
    use super::reference::{bf16, mtp::RefDSpark, SeqState};
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let norm = n.contains("norm");
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if norm {
                    1.0 + 0.2 * u
                } else {
                    0.6 * u
                }
            })
            .collect()
    }
    // (`set`: for the tensors whose names end so, a factor on the draw and a value added: (0, c) is every value c)
    type Set<'a> = &'a [(&'a str, f32, f32)];
    fn tensor(d: &Described, set: Set, n: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        let shape = d.shapes.get(n)?.clone();
        let (a, b) = set.iter().find(|(end, _, _)| n.ends_with(end)).map_or((1.0, 0.0), |x| (x.1, x.2));
        Some((shape.clone(), draw(n, shape.iter().product()).into_iter().map(|v| a * v + b).collect()))
    }
    let cfg = ernie_tiny(serde_json::json!({}));
    let described = |edit: &dyn Fn(&mut Described)| {
        let mut d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d);
        d
    };
    let load = |edit: &dyn Fn(&mut Described), set: Set| -> RefModel {
        let d = described(edit);
        RefModel::load(&d, &|n: &str| tensor(&d, set, n)).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let same = |_: &mut Described| {};
    let toks: Vec<u32> = (0..135u32).map(|t| (t * 7 + 3) % 59).collect();
    let run = |edit: &dyn Fn(&mut Described), set: Set| load(edit, set).forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    let mut m = load(&same, &[]);
    let rows = m.forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(rows.len() == 135 && rows.iter().flatten().all(|x| x.is_finite() && *x == bf16(*x)), "bf16 logits");
    // (both sorts ran past their first choices: an entry of the first 128 tokens in each compressed layer, six picks and the window in the latent one)
    for b in [0, 4] {
        let Some(SeqState::Comp(c)) = m.layers[b].seqs.get(&0) else { panic!("block {b}") };
        assert_eq!((c.comp.entries.len(), c.win.len()), (1, 135), "block {b}");
    }
    let Some(SeqState::Mla(c)) = m.layers[2].seqs.get(&0) else { panic!("block 2") };
    assert_eq!((c.picks.len(), &c.picks[6..]), (10, &[131usize, 132, 133, 134][..]));
    assert!(c.picks[..6].iter().all(|&e| e < 131) && c.ikey.len() == 135);
    // (the stored forms: a mixing matrix is the checkpoint's turned, the scales the three scalars in their order, the routers one above the other)
    let d = described(&same);
    let stored = draw("model.layers.0.self_attention_hyper_connection.mapping_proj.weight", 64 * 8);
    let fn0 = m.layers[0].p.vec("hc_fn").unwrap();
    assert!((0..8).all(|i| (0..64).all(|j| fn0[i * 64 + j] == stored[j * 8 + i])));
    let alphas: Vec<f32> = ["alpha_pre", "alpha_post", "alpha_res"].iter().map(|a| draw(&format!("model.layers.1.mlp_hyper_connection.{a}"), 1)[0]).collect();
    assert_eq!(m.layers[3].p.vec("hc_scale").unwrap(), &alphas[..]);
    let router = m.layers[3].p.vec("router").unwrap();
    assert_eq!((router.len(), &router[8 * 32..]), (2 * 8 * 32, &draw("model.layers.1.block_sparse_moe.gate.weight_1", 8 * 32)[..]));
    // (a later token changes no earlier row, and the last row reads the first token)
    let mut other = toks.clone();
    other[134] = 58;
    assert_eq!(load(&same, &[]).forward(&other, 0).unwrap()[..134], rows[..134]);
    other = toks.clone();
    other[0] = 44;
    assert_ne!(load(&same, &[]).forward(&other, 0).unwrap()[134], rows[134], "the last row reads the first token");
    // (a token at a time, and a prompt then its next tokens: the same bits)
    let mut m = load(&same, &[]);
    let by_step: Vec<Vec<f32>> = toks.iter().enumerate().flat_map(|(t, &tok)| m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg))).collect();
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&same, &[]);
    let mut parts = m.forward(&toks[..100], 0).unwrap();
    parts.extend(m.forward(&toks[100..], 100).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // the gates: of zero they are a half, the output products halved
    let ungated = |d: &mut Described| {
        for b in d.desc.blocks.iter_mut() {
            match &mut b.body {
                Body::Mixer(Mixer::Mla(x)) => x.gate = None,
                Body::Mixer(Mixer::Compressed(x)) => x.gate = None,
                _ => {}
            }
        }
    };
    let halved = run(&same, &[("self_attn.gate_proj.weight", 0.0, 0.0)]);
    assert_eq!(halved, run(&ungated, &[("self_attn.o_proj.weight", 0.5, 0.0)]), "gates of a half are the output products halved");
    assert_ne!(halved[134], rows[134], "the gates as drawn are not a half");
    // the heads' mix
    let unmixed = |d: &mut Described| {
        for b in d.desc.blocks.iter_mut() {
            match &mut b.body {
                Body::Mixer(Mixer::Mla(x)) => x.head_mix = 0,
                Body::Mixer(Mixer::Compressed(x)) => x.head_mix = 0,
                _ => {}
            }
        }
    };
    let plain = run(&unmixed, &[]);
    assert_eq!(run(&same, &[("self_attn.vha_postmix_V", 0.0, 0.0)]), plain, "a mix whose V is zero is no mix");
    assert_ne!(plain[134], rows[134]);
    // the latent attention's sinks, and its window
    let latent = |f: &'static dyn Fn(&mut super::kinds::Mla)| {
        move |d: &mut Described| {
            for b in d.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Mla(x)) = &mut b.body {
                    f(x);
                }
            }
        }
    };
    let sinkless = run(&latent(&|x| x.sinks = false), &[]);
    assert_eq!(run(&same, &[("core_attention.softmax_offset", 0.0, -1e30)]), sinkless, "sinks far below the scores are no sinks");
    assert_ne!(sinkless[134], rows[134]);
    assert_ne!(run(&latent(&|x| x.window = None), &[])[134], rows[134], "the window is read beside the picks");
    // the logits' correction
    let uncorrected = run(&|d: &mut Described| d.desc.head.correction = false, &[]);
    assert_eq!(run(&same, &[("lm_head.multimax_ts", 0.0, 0.0)]), uncorrected, "a correction whose factors are zero is none");
    assert_ne!(uncorrected[134], rows[134]);
    // the routers: scales of one are no scale; the second router is read
    let experts = |f: &'static dyn Fn(&mut super::kinds::Router)| {
        move |d: &mut Described| {
            for b in d.desc.blocks.iter_mut() {
                if let Body::Ffn(Ffn::Moe(x)) = &mut b.body {
                    f(&mut x.router);
                }
            }
        }
    };
    let unscaled = run(&experts(&|r| r.expert_scale = false), &[]);
    assert_eq!(run(&same, &[("gate.routed_scaling_factor_param", 0.0, 1.0)]), unscaled, "scales of one are no scale");
    assert_ne!(unscaled[134], rows[134]);
    assert_ne!(run(&same, &[("block_sparse_moe.gate.weight_1", 0.0, 0.0)])[134], rows[134], "the second router is read");
    // the streams' norm: its epsilon inside the root is another model
    let inside = |d: &mut Described| {
        for b in d.desc.blocks.iter_mut() {
            if let Residual::Streams(s) = &mut b.residual {
                s.eps_outside = false;
            }
        }
    };
    // (at an epsilon that is something beside the streams: at the release's 1e-6 the two forms part below the bf16 of the logits)
    let coarse = ernie_tiny(serde_json::json!({"rms_norm_eps": 0.05}));
    let at_coarse = |edit: &dyn Fn(&mut Described)| {
        let mut d = describe(&coarse).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d);
        RefModel::load(&d, &|n: &str| tensor(&d, &[], n)).unwrap().forward(&toks[..12], 0).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    assert_ne!(at_coarse(&inside)[11], at_coarse(&same)[11]);
    // the drafter: its two stages and its own roles load (the Markov embedding turned), and a block of three is drafted from a context of six positions
    let src = |n: &str| tensor(&d, &[], n);
    let mut drafter = RefDSpark::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((drafter.blocks.len(), drafter.p.t["markov_embed"].shape.clone()), (4, vec![61, 4]));
    let w1 = draw("model.mtp.markov_head.markov_w1.weight", 4 * 61);
    assert!((0..61).all(|v| (0..4).all(|r| drafter.p.vec("markov_embed").unwrap()[v * 4 + r] == w1[r * 61 + v])));
    let ctx: Vec<Vec<f32>> = (0..6).map(|t| draw(&format!("context {t}"), 2 * 32)).collect();
    let (embed, head) = (src("model.embed_tokens.weight").unwrap().1, src("lm_head.weight").unwrap().1);
    let out = drafter.draft(&ctx, 5, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((out.tokens.len(), out.base.len(), out.confidence.len()), (3, 3, 3));
    assert!(out.base.iter().flatten().all(|x| x.is_finite() && *x == bf16(*x)), "the drafter's base logits take the model's head's arithmetic");
    assert!(out.logits.iter().flatten().all(|x| x.is_finite()) && out.confidence.iter().all(|c| (0.0..=1.0).contains(c)));
}

/// Mistral Large as released (Mistral-Large-4-1T-A52B's config and header): 72 layers, each a latent attention with an indexer, then a gated MLP (the
/// first layer) or 128 experts and a shared MLP. Every fourth layer has no positions (no shared key part, keys of 128 from the latent); the others
/// rotate 64 channels by YaRN with learned factors. Every layer scales its queries by position. Layers 39, 43, ... 71 attend to layer 35's latents and
/// have no key-value latent product; from layer 17 two layers in four take the picks of the layer before. The checkpoint is in Mistral's names, its
/// products FP8 with `qscale_weight` scales but those the config leaves out; the vision encoder, its adapter and the draft model are left unread.
#[test]
fn mistral_large_describes_its_latent_attentions_their_indexers_and_its_experts() {
    use super::kinds::{Act, Body, Ffn, IndexForm, Mixer, Mla, NormKind, Rope, RopeScaling, RopeStyle, RouterScore};
    let h = fixture("headers/Mistral-Large-4-1T-A52B.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.final_norm.eps, d.desc.embed.scale, d.fp8_block), (144, false, 1e-5, 1.0, Some(128)));
    assert_eq!((d.desc.hidden, d.desc.vocab, d.convention, d.desc.head.softcap), (6144, 204800, "Mistral (consolidated)", Some(30.0)));
    assert!(d.desc.mtp.is_empty() && d.mtp.is_empty() && d.mtp_layers == 0 && d.desc.vision.is_none());
    let yarn = RopeScaling::Yarn {
        factor: 2048.0,
        original_max: 512,
        beta_fast: 32.0,
        beta_slow: 1.0,
        mscale: None,
        mscale_all_dim: None,
        attention_factor: Some(1.0),
        truncate: true,
    };
    let rope = Rope { style: RopeStyle::Interleaved, scaling: yarn, ..Rope::plain(1e4, 64) };
    assert_eq!(d.desc.rope, Some(rope.clone()));
    let (mut nope, mut lent, mut shared, mut dense, mut sparse) = (0, 0, 0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        assert!(b.norm_out.is_none() && b.residual == super::kinds::Residual::Add && b.norm_in.eps == 1e-5, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Mla(x)) => {
                let turns = l % 4 != 3;
                assert_eq!((x.heads, x.q_lora, x.kv_lora, x.v_dim, x.scale, x.gate), (64, None, 512, 128, 128f32.powf(-0.5), None), "layer {l}");
                assert_eq!((x.nope, x.rope_dim, x.rope.as_ref()), if turns { (64, 64, Some(&rope)) } else { (128, 0, None) }, "layer {l}");
                assert_eq!((x.pos_scale, x.rope_learned, x.kv_norm.eps), (true, turns, 1e-5), "layer {l}");
                assert_eq!(x.kv_from, (l > 35 && !turns).then_some(70), "layer {l}: layer 35's block");
                let ix = x.indexer.as_ref().unwrap();
                assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.form), (32, 128, 2048, 1, IndexForm::LAYER_KEYS), "layer {l}");
                assert_eq!((ix.shared, ix.rope, ix.pos_scale), (l >= 17 && matches!(l % 4, 1 | 2), if turns { 64 } else { 0 }, true), "layer {l}");
                assert!(matches!(ix.q_in, Some(n) if n.kind == NormKind::Layer && n.eps == 1e-6), "layer {l}");
                assert_eq!(x.plain_only(), Some(Mla::PLAIN_ONLY));
                (nope, lent, shared) = (nope + !turns as usize, lent + x.kv_from.is_some() as usize, shared + ix.shared as usize);
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(l == 0 && m.gated && !m.bias && m.act == Act::Silu && m.clamp.is_none(), "layer {l}");
                dense += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!(
                    (m.experts, r.top_k, r.groups, r.renorm, r.bias, r.scale, r.score),
                    (128, 4, None, true, false, 1.0, RouterScore::Softmax),
                    "layer {l}"
                );
                assert!(!r.hash && m.latent.is_none() && !m.shared_gate && m.shared.is_some() && m.expert.clamp.is_none(), "layer {l}");
                sparse += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((nope, lent, shared, dense, sparse), (18, 9, 28, 1, 71));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("tok_embeddings.weight", "norm.weight", Some("output.weight")));
    // every tensor the description reads, at the checkpoint's shape and in the stored format the description says
    let have = header_names(&h);
    let tensors = header_tensors(&h);
    let scale_names: BTreeSet<&String> = d.scales.values().collect();
    let (mut fp8, mut plain) = (0, 0);
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        match (dtype.as_str(), d.scales.get(&n)) {
            // (an FP8 matrix: its scales a block of 128 x 128, under Mistral's name beside it)
            ("F8_E4M3", Some(s)) => {
                assert_eq!((s, d.shapes.get(&n)), (&format!("{}.qscale_weight", n.strip_suffix(".weight").unwrap()), Some(shape)), "{n}");
                assert_eq!((tensors[s].0.as_str(), &tensors[s].1[..]), ("F32", &[shape[0].div_ceil(128), shape[1].div_ceil(128)][..]), "{s}");
                fp8 += 1;
            }
            (_, None) if scale_names.contains(&n) => {}
            (_, None) => {
                assert_eq!(dtype, "BF16", "{n}: with no scales named");
                assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
                plain += 1;
            }
            (t, s) => panic!("{n}: {t}, scales {s:?}"),
        }
    }
    // (72 layers' query and output products, 44 indexers' query products, the dense MLP's three matrices, 71 shared MLPs' and 71 layers of 128 experts')
    assert_eq!(fp8, 72 * 2 + 44 + 3 + 71 * 3 + 71 * 128 * 3);
    assert_eq!(d.names().len(), 2 * fp8 + plain);
    // (bf16 as released: the key-value latent's two products, the indexer's key product and head weights, the routers, the scales by position)
    for n in [
        "layers.0.attention.wkv_a_with_mqa.weight",
        "layers.0.attention.wkv_b.weight",
        "layers.0.attention.indexer.wk.weight",
        "layers.0.attention.indexer.weights_proj.weight",
        "layers.1.gate.weight",
        "layers.0.attention.ssmax_scaling.s",
        "lerope.alpha",
    ] {
        assert!(d.names().contains(n) && !d.scales.contains_key(n) && tensors[n].0 == "BF16", "{n}");
    }
    // (the shapes the layers' sorts make: a layer with no positions has no shared key part and wider keys; a layer that shares has no latent product)
    assert_eq!(d.shapes["layers.0.attention.wkv_a_with_mqa.weight"], [576, 6144]);
    assert_eq!(d.shapes["layers.3.attention.wkv_a_with_mqa.weight"], [512, 6144]);
    assert_eq!((&d.shapes["layers.0.attention.wkv_b.weight"], &d.shapes["layers.3.attention.wkv_b.weight"]), (&vec![12288, 512], &vec![16384, 512]));
    assert_eq!((&d.shapes["layers.5.attention.indexer.wq_b.weight"], &d.shapes["lerope.alpha"]), (&vec![4096, 6144], &vec![32]));
    for l in 0..72 {
        let own = !(l > 35 && l % 4 == 3);
        let full = !(l >= 17 && matches!(l % 4, 1 | 2));
        assert_eq!(d.names().contains(&format!("layers.{l}.attention.wkv_a_with_mqa.weight")), own, "layer {l}");
        assert_eq!(d.names().contains(&format!("layers.{l}.attention.kv_a_norm.weight")), own, "layer {l}");
        assert_eq!(d.names().contains(&format!("layers.{l}.attention.indexer.q_input_norm.bias")), full, "layer {l}");
        assert_eq!(d.blocks[2 * l].iter().any(|(r, _)| r == "rope_alpha"), l % 4 != 3, "layer {l}");
    }
    // (the vision tower and its projector are read: `mistral_larges_vision_tower_is_described_from_its_config`)
    assert_eq!(d.unread, ["mtp_dspark."]);
    for read in ["vision_encoder.patch_conv.weight", "vision_language_adapter.w_in.weight"] {
        assert!(have.contains(read) && d.names().contains(read), "{read}");
    }
    assert!(have.contains("mtp_dspark.backbone.mask_embedding") && !d.names().contains("mtp_dspark.backbone.mask_embedding"));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (its kinds choose the loader of the latent attention with plain residuals, which lowers its layout: `dynamic::lower::latent_moe`)
    crate::dynamic::split::loader(&d).map(|_| ()).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// A small config of the Mistral Large layout in its wrapper with `keys` over its text config: eight layers, every fourth without positions, the
/// last attending to layer 3's latents; indexers of two heads of 8 keeping 4 tokens, layers 2, 5 and 6 taking the picks of the layer before; the first
/// layer's feed-forward dense and the others 8 experts of which 2 a token; YaRN over 8 positions by 4.
fn mistral_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut text = serde_json::json!({
        "model_type": "mistral_large4_text", "hidden_size": 32, "num_hidden_layers": 8, "vocab_size": 61, "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4, "hidden_act": "silu", "attention_bias": false,
        "kv_lora_rank": 12, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "qk_head_dim": 12, "v_head_dim": 6,
        "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4, "original_max_position_embeddings": 8, "beta_fast": 32, "beta_slow": 1,
            "attention_factor": 1.0},
        "no_rope_layers": [1, 1, 1, 0, 1, 1, 1, 0], "no_rope_layer_interval": 4, "kv_source_layers": [0, 1, 2, 3, 4, 5, 6, 3],
        "layer_types": ["indexed_attention", "indexed_attention", "indexed_attention", "indexed_attention", "indexed_attention", "indexed_attention",
            "indexed_attention", "indexed_attention"],
        "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4, "indexer_types": ["full", "full", "shared", "full", "full", "shared", "shared", "full"],
        "intermediate_size": 48, "first_k_dense_replace": 1, "mlp_layer_types": ["dense", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"],
        "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2, "moe_intermediate_size": 16, "n_group": 1, "topk_group": 1,
        "routed_scaling_factor": 1.0, "final_logit_softcapping": 30.0, "tie_word_embeddings": false, "attention_dropout": 0.0, "use_cache": true,
    });
    text.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    serde_json::json!({
        "architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4", "tie_word_embeddings": false, "image_token_index": 10,
        "projector_hidden_act": "gelu", "vision_feature_layer": -1, "multimodal_projector_bias": false, "spatial_merge_size": 2,
        "transformers_weights": "consolidated.safetensors.index.json", "vision_config": {"model_type": "pixtral", "num_hidden_layers": 2}, "text_config": text,
    })
}

/// Mistral Large's vision tower and projector as released (Mistral-Large-4-1T-A52B's config and header): Pixtral's tower of 30 layers over 2048, heads
/// of 128 turned by its axial rotary in Mistral's interleaved pairs, gated SiLU MLPs of 6144, patches of 14 in blocks of 2 x 2; Mistral 3's projector
/// (an RMS norm, the merging product, two products with no bias and a GELU between) into the text's 6144; an image's rows of blocks ended by
/// `[IMG_BREAK]` and `[IMG_END]`. Every tensor the description names is the release's, at its shape and bf16; what the builder does not take is
/// refused in words.
#[test]
fn mistral_larges_vision_tower_is_described_from_its_config() {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/Mistral-Large-4-1T-A52B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (2048, Patches { channels: 3, patch: 14, frames: 1, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::LinearRms { eps: 1e-5 })
    );
    let layer = TowerLayer { mixer: TowerMixer::Axial { heads: 16, theta: 10_000.0, interleaved: true }, inter: 6144, eps: 1e-5 };
    assert_eq!(t.layers, vec![layer; 30]);
    let proj = Projector {
        norm_eps: 1e-5,
        hidden: 6144,
        act: Act::Gelu,
        out: 6144,
        bias: false,
        merged_norm: None,
        merging: true,
        post_norm: None,
        post_rms: None,
        bare: false,
        out_rms: None,
    };
    assert_eq!(t.projector, TowerOut::Mlp(proj));
    assert_eq!(
        (t.splice.image_token, t.splice.place, t.splice.positions, t.splice.marks),
        (10, "[IMG]", ImagePositions::Lines, Some(["[IMG_BREAK]", "[IMG_END]"]))
    );
    assert!(t.tiles.is_none() && t.slices.is_none() && t.head_dim() == 128);
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    let named: std::collections::BTreeSet<String> = roles
        .own
        .iter()
        .chain(roles.blocks.iter().flatten())
        .map(|(_, s)| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let image = ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."];
    let released: std::collections::BTreeSet<String> =
        table.rows.iter().filter(|r| image.iter().any(|p| r.name.starts_with(p))).map(|r| r.name.clone()).collect();
    assert_eq!((named.len(), &named), (276, &released));
    for r in table.rows.iter().filter(|r| released.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!((d.shapes.get(&r.name), r.dtype.as_str()), (Some(&want), "BF16"), "{}", r.name);
    }
    assert!(!d.unread.iter().any(|u| image.contains(&u.as_str())), "{:?}", d.unread);
    let refused = |key: &str, v: serde_json::Value, words: &str| {
        let mut c = base.clone();
        c["vision_config"][key] = v;
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused("hidden_act", "gelu".into(), "hidden_act");
    refused("model_type", "siglip_vision_model".into(), "model_type");
    refused("rope_parameters", serde_json::json!({"rope_type": "yarn", "rope_theta": 10000.0}), "axial");
    let mut c = base.clone();
    c["vision_feature_layer"] = (-2).into();
    assert!(describe(&c).map(|_| ()).unwrap_err().msg.contains("vision_feature_layer"));
}

/// Pixtral's tower and Mistral 3's projector by transformers' names, in a retrieval release that reads both ways (Nemotron-3.5-Rerank-1B-BF16's config and
/// header): 24 layers over 1024, heads of 64 turned by the axial rotary in `rotate_half`'s pairs, gated SiLU MLPs of 4096, patches of 14 in blocks of
/// 2 x 2, the projector into the text's 2048 at the text's own epsilon. Every tensor the description names is the release's, at its shape and bf16;
/// the score head alone is left by name. The wrapper's base model saved alone (`Mistral3Model`, Nemotron 3.5 Embed's) names them with no `model.` before; a
/// copy with no tower, or a config that says nothing of it, is the text model alone.
#[test]
fn a_retrieval_releases_vision_tower_is_described_from_its_config() {
    use super::kinds::{ImagePositions, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/Nemotron-3.5-Rerank-1B-BF16.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    let layer = TowerLayer { mixer: TowerMixer::Axial { heads: 16, theta: 10_000.0, interleaved: false }, inter: 4096, eps: 1e-5 };
    assert_eq!((t.hidden, t.head_dim(), &t.layers), (1024, 64, &vec![layer; 24]));
    let TowerOut::Mlp(p) = &t.projector else { panic!("{:?}", t.projector) };
    assert_eq!((p.hidden, p.out, p.bias, p.merging, p.norm_eps), (2048, 2048, false, true, 1e-5));
    assert_eq!((t.splice.image_token, t.splice.place, t.splice.positions), (10, "[IMG]", ImagePositions::Lines));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let named = |d: &super::describe::Described| -> std::collections::BTreeSet<String> {
        let roles = d.vision.as_ref().expect("its roles");
        let name = |s: &super::describe::Source| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        };
        roles.own.iter().chain(roles.blocks.iter().flatten()).map(|(_, s)| name(s)).collect()
    };
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let image = ["model.vision_tower.", "model.multi_modal_projector."];
    let released: std::collections::BTreeSet<String> =
        table.rows.iter().filter(|r| image.iter().any(|p| r.name.starts_with(p))).map(|r| r.name.clone()).collect();
    assert_eq!((named(&d).len(), &named(&d)), (2 + 24 * 9 + 4, &released));
    for r in table.rows.iter().filter(|r| released.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!((d.shapes.get(&r.name), r.dtype.as_str()), (Some(&want), "BF16"), "{}", r.name);
    }
    assert_eq!(d.unread, ["language_model.score."]);
    let mut alone = base.clone();
    alone["architectures"] = serde_json::json!(["Mistral3Model"]);
    let d = describe(&alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(named(&d), released.iter().map(|n| n.trim_start_matches("model.").to_string()).collect());
    let mut blind = base.clone();
    blind.as_object_mut().unwrap().remove("vision_config");
    let d = describe(&blind).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.tower.is_none() && d.vision.is_none() && d.unread.iter().any(|u| u == "model.vision_tower."), "{:?}", d.unread);
    let mut other = base.clone();
    other["vision_config"]["model_type"] = "siglip_vision_model".into();
    assert!(describe(&other).map(|_| ()).unwrap_err().msg.contains("model_type"));
}

/// The Mistral Large builder reads a config as transformers' config class does: the layers without positions from the list or from the interval; each
/// layer's latents its own or an earlier layer's; the indexers' types from the list or the schedule; the dense layers from the list or the count;
/// the class's defaults where a key is absent; a quantization_config's FP8 products named with Mistral's scales. What the builder does not support,
/// and what the references read differently, is refused in words.
#[test]
fn mistral_large_reads_its_config_as_transformers_does() {
    use super::kinds::{Body, Ffn, Mixer, Mla, RopeScaling};
    let ok = |keys: serde_json::Value| describe(&mistral_tiny(keys)).unwrap_or_else(|e| panic!("{}", e.msg));
    let mla = |d: &super::describe::Described, l: usize| -> Mla {
        match &d.desc.blocks[2 * l].body {
            Body::Mixer(Mixer::Mla(x)) => x.clone(),
            b => panic!("layer {l}: {b:?}"),
        }
    };
    let d = ok(serde_json::json!({}));
    assert_eq!((0..8).map(|l| mla(&d, l).rope.is_some()).collect::<Vec<_>>(), [true, true, true, false, true, true, true, false]);
    assert_eq!((0..8).map(|l| mla(&d, l).kv_from).collect::<Vec<_>>(), [None, None, None, None, None, None, None, Some(6)], "layer 3's mixer is block 6");
    assert_eq!((0..8).map(|l| mla(&d, l).indexer.unwrap().shared).collect::<Vec<_>>(), [false, false, true, false, false, true, true, false]);
    assert_eq!((mla(&d, 0).nope, mla(&d, 0).rope_dim, mla(&d, 3).nope, mla(&d, 3).rope_dim), (8, 4, 12, 0));
    assert_eq!(
        (mla(&d, 0).scale, mla(&d, 3).scale, mla(&d, 0).indexer.unwrap().rope, mla(&d, 3).indexer.unwrap().rope),
        (12f32.powf(-0.5), 12f32.powf(-0.5), 4, 0)
    );
    assert!(
        matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))) && d.desc.blocks.iter().skip(3).step_by(2).all(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_))))
    );
    assert_eq!((&d.shapes["layers.0.attention.wkv_a_with_mqa.weight"], &d.shapes["layers.3.attention.wkv_a_with_mqa.weight"]), (&vec![16, 32], &vec![12, 32]));
    assert_eq!((&d.shapes["layers.0.attention.wkv_b.weight"], &d.shapes["layers.7.attention.wkv_b.weight"]), (&vec![28, 12], &vec![36, 12]));
    assert_eq!((&d.shapes["layers.0.attention.wq.weight"], &d.shapes["layers.3.attention.wq.weight"]), (&vec![24, 32], &vec![24, 32]));
    assert!(!d.names().contains("layers.7.attention.wkv_a_with_mqa.weight") && !d.names().contains("layers.7.attention.kv_a_norm.weight"));
    assert!(d.names().contains("layers.7.attention.indexer.wk.weight") && !d.names().contains("layers.2.attention.indexer.wk.weight"));
    assert!(d.names().contains("lerope.alpha") && d.scales.is_empty() && d.fp8_block.is_none());
    assert_eq!(d.shapes["layers.1.experts.7.w3.weight"], [16, 32]);
    // (the text model alone, with no wrapper: the same description, but for the wrapper's vision tower)
    let alone = describe(&mistral_tiny(serde_json::json!({}))["text_config"]).unwrap_or_else(|e| panic!("{}", e.msg));
    let image = ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."];
    let text: std::collections::BTreeSet<String> = d.names().into_iter().filter(|n| !image.iter().any(|p| n.starts_with(p))).collect();
    assert_eq!((format!("{:?}", alone.desc), alone.names()), (format!("{:?}", d.desc), text));
    assert!(alone.tower.is_none() && d.tower.is_some());
    // (the config class's defaults: every (interval)-th layer without positions, 4 where unsaid; every layer its own latents and indexer; the first
    // layer dense; the rotary YaRN over 512 positions by 2048 with no magnitude factor; eps 1e-5; a cap of 30; the head its own matrix)
    let bare = ok(serde_json::json!({"no_rope_layers": null, "no_rope_layer_interval": null, "kv_source_layers": null, "indexer_types": null,
        "mlp_layer_types": null, "first_k_dense_replace": null, "rope_parameters": null, "rms_norm_eps": null, "final_logit_softcapping": null,
        "layer_types": null, "routed_scaling_factor": null, "n_group": null, "topk_group": null, "n_shared_experts": null, "head_dim": null, "qk_head_dim": null}));
    assert_eq!((0..8).map(|l| mla(&bare, l).rope.is_some()).collect::<Vec<_>>(), [true, true, true, false, true, true, true, false]);
    assert!((0..8).all(|l| mla(&bare, l).kv_from.is_none() && !mla(&bare, l).indexer.unwrap().shared));
    assert!(matches!(&bare.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(_))) && matches!(&bare.desc.blocks[3].body, Body::Ffn(Ffn::Moe(_))));
    assert!(
        matches!(bare.desc.rope.as_ref().unwrap().scaling, RopeScaling::Yarn { factor, original_max: 512, attention_factor: Some(a), .. } if factor == 2048.0 && a == 1.0)
    );
    assert_eq!((bare.desc.final_norm.eps, bare.desc.head.softcap, bare.desc.head.tied), (1e-5, Some(30.0), false));
    let third = ok(serde_json::json!({"no_rope_layers": null, "no_rope_layer_interval": 3, "kv_source_layers": null}));
    assert_eq!((0..8).map(|l| mla(&third, l).rope.is_some()).collect::<Vec<_>>(), [true, true, false, true, true, false, true, true]);
    // (the indexers' schedule where the list is absent, as transformers makes it: a pattern, or a frequency and an offset)
    let pat = ok(serde_json::json!({"indexer_types": null, "index_topk_pattern": "FFSFFSSF"}));
    assert_eq!((format!("{:?}", pat.desc), pat.names()), (format!("{:?}", d.desc), d.names()));
    let freq = ok(serde_json::json!({"indexer_types": null, "index_topk_freq": 2, "index_skip_topk_offset": 3}));
    assert_eq!((0..8).map(|l| mla(&freq, l).indexer.unwrap().shared).collect::<Vec<_>>(), [false, false, false, true, false, true, false, true]);
    // (the dense layers by the count; the older name of the experts' count; a tied head; YaRN's factor on every channel squares into the scores')
    let two = ok(serde_json::json!({"mlp_layer_types": null, "first_k_dense_replace": 2}));
    assert!(matches!(&two.desc.blocks[3].body, Body::Ffn(Ffn::Mlp(_))) && two.names().contains("layers.1.feed_forward.w1.weight"));
    let named = ok(serde_json::json!({"num_experts": 4}));
    assert!(matches!(&named.desc.blocks[3].body, Body::Ffn(Ffn::Moe(m)) if m.experts == 4) && !named.names().contains("layers.1.experts.4.w1.weight"));
    let tied = ok(serde_json::json!({"tie_word_embeddings": true}));
    assert!(tied.desc.head.tied && tied.head.is_none());
    let ms = ok(serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4, "original_max_position_embeddings": 8,
        "mscale": 1.0, "mscale_all_dim": 1.0}}));
    let f = 0.1 * 4f64.ln() + 1.0;
    assert_eq!(mla(&ms, 0).scale, 12f32.powf(-0.5) * (f * f) as f32);
    // (a quantization_config names the FP8 products' scales, Mistral's `qscale_weight`, and leaves out what it lists by transformers' module names)
    let mut q = mistral_tiny(serde_json::json!({}));
    q["quantization_config"] = serde_json::json!({"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head", "kv_b_proj", "indexer.wk", "indexer.weights_proj",
            "kv_a_proj_with_mqa"]});
    let q = describe(&q).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(q.fp8_block, Some(128));
    for held in [
        "layers.0.attention.wq.weight",
        "layers.7.attention.wo.weight",
        "layers.3.attention.indexer.wq_b.weight",
        "layers.0.feed_forward.w2.weight",
        "layers.1.shared_experts.w1.weight",
        "layers.7.experts.7.w3.weight",
    ] {
        assert_eq!(q.scales.get(held), Some(&held.replace(".weight", ".qscale_weight")), "{held}");
    }
    for left in [
        "layers.0.attention.wkv_a_with_mqa.weight",
        "layers.7.attention.wkv_b.weight",
        "layers.0.attention.indexer.wk.weight",
        "layers.0.attention.indexer.weights_proj.weight",
        "layers.1.gate.weight",
        "layers.0.attention.kv_a_norm.weight",
        "layers.0.attention.ssmax_scaling.b",
        "lerope.alpha",
        "tok_embeddings.weight",
        "output.weight",
    ] {
        assert!(q.names().contains(left) && !q.scales.contains_key(left), "{left}");
    }
    assert!(q.names().contains("layers.0.attention.wq.qscale_weight") && q.names().len() == d.names().len() + q.scales.len());
    let refused = |c: serde_json::Value| describe(&c).err().map(|e| e.msg).unwrap_or_default();
    for (keys, word) in [
        (serde_json::json!({"q_lora_rank": 8}), "q_lora_rank = 8 is not supported"),
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act"),
        (serde_json::json!({"attention_bias": true}), "attention_bias"),
        (serde_json::json!({"num_key_value_heads": 1}), "num_key_value_heads"),
        (serde_json::json!({"qk_rope_head_dim": 3}), "qk_rope_head_dim = 3"),
        (serde_json::json!({"layer_types": ["indexed_attention", "full_attention"]}), "layer_types is not 8 layers of indexed_attention"),
        (serde_json::json!({"no_rope_layers": [1, 1, 1]}), "no_rope_layers = [1,1,1] is not a value a layer"),
        (serde_json::json!({"no_rope_layers": [1, 1, 1, 0, 1, 1, 2, 0]}), "no_rope_layers[6] = 2"),
        (serde_json::json!({"no_rope_layers": null, "no_rope_layer_interval": 0}), "no_rope_layer_interval = 0"),
        (serde_json::json!({"rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0}}), "rope_type axial is not supported"),
        (serde_json::json!({"rope_parameters": 5}), "rope_parameters = 5"),
        (serde_json::json!({"kv_source_layers": [0, 1, 2]}), "kv_source_layers = [0,1,2] is not a layer's number a layer"),
        (serde_json::json!({"kv_source_layers": [0, 1, 2, 3, 4, 5, 7, 7]}), "kv_source_layers[6] = 7 is not an earlier layer"),
        (serde_json::json!({"kv_source_layers": [0, 1, 2, 3, 4, 5, 6, 4]}), "a layer without positions attending to the latents of one with"),
        (serde_json::json!({"kv_source_layers": [0, 0, 1, 3, 4, 5, 6, 7]}), "kv_source_layers[2] = 1 is not an earlier layer that makes its own latents"),
        (serde_json::json!({"kv_source_layers": [0, 0, 2, 3, 4, 4, 0, 7]}), "with layer 4 lending its latents between them"),
        (serde_json::json!({"indexer_types": ["shared", "full"]}), "the first layer's indexer is shared"),
        (serde_json::json!({"indexer_types": ["full", "full"]}), "indexer_types has 2 entries for 8 layers"),
        (serde_json::json!({"indexer_types": ["full", "pooled"]}), "an indexer of type"),
        (serde_json::json!({"index_head_dim": 2}), "an indexer of 2 heads of 2"),
        (serde_json::json!({"mlp_layer_types": ["dense", "latent", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"]}), "mlp_layer_types[1]"),
        (serde_json::json!({"n_group": 2}), "n_group = 2"),
        (serde_json::json!({"topk_group": 2}), "topk_group = 2"),
        (serde_json::json!({"n_shared_experts": 0}), "n_shared_experts = 0"),
        (serde_json::json!({"num_experts_per_tok": 9}), "num_experts_per_tok = 9 of 8 experts"),
        (serde_json::json!({"final_logit_softcapping": 0.0}), "final_logit_softcapping = 0"),
        (serde_json::json!({"scoring_func": "sigmoid", "swiglu_limit": 7.0}), "config keys scoring_func, swiglu_limit are not understood"),
    ] {
        let e = refused(mistral_tiny(keys));
        assert!(e.contains(word), "{word}: {e}");
    }
    // (the wrapper's own keys; a quantization of another format)
    for (key, v, word) in [
        ("audio_config", serde_json::json!({}), "config key audio_config is not understood"),
        ("quantization_config", serde_json::json!({"quant_method": "fp8"}), "weight_block_size"),
        ("quantization_config", serde_json::json!({"quant_method": "awq", "weight_block_size": [128, 128]}), "quantization awq"),
    ] {
        let mut c = mistral_tiny(serde_json::json!({}));
        c[key] = v;
        let e = refused(c);
        assert!(e.contains(word), "{word}: {e}");
    }
    // (the planner's lowering takes its kinds, and this config's widths are not the kernels': refused in words. A model of the kernels' widths lowers:
    // `dynamic::lower`'s test of the random model)
    let Err(e) = crate::dynamic::split::lowered_described(&d, 8, 4096) else { panic!("latents of 12 lowered") };
    assert!(e.msg.contains("latents of 12 + 4") && e.msg.contains("the kernels take"), "{}", e.msg);
}

/// The Mistral Large layout on the CPU reference, a random model of the small config (every tensor of the shape its description gives). A prompt at
/// once, the same prompt a token at a time and a prompt then its next tokens are the same bits (the latent caches, the indexers' keys, the lent picks
/// and the lent latents kept between the calls), and a later token changes no earlier row. Each of the layout's forms is read: scales by position of
/// zero with biases of one are, to the bit, the model with no scale by position, and the scales as drawn are another answer; learned factors of zero
/// are the rotary as it is, to the bit; the lent latents, the lent picks, the positions and the cap each change the answer.
#[test]
fn mistral_large_on_the_reference_steps_as_it_prompts_and_reads_each_of_its_forms() {
    use super::kinds::{Body, Mixer, ModelDesc};
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights and a scale by position's bias near 1)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let near_one = (n.contains("norm") && !n.ends_with(".bias")) || n.ends_with("ssmax_scaling.b");
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if near_one {
                    1.0 + 0.2 * u
                } else {
                    0.6 * u
                }
            })
            .collect()
    }
    // (`edit`: a change to the description before it is loaded; `set`: a value for every element of the tensors whose names end so, in the draw's place)
    let load = |cfg: &serde_json::Value, edit: &dyn Fn(&mut ModelDesc), set: &[(&str, f32)]| -> RefModel {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d.desc);
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let len: usize = shape.iter().product();
            let v = match set.iter().find(|(end, _)| n.ends_with(end)) {
                Some(&(_, x)) => vec![x; len],
                None => draw(n, len),
            };
            Some((shape, v))
        };
        RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let same = |_: &mut ModelDesc| {};
    let on_mla = |d: &mut ModelDesc, f: &dyn Fn(&mut super::kinds::Mla)| {
        for b in d.blocks.iter_mut() {
            if let Body::Mixer(Mixer::Mla(x)) = &mut b.body {
                f(x);
            }
        }
    };
    let run = |cfg: &serde_json::Value, toks: &[u32]| load(cfg, &same, &[]).forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    let a: [u32; 9] = [5, 9, 13, 17, 21, 25, 29, 33, 37];
    let base = mistral_tiny(serde_json::json!({}));
    let rows = run(&base, &a);
    assert_eq!((rows.len(), rows[8].len()), (9, 61));
    assert!(rows.iter().flatten().all(|x| x.is_finite() && x.abs() < 30.0) && rows[8].iter().any(|&x| x != rows[8][0]), "finite, under the cap, not one value");
    // (causal)
    let mut later = a;
    later[8] = 44;
    assert_eq!(rows[..8], run(&base, &later)[..8], "a later token changes no earlier row");
    // (a token at a time, and a prompt then its next tokens: the same bits)
    let mut m = load(&base, &same, &[]);
    let mut by_step = Vec::new();
    for (t, &tok) in a.iter().enumerate() {
        by_step.extend(m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg)));
    }
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&base, &same, &[]);
    let mut parts = m.forward(&a[..5], 0).unwrap();
    parts.extend(m.forward(&a[5..], 5).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // the scale by position: a factor of one is the model without it, the attention's and the indexer's; as drawn it is another answer, and it is
    // the position that scales (the first row, whose factor is the bias, is the one with every scale at zero)
    let unscaled = |d: &mut ModelDesc| {
        on_mla(d, &|x| {
            x.pos_scale = false;
            x.indexer.as_mut().unwrap().pos_scale = false;
        })
    };
    let ones = load(&base, &same, &[("ssmax_scaling.s", 0.0), ("ssmax_scaling.b", 1.0)]).forward(&a, 0).unwrap();
    assert_eq!(ones, load(&base, &unscaled, &[]).forward(&a, 0).unwrap(), "a factor of one");
    assert_ne!(rows[8], ones[8], "the scales as drawn");
    let flat = load(&base, &same, &[("ssmax_scaling.s", 0.0)]).forward(&a, 0).unwrap();
    assert_eq!(rows[0], flat[0], "position 0: the bias alone");
    assert_ne!(rows[8], flat[8], "position 8: the scale times ln 9");
    // the learned frequencies: factors of zero are the rotary as it is
    let plain_rope = |d: &mut ModelDesc| on_mla(d, &|x| x.rope_learned = false);
    let zero = load(&base, &same, &[("lerope.alpha", 0.0)]).forward(&a, 0).unwrap();
    assert_eq!(zero, load(&base, &plain_rope, &[]).forward(&a, 0).unwrap(), "exp(0) = 1");
    assert_ne!(rows[8], zero[8], "the factors as drawn");
    // the positions are read (the rotary and the scales): the same tokens further on are another answer
    assert_ne!(rows[8], load(&base, &same, &[]).forward(&a, 7).unwrap()[8]);
    // the lent latents and the lent picks are read: every layer its own is another answer, and the indexers bite (keeping every token is another)
    assert_ne!(rows[8], run(&mistral_tiny(serde_json::json!({"kv_source_layers": null})), &a)[8], "layer 7 on layer 3's latents");
    assert_ne!(rows[8], run(&mistral_tiny(serde_json::json!({"indexer_types": null})), &a)[8], "layers 2, 5 and 6 on the picks before them");
    let all = run(&mistral_tiny(serde_json::json!({"index_topk": 64})), &a);
    assert_eq!(rows[..4], all[..4], "four tokens kept of four");
    assert_ne!(rows[8], all[8], "four tokens kept of nine");
    // the cap, cap tanh(logit / cap): in f32 and with a cap among the logits' own sizes, the head's product through the formula
    let head = |cap: Option<f32>| {
        move |d: &mut ModelDesc| {
            d.head.softcap = cap;
            d.head.rounding = super::kinds::Rounding::F32;
        }
    };
    let uncapped = load(&base, &head(None), &[]).forward(&a, 0).unwrap();
    let capped = load(&base, &head(Some(0.05)), &[]).forward(&a, 0).unwrap();
    let want: Vec<f32> = uncapped[8].iter().map(|&x| 0.05 * (x / 0.05).tanh()).collect();
    assert!(super::reference::testing::rel(&capped[8], &want) < 1e-5 && super::reference::testing::rel(&capped[8], &uncapped[8]) > 1e-2);
}

/// MiniMax M3 as released (MiniMax-M3.1-Flash's config and header): 60 layers of one attention and a feed-forward. Every attention 64 query heads over 4
/// of 128, its queries and keys normed a head times (1 + weight), the first 64 channels of a head rotated at a base of 10,000,000, and the block-max
/// indexer: 4 index heads of 128, one a key head, keeping 16 blocks of 128 positions, the query's own among them. The first three layers a dense MLP of
/// 12,288, the other 57 a mixture of 128 experts of 3,072 with one shared expert, 4 a token by the sigmoid with a choice bias, their sum doubled; the
/// gpt-oss SwiGLU at 1.702 and a limit of 7 everywhere. The products FP8 with a byte's scale a run of 32, the experts NVFP4 with their runs' scales and
/// the scales' own scale, the routers fp32; the image tower as the release has it; the experts' input scales are left unread, and the checkpoint is read whole.
#[test]
fn minimax_m3_1_flash_describes_its_sparse_attention_its_experts_and_its_stored_formats() {
    use super::kinds::{Act, Body, Clamp, Ffn, IndexForm, Mixer, Norm, Rope, RouterScore};
    let h = fixture("headers/MiniMax-M3.1-Flash.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert!(cfg["text_config"].get("model_type").is_none() && cfg["model_type"] == "minimax_m3_vl");
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let pn = Norm::rms_plus_one(1e-6);
    let mlp = super::kinds::Mlp {
        act: Act::SwigluOai { alpha: 1.702 },
        gated: true,
        bias: false,
        clamp: Some(Clamp::Gate(7.0)),
        scales: None,
        norm: None,
        out_scale: false,
        conv: None,
    };
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.final_norm, d.desc.embed.scale, d.fp8_block), (120, false, pn, 1.0, None));
    assert_eq!((d.desc.hidden, d.desc.vocab, d.desc.rope.as_ref()), (6144, 200_064, Some(&Rope::plain(1e7, 64))));
    assert!(d.desc.mtp.is_empty() && d.desc.vision.is_none() && d.mtp_layers == 0);
    let (mut attentions, mut dense, mut sparse) = (0, 0, 0);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == pn && b.norm_out.is_none() && b.residual == super::kinds::Residual::Add, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.scale), (64, 4, 128, 128, 128f32.powf(-0.5)), "layer {}", i / 2);
                assert_eq!(
                    (a.q_norm, a.k_norm, a.v_norm, a.gate, a.window, a.sinks, a.bias),
                    (Some(pn), Some(pn), None, None, None, false, false),
                    "layer {}",
                    i / 2
                );
                // (the first 64 channels of a head, paired (i, i + 32), 32 angles over a span of 64)
                assert_eq!(a.rope.as_ref(), Some(&Rope::plain(1e7, 64)), "layer {}", i / 2);
                let ix = a.indexer.as_ref().unwrap();
                assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.shared), (4, 128, 16 * 128, 128, false), "layer {}", i / 2);
                assert_eq!(ix.form, IndexForm::Max { norm: pn, local: 1 }, "layer {}", i / 2);
                attentions += 1;
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(i < 6 && *m == mlp, "block {i}: {m:?}");
                assert_eq!(m.not_run(), None);
                dense += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!(
                    (m.experts, m.router.top_k, m.router.renorm, m.router.bias, m.router.scale, m.router.logit_scale),
                    (128, 4, true, true, 2.0, 1.0),
                    "block {i}"
                );
                assert!(
                    m.router.score == RouterScore::Sigmoid && m.router.groups.is_none() && !m.router.hash && m.latent.is_none() && !m.shared_gate,
                    "block {i}"
                );
                assert_eq!((m.expert, m.shared), (mlp, Some(mlp)), "block {i}");
                sparse += 1;
            }
            _ => panic!("block {i}"),
        }
    }
    assert_eq!((attentions, dense, sparse), (60, 3, 57));
    // every tensor the description reads, at the checkpoint's shape and in the stored format the description says
    let have = header_names(&h);
    let tensors = header_tensors(&h);
    let (mut fp8, mut fp4, mut plain) = (0, 0, 0);
    let scale_names: BTreeSet<&String> = d.scales.values().collect();
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        match (dtype.as_str(), d.scales.get(&n)) {
            // (an expert's runs' scales, FP8 themselves, and their own scale: one fp32 number a matrix)
            ("F8_E4M3", Some(g)) if n.ends_with(".weight_scale") => {
                assert_eq!((g, &tensors[g].0, tensors[g].1.len()), (&n.replace(".weight_scale", ".weight_global_scale"), &"F32".to_string(), 0), "{n}");
            }
            // (a product: FP8, a byte's scale a run of 32 columns of a row)
            ("F8_E4M3", Some(s)) => {
                assert_eq!((s, d.shapes.get(&n)), (&format!("{n}_scale_inv"), Some(shape)), "{n}");
                assert_eq!((tensors[s].0.as_str(), &tensors[s].1), ("U8", &vec![shape[0], shape[1] / 32]), "{s}");
                fp8 += 1;
            }
            // (an expert's matrix: two 4-bit values a byte along a row, an FP8 scale a run of 16)
            ("U8", Some(s)) if n.ends_with(".weight_packed") => {
                let want = &d.shapes[&n];
                assert_eq!((s, shape), (&n.replace(".weight_packed", ".weight_scale"), &vec![want[0], want[1] / 2]), "{n}");
                assert_eq!((tensors[s].0.as_str(), &tensors[s].1), ("F8_E4M3", &vec![want[0], want[1] / 16]), "{s}");
                fp4 += 1;
            }
            (_, None) if scale_names.contains(&n) => {}
            (_, None) => {
                let router = n.ends_with("block_sparse_moe.gate.weight") || n.ends_with("e_score_correction_bias");
                let patches = n == "vision_tower.vision_model.embeddings.patch_embedding.weight";
                assert_eq!(dtype, if router || patches { "F32" } else { "BF16" }, "{n} with no scales named");
                assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
                plain += 1;
            }
            (t, s) => panic!("{n}: {t}, scales {s:?}"),
        }
    }
    // (60 layers of q, k, v, o and the indexer's two products, three dense MLPs and 57 shared experts of three matrices; 57 layers of 128 experts of three;
    // 60 layers of two norms and four head norms, 57 routers and their biases, the embedding, the last norm and the head, and the vision tower's 523 tensors)
    assert_eq!((fp8, fp4, plain), (60 * 6 + 3 * 3 + 57 * 3, 57 * 128 * 3, 60 * 6 + 57 * 2 + 3 + 523));
    let l = "language_model.model.layers.59";
    assert_eq!(d.shapes[&format!("{l}.self_attn.index_q_proj.weight")], [4 * 128, 6144]);
    assert_eq!(d.shapes[&format!("{l}.self_attn.index_k_proj.weight")], [128, 6144]);
    assert_eq!(d.shapes[&format!("{l}.block_sparse_moe.experts.127.w2.weight_packed")], [6144, 3072]);
    assert_eq!(
        d.scales[&format!("{l}.block_sparse_moe.shared_experts.up_proj.weight")],
        format!("{l}.block_sparse_moe.shared_experts.up_proj.weight_scale_inv")
    );
    assert!(!d.scales.contains_key(&format!("{l}.block_sparse_moe.gate.weight")) && !d.scales.contains_key("language_model.lm_head.weight"));
    // (left unread: each expert matrix's input scale)
    assert_eq!(d.unread, ["*.input_global_scale"]);
    assert_eq!(have.iter().filter(|n| n.ends_with(".input_global_scale")).count(), 57 * 128 * 3);
    let seeing = d.names().iter().filter(|n| !n.starts_with("language_model.")).count();
    assert!(!d.names().iter().any(|n| n.ends_with(".input_global_scale")));
    assert_eq!((have.len(), d.names().len(), seeing), (89_632, 67_221 + 523, 11 + 32 * 16));
    minimax_tower_is(&d);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
}

/// What MiniMax-M3.1's image tower is in its release (`describe::minimax_tower`): 32 layers 1,280 wide of 16 heads and 5,120 neurons of the exact GELU,
/// LayerNorms at 1e-5, patches of 14 pixels two frames deep with a LayerNorm before the layers and none after, the rotary of three axes (frame, row,
/// column), each row through 6,144 GELU neurons and then a block of 2 x 2 of them through 6,144 more. The kernels run it. A checkpoint of the text model
/// alone has none, and another tower's settings are refused by name.
fn minimax_tower_is(d: &super::describe::Described) {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Splice, TowerLayer, TowerMixer, TowerOut, Twofold};
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!((t.hidden, t.patches), (1280, Patches { channels: 3, patch: 14, frames: 2, merge: 2, frame_major: false, channel_last: false }));
    assert_eq!(t.embed, PatchEmbed::LinearNorm { eps: 1e-5 });
    let mixer = TowerMixer::Triaxial { heads: 16, act: Act::Gelu, theta: 10_000.0 };
    assert_eq!(t.layers, vec![TowerLayer { mixer, inter: 5120, eps: 1e-5 }; 32]);
    assert_eq!(t.projector, TowerOut::Twofold(Twofold { hidden: 6144, act: Act::Gelu, out: 6144 }));
    let place = "]<]start of image[>[]<]image[>[]<]end of image[>[";
    assert_eq!(t.splice, Splice { image_token: 200_025, place, positions: ImagePositions::Sequence, marks: None, after_norm: false });
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len()), (11, 32));
    assert_eq!(roles.tensor(None, "each_down_bias").unwrap(), "multi_modal_projector.linear_2.bias");
    assert_eq!(roles.tensor(Some(31), "o").unwrap(), "vision_tower.vision_model.encoder.layers.31.self_attn.out_proj.weight");
    assert_eq!(d.shapes["patch_merge_mlp.linear_1.weight"], [6144, 4 * 6144]);
    let cfg: serde_json::Value = serde_json::from_str(fixture("headers/MiniMax-M3.1-Flash.json")["config"].as_str().unwrap()).unwrap();
    let text: BTreeSet<String> = d.names().into_iter().filter(|n| n.starts_with("language_model.")).collect();
    let alone = super::describe::describe_held(&cfg, &text).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(alone.tower.is_none() && alone.vision.is_none() && alone.names().iter().all(|n| text.contains(n)));
    let refused = |at: &str, key: &str, x: serde_json::Value, want: &str| {
        let mut c = cfg.clone();
        match at {
            "" => c[key] = x,
            _ => c[at][key] = x,
        }
        let e = describe(&c).err().unwrap_or_else(|| panic!("{key}: described")).msg;
        assert!(e.contains(want), "{key}: {e}");
    };
    refused("vision_config", "rope_mode", "2d".into(), "rope_mode");
    refused("vision_config", "num_channels", 1.into(), "patches of 14 pixels of 1 channels");
    // (a key nobody knows leaves the text model, which reads no images)
    text_alone_by(&cfg, "use_cls");
    refused("", "vision_feature_layer", (-2).into(), "vision_feature_layer");
    refused("", "projector_hidden_act", "silu".into(), "take GELUs");
    refused("", "image_token_index", 200_064.into(), "one of the vocabulary's 200064");
    let blocks = serde_json::json!({"image_token_compression_method": "patch_merge", "spatial_merge_size": 4, "temporal_patch_size": 2});
    refused("", "img_token_compression_config", blocks, "blocks of 4 and 2 frames, where vision_config says 2 and 2");
}

/// A small config of the MiniMax M3 layout with `keys` over its text model's (a key `sparse`: over its `sparse_attention_config`'s; `top`: over the
/// wrapper's): three layers of 4 query heads over 2 of 8 with half a head rotated, the first and the last sparse (2 index heads of 8 keeping 2 blocks of 2
/// positions, the query's own among them), the first a dense MLP and the others 6 experts of 2 a token with a shared expert.
fn minimax_tiny(keys: serde_json::Value) -> serde_json::Value {
    let sparse = serde_json::json!({
        "use_sparse_attention": true, "sparse_index_dim": 8, "sparse_num_index_heads": 2, "sparse_topk_blocks": 2, "sparse_block_size": 2,
        "sparse_score_type": "max", "sparse_init_block": 0, "sparse_local_block": 1, "sparse_attention_freq": [1, 0, 1],
        "sparse_disable_index_value": [1, 1, 1],
    });
    let mut text = serde_json::json!({
        "hidden_size": 32, "intermediate_size": 16, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "vocab_size": 61, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "use_gemma_norm": true, "attention_output_gate": false,
        "rope_theta": 10000000, "rotary_dim": 4, "partial_rotary_factor": 0.5, "hidden_act": "swigluoai", "use_qk_norm": true,
        "tie_word_embeddings": false, "dense_intermediate_size": 48, "shared_intermediate_size": 16, "num_local_experts": 6, "num_experts_per_tok": 2,
    });
    text.as_object_mut().unwrap().extend(
        serde_json::json!({
            "n_shared_experts": 1, "scoring_func": "sigmoid", "use_routing_bias": true, "moe_layer_freq": [0, 1, 1], "qk_norm_type": "per_head",
            "swiglu_alpha": 1.702, "swiglu_limit": 7.0, "routed_scaling_factor": 2.0, "sparse_attention_config": sparse,
        })
        .as_object()
        .unwrap()
        .clone(),
    );
    let mut c = serde_json::json!({
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"], "model_type": "minimax_m3_vl", "image_token_index": 200025, "torch_dtype": "bfloat16",
        "text_config": text,
    });
    let mut keys = keys.as_object().unwrap().clone();
    if let Some(s) = keys.remove("sparse") {
        c["text_config"]["sparse_attention_config"].as_object_mut().unwrap().extend(s.as_object().unwrap().clone());
    }
    if let Some(t) = keys.remove("top") {
        c.as_object_mut().unwrap().extend(t.as_object().unwrap().clone());
    }
    c["text_config"].as_object_mut().unwrap().extend(keys);
    c
}

/// The MiniMax M3 builder reads a config as the release's code does: the norms times the weight where `use_gemma_norm` is unsaid, the whole head rotated at
/// 10,000 where the rotary's keys are, every layer a mixture where `moe_layer_freq` is, no shared expert, no choice bias and an unscaled sum where their
/// keys are, no indexer without a `sparse_attention_config` and none on a layer its list says 0; a quantization_config's formats named as scales; and
/// what it does not know, or what the references do not agree on, is refused by name.
#[test]
fn minimax_m3_reads_its_config_as_the_releases_code_does() {
    use super::kinds::{Act, Attn, Body, Clamp, Ffn, IndexForm, Mixer, Moe, Norm, Rope};
    let attn = |d: &super::describe::Described, layer: usize| -> Attn {
        match &d.desc.blocks[2 * layer].body {
            Body::Mixer(Mixer::Attention(a)) => a.clone(),
            _ => panic!(),
        }
    };
    let moe = |d: &super::describe::Described, layer: usize| -> Moe {
        match &d.desc.blocks[2 * layer + 1].body {
            Body::Ffn(Ffn::Moe(m)) => m.clone(),
            b => panic!("layer {layer}: {b:?}"),
        }
    };
    let d = describe(&minimax_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let pn = Norm::rms_plus_one(1e-6);
    let (a, b) = (attn(&d, 0), attn(&d, 1));
    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.q_norm, a.rope.as_ref()), (4, 2, 8, Some(pn), Some(&Rope::plain(1e7, 4))));
    let ix = a.indexer.as_ref().unwrap();
    assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.form), (2, 8, 4, 2, IndexForm::Max { norm: pn, local: 1 }));
    assert!(b.indexer.is_none() && attn(&d, 2).indexer == a.indexer);
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.act == Act::SwigluOai { alpha: 1.702 } && m.clamp == Some(Clamp::Gate(7.0))));
    let m = moe(&d, 1);
    assert_eq!((m.experts, m.router.top_k, m.router.bias, m.router.scale, m.shared, m.expert.clamp), (6, 2, true, 2.0, Some(m.expert), Some(Clamp::Gate(7.0))));
    assert!(d.scales.is_empty() && d.fp8_block.is_none());
    let l = |n: usize, rest: &str| format!("language_model.model.layers.{n}.{rest}");
    assert_eq!((&d.shapes[&l(0, "self_attn.index_q_proj.weight")], &d.shapes[&l(0, "self_attn.index_k_norm.weight")]), (&vec![16, 32], &vec![8]));
    assert_eq!((&d.shapes[&l(0, "mlp.gate_proj.weight")], &d.shapes[&l(2, "block_sparse_moe.experts.5.w3.weight")]), (&vec![48, 32], &vec![16, 32]));
    assert_eq!(d.shapes[&l(1, "block_sparse_moe.shared_experts.down_proj.weight")], [32, 16]);
    assert!(!d.names().iter().any(|n| n.starts_with(&l(1, "self_attn.index_"))) && d.names().contains(&l(1, "block_sparse_moe.e_score_correction_bias")));
    assert_eq!((d.embed.as_str(), d.head.as_deref()), ("language_model.model.embed_tokens.weight", Some("language_model.lm_head.weight")));
    // (unsaid: the norms times their weights, the whole head rotated at 10,000, every layer a mixture with no shared expert, no choice bias, an unscaled sum)
    let mut plain = minimax_tiny(serde_json::json!({}));
    for key in [
        "use_gemma_norm",
        "rotary_dim",
        "partial_rotary_factor",
        "rope_theta",
        "moe_layer_freq",
        "n_shared_experts",
        "shared_intermediate_size",
        "use_routing_bias",
        "routed_scaling_factor",
        "sparse_attention_config",
        "dense_intermediate_size",
        "use_qk_norm",
        "attention_output_gate",
    ] {
        plain["text_config"].as_object_mut().unwrap().remove(key);
    }
    let p = describe(&plain).unwrap_or_else(|e| panic!("{}", e.msg));
    let (a, m) = (attn(&p, 0), moe(&p, 0));
    assert_eq!((a.q_norm, a.rope.as_ref(), a.indexer.as_ref(), p.desc.final_norm), (Some(Norm::rms(1e-6)), Some(&Rope::plain(1e4, 8)), None, Norm::rms(1e-6)));
    assert_eq!((m.shared, m.router.bias, m.router.scale), (None, false, 1.0));
    assert!(!p.names().iter().any(|n| n.contains("index_") || n.contains("shared_experts") || n.contains("e_score_correction_bias") || n.contains(".mlp.")));
    // (a head's width unsaid is the model's over its heads)
    let mut wide = minimax_tiny(serde_json::json!({"rotary_dim": 8, "partial_rotary_factor": 1.0}));
    wide["text_config"].as_object_mut().unwrap().remove("head_dim");
    assert_eq!(attn(&describe(&wide).unwrap_or_else(|e| panic!("{}", e.msg)), 1).head_dim, 8);
    // (the release's quantization_config: the products FP8 with a scale a run of 32, but the modules it leaves out; the experts' codes, their runs' scales
    // and the scales' own scale)
    let quant = serde_json::json!({"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32], "group_size": 16,
        "moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": ["language_model.model.layers.1.block_sparse_moe.gate", "lm_head", "model.embed_tokens", "vision_tower", "model.layers.2.self_attn.o_proj"]});
    let q = describe(&minimax_tiny(serde_json::json!({"top": {"quantization_config": quant}}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let scale = |n: &str| q.scales.get(n).map(String::as_str);
    for w in ["self_attn.q_proj", "self_attn.index_k_proj", "mlp.down_proj"] {
        assert_eq!(scale(&l(0, &format!("{w}.weight"))), Some(l(0, &format!("{w}.weight_scale_inv")).as_str()), "{w}");
    }
    assert_eq!(
        scale(&l(1, "block_sparse_moe.shared_experts.gate_proj.weight")),
        Some(l(1, "block_sparse_moe.shared_experts.gate_proj.weight_scale_inv").as_str())
    );
    let e = l(1, "block_sparse_moe.experts.3.w1");
    assert!(q.names().contains(&format!("{e}.weight_packed")) && !q.names().contains(&format!("{e}.weight")));
    assert_eq!(scale(&format!("{e}.weight_packed")), Some(format!("{e}.weight_scale").as_str()));
    assert_eq!(scale(&format!("{e}.weight_scale")), Some(format!("{e}.weight_global_scale").as_str()));
    assert_eq!(q.shapes[&format!("{e}.weight_packed")], [16, 32]);
    for left in
        [l(2, "self_attn.o_proj.weight"), l(1, "block_sparse_moe.gate.weight"), l(0, "input_layernorm.weight"), "language_model.lm_head.weight".to_string()]
    {
        assert_eq!(scale(&left), None, "{left}");
    }
    assert_eq!((q.fp8_block, q.desc.blocks.len()), (None, 6));
    let quant_with = |key: &str, v: serde_json::Value| {
        let mut q = quant.clone();
        q[key] = v;
        serde_json::json!({"top": {"quantization_config": q}})
    };
    let sparse = |key: &str, v: serde_json::Value| serde_json::json!({"sparse": {key: v}});
    for (keys, word) in [
        (serde_json::json!({"use_qk_norm": false}), "use_qk_norm"),
        (serde_json::json!({"qk_norm_type": "per_layer"}), "qk_norm_type per_layer"),
        (serde_json::json!({"qk_norm_type": null}), "no qk_norm_type"),
        (serde_json::json!({"attention_output_gate": true}), "attention_output_gate"),
        (serde_json::json!({"num_key_value_heads": 3}), "not whole heads a key head"),
        (serde_json::json!({"partial_rotary_factor": 0.25}), "partial_rotary_factor = 0.25"),
        (serde_json::json!({"rotary_dim": 3}), "rotary_dim = 3"),
        (serde_json::json!({"rope_scaling": {"type": "yarn", "factor": 4.0}}), "rope_scaling"),
        (serde_json::json!({"hidden_act": "silu"}), "hidden_act"),
        (serde_json::json!({"swiglu_limit": 0.0}), "swiglu_limit = 0"),
        (serde_json::json!({"swiglu_alpha": null}), "no swiglu_alpha"),
        (serde_json::json!({"scoring_func": "softmax"}), "scoring_func"),
        (serde_json::json!({"shared_intermediate_size": 32}), "shared_intermediate_size = 32"),
        (serde_json::json!({"moe_layer_freq": [0, 1]}), "moe_layer_freq has 2 entries for 3 layers"),
        (serde_json::json!({"num_experts_per_tok": 7}), "num_experts_per_tok = 7"),
        (serde_json::json!({"dense_intermediate_size": null}), "no dense_intermediate_size"),
        (serde_json::json!({"intermediate_size": null}), "no intermediate_size"),
        (serde_json::json!({"num_mtp_modules": 1}), "config key num_mtp_modules is not understood"),
        (serde_json::json!({"sparse_attention_config": 4}), "sparse_attention_config = 4 is not an object"),
        (sparse("sparse_score_type", "lse".into()), "sparse_score_type lse"),
        (sparse("sparse_init_block", 1.into()), "sparse_init_block = 1"),
        (sparse("sparse_init_tokens", 4.into()), "config key sparse_init_tokens is not understood"),
        (sparse("sparse_num_index_heads", 4.into()), "sparse_num_index_heads = 4 for 2 key heads"),
        (sparse("sparse_disable_index_value", serde_json::json!([1, 1, 0])), "does not say 1 for the sparse layer 2"),
        (sparse("sparse_disable_index_value", serde_json::Value::Null), "does not say 1 for the sparse layer 0"),
        (sparse("sparse_local_block", 3.into()), "keeping 2 blocks of 2, 3 of them the query's own"),
        (sparse("sparse_index_dim", 2.into()), "under a rotary of 4"),
        (sparse("use_sparse_attention", false.into()), "use_sparse_attention"),
        (sparse("sparse_attention_freq", serde_json::json!([1, 1])), "sparse_attention_freq has 2 entries for 3 layers"),
        (sparse("training_stage", "dash".into()), "config key training_stage is not understood"),
        (serde_json::json!({"top": {"num_reward_heads": 2}}), "num_reward_heads = 2"),
        (serde_json::json!({"top": {"dspark_block_size": 7}}), "config key dspark_block_size is not understood"),
        (quant_with("quant_method", "fp8".into()), "where the description reads mxfp8"),
        (quant_with("weight_block_size", serde_json::json!([128, 128])), "weight_block_size [128,128] is not supported"),
        (quant_with("moe_quant_algo", "MXFP4".into()), "the experts' stored format is read as NVFP4"),
        (quant_with("moe_quant_format", serde_json::Value::Null), "the experts' stored format is read as NVFP4"),
        (quant_with("group_size", 32.into()), "group_size"),
        (quant_with("activation_scheme", "static".into()), "activation_scheme"),
        (quant_with("kv_cache_quant_algo", "FP8".into()), "config key kv_cache_quant_algo is not understood"),
    ] {
        let e = describe(&minimax_tiny(keys)).unwrap_err().msg;
        assert!(e.contains(word), "{word}: {e}");
    }
    // (a sparse layer's indexer with no block of its own always kept, and a layer said dense whose flag of the indexer's values is then nothing)
    let free = describe(&minimax_tiny(sparse("sparse_local_block", 0.into()))).unwrap();
    assert_eq!(attn(&free, 0).indexer.unwrap().form, IndexForm::Max { norm: pn, local: 0 });
    assert!(describe(&minimax_tiny(sparse("sparse_disable_index_value", serde_json::json!([1, 0, 1])))).is_ok());
    // (the wrapper's type alone chooses the builder: another wrapper whose text model names no type has none)
    let other = describe(&minimax_tiny(serde_json::json!({"top": {"model_type": "minimax_m2_vl"}}))).unwrap_err().msg;
    assert_eq!(other, "model_type minimax_m2_vl has no description builder yet");
}

/// The MiniMax M3 layout on the CPU reference, a random model of each small config. It is causal, reads the whole context, and steps as it prompts (the
/// indexer's keys are cached a token, its blocks are the positions'). While a query sees no more blocks than its indexer keeps, the sparse layers are the
/// attention without an indexer, to the bit; from the first position of the third block on they are not, at every row; and an indexer that keeps every
/// block is no indexer at any length. The SwiGLU's gain and limit are read, and it is not SiLU's gated pair: the up is shifted. The experts' sum is
/// scaled: at 2 it is, to the bit, the one of a model at 1 whose experts' second matrices are doubled, and not the one whose shared expert's is too.
#[test]
fn minimax_m3_on_the_reference_keeps_blocks_a_key_head_and_shifts_the_up() {
    use super::kinds::{Act, Body, Ffn, ModelDesc};
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights, which are added to 1, near 0)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let x = if n.contains("norm") { 0.2 } else { 0.6 };
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                x * (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            })
            .collect()
    }
    // (`edit`: a change to the description before it is loaded; `w2_x`: a factor on every routed expert's second matrix; `shared_x`: on every shared expert's)
    let load = |cfg: &serde_json::Value, edit: &dyn Fn(&mut ModelDesc), w2_x: f32, shared_x: f32| -> RefModel {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d.desc);
        let src = |n: &str| {
            let shape = d.shapes.get(n)?.clone();
            let x = match n {
                _ if n.ends_with(".w2.weight") => w2_x,
                _ if n.ends_with(".shared_experts.down_proj.weight") => shared_x,
                _ => 1.0,
            };
            Some((shape.clone(), draw(n, shape.iter().product()).into_iter().map(|v| v * x).collect()))
        };
        RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let same = |_: &mut ModelDesc| {};
    let run = |cfg: &serde_json::Value, toks: &[u32]| load(cfg, &same, 1.0, 1.0).forward(toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    let a: [u32; 9] = [5, 9, 13, 17, 21, 25, 29, 33, 37];
    let base = minimax_tiny(serde_json::json!({}));
    let rows = run(&base, &a);
    assert_eq!((rows.len(), rows[8].len()), (9, 61));
    assert!(rows.iter().flatten().all(|x| x.is_finite()) && rows[8].iter().any(|&x| x != rows[8][0]), "finite, and not one value");
    // (causal, and the context is read: the middle layer attends to every token)
    let mut later = a;
    later[8] = 44;
    assert_eq!(rows[..8], run(&base, &later)[..8], "a later token changes no earlier row");
    let mut first = a;
    first[0] = 44;
    assert_ne!(rows[8], run(&base, &first)[8], "the last row reads the first token");
    // (a token at a time, and a prompt then its next tokens: the same bits)
    let mut m = load(&base, &same, 1.0, 1.0);
    let mut by_step = Vec::new();
    for (t, &tok) in a.iter().enumerate() {
        by_step.extend(m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg)));
    }
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&base, &same, 1.0, 1.0);
    let mut parts = m.forward(&a[..5], 0).unwrap();
    parts.extend(m.forward(&a[5..], 5).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // the indexer: 2 blocks of 2 positions kept
    let sparse = |key: &str, v: serde_json::Value| minimax_tiny(serde_json::json!({"sparse": {key: v}}));
    let full = run(&sparse("sparse_attention_freq", serde_json::json!([0, 0, 0])), &a);
    for t in 0..9 {
        assert_eq!(rows[t] == full[t], t < 4, "row {t}: two blocks hold the first four positions");
    }
    assert_eq!(run(&sparse("sparse_topk_blocks", 5.into()), &a), full, "an indexer that keeps every block is none");
    assert_ne!(run(&sparse("sparse_topk_blocks", 4.into()), &a)[8], full[8], "four of five blocks are not the context");
    assert_eq!(run(&sparse("sparse_topk_blocks", 4.into()), &a)[..8], full[..8], "four blocks hold the first eight positions");
    assert_ne!(run(&sparse("sparse_local_block", 2.into()), &a), rows, "the own block and the one before it are another choice than the own and the best");
    // the SwiGLU
    assert_ne!(rows[8], run(&minimax_tiny(serde_json::json!({"swiglu_alpha": 1.0})), &a)[8], "the sigmoid's gain is read");
    assert_ne!(rows[8], run(&minimax_tiny(serde_json::json!({"swiglu_limit": 0.05})), &a)[8], "a limit that bites is another answer");
    let silu = |d: &mut ModelDesc| {
        for b in d.blocks.iter_mut() {
            match &mut b.body {
                Body::Ffn(Ffn::Mlp(m)) => m.act = Act::Silu,
                Body::Ffn(Ffn::Moe(m)) => {
                    m.expert.act = Act::Silu;
                    m.shared = m.shared.map(|s| super::kinds::Mlp { act: Act::Silu, ..s });
                }
                _ => {}
            }
        }
    };
    let gain_one = minimax_tiny(serde_json::json!({"swiglu_alpha": 1.0}));
    assert_ne!(
        run(&gain_one, &a)[8],
        load(&gain_one, &silu, 1.0, 1.0).forward(&a, 0).unwrap()[8],
        "at a gain of 1 the gate is SiLU's and the up is still shifted"
    );
    // the experts' sum, scaled; the shared expert is not
    let unscaled = minimax_tiny(serde_json::json!({"routed_scaling_factor": 1.0}));
    assert_ne!(rows[8], run(&unscaled, &a)[8], "the experts' sum doubled is another answer");
    assert_eq!(rows, load(&unscaled, &same, 2.0, 1.0).forward(&a, 0).unwrap(), "the experts' sum doubled is their second matrices doubled");
    assert_ne!(rows[8], load(&unscaled, &same, 2.0, 2.0).forward(&a, 0).unwrap()[8], "the shared expert is added as it is");
}

/// Hy4 Flash's config as released (the top level with its text model's and its tower's keys), with `text` over the text model's keys and `top` over the top
/// level's. The lists a layer and the n-gram tables' sizes are made as the release has them: a layer of latent attention with the indexer first and on
/// every fourth after layer 1, sliding ones between; a dense feed-forward on the first layer; the tables' sizes the 64 primes past 10,312,000 in order,
/// 16 a layer of the memory.
fn hy4_config(text: serde_json::Value, top: serde_json::Value) -> serde_json::Value {
    let sparse = |l: usize| l == 0 || l % 4 == 1;
    let prime = |n: &u64| (2..).take_while(|i| i * i <= *n).all(|i| n % i != 0);
    let primes: Vec<u64> = (10_312_000u64..).filter(prime).take(64).collect();
    let tables: serde_json::Map<String, serde_json::Value> =
        [2, 12, 22, 32].iter().zip(primes.chunks(16)).map(|(l, p)| (l.to_string(), serde_json::json!([p[..8], p[8..]]))).collect();
    let mut t = serde_json::Map::new();
    for part in [
        serde_json::json!({
            "architectures": ["HYV4FlashForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bitwise_backward_align": true, "bos_token_id": 120000,
            "compressed_indexer_candidate_topk": 2048, "compressed_indexer_compress_ratio": 4, "compressed_indexer_group_topk": 512,
            "compressed_indexer_head_dim": 128, "compressed_indexer_key_pooling": "gated", "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_reuse_fine_indexer": false, "compressed_indexer_skip_fine_select": true, "compressed_indexer_stage2_query_block_size": 8192,
            "compressed_indexer_teacher_pooling_type": "max", "compressed_indexer_triton_pooling_min_groups": 1, "compressed_indexer_use_triton_pooling": true,
            "dsa_skip_attn_post_norm": false, "enable_ihc": true, "enable_lm_head_fp32": true, "engram_embed_random_seed": 1234, "engram_fp8_embedding": false,
            "engram_isolate_fffd_namespace": false, "engram_layer_ids": [2, 12, 22, 32], "engram_max_ngram_size": 3, "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8, "engram_pad_id": 120002, "engram_seed": 0, "engram_tokenizer_name_or_path": null, "engram_vocab_map_path": null,
            "engram_vocab_size": [10312000, 10312000], "eos_token_id": 120025, "fast_op_fp32_linear_gemm": true, "first_k_dense_replace": 1,
        }),
        serde_json::json!({
            "full_nope": false, "gate_groups": 1, "gate_lora_op": "none", "gate_lora_rank": null, "gated_mla": true, "gating_type": "elementwise", "hc_eps": 1e-06,
            "hc_magnitude": 2.0, "hc_mult": 4, "head_dim": 64, "hidden_act": "silu", "hidden_size": 3072, "ihc_kernel_backend": "naive", "index_head_dim": 128,
            "index_n_heads": 16, "index_topk": 2048, "initializer_range": 0.006, "intermediate_size": 13824, "kv_lora_rank": 512, "learnable_sink": true,
            "learnable_sink_init": 0.0, "max_position_embeddings": 1048576, "model_type": "hy_v4_flash", "moe_aux_loss_coeff": 0.0, "moe_intermediate_size": 1536,
            "moe_router_enable_expert_bias": true, "moe_router_use_sigmoid": true, "n_group": 1, "n_routed_experts": 512, "n_shared_experts": 1,
            "norm_topk_prob": true, "num_attention_heads": 32, "num_experts_per_tok": 16, "num_hidden_layers": 42, "num_key_value_heads": 32,
        }),
        serde_json::json!({
            "num_nextn_predict_layers": 0, "o_groups": 1, "o_lora_op": "none", "o_lora_rank": null, "output_router_logits": false, "pad_token_id": 120002,
            "q_lora_rank": 1024, "qk_head_dim": 256, "qk_nope_head_dim": 192, "qk_norm": true, "qk_rope_head_dim": 64, "return_bos_score": true,
            "return_max_logit": true, "rms_norm_eps": 1e-05, "routed_expert_hidden_size": 1536, "routed_scaling_factor": 3.998, "sandwich_norm": true,
            "sliding_window": 512, "swa_num_attention_heads": 64, "swa_qk_head_dim": 256, "swa_qk_nope_head_dim": 192, "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 256, "swiglu_limit": 10.0, "tie_word_embeddings": false, "topk_group": 1, "use_cache": true, "use_compressed_indexer": true,
            "use_dsa": true, "use_grouped_mm": false, "use_mla": true, "v_head_dim": 256, "vocab_size": 120832, "window_size": [511, 0],
        }),
        serde_json::json!({
            "layer_types": (0..42).map(|l| if sparse(l) { "deepseek_sparse_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
            "swa_pattern": (0..42).map(|l| !sparse(l) as usize).collect::<Vec<_>>(),
            "mlp_layer_types": (0..42).map(|l| if l == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>(),
            "indexer_types": vec!["full"; 42],
            "engram_layer_head_vocab_sizes": tables,
            "rope_parameters": {
                "sliding_attention": {"mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000, "rope_type": "default"},
                "deepseek_sparse_attention": {"mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000000, "rope_type": "default"},
            },
        }),
        text,
    ] {
        t.extend(part.as_object().unwrap().clone());
    }
    let vision = serde_json::json!({
        "add_patchemb_bias": true, "anyres_vit_max_image_size": 2048, "attention_backend": "hf_align_sdpa", "attention_dropout": 0.0, "bias_activation_fusion": true,
        "cat_extra_token": 0, "hidden_act": "gelu", "hidden_dropout": 0.0, "hidden_size": 1152, "img_max_token_num": 4096, "intermediate_size": 4304,
        "interpolate_mode": "bilinear", "learnable_mlp_pooling_size": 0, "max_image_size": 2048, "max_vit_seq_len": 16384, "min_image_size": 512,
        "model_type": "hy_v4_flash", "num_attention_heads": 16, "num_channels": 3, "num_hidden_layers": 27, "num_key_value_heads": 16, "out_hidden_size": 3072,
        "packed_seq_alignment": 128, "patch_size": 16, "perceive_post_norm": false, "perceive_pre_norm": true, "projector_type": "rmsnorm_mlp_adapter",
        "remove_prenorm": true, "resize_resolution": 2048, "rms_norm_eps": 1e-05, "rope_2d_percent": 1.0, "rope_2d_theta": 10000.0, "spatial_merge_size": 2,
        "spatial_patch_size": 1, "temporal_patch_size": 1, "text_hidden_size": 3072, "video_max_image_size": 768, "video_min_image_size": 256,
        "video_spatial_compression": false, "video_temporal_compression": false, "vision_full_attention": false,
    });
    let mut c = serde_json::json!({
        "architectures": ["HYV4FlashForConditionalGeneration"], "dtype": "bfloat16", "image_end_token_id": 120119, "image_newline_token_id": 120121,
        "image_start_token_id": 120118, "image_token_id": 120120, "model_type": "hy_v4_flash", "processor_class": "HYV4FlashProcessor", "spatial_merge_size": 2,
        "transformers_version": "5.23.0", "video_end_token_id": 120123, "video_start_token_id": 120122, "video_token_id": 120124, "vision_start_token_id": 120118,
        "dfly_block_size": 6, "dfly_mtp_fusion": "slot0", "dfly_target_index_topk": 2048, "dfly_context_local_window": null, "dfly_enable_hidden_correction": true,
        "dfly_num_hidden_layers": 5, "dfly_mask_token_id": 120009, "dfly_target_index_layer": [25, 29, 33, 37, 41], "dfly_target_kv_layers": [25, 29, 33, 37, 41],
    });
    c.as_object_mut().unwrap().extend(top.as_object().unwrap().clone());
    c["text_config"] = serde_json::Value::Object(t);
    c["vision_config"] = vision;
    c
}

/// Hy4 Flash's released config describes: every key of it read, the text model's and the top level's; 12 layers of latent attention with the
/// compressed indexer and 30 in a window, each sort with its own heads and rotary, sinks and the gate of the block's input; a dense feed-forward on the
/// first layer and experts in a latent on the rest; four residual streams that do not mix; the n-gram memory a block before the attention of four
/// layers, numbered from 1; the hyper-head and fp32 logits. The drafter and the vision tower are left, by name: no draft head is described. The counts
/// are the config's: a model of other layers says its own. The executor lowers every part of it, the n-gram memory too (`lower::latent_streams`). (Until
/// every part had a kind the builder refused here and named the parts that had none: the latent attention's sinks and window, the compressed indexer,
/// the streams, the memory's form; until the executor ran each, it named the first it had no operation for.)
#[test]
fn hy4_flashs_released_config_is_read_and_described_part_by_part() {
    use super::describe::keys_named;
    use super::kinds::{Act, Body, Clamp, Collapse, Ffn, GateFrom, IndexForm, Mixer, NgramForm, Norm, OutGate, Residual, RopeScaling, RopeStyle, Rounding};
    use super::kinds::{RouterScore, TableAt};
    let none = || serde_json::json!({});
    let c = hy4_config(none(), none());
    let keys = |v: &serde_json::Value| v.as_object().unwrap().len();
    assert_eq!((keys(&c), keys(&c["text_config"]), keys(&c["vision_config"])), (25, 110, 41), "every key of the release's config.json");
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.convention, d.mtp_layers), (88, 3072, 120832, "Hunyuan", 0));
    let norm = Norm::rms(1e-5);
    let gate = Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None });
    let (mut l, mut sparse, mut sliding, mut dense, mut experts, mut memory) = (0usize, 0, 0, 0, 0, Vec::new());
    for (i, b) in d.desc.blocks.iter().enumerate() {
        match &b.body {
            Body::Ngram(n) => {
                assert!(b.residual == Residual::Add && b.norm_out.is_none() && b.norm_in == Norm::rms(0.0078125), "block {i}");
                assert_eq!((n.order, n.heads, n.dim, n.base, n.vocab, n.eos, n.streams, n.conv), (3, 8, 1536, 10_312_000, 120832, 120002, 4, 0), "block {i}");
                assert_eq!(
                    (n.seed, n.index, n.form, n.table, n.norm),
                    (10007 * (l as u64 + 1), memory.len(), NgramForm::EngramNormed, TableAt::Host, b.norm_in)
                );
                assert!(matches!(d.desc.blocks[i + 1].body, Body::Mixer(_)), "block {i}: before its layer's attention");
                memory.push(l + 1);
                continue;
            }
            Body::Mixer(Mixer::Mla(x)) => {
                let is_sparse = l == 0 || l % 4 == 1;
                assert_eq!((x.q_lora, x.kv_lora, x.nope, x.rope_dim, x.v_dim, x.scale), (Some(1024), 512, 192, 64, 256, 1.0 / 16.0), "layer {l}");
                assert!(x.sinks && x.gate == gate && x.head_mix == 0 && x.absorbed && !x.pos_scale && x.kv_from.is_none() && !x.rope_learned, "layer {l}");
                assert!(x.q_norm == norm && x.kv_norm == norm && b.norm_in == norm && b.norm_out == Some(norm), "layer {l}");
                let r = x.rope.as_ref().unwrap();
                assert_eq!((r.dim, r.style, &r.scaling, r.mrope), (64, RopeStyle::Interleaved, &RopeScaling::None, Some([12, 10, 10])), "layer {l}");
                if is_sparse {
                    let ix = x.indexer.as_ref().unwrap();
                    assert_eq!((x.heads, x.window, r.theta), (32, None, 1e7), "layer {l}");
                    assert_eq!(
                        (ix.heads, ix.head_dim, ix.top_k, ix.block, ix.shared, ix.rope, ix.rope_style),
                        (16, 128, 2048, 4, false, 64, None),
                        "layer {l}"
                    );
                    assert!(ix.form == IndexForm::Grouped { key: norm, pool: norm } && ix.q_in.is_none() && !ix.pos_scale, "layer {l}");
                    sparse += 1;
                } else {
                    assert_eq!((x.heads, x.window, r.theta), (64, Some(512), 1e4), "layer {l}");
                    assert!(x.indexer.is_none(), "layer {l}");
                    sliding += 1;
                }
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(l == 0 && m.gated && !m.bias && m.clamp.is_none() && m.act == Act::Silu && b.norm_out == Some(norm), "layer {l}");
                dense += 1;
                l += 1;
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.routers, r.expert_scale, r.bias, r.renorm, r.scale), (512, 16, 1, false, true, true, 3.998), "layer {l}");
                assert!(r.score == RouterScore::Sigmoid && !r.hash && r.groups.is_none() && !m.shared_gate && b.norm_out == Some(norm), "layer {l}");
                assert!(matches!(m.expert.clamp, Some(Clamp::Gate(limit)) if limit == 10.0) && m.shared.is_some_and(|s| s.clamp.is_none()), "layer {l}");
                let lt = m.latent.as_ref().unwrap();
                assert!(lt.dim == 1536 && lt.norm_in.is_none() && lt.expert_norm.is_none() && lt.norm_out.is_none(), "layer {l}");
                experts += 1;
                l += 1;
            }
            b => panic!("block {i}: {b:?}"),
        }
        let Residual::Streams(s) = b.residual else { panic!("block {i}") };
        assert_eq!(
            (s.streams, s.sinkhorn_iters, s.eps, s.norm_eps, s.rounding, s.lagged, s.eps_outside, s.apart),
            (4, 0, 1e-6, 1e-5, Rounding::Once, false, false, Some(2.0))
        );
    }
    assert_eq!((l, sparse, sliding, dense, experts, memory), (42, 12, 30, 1, 41, vec![2, 12, 22, 32]));
    let h = d.desc.head;
    assert!(!h.tied && !h.correction && h.rounding == Rounding::F32 && h.softcap.is_none() && h.scale == 1.0);
    assert_eq!((h.collapse, d.desc.embed.streams, d.desc.final_norm), (Collapse::Weighted { eps: 1e-6, norm_eps: 1e-5 }, 4, norm));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("model.embed_tokens.weight", "model.norm.weight", Some("lm_head.weight")));
    // (the drafter and the tower: left by name, nothing of either described or read)
    assert!(d.desc.mtp.is_empty() && d.mtp.is_empty() && d.desc.vision.is_none() && d.scales.is_empty() && d.fp8_block.is_none());
    assert_eq!(d.unread, ["vit.", "model.dfly_layers."]);
    assert!(!d.names().iter().any(|n| n.starts_with("vit.") || n.contains("dfly")));
    // (the counts are the config's: a model of other layers says its own; a layer's names as the readers fold them; one layer for every draft layer's picks)
    let primes = |from: usize, n: usize| -> Vec<u64> {
        let prime = |n: &u64| (2..).take_while(|i| i * i <= *n).all(|i| n % i != 0);
        (10_312_000u64..).filter(prime).skip(from).take(n).collect()
    };
    let small = hy4_config(
        serde_json::json!({
            "num_hidden_layers": 3, "layer_types": ["sparse", "sliding_attention", "indexed_attention"], "swa_pattern": [0, 1, 0], "indexer_types": null,
            "mlp_layer_types": ["dense", "dense", "sparse"], "first_k_dense_replace": 2, "n_routed_experts": 32, "sliding_window": 64, "window_size": [63, 0],
            "engram_layer_ids": [3], "engram_layer_head_vocab_sizes": {"3": [primes(0, 8), primes(8, 8)]},
        }),
        serde_json::json!({"dfly_num_hidden_layers": 1, "dfly_target_index_layer": 2, "dfly_target_kv_layers": [2]}),
    );
    let small = describe(&small).unwrap_or_else(|e| panic!("{}", e.msg));
    let sorts: Vec<String> = small
        .desc
        .blocks
        .iter()
        .map(|b| match &b.body {
            Body::Ngram(n) => format!("memory {}", n.seed / 10007),
            Body::Mixer(Mixer::Mla(x)) if x.indexer.is_some() => "indexed".into(),
            Body::Mixer(Mixer::Mla(x)) => format!("window {}", x.window.unwrap()),
            Body::Ffn(Ffn::Mlp(_)) => "dense".into(),
            Body::Ffn(Ffn::Moe(m)) => format!("experts {}", m.experts),
            b => panic!("{b:?}"),
        })
        .collect();
    assert_eq!(sorts, ["indexed", "dense", "window 64", "dense", "memory 3", "indexed", "experts 32"]);
    // (the text model alone, its keys at the top level, with no memory: no drafter's keys are asked for, nor the tables')
    let mut flat = c["text_config"].clone();
    for key in ["engram_layer_ids", "engram_layer_head_vocab_sizes", "engram_vocab_size"] {
        flat[key] = serde_json::Value::Null;
    }
    let flat = describe(&flat).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(flat.desc.blocks.len() == 84 && !flat.desc.blocks.iter().any(|b| matches!(b.body, Body::Ngram(_))));
    // (the forms the config can turn: no norm of a block's output; none of the attention's on the layers with the indexer; no limit, no latent)
    let bare = describe(&hy4_config(serde_json::json!({"sandwich_norm": false, "swiglu_limit": 0.0, "enable_lm_head_fp32": false}), none())).unwrap();
    assert!(bare.desc.blocks.iter().all(|b| b.norm_out.is_none()) && bare.desc.head.rounding == Rounding::Once);
    assert!(!bare.names().iter().any(|n| n.contains("post_proj_norm") || n.contains("combine_output_norm") || n.contains("post_fc2_norm")));
    assert!(bare.desc.blocks.iter().all(|b| !matches!(&b.body, Body::Ffn(Ffn::Moe(m)) if m.expert.clamp.is_some())));
    let skip = describe(&hy4_config(serde_json::json!({"dsa_skip_attn_post_norm": true}), none())).unwrap();
    let normed = |b: &super::kinds::Block| matches!(&b.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.is_none() == b.norm_out.is_some());
    assert!(skip.desc.blocks.iter().filter(|b| matches!(b.body, Body::Mixer(_))).all(normed));
    // (what the builder itself still refuses: a form the readers do not compute or the kinds do not say, in words)
    for (text, want) in [
        (serde_json::json!({"engram_fp8_embedding": true}), "engram_fp8_embedding = true is not supported (only false"),
        (
            serde_json::json!({"engram_layer_ids": [2], "engram_layer_head_vocab_sizes": {"2": [primes(1, 8), primes(9, 8)]}}),
            "layer 2's tables are not the primes 1 to 16 past 10312000 in order (10312007 to ",
        ),
    ] {
        let e = describe(&hy4_config(text.clone(), none())).expect_err("refused").msg;
        assert!(e.starts_with("hy_v4_flash: ") && e.contains(want) && keys_named(&e).is_empty(), "{text}: {e}");
    }
    // (run: the executor has an operation for every part (the streams that do not mix, the sinks, the sliding layers' window, the indexer of groups and the
    // n-gram memory: `lower::latent_streams`) and a loader of the layout)
    assert_eq!(crate::dynamic::split::not_run(&d), None);
    assert!(crate::dynamic::split::loader(&d).is_ok());
    // (the release lowers: its 42 layers, 12 with the indexer of groups, 54 rings; the memory before the attention of the layers the config numbers 2, 12, 22
    // and 32: its rows through the checkpoint's compressed vocabulary, each table's row normed, its keys' and value's product and its normed add, the pad
    // token adding nothing; a state of the last two ids each, its table on the host)
    use crate::dynamic::{Op, Slot};
    let low = crate::dynamic::split::lowered_described(&d, 42, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    let groups = low.layers.iter().flatten().filter(|o| matches!(o, Op::Mla(a) if a.indexer.as_ref().is_some_and(|x| x.groups.is_some()))).count();
    assert_eq!((low.layers.len(), groups, low.rings.len()), (42, 12, 54));
    let mut at = Vec::new();
    for (l, ops) in low.layers.iter().enumerate() {
        let Some(Op::NgramRows(r)) = ops.first() else { continue };
        let Some(Op::NgramAdd(a)) = ops.get(2) else { panic!("layer {l}: {:?}", ops.get(2)) };
        assert!(matches!(ops[1], Op::Linear { x: Slot::In, y: Slot::Gu, .. }) && matches!(ops[3], Op::StreamsPre { .. }), "layer {l}");
        assert_eq!((r.order, r.per, r.row, r.eos, r.segments, r.map.is_some(), r.norm.is_some()), (3, 8, 96, 120002, false, true, true), "layer {l}");
        assert!(a.conv.is_none() && !a.plus_one && a.eps == 0.0078125 && a.normed.is_some_and(|x| x.pad == 120002), "layer {l}");
        assert!(low.states[r.hist] == 8 && low.mats[r.table].cols == 96 && low.host.contains(&r.table), "layer {l}");
        at.push(l);
    }
    assert_eq!((at, low.states.len(), low.host.len()), (vec![1, 11, 21, 31], 4, 4));
    // (its rows in In; its products in Gu, which the dense MLP's gate and up are wider than)
    assert_eq!((low.width(Slot::In), low.width(Slot::Gu)), (1536, 2 * 13824));
}

/// Hy4-flash's released header: the description reads every tensor of the text model, each at the shape the checkpoint stores it in (the compressed
/// vocabulary's length is the checkpoint's own, and no key of the config's) and in the type it is released in; what it does not read is the drafter's
/// and the vision tower's, each by its prefix, and nothing else. The streams' weights, the sinks, the routers' choice bias and the indexer's four
/// pooling tensors are fp32, the compressed vocabulary int32, the rest bf16.
#[test]
fn hy4_flash_describes_its_text_models_whole_checkpoint() {
    use super::describe::Source;
    let h = fixture("headers/Hy4-flash.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert_eq!(cfg, hy4_config(serde_json::json!({}), serde_json::json!({})), "the release's config is the one the tests of the builder read");
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let (have, tensors) = (header_names(&h), header_tensors(&h));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let left: Vec<&String> = have.iter().filter(|n| !d.names().contains(*n)).collect();
    let (tower, drafter) = (left.iter().filter(|n| n.starts_with("vit.")).count(), left.iter().filter(|n| n.starts_with("model.dfly_layers.")).count());
    assert_eq!((have.len(), d.names().len(), tower, drafter, left.len()), (1964, 1436, 441, 87, 528));
    let fp32 = |n: &str| {
        let ends = ["learnable_sink_param", "e_score_correction_bias", "intra_group_ape", "key_gate_projection.weight", "key_value_projection.weight"];
        n.contains(".hc_pre.") || n.contains("hc_head.") || n.ends_with("compressed_indexer.key_norm.weight") || ends.iter().any(|e| n.ends_with(e))
    };
    for n in d.names() {
        let (dtype, shape, _) = &tensors[&n];
        if n.ends_with("engram_layer.lookup_table") {
            assert_eq!((dtype.as_str(), shape, d.shapes.get(&n)), ("I32", &vec![120818], None), "{n}");
            continue;
        }
        assert_eq!(d.shapes.get(&n), Some(shape), "{n}");
        assert_eq!(dtype, if fp32(&n) { "F32" } else { "BF16" }, "{n}");
    }
    // (blocks: layer 0's attention and MLP; layer 1's memory, attention with the indexer and experts; layer 2's attention in a window)
    let role = |b: usize, r: &str| d.blocks[b].iter().find(|(x, _)| x == r).unwrap_or_else(|| panic!("block {b}: no {r}")).1.clone();
    let at = |l: usize, n: &str| format!("model.layers.{l}.{n}");
    assert_eq!(role(0, "sinks"), Source::Tensor(at(0, "self_attn.learnable_sink_param")));
    assert_eq!(role(0, "g"), Source::Tensor(at(0, "self_attn.linear_gate.weight")));
    assert_eq!(role(0, "indexer_pool_ape"), Source::Tensor(at(0, "self_attn.compressed_indexer.intra_group_ape")));
    assert_eq!(role(0, "hc_fn"), Source::Tensor(at(0, "hc_attn_layer.hc_pre.hc_fn")));
    assert_eq!((d.shapes[&at(0, "hc_attn_layer.hc_pre.hc_fn")].clone(), d.shapes[&at(0, "hc_mlp_layer.hc_pre.hc_scale")].clone()), (vec![8, 12288], vec![2]));
    assert_eq!(role(1, "norm_out"), Source::Tensor(at(0, "mlp.post_fc2_norm.weight")));
    assert_eq!(role(2, "ngram"), Source::Tensor(at(1, "engram_layer.multi_head_embedding.embedding.weight")));
    assert_eq!(d.shapes[&at(1, "engram_layer.multi_head_embedding.embedding.weight")], [164_994_380, 96]);
    assert_eq!(d.shapes[&at(31, "engram_layer.multi_head_embedding.embedding.weight")], [165_008_942, 96]);
    assert_eq!(role(2, "ngram_map"), Source::Tensor(at(1, "engram_layer.lookup_table")));
    let rows = |pat: &str, n: usize| Source::Rows((0..n).map(|s| at(1, &pat.replace("{S}", &s.to_string()))).collect());
    assert_eq!(role(2, "ngram_norm"), rows("engram_layer.lookup_per_head_norms.{S}.weight", 16));
    assert_eq!(role(2, "norm_in"), rows("engram_layer.norm_query.{S}.weight", 4));
    assert_eq!(role(2, "stream_scale"), rows("engram_layer.unified_per_hc_scales.{S}", 4));
    let Source::Rows(mut kv) = rows("engram_layer.key_projs.{S}.weight", 4) else { unreachable!() };
    kv.push(at(1, "engram_layer.value_proj.weight"));
    assert_eq!(role(2, "kv"), Source::Rows(kv));
    assert!(
        d.blocks[3].iter().any(|(r, _)| r == "indexer_wk") && !d.blocks[5].iter().any(|(r, _)| r.starts_with("indexer_")),
        "a sliding layer has no indexer"
    );
    assert_eq!(
        (d.shapes[&at(2, "self_attn.q_b_proj.weight")].clone(), d.shapes[&at(1, "self_attn.q_b_proj.weight")].clone()),
        (vec![16384, 1024], vec![8192, 1024])
    );
    assert_eq!(role(4, "experts_gate_up"), Source::Tensor(at(1, "mlp.experts.gate_up_proj")));
    assert_eq!(
        (d.shapes[&at(1, "mlp.experts.gate_up_proj")].clone(), d.shapes[&at(1, "mlp.experts.down_proj")].clone()),
        (vec![512, 3072, 1536], vec![512, 1536, 1536])
    );
    let extra = |r: &str| d.extra.iter().find(|(x, _)| x == r).unwrap().1.clone();
    assert_eq!(extra("out_hc_fn"), Source::Tensor("model.hc_head.hc_head_fn".into()));
}

/// The Hy4 builder holds each key to what the family's readers compute: a setting of another form is refused by its key before the parts are, a key
/// nobody knows by its name (the top level's and the text model's together), and a list that is not the layers', a sort that is no layer's, a width
/// that is not the form's, a table or a drafter's layer that cannot be, in words.
#[test]
fn hy4_flash_holds_every_key_to_the_form_its_readers_compute() {
    use super::describe::keys_named;
    let refusal = |text: serde_json::Value, top: serde_json::Value| describe(&hy4_config(text, top)).expect_err("refused").msg;
    for (text, want) in [
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act = \"gelu\" is not supported (only \"silu\")"),
        (serde_json::json!({"gated_mla": false}), "gated_mla = false is not supported"),
        (serde_json::json!({"gating_type": "headwise"}), "gating_type = \"headwise\" is not supported (only \"elementwise\")"),
        (serde_json::json!({"learnable_sink": false}), "learnable_sink = false is not supported"),
        (serde_json::json!({"enable_ihc": false}), "enable_ihc = false is not supported"),
        (serde_json::json!({"use_compressed_indexer": false}), "use_compressed_indexer = false is not supported"),
        (serde_json::json!({"compressed_indexer_key_pooling": "mean"}), "compressed_indexer_key_pooling = \"mean\" is not supported (only \"gated\")"),
        (serde_json::json!({"compressed_indexer_skip_fine_select": false}), "compressed_indexer_skip_fine_select = false is not supported"),
        (serde_json::json!({"index_head_dim": 64}), "index_head_dim = 64 is not supported (only 128)"),
        (serde_json::json!({"o_lora_rank": 256}), "o_lora_rank = 256 is not supported (only null)"),
        (serde_json::json!({"qk_norm": false}), "qk_norm = false is not supported"),
        (serde_json::json!({"full_nope": true}), "full_nope = true is not supported"),
        (serde_json::json!({"use_mla": false}), "use_mla = false is not supported"),
        (serde_json::json!({"n_group": 2}), "n_group = 2 is not supported (only 1)"),
        (serde_json::json!({"moe_router_use_sigmoid": false}), "moe_router_use_sigmoid = false is not supported"),
        (serde_json::json!({"swa_qk_rope_head_dim": 32}), "swa_qk_rope_head_dim = 32 is not supported (only 64, qk_rope_head_dim"),
        (serde_json::json!({"qk_head_dim": 128}), "qk_head_dim = 128 is not supported (only 256, qk_nope_head_dim + qk_rope_head_dim)"),
        (serde_json::json!({"head_dim": 256}), "head_dim = 256 is not supported (only 64, qk_rope_head_dim"),
        (serde_json::json!({"num_key_value_heads": 1}), "num_key_value_heads = 1 is not supported (only 32, num_attention_heads"),
        (serde_json::json!({"layer_types": ["sparse", "sliding_attention"]}), "2 layer_types for 42 layers"),
        (serde_json::json!({"num_hidden_layers": 2, "layer_types": ["sparse", "full_attention"]}), "layer 1 is of type \"full_attention\" (only deepseek_sparse_attention"),
        (serde_json::json!({"swa_pattern": vec![0; 42]}), "swa_pattern is not layer_types'"),
        (serde_json::json!({"indexer_types": (0..42).map(|l| if l == 5 { "shared" } else { "full" }).collect::<Vec<_>>()}), "indexer_types is not \"full\" for each of the 42"),
        (serde_json::json!({"window_size": [512, 0]}), "window_size = [512,0] is not supported (only [511, 0]"),
        (
            serde_json::json!({"rope_parameters": {"rope_theta": 10000, "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 4096}}),
            "rope_type yarn is not supported (only default)",
        ),
        (serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_theta": 10000}}}), "rope_parameters has no rotary for the deepseek_sparse_attention layers"),
        (serde_json::json!({"rope_parameters": {"rope_theta": 10000, "mrope_section": [16, 8, 4]}}), "mrope_section [16, 8, 4] is not the 32 angles of qk_rope_head_dim"),
        (serde_json::json!({"rope_parameters": {"mrope_section": [12, 10, 10], "mrope_interleaved": false}}), "mrope_interleaved = false is not supported"),
        (serde_json::json!({"rope_parameters": {"sparse": {"rope_theta": 10000}, "sliding_attention": {}, "rope_theta": 10}}), "rope_parameters has rope_theta beside"),
        (serde_json::json!({"compressed_indexer_compress_ratio": 3}), "compressed_indexer_compress_ratio = 3 is not supported (only 2, 4, 8 or 16"),
        (
            serde_json::json!({"index_topk": 1024}),
            "index_topk = 1024 and compressed_indexer_candidate_topk = 2048, where both are compressed_indexer_group_topk x compressed_indexer_compress_ratio (2048)",
        ),
        (serde_json::json!({"hc_mult": 0}), "0 residual streams"),
        (serde_json::json!({"mlp_layer_types": ["dense"]}), "1 mlp_layer_types for 42 layers"),
        (serde_json::json!({"first_k_dense_replace": 3}), "first_k_dense_replace = 3, where mlp_layer_types has 1 dense layers"),
        (serde_json::json!({"num_experts_per_tok": 600}), "600 of 512 experts a token"),
        (serde_json::json!({"routed_scaling_factor": null}), "no routed_scaling_factor"),
        (serde_json::json!({"num_nextn_predict_layers": 1}), "num_nextn_predict_layers = 1 is not supported (only 0"),
        (serde_json::json!({"num_nextn_predict_layers": null}), "no num_nextn_predict_layers"),
        (serde_json::json!({"engram_layer_ids": [0, 12]}), "engram_layer_ids names layer 0: the layers numbered from 1, 1 to 42"),
        (serde_json::json!({"engram_layer_ids": [2, 43]}), "engram_layer_ids names layer 43"),
        (serde_json::json!({"engram_layer_ids": [2, 2]}), "names a layer twice"),
        (serde_json::json!({"engram_layer_ids": [3]}), "engram_layer_head_vocab_sizes has no tables for layer 3 (2 orders of 8 sizes)"),
        (serde_json::json!({"engram_vocab_size": [10312000, 10400000]}), "layer 2's table of 10312177 rows is not past engram_vocab_size (10400000)"),
        (serde_json::json!({"engram_n_head_per_ngram": 7}), "an n-gram memory of orders up to 3, 7 heads an order over 768 values"),
        (serde_json::json!({"engram_pad_id": 120832}), "engram_pad_id 120832 of 120832"),
        (
            serde_json::json!({"qk_rope_head_dim": 256, "swa_qk_rope_head_dim": 256, "head_dim": 256, "qk_head_dim": 448, "swa_qk_head_dim": 448,
                "rope_parameters": {"rope_theta": 10000}}),
            "qk_rope_head_dim = 256 is past the indexer's keys of 128",
        ),
    ] {
        let e = refusal(text.clone(), serde_json::json!({}));
        assert!(e.starts_with("hy_v4_flash") && e.contains(want), "{text}: {e}");
        assert!(!e.contains("its config is read"), "{text}: refused at the key, before the parts: {e}");
    }
    // (the drafter's keys, the top level's)
    for (top, want) in [
        (serde_json::json!({"dfly_mtp_fusion": "concat"}), "dfly_mtp_fusion = \"concat\" is not supported (only \"slot0\")"),
        (serde_json::json!({"dfly_enable_hidden_correction": false}), "dfly_enable_hidden_correction = false is not supported"),
        (serde_json::json!({"dfly_enable_ihc": true}), "dfly_enable_ihc = true is not supported"),
        (serde_json::json!({"dfly_block_size": null}), "a drafter without its dfly_block_size"),
        (serde_json::json!({"dfly_mask_token_id": 120832}), "or its dfly_mask_token_id (a token of the vocabulary)"),
        (serde_json::json!({"dfly_target_index_topk": 1024}), "dfly_target_index_topk = 1024 is not supported (only index_topk, 2048"),
        (serde_json::json!({"dfly_target_index_layer": [25]}), "dfly_target_index_layer is not a layer of the model for each of the 5 draft layers"),
        (
            serde_json::json!({"dfly_target_kv_layers": [25, 29, 33, 37, 40]}),
            "dfly_target_kv_layers names layer 40: a layer of latent attention with the indexer, 1 to 41",
        ),
        (serde_json::json!({"dfly_target_kv_layers": [25, 25, 33, 37, 41]}), "dfly_target_kv_layers names a layer twice"),
        (serde_json::json!({"dfly_attn_post_proj_norm": "rms"}), "dfly_attn_post_proj_norm is not true or false"),
    ] {
        let e = refusal(serde_json::json!({}), top.clone());
        assert!(e.starts_with("hy_v4_flash: ") && e.contains(want), "{top}: {e}");
        assert!(!e.contains("its config is read"), "{top}: refused at the key, before the parts: {e}");
    }
    // (a key no builder knows is named, the top level's and the text model's, with every other one, before the parts are)
    let e = refusal(serde_json::json!({"attn_merger_rank": 16}), serde_json::json!({"dfly_new_setting": 1, "quantization_config": {}}));
    assert_eq!(keys_named(&e), ["dfly_new_setting", "quantization_config", "attn_merger_rank"], "{e}");
}

/// A small config of the Hy4 Flash layout with `keys` over the text model's: four layers of hidden 32 on two residual streams, the first and the third
/// of latent attention with the compressed indexer (4 heads; groups of 4 tokens, two closed groups and the query's own kept: 12 tokens), the second and
/// the fourth in a window of 6 tokens (2 heads); a dense feed-forward on the first layer and 8 experts in a latent of 12 on the others; the n-gram
/// memory on the layer the config numbers 2 (four tables of 53, 59, 61 and 67 rows of 4); a drafter of one layer, which the description leaves.
fn hy4_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut text = serde_json::json!({
        "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 64, "max_position_embeddings": 4096,
        "layer_types": ["deepseek_sparse_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention"], "swa_pattern": [0, 1, 0, 1],
        "indexer_types": ["full", "full", "full", "full"], "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "first_k_dense_replace": 1,
        "num_attention_heads": 4, "num_key_value_heads": 4, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "qk_head_dim": 8, "head_dim": 4, "v_head_dim": 6,
        "q_lora_rank": 12, "kv_lora_rank": 10, "swa_num_attention_heads": 2, "swa_qk_nope_head_dim": 4, "swa_qk_rope_head_dim": 4, "swa_qk_head_dim": 8,
        "swa_v_head_dim": 6, "sliding_window": 6, "window_size": [5, 0],
    });
    let rest = serde_json::json!({
        "rope_parameters": {"deepseek_sparse_attention": {"rope_theta": 10000000, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}},
        "index_topk": 12, "compressed_indexer_candidate_topk": 12, "compressed_indexer_group_topk": 3, "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_num_attention_heads": 2, "hc_mult": 2, "intermediate_size": 48, "moe_intermediate_size": 16, "routed_expert_hidden_size": 12,
        "n_routed_experts": 8, "num_experts_per_tok": 2,
        "engram_layer_ids": [2], "engram_layer_head_vocab_sizes": {"2": [[53, 59], [61, 67]]}, "engram_vocab_size": [50, 50], "engram_n_embed_per_ngram": 8,
        "engram_n_head_per_ngram": 2, "engram_pad_id": 60,
    });
    for part in [rest, keys] {
        text.as_object_mut().unwrap().extend(part.as_object().unwrap().clone());
    }
    let top = serde_json::json!({
        "dfly_num_hidden_layers": 1, "dfly_target_index_layer": [2], "dfly_target_kv_layers": [2], "dfly_mask_token_id": 9, "dfly_target_index_topk": 12,
    });
    hy4_config(text, top)
}

/// The Hy4 Flash layout on the CPU reference: a random model of the small config, every tensor of the shape its description gives and in the form the
/// checkpoint stores it (the memory's keys and value apart, a norm a table and a stream apart), its compressed vocabulary a tensor shorter than the
/// vocabulary. Over a prompt of 45 tokens, the pad token and a token past the map among them, past the window and past the groups the indexer keeps: a
/// prompt at once, a token at a time and a prompt then its next tokens are the same bits (a group's key is made when its last token arrives, the
/// memory keeps its last tokens), and a later token changes no earlier row. The layers with the indexer hold a key a closed group, and their last
/// query keeps two whole groups and its own token. Each part is read, to the bit where a value of it is the model without it: sinks far below the
/// scores are no sinks; a memory whose value weighs nothing is the model with no memory block; and the window, the indexer, the streams' magnitude, the
/// experts and their limit each change the answer. No drafter is loaded: the description has none.
#[test]
fn hy4_on_the_reference_runs_both_sorts_of_layer_the_streams_the_memory_and_the_experts() {
    use super::describe::{Described, Source};
    use super::kinds::{Body, Ffn, Mixer, Residual};
    use super::reference::SeqState;
    // (a fixed draw a tensor: its name's bytes seed it; a norm's weights near 1)
    fn draw(n: &str, len: usize) -> Vec<f32> {
        let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
        let norm = n.contains("norm");
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                if norm {
                    1.0 + 0.2 * u
                } else {
                    0.6 * u
                }
            })
            .collect()
    }
    // (`set`: for the tensors whose names end so, a factor on the draw and a value added: (0, c) is every value c. The compressed vocabulary is the
    // checkpoint's own: 48 ids below 40 for a vocabulary of 64, the tokens past it their own ids)
    type Set<'a> = &'a [(&'a str, f32, f32)];
    fn tensor(d: &Described, set: Set, n: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        if n.ends_with("engram_layer.lookup_table") {
            return Some((vec![48], (0..48).map(|t| ((t * 5 + 1) % 40) as f32).collect()));
        }
        let shape = d.shapes.get(n)?.clone();
        let (a, b) = set.iter().find(|(end, _, _)| n.ends_with(end)).map_or((1.0, 0.0), |x| (x.1, x.2));
        Some((shape.clone(), draw(n, shape.iter().product()).into_iter().map(|v| a * v + b).collect()))
    }
    let cfg = hy4_tiny(serde_json::json!({}));
    let described = |edit: &dyn Fn(&mut Described)| {
        let mut d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        edit(&mut d);
        d
    };
    let load = |edit: &dyn Fn(&mut Described), set: Set| -> RefModel {
        let d = described(edit);
        RefModel::load(&d, &|n: &str| tensor(&d, set, n)).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let same = |_: &mut Described| {};
    let mut toks: Vec<u32> = (0..45u32).map(|t| (t * 7 + 3) % 59).collect();
    (toks[20], toks[21]) = (60, 62);
    let run = |edit: &dyn Fn(&mut Described), set: Set| load(edit, set).forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    // (blocks: layer 0's attention and MLP; layer 1's memory, attention and experts; layers 2 and 3's attention and experts)
    let d = described(&same);
    let sorts: Vec<&str> = d
        .desc
        .blocks
        .iter()
        .map(|b| match &b.body {
            Body::Ngram(_) => "memory",
            Body::Mixer(Mixer::Mla(x)) if x.indexer.is_some() => "indexed",
            Body::Mixer(Mixer::Mla(_)) => "window",
            Body::Ffn(Ffn::Mlp(_)) => "dense",
            Body::Ffn(Ffn::Moe(_)) => "experts",
            b => panic!("{b:?}"),
        })
        .collect();
    assert_eq!(sorts, ["indexed", "dense", "memory", "window", "experts", "indexed", "experts", "window", "experts"]);
    let mut m = load(&same, &[]);
    let rows = m.forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(rows.len() == 45 && rows.iter().all(|r| r.len() == 64) && rows.iter().flatten().all(|x| x.is_finite()), "fp32 logits");
    // (the layers with the indexer: a key each of the 11 closed groups, the last query's two best groups whole and its own token; the layers in a
    // window: every token's latent kept, and no picks)
    for b in [0, 5] {
        let Some(SeqState::Mla(c)) = m.layers[b].seqs.get(&0) else { panic!("block {b}") };
        assert_eq!((c.ikey.len(), c.pool.len(), c.picks.len(), c.picks[8]), (45, 11, 9, 44), "block {b}: {:?}", c.picks);
        assert!(c.picks[..8].chunks(4).all(|g| g[0] % 4 == 0 && g[0] < 44 && g.windows(2).all(|w| w[1] == w[0] + 1)), "block {b}: {:?}", c.picks);
    }
    for b in [3, 7] {
        let Some(SeqState::Mla(c)) = m.layers[b].seqs.get(&0) else { panic!("block {b}") };
        assert!(c.lat.len() == 45 && c.ikey.is_empty() && c.pool.is_empty() && c.picks.is_empty(), "block {b}");
    }
    // (the stored forms: the memory's keys' products and its value's one above the other, a table's norm after another's)
    let kv = m.layers[2].p.vec("kv").unwrap();
    assert_eq!((kv.len(), &kv[2 * 32 * 16..]), (3 * 32 * 16, &draw("model.layers.1.engram_layer.value_proj.weight", 32 * 16)[..]));
    let per = m.layers[2].p.vec("ngram_norm").unwrap();
    assert_eq!((per.len(), &per[12..]), (16, &draw("model.layers.1.engram_layer.lookup_per_head_norms.3.weight", 4)[..]));
    assert_eq!((m.layers[2].p.t["ngram"].shape.clone(), m.layers[2].p.vec("ngram_map").unwrap().len()), (vec![240, 4], 48));
    assert!(matches!(&d.blocks[2].iter().find(|(r, _)| r == "kv_bias").unwrap().1, Source::Rows(v) if v.len() == 3));
    // (a later token changes no earlier row)
    let mut other = toks.clone();
    other[44] = 58;
    assert_eq!(load(&same, &[]).forward(&other, 0).unwrap()[..44], rows[..44]);
    // (a token at a time, and a prompt then its next tokens: the same bits)
    let mut m = load(&same, &[]);
    let by_step: Vec<Vec<f32>> = toks.iter().enumerate().flat_map(|(t, &tok)| m.forward(&[tok], t as u32).unwrap_or_else(|e| panic!("{}", e.msg))).collect();
    assert_eq!(by_step, rows, "a token at a time is the prompt");
    let mut m = load(&same, &[]);
    let mut parts = m.forward(&toks[..30], 0).unwrap();
    parts.extend(m.forward(&toks[30..], 30).unwrap());
    assert_eq!(parts, rows, "a prompt, then its next tokens");
    // the latent attention's sinks, a sliding layer's window, a layer's indexer
    let latent = |f: &'static dyn Fn(&mut super::kinds::Mla)| {
        move |d: &mut Described| {
            for b in d.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Mla(x)) = &mut b.body {
                    f(x);
                }
            }
        }
    };
    let sinkless = run(&latent(&|x| x.sinks = false), &[]);
    assert_eq!(run(&same, &[("self_attn.learnable_sink_param", 0.0, -1e30)]), sinkless, "sinks far below the scores are no sinks");
    assert_ne!(sinkless[44], rows[44]);
    assert_ne!(run(&latent(&|x| x.window = None), &[])[44], rows[44], "a sliding layer reads its window alone");
    assert_ne!(run(&latent(&|x| x.indexer = None), &[])[44], rows[44], "a layer with the indexer reads its picks alone");
    // the n-gram memory: a value that weighs nothing is the model with no memory block
    let no_memory = |d: &mut Described| {
        d.desc.blocks.remove(2);
        d.blocks.remove(2);
    };
    let without = run(&no_memory, &[]);
    assert_eq!(run(&same, &[("engram_layer.unified_pre_gamma", 0.0, 0.0)]), without, "a memory whose value weighs nothing is no memory");
    assert_ne!(without[44], rows[44]);
    // the streams: their output's magnitude; the experts, and their limit
    let magnitude = |d: &mut Described| {
        for b in d.desc.blocks.iter_mut() {
            if let Residual::Streams(s) = &mut b.residual {
                s.apart = Some(1.0);
            }
        }
    };
    assert_ne!(run(&magnitude, &[])[44], rows[44], "the streams' output weights take the magnitude");
    assert_ne!(run(&same, &[("mlp.experts.down_proj", 0.0, 0.0)])[44], rows[44], "the routed experts are read");
    let held = hy4_tiny(serde_json::json!({"swiglu_limit": 0.01}));
    let held = describe(&held).unwrap_or_else(|e| panic!("{}", e.msg));
    let held = RefModel::load(&held, &|n: &str| tensor(&held, &[], n)).unwrap().forward(&toks, 0).unwrap();
    assert_ne!(held[44], rows[44], "the routed experts' limit");
    // (no drafter: the description has none, and none of its tensors is asked for)
    assert!(d.desc.mtp.is_empty() && !d.names().iter().any(|n| n.contains("dfly")));
}

/// A tensor as a test writes it: its name, type, shape and bytes.
pub(crate) type Written = (String, &'static str, Vec<u64>, Vec<u8>);

/// A fixed stream of numbers a tensor: its name's bytes seed it.
fn stream(n: &str) -> impl FnMut() -> u64 {
    let mut s = n.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |a, b| (a ^ b as u64).wrapping_mul(0x0100_0000_01B3));
    move || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        s >> 24
    }
}

/// E4M3's definition in f64: a sign, four bits of exponent with bias 7, three of fraction; exponent 0 subnormal.
fn e4m3_f64(b: u8) -> f64 {
    let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
    let v = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// `n` E4M3 codes of magnitudes below 2 (the exponent's field 0 to 7), from `next`.
fn small_codes(next: &mut dyn FnMut() -> u64, n: usize) -> Vec<u8> {
    (0..n).map(|_| (next() & 0xBF) as u8).collect()
}

/// A random model of `d` (every tensor it reads, at the description's shape) written twice under the temporary directory, with `cfg` as each one's
/// config.json: `plain`, every tensor bf16; and `released`, where a matrix the description names scales for is what `store` writes for it (its name,
/// its scales' name, its shape as the description gives it: the stored tensors, and the values they stand for, which `plain` holds as bf16 and must
/// be bf16 exactly; None: the matrix as bf16 in both). The scales' own tensors are `store`'s to write.
pub(crate) fn twins(
    tag: &str,
    cfg: &serde_json::Value,
    d: &super::describe::Described,
    store: &dyn Fn(&str, &str, &[usize], &mut dyn FnMut() -> u64) -> Option<(Vec<Written>, Vec<f32>)>,
) -> (PathBuf, PathBuf) {
    let bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect() };
    let scale_names: BTreeSet<&String> = d.scales.values().collect();
    let (mut plain, mut released): (Vec<Written>, Vec<Written>) = (Vec::new(), Vec::new());
    for n in d.names() {
        if scale_names.contains(&n) {
            continue;
        }
        let shape = d.shapes.get(&n).unwrap_or_else(|| panic!("{n}: no shape in the description")).clone();
        let dims: Vec<u64> = shape.iter().map(|&x| x as u64).collect();
        let mut next = stream(&n);
        if let Some((tensors, values)) = d.scales.get(&n).and_then(|s| store(&n, s, &shape, &mut next)) {
            assert_eq!(values.len(), shape.iter().product::<usize>(), "{n}");
            assert!(values.iter().all(|x| x.is_finite() && x.to_bits() & 0xFFFF == 0), "{n}: values bf16 holds exactly");
            plain.push((n.clone(), "BF16", dims, bf16(&values)));
            released.extend(tensors);
            continue;
        }
        // (a draw rounded down to bf16; a norm's weights near 1)
        let near_one = (n.contains("norm") && !n.ends_with(".bias")) || n.ends_with("ssmax_scaling.b");
        let v: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| {
                let u = (next() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32 - 0.5;
                f32::from_bits((if near_one { 1.0 + 0.2 * u } else { 0.6 * u }).to_bits() & 0xFFFF_0000)
            })
            .collect();
        plain.push((n.clone(), "BF16", dims.clone(), bf16(&v)));
        released.push((n, "BF16", dims, bf16(&v)));
    }
    let write = |kind: &str, t: &[Written]| {
        let dir = std::env::temp_dir().join(format!("glyd-twins-{tag}-{kind}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs).unwrap();
        dir
    };
    (write("plain", &plain), write("released", &released))
}

/// The twins of `twins` on the CPU reference, each read through its description (`model::described_source`): every matrix the description names
/// scales for is, in the released form, the values the plain form holds, to the bit, and so are the logits of `tokens`; and the bf16 words the
/// executor's loader reads of it (`weights::item_words_as`) are the plain form's. The matrices so held, and those of them the checkpoint's own
/// names do not read (`model::checkpoint_tensor`).
fn twins_agree(d: &super::describe::Described, plain: &std::path::Path, released: &std::path::Path, tokens: &[u32]) -> (usize, usize) {
    use super::reference::model::{checkpoint_tensor, described_source};
    let (cp, cr) = (glyd_gpu::safetensors::Checkpoint::open(plain).unwrap(), glyd_gpu::safetensors::Checkpoint::open(released).unwrap());
    let (sp, sr) = (described_source(&cp, d), described_source(&cr, d));
    let (mut held, mut by_description) = (0, 0);
    let stored = d.stored();
    for n in d.scales.keys().filter(|n| d.shapes.contains_key(*n)) {
        let (a, b) = (sp(n).unwrap_or_else(|| panic!("{n}: plain")), sr(n).unwrap_or_else(|| panic!("{n}: not read as released")));
        assert_eq!(a.0, b.0, "{n}");
        assert!(a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits()), "{n}: the released form's values are the plain form's");
        // (and where the executor's loader reads a matrix, `weights::item_words_as` with the description's stored formats: the released form's
        // words are the plain form's bf16, to the bit, whatever the scales' name, block or type, and 4-bit codes under any name)
        let it = crate::weights::Item { members: vec![n.clone()], rows: a.0[0], cols: a.0[1] };
        let words = crate::weights::item_words_as(&cr, &it, &stored).unwrap_or_else(|e| panic!("{n}: {}", e.msg));
        assert!(words == crate::weights::item_words(&cp, &it).unwrap(), "{n}: the loader's words of the released form are the plain form's");
        if cr.get(n).is_some_and(|(_, t)| t.dtype != "BF16") {
            held += 1;
            by_description += checkpoint_tensor(&cr, n).is_none() as usize;
        }
    }
    let run = |src: &dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>| {
        let mut m = RefModel::load(d, src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(tokens, 0).unwrap_or_else(|e| panic!("{}", e.msg))
    };
    let (a, b) = (run(&sp), run(&sr));
    assert!(a.iter().flatten().all(|x| x.is_finite()) && a.last().is_some_and(|r| r.iter().any(|&x| x != r[0])), "finite, not one value");
    assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()), "the released form's logits are the plain form's");
    for dir in [plain, released] {
        let _ = std::fs::remove_dir_all(dir);
    }
    (held, by_description)
}

/// An FP8 matrix with fp32 scales a block of `block` under the name `scales`, as `twins` stores one: codes below 2 and a power of two from 1/8 to 1/2
/// a block, so each weight (its code's value times its block's scale, here in f64) is one bf16 holds.
pub(crate) fn fp8_grid(n: &str, scales: &str, shape: &[usize], block: usize, next: &mut dyn FnMut() -> u64) -> (Vec<Written>, Vec<f32>) {
    let (rows, cols) = (shape[0], shape[1]);
    let (gr, gc) = (rows.div_ceil(block), cols.div_ceil(block));
    let q = small_codes(next, rows * cols);
    let s: Vec<f32> = (0..gr * gc).map(|_| 2f32.powi(-1 - (next() % 3) as i32)).collect();
    let values = (0..rows * cols).map(|i| (e4m3_f64(q[i]) * s[i / cols / block * gc + i % cols / block] as f64) as f32).collect();
    let stored = vec![
        (n.to_string(), "F8_E4M3", vec![rows as u64, cols as u64], q),
        (scales.to_string(), "F32", vec![gr as u64, gc as u64], s.iter().flat_map(|x| x.to_le_bytes()).collect()),
    ];
    (stored, values)
}

/// Mistral Large's stored format on the CPU reference: a random model of the small config whose FP8 products hold fp32 scales a block of 8 under
/// Mistral's name, `X.qscale_weight` (matrices whose columns do not divide by the block among them), answers to the bit as the same weights
/// in bf16 do; no matrix of the released form is read by the checkpoint's names alone, each by the description's.
#[test]
fn mistral_large_as_released_in_fp8_is_its_weights_on_the_reference() {
    let mut cfg = mistral_tiny(serde_json::json!({}));
    cfg["quantization_config"] = serde_json::json!({"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [8, 8],
        "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head", "kv_b_proj", "indexer.wk", "indexer.weights_proj",
            "kv_a_proj_with_mqa"]});
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.fp8_block, Some(8));
    let (plain, released) = twins("mistral", &cfg, &d, &|n, s, shape, next| {
        assert!(s.ends_with(".qscale_weight"), "{n}: {s}");
        Some(fp8_grid(n, s, shape, 8, next))
    });
    let (held, by_description) = twins_agree(&d, &plain, &released, &[5, 9, 13, 17, 21, 25, 29, 33, 37]);
    assert_eq!((held, by_description), (d.scales.len(), d.scales.len()));
    assert!(held > 100 && d.scales.keys().any(|n| d.shapes[n][1] % 8 != 0), "{held}");
}

/// An FP8 matrix with a byte's power-of-two scale (U8: 2^(s - 127), here 1/8 to 1/2) a run of 32 columns of a row under the name `scales`, as `twins`
/// stores one; a row's last run short where its columns do not divide.
pub(crate) fn fp8_runs(n: &str, scales: &str, shape: &[usize], next: &mut dyn FnMut() -> u64) -> (Vec<Written>, Vec<f32>) {
    let (rows, cols) = (shape[0], shape[1]);
    let runs = cols.div_ceil(32);
    let q = small_codes(next, rows * cols);
    let s: Vec<u8> = (0..rows * runs).map(|_| 124 + (next() % 3) as u8).collect();
    let values = (0..rows * cols).map(|i| (e4m3_f64(q[i]) * 2f64.powi(s[i / cols * runs + i % cols / 32] as i32 - 127)) as f32).collect();
    (vec![(n.to_string(), "F8_E4M3", vec![rows as u64, cols as u64], q), (scales.to_string(), "U8", vec![rows as u64, runs as u64], s)], values)
}

/// An NVFP4 matrix as `twins` stores one: 4-bit codes two a byte along a row, the even column in the low four bits (`codes`), an E4M3 scale from 1 to
/// 7.5 a run of 16 (`scales`), and the scales' own scale, a power of two (`global`, a scalar); each weight its code's E2M1 value times its run's scale
/// over that scale, here in f64, which bf16 holds.
pub(crate) fn nvfp4_runs(codes: &str, scales: &str, global: &str, shape: &[usize], next: &mut dyn FnMut() -> u64) -> (Vec<Written>, Vec<f32>) {
    let (rows, cols) = (shape[0], shape[1]);
    assert_eq!(cols % 16, 0, "{codes}");
    let packed: Vec<u8> = (0..rows * cols / 2).map(|_| next() as u8).collect();
    let s: Vec<u8> = (0..rows * cols / 16).map(|_| ((7 + (next() % 3) as u8) << 3) | (next() & 7) as u8).collect();
    let g = 2f32.powi(5 + (next() % 3) as i32);
    let e2m1 = |c: u8| {
        let (e, m) = (((c >> 1) & 3) as i32, (c & 1) as f64);
        (if c & 8 != 0 { -1.0 } else { 1.0 }) * if e == 0 { m / 2.0 } else { (1.0 + m / 2.0) * 2f64.powi(e - 1) }
    };
    let values = (0..rows * cols).map(|i| (e2m1((packed[i / 2] >> (4 * (i % 2))) & 15) * e4m3_f64(s[i / 16]) / g as f64) as f32).collect();
    let stored = vec![
        (codes.to_string(), "U8", vec![rows as u64, cols as u64 / 2], packed),
        (scales.to_string(), "F8_E4M3", vec![rows as u64, cols as u64 / 16], s),
        (global.to_string(), "F32", vec![], g.to_le_bytes().to_vec()),
    ];
    (stored, values)
}

/// MiniMax M3 as released, on the CPU reference: a random model of the small config in the release's two stored forms, as its builder names them.
/// Every product the quantization_config does not leave out is FP8 with a byte's power-of-two scale a run of 32 columns of a row, under
/// `X.weight_scale_inv` (which, for all its name, is what a code is multiplied by); every routed expert's matrix is NVFP4, its codes `X.weight_packed`,
/// its runs' scales `X.weight_scale` and the scales' own scale `X.weight_global_scale`, which the description names as the scales' scales. The model
/// answers to the bit as the same weights in bf16 do; the FP8 matrices are read by the description's scales and not by the checkpoint's names alone.
#[test]
fn a_release_with_a_scale_a_run_is_its_weights_on_the_reference() {
    let quant = serde_json::json!({"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32], "group_size": 16,
        "moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": ["language_model.model.layers.1.block_sparse_moe.gate", "lm_head", "model.embed_tokens", "vision_tower", "model.layers.2.self_attn.o_proj"]});
    let cfg = minimax_tiny(serde_json::json!({"top": {"quantization_config": quant}}));
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.fp8_block, None);
    let experts: Vec<&String> = d.scales.keys().filter(|n| n.ends_with(".weight_packed")).collect();
    let fp8: Vec<&String> = d.scales.keys().filter(|n| n.ends_with(".weight")).collect();
    assert_eq!((experts.len(), d.scales.len()), (2 * 6 * 3, fp8.len() + 2 * experts.len()));
    let (plain, released) = twins("runs", &cfg, &d, &|n, s, shape, next| match n.strip_suffix(".weight_packed") {
        Some(_) => Some(nvfp4_runs(n, s, &d.scales[s], shape, next)),
        None => Some(fp8_runs(n, s, shape, next)),
    });
    let (held, by_description) = twins_agree(&d, &plain, &released, &[5, 9, 13, 17, 21, 25]);
    assert_eq!((held, by_description), (fp8.len() + experts.len(), fp8.len()));
    assert!(fp8.len() >= 20 && fp8.iter().any(|n| d.shapes[*n][1] % 32 != 0) && fp8.iter().any(|n| d.shapes[*n][1] > 32), "{}", fp8.len());
}

/// `fp8_grid` of a matrix cut in `shards` equal parts of its rows, a grid a shard, one after another: a shard's scales start at its first row.
pub(crate) fn fp8_shard_grids(n: &str, scales: &str, shape: &[usize], block: usize, shards: usize, next: &mut dyn FnMut() -> u64) -> (Vec<Written>, Vec<f32>) {
    let (each, cols) = (shape[0] / shards, shape[1]);
    let (mut q, mut s, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..shards {
        let (t, v) = fp8_grid(n, scales, &[each, cols], block, next);
        q.extend_from_slice(&t[0].3);
        s.extend_from_slice(&t[1].3);
        values.extend(v);
    }
    let grid = vec![(shards * each.div_ceil(block)) as u64, cols.div_ceil(block) as u64];
    (vec![(n.to_string(), "F8_E4M3", vec![shape[0] as u64, cols as u64], q), (scales.to_string(), "F32", grid, s)], values)
}

/// MiMo V2's fused matrix as released, on the CPU reference: a random model of the small config whose products are FP8 with fp32 scales a block of 8,
/// the fused `qkv_proj` holding a grid of scales a shard (the first layer's two shards of 28 rows: 2 x 4 rows of blocks, where one grid over its 56
/// rows would be 7; the second's, of 40 rows, are whole blocks). The model answers to the bit as the same weights in bf16 do, the fused matrix cut
/// into its products after it is decoded. Read with one grid over the whole matrix, as the description's shards forbid, the first layer's is not read.
#[test]
fn mimo_v2s_fused_matrix_as_released_in_fp8_is_its_weights_on_the_reference() {
    let cfg = mimo_tiny(serde_json::json!({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [8, 8],
        "store_dtype": "mxfp4", "mxfp4_block_size": 32, "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj"]}}));
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let st = d.stored();
    let fused = |l: usize| format!("model.layers.{l}.self_attn.qkv_proj.weight");
    assert_eq!((st.shards.get(&fused(0)), st.shards.get(&fused(1)), st.shards.len(), st.block), (Some(&2), Some(&2), 2, Some(8)));
    assert_eq!((d.shapes[&fused(0)].clone(), d.shapes[&fused(1)].clone()), (vec![56, 32], vec![80, 32]));
    let (plain, released) = twins("mimo-fused", &cfg, &d, &|n, s, shape, next| {
        // (the experts: bf16 in both)
        if n.contains(".experts.") {
            return None;
        }
        assert!(s.ends_with(".weight_scale_inv"), "{n}: {s}");
        Some(fp8_shard_grids(n, s, shape, 8, st.shards.get(n).copied().unwrap_or(1), next))
    });
    let ck = glyd_gpu::safetensors::Checkpoint::open(&released).unwrap();
    assert_eq!(
        (ck.get(&format!("{}_scale_inv", fused(0))).unwrap().1.shape.clone(), ck.get(&format!("{}_scale_inv", fused(1))).unwrap().1.shape.clone()),
        (vec![8, 4], vec![10, 4])
    );
    let uncut = crate::formats::Stored { shards: Default::default(), ..d.stored() };
    assert!(uncut.tensor(&ck, &fused(0)).is_none() && uncut.tensor(&ck, &fused(1)) == st.tensor(&ck, &fused(1)) && st.tensor(&ck, &fused(0)).is_some());
    drop(ck);
    let (held, by_description) = twins_agree(&d, &plain, &released, &[5, 9, 13, 17, 21, 25]);
    // (two fused matrices, the second layer's `o`, the first's dense MLP: in blocks of 8, none is read by the checkpoint's names alone)
    assert_eq!((held, by_description), (6, 6));
}

/// An MXFP4 matrix as `twins` stores one under the names a release gives the two tensors: 4-bit codes two a byte along a row, the even column in the
/// low four bits, and a byte's power-of-two scale (2^(s - 127), here 1/32 to 1/8) a run of 32; each weight its code's E2M1 value (a sign, two bits of
/// exponent, one of fraction, here in f64) times its run's scale.
pub(crate) fn mxfp4_runs(n: &str, scales: &str, shape: &[usize], next: &mut dyn FnMut() -> u64) -> (Vec<Written>, Vec<f32>) {
    let (rows, cols) = (shape[0], shape[1]);
    assert_eq!(cols % 32, 0, "{n}");
    let packed: Vec<u8> = (0..rows * cols / 2).map(|_| next() as u8).collect();
    let s: Vec<u8> = (0..rows * cols / 32).map(|_| 122 + (next() % 3) as u8).collect();
    let e2m1 = |c: u8| {
        let (e, m) = (((c >> 1) & 3) as i32, (c & 1) as f64);
        (if c & 8 != 0 { -1.0 } else { 1.0 }) * if e == 0 { m / 2.0 } else { (1.0 + m / 2.0) * 2f64.powi(e - 1) }
    };
    let values = (0..rows * cols).map(|i| (e2m1((packed[i / 2] >> (4 * (i % 2))) & 15) * 2f64.powi(s[i / 32] as i32 - 127)) as f32).collect();
    let stored = vec![(n.to_string(), "U8", vec![rows as u64, cols as u64 / 2], packed), (scales.to_string(), "U8", vec![rows as u64, cols as u64 / 32], s)];
    (stored, values)
}

/// MiMo V2 as released, on the CPU reference: a random model of the small config in the release's three stored forms (the fused matrix FP8 with a grid
/// of scales a shard, the other products FP8 with one grid, the experts' matrices 4-bit codes two a byte under `X.weight` with a byte's scale a run of
/// 32 under `X.weight_scale`) answers to the bit as the same weights in bf16 do. None of its quantized matrices is read by the checkpoint's names
/// alone: each by the description's scales.
#[test]
fn mimo_v2_as_released_with_packed_experts_is_its_weights_on_the_reference() {
    let cfg = mimo_tiny(serde_json::json!({"moe_intermediate_size": 32, "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
        "weight_block_size": [8, 8], "store_dtype": "mxfp4", "mxfp4_block_size": 32, "activation_scheme": "dynamic",
        "ignored_layers": ["model.layers.0.self_attn.o_proj"]}}));
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    let st = d.stored();
    let experts = d.scales.keys().filter(|n| n.contains(".experts.")).count();
    assert_eq!(experts, 6 * 3);
    let (plain, released) = twins("mimo", &cfg, &d, &|n, s, shape, next| {
        if n.contains(".experts.") {
            assert_eq!(s, format!("{n}_scale"));
            return Some(mxfp4_runs(n, s, shape, next));
        }
        Some(fp8_shard_grids(n, s, shape, 8, st.shards.get(n).copied().unwrap_or(1), next))
    });
    let (held, by_description) = twins_agree(&d, &plain, &released, &[5, 9, 13, 17, 21, 25]);
    assert_eq!((held, by_description), (experts + 6, experts + 6));
}

/// The released checkpoints' scales are of the shapes the description's reader takes, by their recorded headers. Mistral Large: every FP8 matrix's
/// `X.qscale_weight` is fp32, one grid of the config's blocks of 128. MiMo V2: every FP8 product's `X.weight_scale_inv` is fp32 in blocks of 128, the
/// fused matrix's a grid a shard for the description's 4 shards, which on the 9 layers over the whole context is not the whole matrix's grid (4 x 27
/// rows of blocks, where one grid would be 106) and on the others is; every expert's codes are U8 [rows, cols / 2] with U8 scales [rows, cols / 32].
/// MiniMax M3: every FP8 product's `X.weight_scale_inv` is a byte a run of 32 columns of a row; every routed expert's codes are U8 [rows, cols / 2]
/// with E4M3 scales [rows, cols / 16] and the scales' own scale one fp32 number, the tensor the description names for the scales.
#[test]
fn released_headers_scales_are_of_the_shapes_the_reader_takes() {
    use crate::formats::grid_block;
    let mut seen = Vec::new();
    for name in ["Mistral-Large-4-1T-A52B", "MiMo-V2.6-Flash-RL", "MiniMax-M3.1-Flash"] {
        let h = fixture(&format!("headers/{name}.json"));
        let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let (st, tensors) = (d.stored(), header_tensors(&h));
        let (mut grids, mut by_shard, mut restart, mut codes, mut runs, mut nvfp4) = (0, 0, 0, 0, 0, 0);
        let given: Vec<[usize; 2]> = st.block.map(|b| [b, b]).into_iter().collect();
        for (w, s) in &d.scales {
            // (the scales' own scale, named for the scales: held with its matrix below)
            if s.ends_with(".weight_global_scale") {
                continue;
            }
            let ((dt, shape, _), (sdt, sshape, _)) = (&tensors[w], &tensors[s]);
            let (rows, cols) = (shape[0], shape[1]);
            let grid: Vec<u64> = sshape.iter().map(|&x| x as u64).collect();
            match (dt.as_str(), sdt.as_str()) {
                ("F8_E4M3", "F32") => {
                    let shards = st.shards.get(w).copied().unwrap_or(1);
                    let (block, k) = grid_block(rows, cols, &grid, &given, shards).unwrap_or_else(|| panic!("{w}: {shape:?} {sshape:?}"));
                    assert_eq!((block, k), ([128, 128], shards), "{w}");
                    grids += 1;
                    by_shard += (k > 1) as usize;
                    restart += (k > 1 && grid[0] as usize != rows.div_ceil(128)) as usize;
                }
                ("U8", "U8") => {
                    assert_eq!(sshape, &vec![rows, cols / 16], "{w}");
                    codes += 1;
                }
                // (a byte's scale a run of 32 columns of a row: where a row is one run, a block of 128 columns is the same run)
                ("F8_E4M3", "U8") => {
                    let (block, k) = grid_block(rows, cols, &grid, &given, 1).unwrap_or_else(|| panic!("{w}: {shape:?} {sshape:?}"));
                    assert!(k == 1 && block[0] == 1 && cols.div_ceil(block[1]) == cols.div_ceil(32) && cols > 32, "{w}: {block:?}");
                    assert_eq!(block, [1, 32], "{w}");
                    runs += 1;
                }
                // (the codes two a byte, an E4M3 scale a run of 16, and the scales' own scale, one fp32 number, named as the scales' scales)
                ("U8", "F8_E4M3") => {
                    assert_eq!(sshape, &vec![rows, cols / 8], "{w}");
                    let (gdt, gshape, _) = &tensors[&d.scales[s]];
                    assert!(gdt == "F32" && gshape.iter().product::<usize>() == 1 && d.scales[s] == s.replace(".weight_scale", ".weight_global_scale"), "{w}");
                    nvfp4 += 1;
                }
                other => panic!("{w}: {other:?}"),
            }
        }
        seen.push((grids, by_shard, restart, codes, runs, nvfp4));
    }
    assert_eq!(seen, [(27_668, 0, 0, 0, 0, 0), (63, 51, 9, 47 * 256 * 3, 0, 0), (0, 0, 0, 0, 540, 57 * 128 * 3)]);
}

/// What Qwen3-VL's tower is in a release whose text model is `out` wide, its tensors' names after `at`: 27 blocks of 16 heads over 1,152 and 4,304
/// neurons, patches of 16 pixels two frames deep in blocks of 2 x 2, a table of 48 a side, the merger, and three deepstack mergers after blocks 8, 16 and
/// 24, whose rows are added after the text's first three layers; the image's token 151,655 between the vision marks. The kernels run it.
fn qwen3_vl_tower_is(d: &super::describe::Described, at: &str, out: usize) {
    use super::kinds::{Act, VisionDesc, QWEN_IMAGE_PLACE};
    let want = VisionDesc {
        blocks: 27,
        hidden: 1152,
        heads: 16,
        inter: 4304,
        act: Act::GeluTanh,
        channels: 3,
        patch: 16,
        frames: 2,
        merge: 2,
        out,
        table: 48,
        theta: 1e4,
        eps: 1e-6,
        image_token: 151_655,
        deep: vec![8, 16, 24],
        place: QWEN_IMAGE_PLACE,
        mid: 4608,
        centred: false,
    };
    let v = d.desc.vision.as_ref().unwrap_or_else(|| panic!("{at}: no tower"));
    assert!(d.tower.is_none() && *v == want, "{at}: {v:?}");
    crate::vision::Tower::takes(v).unwrap_or_else(|e| panic!("{at}: {}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len(), roles.blocks[26].len()), (9 + 3 * 6, 27, 12), "{at}");
    assert_eq!(roles.tensor(None, "deep2_down").unwrap(), format!("{at}deepstack_merger_list.2.linear_fc2.weight"));
    assert_eq!(roles.tensor(Some(26), "qkv").unwrap(), format!("{at}blocks.26.attn.qkv.weight"));
}

/// What Cosmos3-Edge's tower and its projector are in a release whose text model is 2,048 wide (`cosmos_tower`): 27 plain layers over the whole image with
/// no rotary, 1,152 wide, 16 heads and 4,304 neurons, patches of 16 pixels, their channels last, in blocks of 2 x 2, a table of 16 x 16 places resized with
/// antialiasing, the tower's last norm and the projector's, 11,520 neurons, and the image's token 19 between the vision marks, at its block's three
/// positions. The kernels run it.
fn cosmos_tower_is(d: &super::describe::Described, at: &str) {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerLayer, TowerMixer, TowerOut};
    let t = d.tower.as_ref().unwrap_or_else(|| panic!("{at}: no tower"));
    assert_eq!((t.hidden, t.patches), (1152, Patches { channels: 3, patch: 16, frames: 1, merge: 2, frame_major: false, channel_last: true }), "{at}");
    assert_eq!(t.embed, PatchEmbed::BiasSmooth { side: 16 }, "{at}");
    let mixer = TowerMixer::Windowed { heads: 16, act: Act::GeluTanh, theta: 0.0, window: 0 };
    assert_eq!(t.layers, vec![TowerLayer { mixer, inter: 4304, eps: 1e-6 }; 27], "{at}");
    let p = Projector {
        norm_eps: 1e-6,
        hidden: 11_520,
        act: Act::Gelu,
        out: 2048,
        bias: true,
        merged_norm: None,
        merging: false,
        post_norm: Some(1e-6),
        post_rms: None,
        bare: false,
        out_rms: None,
    };
    assert_eq!(t.projector, TowerOut::Mlp(p), "{at}");
    let place = "<|vision_start|><|image_pad|><|vision_end|>";
    assert_eq!(t.splice, Splice { image_token: 19, place, positions: ImagePositions::Grid, marks: None, after_norm: false }, "{at}");
    assert!(t.tiles.is_none() && t.slices.is_none() && d.desc.vision.is_none(), "{at}");
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{at}: {}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len(), roles.blocks[26].len()), (11, 27, 16), "{at}");
    assert_eq!(roles.tensor(None, "post_norm").unwrap(), format!("{at}.visual.post_layernorm.weight"));
    assert_eq!(roles.tensor(Some(26), "o").unwrap(), format!("{at}.visual.encoder.layers.26.self_attn.out_proj.weight"));
}

/// Cosmos3-Edge: the release (its recorded header: the 992 tensors of the shards its root index names in `transformer/` and `vision_encoder/`) describes
/// its text model, 28 layers of an attention then an MLP: 16 query heads over 8 of 128, no biases, no q or k norm, the scores times 1 / sqrt(128),
/// every layer over the whole context, the rotary M-RoPE of sections 24, 20 and 20 over the whole head at base 1e8; the MLP two products and no gate,
/// relu(x)^2 between them, 9,216 wide; RMS norms at 1e-5; the head its own. Its 227 tensors are under the release's names (`names::COSMOS`) at the
/// checkpoint's shapes, with the 443 of its vision encoder and projector (`cosmos_tower_is`), and the checkpoint is read whole but the part left by name,
/// the diffusion generator (322: the 294 its shards hold beside the text model, which the root index does not name, and the 28 norms of the text's keys
/// for its own attention, which it does). A checkpoint with no tower's tensors describes the text model alone, its tower's names among the unread. Its
/// family is one of described layers.
#[test]
fn cosmos3_edge_describes_its_text_model_and_its_tower_and_leaves_its_generator() {
    use super::kinds::{Act, Body, Ffn, Mixer, Mlp, Rope};
    let h = fixture("headers/Cosmos3-Edge.json");
    let text = h["config"].as_str().unwrap();
    let cfg: serde_json::Value = serde_json::from_str(text).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.convention), (56, false, 2048, 131_072, "Cosmos3-Edge"));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("embed_tokens.weight", "norm.weight", Some("lm_head.weight")));
    assert!(d.desc.mtp.is_empty() && d.scales.is_empty());
    cosmos_tower_is(&d, "model");
    let rope = Rope { mrope: Some([24, 20, 20]), ..Rope::plain(1e8, 128) };
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_none() && b.norm_in == super::kinds::Norm::rms(1e-5), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.bias, a.sinks, a.window), (16, 8, 128, 128, false, false, None), "block {i}");
                assert!(a.q_norm.is_none() && a.k_norm.is_none() && a.gate.is_none() && a.scale == 128f32.powf(-0.5), "block {i}");
                assert_eq!(a.rope.as_ref(), Some(&rope), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => assert_eq!(
                *m,
                Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
                "block {i}"
            ),
            other => panic!("block {i}: {other:?}"),
        }
    }
    assert_eq!(d.blocks[1].iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), ["norm_in", "up", "down"]);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!((d.names().len(), have.len()), (227 + 443, 992));
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    for (n, s) in
        [("self_attn.to_q", vec![2048, 2048]), ("self_attn.to_k", vec![1024, 2048]), ("mlp.up_proj", vec![9216, 2048]), ("mlp.down_proj", vec![2048, 9216])]
    {
        assert_eq!(d.shapes.get(&format!("layers.27.{n}.weight")), Some(&s), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (what is left, by part: the generator)
    let names = d.names();
    let left: Vec<&String> = have.iter().filter(|n| !names.contains(*n)).collect();
    let tower = |n: &str| n.starts_with("model.visual.") || n.starts_with("model.projector.");
    let und = left.iter().filter(|n| n.ends_with(".self_attn.k_norm_und_for_gen.weight")).count();
    assert_eq!((left.len(), left.iter().filter(|n| tower(n)).count(), und), (294 + 28, 0, 28));
    // (a conversion of the text model alone)
    let c = crate::runtime::config::ModelConfig::parse(text).unwrap();
    let blind: std::collections::BTreeSet<String> = have.iter().filter(|n| !tower(n)).cloned().collect();
    let b = super::describe::describe_config_in(&c, Some(&blind)).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(b.tower.is_none() && b.vision.is_none() && b.names().len() == 227);
    b.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
}

/// Cosmos3-Nano: the release (its recorded header: the tensors of the shards its root index names in `transformer/` and `vision_encoder/`) describes
/// as Qwen3-VL's text model and its tower (`qwen3_vl_tower_is`, at the top of the names): 36 layers of 4096, each an attention of 32 heads over 8 of 128 with its queries and keys normed a head and
/// the gated SiLU MLP of 12288, the rotary M-RoPE of sections 24, 20 and 20 at base 5e6 over the whole head, a head of its own. The tensors are the
/// unified checkpoint's (no prefix, diffusers' names for the attention), each at the header's shape; the generator's tensors are left by name, and the checkpoint is read whole. A text model of another type is refused, and a wrapper's key nobody knows is named.
#[test]
fn cosmos3_nano_describes_its_text_model_in_the_unified_checkpoint() {
    use super::kinds::{Act, Body, Ffn, Mixer};
    let h = fixture("headers/Cosmos3-Nano.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.convention), (72, false, 4096, 151_936, "Cosmos3-Nano"));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_none() && b.norm_in.eps == 1e-6, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.window, a.bias), (32, 8, 128, None, false), "block {i}");
                assert!(a.q_norm.is_some() && a.k_norm.is_some() && a.gate.is_none(), "block {i}");
                let r = a.rope.clone().unwrap();
                assert_eq!((r.mrope, r.theta, r.dim), (Some([24, 20, 20]), 5e6, 128), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => assert!(i % 2 == 1 && m.gated && m.act == Act::Silu && !m.bias, "block {i}"),
            _ => panic!("block {i} is no kind of the layout"),
        }
    }
    qwen3_vl_tower_is(&d, "", 4096);
    // (a conversion of the text model alone: its tower's names among the unread)
    let c = crate::runtime::config::ModelConfig::parse(h["config"].as_str().unwrap()).unwrap();
    let blind: std::collections::BTreeSet<String> =
        d.names().into_iter().filter(|n| n.starts_with("layers.") || !n.contains("bias")).filter(|n| n != "patch_embed.proj.weight").collect();
    let b = super::describe::describe_config_in(&c, Some(&blind)).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(b.desc.vision.is_none() && b.vision.is_none() && b.unread.iter().any(|u| u == "deepstack_merger_list."));
    assert_eq!((d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()), ("embed_tokens.weight", "norm.weight", Some("lm_head.weight")));
    let (have, held, named) = (header_names(&h), header_tensors(&h), d.names());
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (36 layers of 11 tensors, the embedding, the final norm and the head; the tower's 27 blocks of 12, its patch product and table, its merger and three more)
    assert_eq!((named.len(), have.len()), (36 * 11 + 3 + 27 * 12 + 3 + 4 * 6, 1165));
    assert!(named.contains("layers.35.self_attn.norm_q.weight") && named.contains("layers.0.self_attn.to_out.weight"));
    assert!(!named.iter().any(|n| n.contains("moe_gen") || n.contains("add_")));
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), named, "a shape for every tensor described");
    for (n, want) in &d.shapes {
        assert_eq!(&held[n].1, want, "{n}");
    }
    let refused = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = cfg.clone();
        edit(&mut c);
        describe(&c).unwrap_err().msg
    };
    assert!(refused(&|c| c["text_config"]["model_type"] = "qwen3".into()).contains("where its text_config is a qwen3_vl_text model"));
    assert!(refused(&|c| c["image_grid"] = 3.into()).contains("image_grid"));
    assert!(refused(&|c| c["text_config"]["attention_gate"] = true.into()).contains("attention_gate"));
}

/// A small config of Cosmos3-Edge's wrapper: heads of 128 (4 over 2), a text model 512 wide, and `keys` over its text config.
fn cosmos_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["Cosmos3EdgeForConditionalGeneration"], "model_type": "cosmos3_edge", "image_token_id": 19, "projector_hidden_size": 64,
        "projector_config": {"input_hidden_size": 32, "out_hidden_size": 512}, "tie_word_embeddings": false, "allow_patterns_overrides": ["*/*.safetensors"],
        "vision_config": {"hidden_size": 32, "model_type": "cosmos3_edge_vision"},
        "text_config": {"model_type": "cosmos3_edge_text", "hidden_size": 512, "num_hidden_layers": 2, "vocab_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 768, "hidden_act": "relu2", "rms_norm_eps": 1e-5, "attention_bias": false,
            "mlp_bias": false, "max_position_embeddings": 4096,
            "rope_parameters": {"rope_type": "default", "rope_theta": 100000000, "mrope_section": [24, 20, 20]}},
    });
    c["text_config"].as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The Cosmos3-Edge builder reads its config as the release's classes do: a text config that leaves the rotary unsaid takes the class's (base 1e8,
/// sections 24, 20 and 20), the norms' eps 1e-5 and relu(x)^2; and what it does not take is refused in words that name it: biases, a rotary of another
/// type or of part of the head, sections that are not the head's angles, a key no code reads, a top key of the wrapper no code reads, and another text
/// model under the wrapper.
#[test]
fn cosmos3_edge_reads_its_config_as_the_releases_code_does() {
    use super::kinds::{Body, Ffn, Mixer, Rope};
    let rope_of = |d: &super::describe::Described| match &d.desc.blocks[0].body {
        Body::Mixer(Mixer::Attention(a)) => a.rope.clone().unwrap(),
        other => panic!("{other:?}"),
    };
    let base = describe(&cosmos_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(rope_of(&base), Rope { mrope: Some([24, 20, 20]), ..Rope::plain(1e8, 128) });
    let mut unsaid = cosmos_tiny(serde_json::json!({}));
    for k in ["rope_parameters", "rms_norm_eps", "hidden_act"] {
        unsaid["text_config"].as_object_mut().unwrap().remove(k);
    }
    let d = describe(&unsaid).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((rope_of(&d), d.desc.final_norm.eps), (rope_of(&base), 1e-5));
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.act == super::kinds::Act::Relu2 && !m.gated));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(cosmos_tiny(serde_json::json!({"attention_bias": true})), "attention_bias = true is not supported");
    refused(cosmos_tiny(serde_json::json!({"mlp_bias": true})), "mlp_bias = true is not supported");
    refused(
        cosmos_tiny(serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e8, "factor": 2.0, "original_max_position_embeddings": 4096,
        "mrope_section": [24, 20, 20]}})),
        "rope_type default over the whole head",
    );
    refused(
        cosmos_tiny(serde_json::json!({"rope_parameters": {"rope_theta": 1e8, "partial_rotary_factor": 0.5, "mrope_section": [12, 10, 10]}})),
        "the whole head",
    );
    refused(cosmos_tiny(serde_json::json!({"rope_parameters": {"rope_theta": 1e8, "mrope_section": [16, 16, 16]}})), "mrope_section Some([16, 16, 16])");
    refused(cosmos_tiny(serde_json::json!({"zz_new": 1})), "config key zz_new is not understood");
    let mut top = cosmos_tiny(serde_json::json!({}));
    top["zz_top"] = 1.into();
    refused(top, "cosmos3_edge: config key zz_top is not understood");
    let mut other = cosmos_tiny(serde_json::json!({}));
    other["text_config"]["model_type"] = "qwen3".into();
    refused(other, "where its text_config is a cosmos3_edge_text model");
    // (its tower's config: a key nobody reads, which leaves the text model; a table that is no square, another activation, and a projector said a second time in another shape)
    let of = |part: &str, key: &str, x: serde_json::Value| {
        let mut c = cosmos_tiny(serde_json::json!({}));
        c[part][key] = x;
        c
    };
    text_alone_by(&cosmos_tiny(serde_json::json!({})), "zz_tower");
    refused(of("vision_config", "num_patches", 200.into()), "a table of 200 places: not a tower of this kind");
    refused(of("vision_config", "hidden_act", "relu".into()), "activation relu is not supported");
    refused(of("vision_config", "hidden_act", "silu".into()), "where the tower's MLP takes a GELU");
    refused(of("projector_config", "out_hidden_size", 256.into()), "projector_config");
    refused(of("projector_config", "use_postshuffle_norm", true.into()), "use_postshuffle_norm = true is not supported");
    let mut far = cosmos_tiny(serde_json::json!({}));
    far["image_token_id"] = 64.into();
    refused(far, "an image's token must be one of the vocabulary's 64");
}

/// Command A+ (Cohere2 MoE): North-Mini-Code-1.0 as released (its recorded header: 18,730 tensors) describes as 49 parallel blocks, each the attention's block
/// of the parallel rule on an RMS norm at 1e-6 and the feed-forward's on its normed input, with no norm of its own: 32 query heads over 4 of 128, no biases, no
/// q or k norm; the first layer full and turned (the dense prefix's forced rotary), then three sliding layers turned and windowed to 4,097 positions with their
/// own (the serving readers' window of `sliding_window` 4,096 before it) to a full one with no positions; the rotary's pairs interleaved, base 50,000; the
/// first feed-forward the gated SiLU MLP of 3,072, the others 128 experts of 768 of which a token takes the best 8 by their sigmoids, not renormalised, with
/// no shared expert; the head the embedding, its logits times 1. Every tensor is read at the checkpoint's shape, and its family is one of described layers.
#[test]
fn cohere2_moe_describes_its_release_as_parallel_blocks() {
    use super::kinds::*;
    let h = fixture("headers/North-Mini-Code-1.0.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.head.scale, d.desc.hidden, d.desc.vocab), (98, true, 1.0, 2048, 262_144));
    assert!(d.head.is_none() && d.desc.final_norm == Norm::rms(1e-6) && d.desc.vision.is_none() && d.desc.mtp.is_empty() && d.scales.is_empty());
    let rope = Rope { style: RopeStyle::Interleaved, ..Rope::plain(50_000.0, 128) };
    for l in 0..49 {
        let (a, f) = (&d.desc.blocks[2 * l], &d.desc.blocks[2 * l + 1]);
        assert_eq!((a.norm_in, &a.residual, f.norm_in, &f.residual), (Norm::rms(1e-6), &Residual::Parallel, Norm::identity(), &Residual::Add), "layer {l}");
        assert!(a.norm_out.is_none() && f.norm_out.is_none(), "layer {l}");
        let Body::Mixer(Mixer::Attention(at)) = &a.body else { panic!("layer {l}: {:?}", a.body) };
        let full = l % 4 == 0;
        assert_eq!((at.heads, at.kv_heads, at.head_dim, at.window, at.bias, at.sinks), (32, 4, 128, (!full).then_some(4097), false, false), "layer {l}");
        assert!(at.q_norm.is_none() && at.k_norm.is_none() && at.gate.is_none() && at.scale == 128f32.powf(-0.5), "layer {l}");
        assert_eq!(at.rope.as_ref(), (l == 0 || !full).then_some(&rope), "layer {l}");
        match &f.body {
            Body::Ffn(Ffn::Mlp(m)) => {
                assert!(
                    l == 0 && *m == Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
                    "layer {l}"
                )
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert!(l > 0 && m.shared.is_none() && !m.shared_average && !m.shared_gate && m.latent.is_none(), "layer {l}");
                assert_eq!((m.experts, r.top_k, r.score, r.renorm, r.bias, r.scale, r.logit_scale), (128, 8, RouterScore::Sigmoid, false, false, 1.0, 1.0));
            }
            b => panic!("layer {l}: {b:?}"),
        }
    }
    assert_eq!(d.blocks[1].iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), ["gate", "up", "down"]);
    assert_eq!(d.blocks[3].iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), ["router", "experts_gate_up", "experts_down"]);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!((d.names().len(), have.len()), (18_730, 18_730));
    for n in d.names().iter().filter(|n| !n.contains(".experts.") || n.contains(".experts.0.")) {
        let r = table.rows.iter().find(|r| &r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
}

/// A small config of Cohere2 MoE: heads of 128 (2 over 1), 256 wide, four layers of which the first is dense, and `keys` over it.
fn cohere2_moe_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["Cohere2MoeForCausalLM"], "model_type": "cohere2_moe", "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 64,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": 128, "prefix_dense_intermediate_size": 512,
        "num_experts": 4, "num_experts_per_tok": 2, "first_k_dense_replace": 1, "sliding_window": 8
    });
    c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The Cohere2 MoE builder reads a config as transformers' class does where its readers agree: with nothing said, LayerNorms with no bias at 1e-5 (no
/// `rms_norm_eps`), the softmax over the chosen logits, the logits times 0.0625, the head the embedding, the layers' types from the two patterns (the dense
/// prefix's of 1 a full layer turned; the rest a full layer every 4, with no positions); a shared expert averaged or added as the strategy says. Where its
/// readers read a config two ways it is refused in words that name it (the softmax with `norm_topk_prob` false, shared experts with no strategy, a dense
/// layer after a sparse one), and so is what no reader builds (a q or k norm, biases, no parallel block, a selection of another name, a key no code reads).
#[test]
fn cohere2_moe_reads_its_config_as_its_readers_do() {
    use super::kinds::*;
    let d = describe(&cohere2_moe_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let layer_norm = Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: 1e-5, rounding: Rounding::F32 };
    assert_eq!((d.desc.blocks[0].norm_in, d.desc.final_norm, d.desc.head.scale, d.desc.head.tied), (layer_norm, layer_norm, 0.0625, true));
    let attn = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l].body {
        Body::Mixer(Mixer::Attention(a)) => (a.window, a.rope.is_some()),
        b => panic!("{b:?}"),
    };
    assert_eq!((0..4).map(|l| attn(&d, l)).collect::<Vec<_>>(), [(None, true), (Some(9), true), (Some(9), true), (Some(9), true)]);
    let moe = |d: &super::describe::Described| match &d.desc.blocks[3].body {
        Body::Ffn(Ffn::Moe(m)) => m.clone(),
        b => panic!("{b:?}"),
    };
    let m = moe(&d);
    assert_eq!((m.router.score, m.router.renorm, m.shared, m.shared_average), (RouterScore::SoftmaxChosen, false, None, false));
    let five = describe(&cohere2_moe_tiny(serde_json::json!({"num_hidden_layers": 6}))).unwrap();
    assert_eq!((0..6).map(|l| attn(&five, l)).collect::<Vec<_>>()[4..], [(None, false), (Some(9), true)]);
    let unturned = describe(&cohere2_moe_tiny(serde_json::json!({"prefix_dense_sliding_window_pattern": 2}))).unwrap();
    assert_eq!(attn(&unturned, 0), (Some(9), true));
    let avg = describe(&cohere2_moe_tiny(serde_json::json!({"num_shared_experts": 2, "shared_expert_combination_strategy": "average"}))).unwrap();
    assert!(moe(&avg).shared_average && moe(&avg).shared.is_some() && avg.shapes["model.layers.1.mlp.shared_experts.up_proj.weight"] == [256, 256]);
    let sum = describe(&cohere2_moe_tiny(serde_json::json!({"num_shared_experts": 1, "shared_expert_combination_strategy": "sum"}))).unwrap();
    assert!(!moe(&sum).shared_average && moe(&sum).shared.is_some());
    let sig = describe(&cohere2_moe_tiny(serde_json::json!({"expert_selection_fn": "sigmoid", "norm_topk_prob": false, "rms_norm_eps": 1e-6}))).unwrap();
    assert_eq!((moe(&sig).router.score, moe(&sig).router.renorm, sig.desc.final_norm), (RouterScore::Sigmoid, false, Norm::rms(1e-6)));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(cohere2_moe_tiny(serde_json::json!({"norm_topk_prob": false})), "which the family's readers read two ways");
    refused(cohere2_moe_tiny(serde_json::json!({"num_shared_experts": 1})), "no shared_expert_combination_strategy");
    refused(cohere2_moe_tiny(serde_json::json!({"mlp_layer_types": ["dense", "sparse", "dense", "sparse"]})), "dense after a sparse layer");
    refused(cohere2_moe_tiny(serde_json::json!({"use_qk_norm": true})), "use_qk_norm = true is not supported");
    refused(cohere2_moe_tiny(serde_json::json!({"use_parallel_block": false})), "use_parallel_block = false is not supported");
    refused(cohere2_moe_tiny(serde_json::json!({"attention_bias": true})), "attention_bias = true is not supported");
    refused(cohere2_moe_tiny(serde_json::json!({"expert_selection_fn": "relu"})), "expert_selection_fn relu is not supported");
    refused(cohere2_moe_tiny(serde_json::json!({"shared_expert_combination_strategy": "max", "num_shared_experts": 1})), "max is not supported");
    refused(cohere2_moe_tiny(serde_json::json!({"zz_new": 1})), "config key zz_new is not understood");
}

/// North: North-Micro-Vision-Instruct as released (its recorded header: 577 tensors) describes its text model alone, 28 parallel blocks, each the attention's
/// block of the parallel rule on a LayerNorm at 1e-5 times its weight with no bias and the gated SiLU MLP of 6,144 on its normed input, with no norm of its
/// own: 16 query heads over 8 of 128, no biases, no q or k norm; three sliding layers windowed to 4,096 positions with their own and turned by M-RoPE of
/// sections 24, 20 and 20 at base 50,000, the pairs (i, i + 64), to a full one with no positions; the final norm the same LayerNorm; the head the embedding,
/// its logits times 0.25. Its vision tower is the Qwen-VL kind (27 blocks of 16 heads over 1,152, an MLP of 4,304 with the GELU (tanh), patches of 16
/// pixels two frames deep, a table of 48 x 48 places, the merger into the text's 2,048) with three deepstack mergers after blocks 8, 16 and 24, an
/// image the release's template's place of `<|IMAGE_PAD|>` (255031). Its 577 tensors are read at the checkpoint's shapes, the tower's 351 among them
/// (each deepstack merger's six). Its family is one of described layers.
#[test]
fn north_describes_its_text_model_as_parallel_blocks_and_its_tower() {
    use super::kinds::*;
    let h = fixture("headers/North-Micro-Vision-Instruct.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    let ln = Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: 1e-5, rounding: Rounding::F32 };
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.head.scale, d.desc.hidden, d.desc.vocab, d.desc.final_norm), (56, true, 0.25, 2048, 262_144, ln));
    assert_eq!(
        (d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()),
        ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight", None)
    );
    assert!(d.desc.mtp.is_empty() && d.scales.is_empty() && d.tower.is_none());
    let v = d.desc.vision.as_ref().expect("its tower");
    assert_eq!(
        (v.blocks, v.hidden, v.heads, v.inter, v.act, v.patch, v.frames, v.merge, v.out, v.table, v.theta, v.image_token),
        (27, 1152, 16, 4304, Act::GeluTanh, 16, 2, 2, 2048, 48, 10_000.0, 255_031)
    );
    assert_eq!((v.deep.as_slice(), v.place, v.sets()), (&[8usize, 16, 24][..], super::describe::NORTH_IMAGE_PLACE, 4));
    let rope = Rope { mrope: Some([24, 20, 20]), ..Rope::plain(50_000.0, 128) };
    for l in 0..28 {
        let (a, f) = (&d.desc.blocks[2 * l], &d.desc.blocks[2 * l + 1]);
        assert_eq!((a.norm_in, &a.residual, f.norm_in, &f.residual), (ln, &Residual::Parallel, Norm::identity(), &Residual::Add), "layer {l}");
        let Body::Mixer(Mixer::Attention(at)) = &a.body else { panic!("layer {l}: {:?}", a.body) };
        let full = l % 4 == 3;
        assert_eq!((at.heads, at.kv_heads, at.head_dim, at.window, at.bias, at.sinks), (16, 8, 128, (!full).then_some(4096), false, false), "layer {l}");
        assert!(at.q_norm.is_none() && at.k_norm.is_none() && at.gate.is_none() && at.scale == 128f32.powf(-0.5), "layer {l}");
        assert_eq!(at.rope.as_ref(), (!full).then_some(&rope), "layer {l}");
        assert_eq!(
            f.body,
            Body::Ffn(Ffn::Mlp(Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None })),
            "layer {l}"
        );
    }
    assert_eq!(d.blocks[0].iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), ["norm_in", "q", "k", "v", "o"]);
    assert_eq!(d.blocks[1].iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), ["gate", "up", "down"]);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have = header_names(&h);
    assert_eq!((d.names().len(), have.len()), (577, 577));
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let tower: Vec<String> = d.names().into_iter().filter(|n| n.starts_with("model.visual.")).collect();
    assert_eq!((tower.len(), tower.iter().filter(|n| n.contains(".deepstack_merger_list.")).count()), (351, 18));
    assert!(d.unread.iter().all(|p| !p.starts_with("model.visual")), "{:?}", d.unread);
    assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
}

/// A small config of North's wrapper: heads of 128 (2 over 1), a text model 256 wide, a tower of two blocks 32 wide with a deepstack merger after its
/// first, and `keys` over its text config.
fn north_tiny(keys: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["CohereCompassForConditionalGeneration"], "model_type": "cohere_compass", "image_token_id": 60, "video_token_id": 61,
        "vision_start_token_id": 62, "vision_end_token_id": 63, "tie_word_embeddings": true, "fusion_config": {"patch_embeddings": true},
        "vision_config": {"hidden_size": 32, "model_type": "cohere_compass_vision", "deepstack_visual_indexes": [0], "depth": 2, "num_heads": 2,
            "intermediate_size": 64, "patch_size": 2, "num_position_embeddings": 16, "out_hidden_size": 256},
        "text_config": {"model_type": "cohere_compass_text", "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 64, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": 512, "sliding_window": 8, "pooling": null, "score_shift_a": null,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 50000, "mrope_section": [24, 20, 20], "mrope_interleaved": true},
                "full_attention": null}},
    });
    c["text_config"].as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    c
}

/// The North builder reads its config as transformers' and vLLM's classes do: a text config that leaves its layers' types unsaid has every layer full, with
/// the full layers' rotary its entry's; the LayerNorms' eps 1e-5 and the logits' scale 1 where unsaid; a rotary entry's sections the class's where unsaid;
/// a dangling `rope_theta` beside the types' entries read by neither and dropped; as many key-value heads as query heads where unsaid; and what it does
/// not take is refused in words that name it: a rotary of another type or of part of the head, a layer type with no entry, sections that are not the
/// head's angles, a score shift, biases, a head width other than the class's, a key no code reads, a top key of the wrapper no code reads, and another text
/// model under the wrapper. Its tower's deepstack mergers are read after blocks of the tower, in order, fewer than the text's layers, and its rotary's
/// sections must be said interleaved in each type's entry that turns; else refused in words.
#[test]
fn north_reads_its_config_as_its_readers_do() {
    use super::kinds::*;
    let rope_of = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l].body {
        Body::Mixer(Mixer::Attention(a)) => (a.window, a.rope.clone()),
        other => panic!("{other:?}"),
    };
    let base = describe(&north_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(base.desc.vision.as_ref().map(|v| (v.deep.clone(), v.sets(), v.table, v.image_token)), Some((vec![0], 2, 4, 60)));
    let mergers: Vec<String> = base.vision.as_ref().unwrap().own.iter().map(|(r, _)| r.clone()).filter(|r| r.starts_with("deep")).collect();
    assert_eq!(mergers, ["deep0_norm", "deep0_norm_bias", "deep0_up", "deep0_up_bias", "deep0_down", "deep0_down_bias"]);
    assert_eq!(base.shapes.get("model.visual.deepstack_merger_list.0.linear_fc1.weight"), Some(&vec![128, 128]));
    let rope = Rope { mrope: Some([24, 20, 20]), ..Rope::plain(50_000.0, 128) };
    assert_eq!((rope_of(&base, 0), rope_of(&base, 3)), ((Some(8), Some(rope.clone())), (None, None)));
    assert_eq!((base.desc.final_norm.eps, base.desc.head.scale, base.desc.final_norm.kind), (1e-5, 1.0, NormKind::Layer));
    let mut unsaid = north_tiny(serde_json::json!({"rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 10000}}}));
    unsaid["text_config"].as_object_mut().unwrap().remove("layer_types");
    // (its text model alone: a tower beside a rotary whose sections are not said interleaved is refused, below)
    unsaid.as_object_mut().unwrap().remove("vision_config");
    let d = describe(&unsaid).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!((0..4).all(|l| rope_of(&d, l) == (None, Some(Rope { mrope: Some([24, 20, 20]), ..Rope::plain(10_000.0, 128) }))));
    let dangling =
        north_tiny(serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 50000, "mrope_section": [24, 20, 20],
        "mrope_interleaved": true}, "full_attention": null, "rope_theta": 1.0, "rope_type": "default"}}));
    assert_eq!(rope_of(&describe(&dangling).unwrap(), 0), rope_of(&base, 0));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(
        north_tiny(
            serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "linear", "factor": 2.0, "rope_theta": 50000}, "full_attention": null}}),
        ),
        "rope_type default over the whole head",
    );
    refused(north_tiny(serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_theta": 50000}}})), "no entry for the layer type full_attention");
    refused(
        north_tiny(serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_theta": 50000, "mrope_section": [16, 16, 16]}, "full_attention": null}})),
        "mrope_section [16, 16, 16]",
    );
    refused(north_tiny(serde_json::json!({"score_shift_a": 0.5})), "score_shift_a = 0.5, which no reader of the family reads");
    refused(north_tiny(serde_json::json!({"attention_bias": true})), "attention_bias = true is not supported");
    refused(north_tiny(serde_json::json!({"head_dim": 64})), "head_dim 64, where the family's readers take hidden_size / num_attention_heads = 128");
    let mut no_kv = north_tiny(serde_json::json!({"num_attention_heads": 2}));
    no_kv["text_config"].as_object_mut().unwrap().remove("num_key_value_heads");
    assert!(matches!(&describe(&no_kv).unwrap().desc.blocks[0].body, Body::Mixer(Mixer::Attention(a)) if a.kv_heads == 2));
    refused(north_tiny(serde_json::json!({"zz_new": 1})), "config key zz_new is not understood");
    let mut top = north_tiny(serde_json::json!({}));
    top["zz_top"] = 1.into();
    refused(top, "cohere_compass: config key zz_top is not understood");
    for deep in [serde_json::json!([2]), serde_json::json!([1, 0]), serde_json::json!([0, 0, 1, 1])] {
        let mut c = north_tiny(serde_json::json!({}));
        c["vision_config"]["deepstack_visual_indexes"] = deep.clone();
        refused(c, "deepstack_visual_indexes");
    }
    refused(
        north_tiny(serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 50000, "mrope_section": [24, 20, 20]},
            "full_attention": null}})),
        "does not turn as interleaved M-RoPE sections",
    );
    let mut other = north_tiny(serde_json::json!({}));
    other["text_config"]["model_type"] = "cohere2".into();
    refused(other, "where its text_config is a cohere_compass_text model");
}

/// Kolibri-1 as released (its recorded header): 50 layers of 2,560, each an attention and a block of experts between two norms; the attention 48 query heads
/// over 4 of 128 with normed queries and keys, its sliding layers (four of every five) windowed to 513 positions with the rotary and every fifth over the
/// whole context with none; 384 experts of 512, 6 a token by the logits plus the choice bias, weighed by their sigmoid scores and not divided by their sum,
/// beside a shared expert of 512 added in full; the products and experts FP8 with their block scales, the routers, norms, embedding and head bf16. Every
/// tensor of the checkpoint is read at its shape.
#[test]
fn kolibri1_describes_its_release() {
    use super::kinds::{Body, Ffn, Mixer, Norm, Rope};
    let h = fixture("headers/Kolibri-1.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.fp8_block), (100, false, 2560, 128_000, Some(128)));
    let n = Norm::rms(1e-6);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == n && b.norm_out == Some(n), "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let sliding = (i / 2 + 1) % 5 != 0;
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.sinks, a.window), (48, 4, 128, false, sliding.then_some(513)), "block {i}");
                assert_eq!((a.q_norm, a.k_norm, a.rope.clone()), (Some(n), Some(n), sliding.then(|| Rope::plain(10_000.0, 128))), "block {i}");
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!(
                    (m.experts, r.top_k, r.bias, r.bias_on_logits, r.renorm, r.scale, m.shared.is_some(), m.shared_gate),
                    (384, 6, true, true, false, 1.0, true, false)
                );
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names().iter().filter(|n| !n.ends_with("_scale_inv")) {
        let r = table.rows.iter().find(|r| &r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.names().len(), have.len());
    // (FP8 with its scales: the attention's four products, each expert's three and the shared expert's three; the router is bf16)
    assert_eq!(d.scales.len(), 50 * (4 + 384 * 3 + 3));
    assert!(d.scales.contains_key("model.layers.7.mlp.experts.300.up_proj.weight") && !d.scales.contains_key("model.layers.7.mlp.gate.weight"));
    assert_eq!(d.blocks[1].iter().find(|(r, _)| r == "choice_bias").map(|(_, s)| s.names()), Some(vec!["model.layers.0.moe.router.expert_bias".to_string()]));
}

/// Nanbeige4.2 as released (its recorded header): 22 layers of 3,072, each a Llama one, an attention of 48 query heads over 8 of 128 (twice the hidden
/// width) with the plain rotary of its base of 70,000,000, and a gated SiLU MLP of 10,752, after an RMS norm of eps 1e-5 each; looped depth over the whole
/// stack, two passes, the final norm between them. Every tensor of the checkpoint is read at its shape, each once: the blocks and the weight map name
/// the 22 layers, and the 44 that run are theirs.
#[test]
fn nanbeige_describes_its_release() {
    use super::kinds::{Act, Between, Body, Ffn, Looped, Mixer, Mlp, Norm, Residual, Rope};
    let h = fixture("headers/Nanbeige4.2-3B.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.desc.embed.scale), (44, false, 3072, 166_144, 1.0));
    assert_eq!(d.looped, Some(Looped::whole(44, 2, Between::FinalNorm)));
    let order = d.order();
    assert_eq!((order.len(), order[43], order[44], order[87], d.named_layers(44)), (88, (43, 0), (0, 1), (43, 1), 22));
    let n = Norm::rms(1e-5);
    assert_eq!(d.desc.final_norm, n);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == n && b.norm_out.is_none() && b.residual == Residual::Add, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.window, a.bias), (48, 8, 128, 128, None, false), "block {i}");
                assert_eq!((a.rope.clone(), a.q_norm, a.scale), (Some(Rope::plain(70_000_000.0, 128)), None, 128f32.powf(-0.5)), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => assert_eq!(
                *m,
                Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
                "block {i}"
            ),
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.names().len(), have.len()), (201, 201));
}

/// The Nanbeige builder reads a config as the release's class does: unsaid, 22 layers of 3,072 with 48 heads of 64 over as many key heads, the rotary's
/// base 50,000, eps 1e-5, two passes and the final norm between them; `skip_loop_final_norm` leaves nothing between the passes; one pass is a model
/// with no loop; three passes with their two losses' weights are three. What it does not take is refused in words that name it.
#[test]
fn nanbeige_reads_its_config_as_the_class_does() {
    use super::kinds::{Between, Body, Looped, Mixer, Norm, Rope};
    let tiny = |keys: serde_json::Value| {
        // (the loops and the rotary's base are said: the family's readers default them differently, so a config without them is refused)
        let mut c = serde_json::json!({"architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige", "num_loops": 2, "rope_theta": 50_000.0});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.final_norm), (44, 3072, 166_144, Norm::rms(1e-5)));
    assert_eq!(d.looped, Some(Looped::whole(44, 2, Between::FinalNorm)));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!() };
    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.rope.clone()), (48, 48, 64, Some(Rope::plain(50_000.0, 64))));
    let small = serde_json::json!({"hidden_size": 256, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
        "kv_channels": 128, "vocab_size": 64, "intermediate_size": 512});
    let with = |keys: serde_json::Value| {
        let mut c = tiny(small.clone());
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let looped = |keys: serde_json::Value| describe(&with(keys)).unwrap_or_else(|e| panic!("{}", e.msg)).looped;
    assert_eq!(looped(serde_json::json!({})), Some(Looped::whole(6, 2, Between::FinalNorm)));
    assert_eq!(looped(serde_json::json!({"skip_loop_final_norm": true})), Some(Looped::whole(6, 2, Between::AsIs)));
    assert_eq!(looped(serde_json::json!({"num_loops": 1, "skip_loop_final_norm": true})), None);
    assert_eq!(looped(serde_json::json!({"num_loops": 3, "loop_loss_weights": [0.5, 1.0]})), Some(Looped::whole(6, 3, Between::FinalNorm)));
    assert_eq!(looped(serde_json::json!({"loop_share_kv": false, "enable_depth_attention": false, "loop_loss_weights": []})).map(|l| l.passes), Some(2));
    // (the looped model names the tensors of the model with no loop)
    let (two, one) = (describe(&with(serde_json::json!({}))).unwrap(), describe(&with(serde_json::json!({"num_loops": 1}))).unwrap());
    assert!(two.names() == one.names() && two.desc == one.desc && two.blocks == one.blocks);
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(with(serde_json::json!({"num_loops": 0})), "num_loops = 0");
    refused(with(serde_json::json!({"num_loops": 2, "loop_loss_weights": [0.5, 1.0]})), "2 loop_loss_weights beside num_loops = 2");
    refused(with(serde_json::json!({"loop_share_kv": true})), "loop_share_kv");
    refused(with(serde_json::json!({"enable_double_loop_split": true})), "enable_double_loop_split");
    refused(with(serde_json::json!({"enable_depth_attention": true})), "enable_depth_attention");
    refused(with(serde_json::json!({"kv_channels": 64})), "kv_channels = 64 beside heads of 128");
    refused(with(serde_json::json!({"hidden_act": "gelu"})), "hidden_act");
    refused(with(serde_json::json!({"mlp_bias": true})), "mlp_bias");
    refused(with(serde_json::json!({"zz_new": 1})), "zz_new");
}

/// Nemotron-Labs Dory as released (its recorded header): 72 blocks of 2,560, an attention's then an MLP's in turn, every norm a weightless L2 norm; the
/// attention 16 query heads over 4 of 256, sliding over 1,024 positions with the rotary of base 10,000 but every fourth layer's over the whole context at
/// 10,000,000, unit queries and keys, the queries scaled a channel after the rotary (sqrt(256) / 0.0177), a gate of its own product scaled a channel
/// (2560^0.25 / 0.0177), the output normed before its product; the MLP of 7,168 scaled a channel (sqrt(2560)) and normed before `down`; the residual
/// normalized at rates times 0.05 / 0.0177; the head its own, the logits scaled a vocabulary entry (1 / 0.0177). Blocks 16 to 56 run twice, each pass from
/// the final norm of the residual plus the entry's, keys and values a pass. Every tensor of the checkpoint is read at its shape, each once.
#[test]
fn dory_describes_its_release() {
    use super::kinds::{Act, Attn, Between, Body, Ffn, GateFrom, Looped, Mixer, Mlp, Norm, NormKind, NormWeight, PassCache, Residual, Rope, Rounding};
    let h = fixture("headers/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.desc.embed.scale), (72, false, 2560, 131_072, 1.0));
    assert_eq!(d.looped, Some(Looped { blocks: (16, 56), passes: 2, between: Between::FinalNormPlusEntry, cache: PassCache::Own }));
    assert_eq!((d.order().len(), d.named_layers(56)), (112, 36));
    let l2 = Norm { kind: NormKind::L2, weight: NormWeight::None, eps: 1e-6, rounding: Rounding::F32 };
    assert_eq!(
        (d.desc.final_norm, d.final_norm.as_str(), d.desc.head.vocab_scale, d.desc.head.rounding),
        (l2, "", Some((1.0 / 0.0177f64) as f32), Rounding::Once)
    );
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == l2 && b.norm_out == Some(l2) && b.residual == Residual::Lerp { scale: (0.05f64 / 0.0177) as f32 }, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let full = (i / 2 + 1) % 4 == 0;
                let Attn { heads, kv_heads, head_dim, window, rope, q_norm, k_norm, gate, q_chan, gate_scale, o_norm, scale, .. } = a.clone();
                assert_eq!(
                    (heads, kv_heads, head_dim, window, q_norm, k_norm, o_norm),
                    (16, 4, 256, (!full).then_some(1024), Some(l2), Some(l2), Some(l2)),
                    "block {i}"
                );
                assert_eq!(rope, Some(Rope::plain(if full { 10_000_000.0 } else { 10_000.0 }, 256)), "block {i}");
                assert_eq!((gate.map(|g| (g.act, g.from, g.norm)), scale), (Some((Act::Sigmoid, GateFrom::Own, None)), 1.0 / 16.0), "block {i}");
                assert_eq!((q_chan, gate_scale), (Some((16.0 / 0.0177f64) as f32), Some((2560f64.powf(0.25) / 0.0177) as f32)), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert_eq!(*m, Mlp { scales: Some(2560f64.sqrt() as f32), norm: Some(l2), ..Mlp::gated(Act::Silu) }, "block {i}");
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    assert_eq!(d.blocks[16].iter().find(|(r, _)| r == "rate").map(|(_, s)| s.names()), Some(vec!["backbone.layers.16.attn_alpha".to_string()]));
    assert_eq!(d.extra.iter().map(|(r, s)| (r.as_str(), s.names())).collect::<Vec<_>>(), [("logit_scale", vec!["lm_head.logit_scale".to_string()])]);
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.names().len(), have.len()), (507, 507));
}

/// The Dory builder reads a config as its two readers agree on it, and refuses in words what they read apart: the keys they default differently
/// unsaid (`initializer_range`, the sections, the passes), a partial rotary, a gate's scale of its own, odd sections, blocks out of their turn. One pass is
/// a model with no loop; "last_loop" is the passes sharing the last one's keys and values; `n_recurrent_layers` unsaid is the blocks between the others.
#[test]
fn dory_reads_its_config_as_its_readers_agree() {
    use super::kinds::{Between, Looped, PassCache};
    let types: Vec<&str> = (0..8)
        .map(|i| {
            if i % 2 == 1 {
                "mlp"
            } else if i == 6 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let base = serde_json::json!({"architectures": ["DoryForCausalLM"], "model_type": "dory", "vocab_size": 64, "hidden_size": 256,
        "num_hidden_layers": 8, "intermediate_size": 512, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "initializer_range": 0.02,
        "n_input_layers": 2, "n_recurrent_layers": 4, "n_output_layers": 2, "n_recurrent_loops": 3, "sliding_window": 8, "layer_types": types,
        "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}, "full_attention": {"rope_type": "default", "rope_theta": 1e6}}});
    let with = |keys: serde_json::Value| {
        let mut c = base.clone();
        for (k, v) in keys.as_object().unwrap() {
            match v {
                serde_json::Value::Null => c.as_object_mut().unwrap().remove(k),
                v => c.as_object_mut().unwrap().insert(k.clone(), v.clone()),
            };
        }
        c
    };
    let looped = |keys: serde_json::Value| describe(&with(keys)).unwrap_or_else(|e| panic!("{}", e.msg)).looped;
    let run = |passes, cache| Some(Looped { blocks: (2, 6), passes, between: Between::FinalNormPlusEntry, cache });
    assert_eq!(looped(serde_json::json!({})), run(3, PassCache::Own));
    assert_eq!(looped(serde_json::json!({"n_recurrent_layers": null})), run(3, PassCache::Own));
    assert_eq!(looped(serde_json::json!({"recurrent_kv_cache_mode": "last_loop"})), run(3, PassCache::Last));
    assert_eq!(looped(serde_json::json!({"n_recurrent_loops": 1})), None);
    // (the looped model names the tensors of the model with no loop)
    let (three, one) = (describe(&with(serde_json::json!({}))).unwrap(), describe(&with(serde_json::json!({"n_recurrent_loops": 1}))).unwrap());
    assert!(three.names() == one.names() && three.desc == one.desc && three.blocks == one.blocks);
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    for key in ["initializer_range", "n_input_layers", "n_output_layers", "n_recurrent_loops"] {
        refused(with(serde_json::json!({ key: null })), &format!("no {key}"));
    }
    refused(with(serde_json::json!({"rope_parameters": null})), "no rope_parameters");
    refused(with(serde_json::json!({"layer_types": null})), "no list layer_types");
    refused(with(serde_json::json!({"attention_output_gate_logit_scale_init": 16.0})), "attention_output_gate_logit_scale_init");
    refused(with(serde_json::json!({"n_input_layers": 1, "n_recurrent_layers": 5})), "whole layers");
    refused(with(serde_json::json!({"n_recurrent_layers": 2})), "blocks 2 + 2 + 2 of num_hidden_layers 8");
    refused(
        with(serde_json::json!({"layer_types": ["mlp", "sliding_attention", "mlp", "sliding_attention", "mlp", "full_attention", "mlp", "mlp"]})),
        "layer_types[0]",
    );
    refused(
        with(serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
            "full_attention": {"rope_type": "default", "rope_theta": 1e6}}})),
        "a partial rotary",
    );
    refused(with(serde_json::json!({"recurrent_kv_cache_mode": "loop1"})), "loop1");
    refused(with(serde_json::json!({"tie_word_embeddings": true})), "tied");
    refused(with(serde_json::json!({"hidden_act": "gelu"})), "hidden_act");
    refused(with(serde_json::json!({"zz_new": 1})), "zz_new");
}

/// Inkling as released (its recorded headers; its wrapper `inkling_mm_model`, its text model of no type): Inkling, 66 layers of 6,144, and Inkling-Small, 42
/// of 4,096. Every sixth layer attends over the whole context (64 query heads over 8 of 128; Small 32 over 8), the others over a window of 512 (64 over 16;
/// Small 32 over 8); no rotary: relative-position logits of 16 values a head over the window or 1,024 positions, q and k normed a head, scores times
/// 1/128, the log-scaled temperature from position 128,000 on the full layers; the keys, values and output each through a short convolution of 4 taps
/// with its residual. The first two layers' MLP is dense (24,576; Small 16,384) times its scalar; the others 256 experts of 3,072 (Small 2,048), 6 a token
/// by sigmoid scores and the choice bias, beside 2 shared experts the router weighs among them, times 8 and the router's scalar; each feed-forward's
/// output through a convolution too. The embedding normed by its weight, the head its own, the final state divided by 24 (Small 16). Every tensor of the
/// checkpoint is read at its shape, each once, but the towers and the 8 draft layers, left by name.
#[test]
fn inkling_describes_its_releases() {
    use super::kinds::{Act, Attn, Body, ConvRes, Ffn, Mixer, Mlp, Norm, RelPos, Rounding};
    let conv = Some(ConvRes::plain(4));
    for (name, layers, hidden, full, sliding, mup, (inter, moe_inter), names) in
        [("Inkling", 66, 6144, (64, 8), (64, 16), 24.0f32, (24_576, 3072), 1_382), ("Inkling-Small", 42, 4096, (32, 8), (32, 8), 16.0, (16_384, 2048), 878)]
    {
        let h = fixture(&format!("headers/{name}.json"));
        let text = h["config"].as_str().unwrap();
        let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.mtp_layers), (2 * layers, hidden, 201_024, false, 8), "{name}");
        assert_eq!(
            (d.desc.head.scale, d.desc.head.rounding, d.desc.embed.norm, d.desc.final_norm),
            (1.0 / mup, Rounding::Once, Some(Norm::rms(1e-6)), Norm::rms(1e-6))
        );
        assert_eq!(d.extra.iter().map(|(r, s)| (r.as_str(), s.names())).collect::<Vec<_>>(), [("embed_norm", vec!["model.llm.embed_norm.weight".to_string()])]);
        for (i, b) in d.desc.blocks.iter().enumerate() {
            let l = i / 2;
            let sl = (l + 1) % 6 != 0;
            assert_eq!(b.norm_in, Norm::rms(1e-6), "{name} block {i}");
            match &b.body {
                Body::Mixer(Mixer::Attention(a)) => {
                    let (nq, nk) = if sl { sliding } else { full };
                    let Attn { heads, kv_heads, head_dim, window, rope, q_norm, k_norm, scale, rel, log_scale, conv: c, .. } = a.clone();
                    assert_eq!(
                        (heads, kv_heads, head_dim, window, rope, q_norm, k_norm, scale),
                        (nq, nk, 128, sl.then_some(512), None, Some(Norm::rms(1e-6)), Some(Norm::rms(1e-6)), 1.0 / 128.0),
                        "{name} block {i}"
                    );
                    assert_eq!(
                        (rel, log_scale, c),
                        (Some(RelPos { dim: 16, extent: if sl { 512 } else { 1024 } }), (!sl).then_some((0.1, 128_000.0)), conv),
                        "{name} block {i}"
                    );
                }
                Body::Ffn(Ffn::Mlp(m)) => assert!(l < 2 && *m == Mlp { out_scale: true, conv, ..Mlp::gated(Act::Silu) }, "{name} block {i}"),
                Body::Ffn(Ffn::Moe(m)) => {
                    let r = &m.router;
                    assert!(l >= 2 && m.shared.is_none() && m.expert == Mlp::gated(Act::Silu), "{name} block {i}");
                    assert_eq!(
                        (m.experts, m.sink, m.conv, r.top_k, r.scale, r.bias, r.renorm, r.learned_scale),
                        (256, 2, conv, 6, 8.0, true, true, true),
                        "{name} block {i}"
                    );
                }
                other => panic!("{name} block {i}: {other:?}"),
            }
        }
        // (the widths: the checkpoint's `intermediate_size` is the experts', `dense_intermediate_size` the dense MLP's)
        assert_eq!(d.shapes.get("model.llm.layers.0.mlp.w13_dn.weight"), Some(&vec![2 * inter, hidden]), "{name}");
        assert_eq!(d.shapes.get("model.llm.layers.2.mlp.experts.w2_weight"), Some(&vec![256, hidden, moe_inter]), "{name}");
        let have = header_names(&h);
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        for n in d.names() {
            let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
            assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
        }
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!(d.names().len(), names, "{name}");
    }
}

/// Inkling 2 as released (its recorded header, Inkling-2-Small-MXFP8; its wrapper `inkling2`): 48 layers of 4,608, each an attention and 384 experts,
/// every block of the block attention residuals (the normed mix by a query of the block's own over the groups of 6 layers before it and the open
/// group's partial sum; a group closes at each sixth layer, 0, 6, ...; the first attention reads the embedding, the final norm the mix by the model's
/// query). Every sixth layer from the sixth (5, 11, ...) attends over the whole context (48 query heads over 8 of 128, its query, key and value inputs
/// three mixes each normed by its own weight, its keys' and values' convolutions dynamic, the log-scaled temperature from position 8,192 at 0.1), the
/// others over a window of 1,024 (48 over 8); no rotary: relative logits of 16 values a head over 1,024 positions, queries, keys and relative states
/// clipped at 22.63 and 8 after their scales, the values normed with no weight, scores times 1/sqrt(128), a sink a token, a sigmoid output gate, scaled
/// convolutions of 4 taps on the keys, values and output. The experts: 384 of 2,304, situ (4, 25), 8 a token by sigmoid scores and the choice bias,
/// renormalized, times 8; the block's output through a scaled convolution. The embedding normed by its weight, the head its own, the logits capped at 30.
/// The experts stored FP8 with a byte's scale a run of 32 (each stack's `_scale` beside it); every tensor of the checkpoint read at its shape, each once,
/// but the vision tower and the 5 draft layers, left by name.
#[test]
fn inkling2_describes_its_release() {
    use super::kinds::{Act, Attn, Body, Collapse, ConvRes, DepthMixP, Ffn, L2Clip, Mixer, Mlp, Norm, RelPos, Residual, Rounding};
    let conv = Some(ConvRes { taps: 4, scaled: true });
    let h = fixture("headers/Inkling-2-Small-MXFP8.json");
    let d = describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.mtp_layers, d.looped), (96, 4608, 201_024, false, 5, None));
    assert_eq!(
        (d.desc.head.softcap, d.desc.head.scale, d.desc.head.rounding, d.desc.head.collapse, d.desc.embed.norm, d.desc.final_norm),
        (Some(30.0), 1.0, Rounding::Once, Collapse::NormedMix, Some(Norm::rms(1e-6)), Norm::rms(1e-6))
    );
    let extra: Vec<(&str, Vec<String>)> = d.extra.iter().map(|(r, s)| (r.as_str(), s.names())).collect();
    assert_eq!(
        extra,
        [("embed_norm", vec!["model.llm.embed_norm.weight".to_string()]), ("out_mix_query", vec!["model.llm.attn_res.output_query".to_string()])]
    );
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        let sl = (l + 1) % 6 != 0;
        assert_eq!(b.norm_in, Norm::rms(1e-6), "block {i}");
        let query = |r: &str| d.blocks[i].iter().find(|(x, _)| x == "mix_query").map(|(_, s)| s.names()).unwrap_or_default().concat().contains(r);
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                assert_eq!(b.residual, Residual::DepthMix(DepthMixP { starts: l % 6 == 0, normed: true, queries: if sl { 1 } else { 3 } }), "block {i}");
                assert!(if l == 0 { !query("attn_queries") } else { query(&format!("attn_queries.{}", l - 1)) }, "block {i}");
                let nq = 48;
                let Attn {
                    heads,
                    kv_heads,
                    head_dim,
                    window,
                    rope,
                    q_norm,
                    k_norm,
                    v_norm,
                    scale,
                    rel,
                    log_scale,
                    conv: c,
                    clip,
                    kv_dyn,
                    token_sinks,
                    kv_in,
                    ..
                } = a.clone();
                assert_eq!(
                    (heads, kv_heads, head_dim, window, rope, q_norm, k_norm, v_norm, scale),
                    (nq, 8, 128, sl.then_some(1024), None, None, None, Some(Norm::rms_bare(1e-6)), 1.0 / 128f32.sqrt()),
                    "block {i}"
                );
                assert_eq!(
                    (rel, log_scale, c, clip, kv_dyn, token_sinks, kv_in, a.gate.map(|g| g.act)),
                    (
                        Some(RelPos { dim: 16, extent: 1024 }),
                        (!sl).then_some((0.1, 8192.0)),
                        conv,
                        Some(L2Clip { qk: 22.627_417, rel: 8.0 }),
                        !sl,
                        true,
                        !sl,
                        Some(Act::Sigmoid)
                    ),
                    "block {i}"
                );
            }
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!(b.residual, Residual::DepthMix(DepthMixP { starts: false, normed: true, queries: 1 }), "block {i}");
                assert!(query(&format!("mlp_queries.{l}")), "block {i}");
                let r = &m.router;
                assert_eq!(m.expert, Mlp::gated(Act::Situ { beta: 4.0, linear: 25.0 }), "block {i}");
                assert_eq!(
                    (m.experts, m.sink, m.conv, m.shared.is_none(), r.top_k, r.scale, r.bias, r.renorm, r.learned_scale),
                    (384, 0, conv, true, 8, 8.0, true, true, false),
                    "block {i}"
                );
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    // (the experts' FP8 stacks, each with its scales)
    assert_eq!(d.scales.len(), 2 * 48);
    assert_eq!(d.scales.get("model.llm.layers.7.mlp.experts.w13_weight").map(String::as_str), Some("model.llm.layers.7.mlp.experts.w13_weight_scale"));
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let left: Vec<&String> = have.iter().filter(|n| !d.names().contains(*n)).collect();
    assert!(left.iter().all(|n| !n.starts_with("model.")), "{left:?}");
    inkling2_tower_is(&d, 4608);
}

/// What Inkling 2's image tower is in a release whose text model is `out` wide (`describe::inkling2_tower`): 23 layers 1,024 wide of 16 heads and 4,096
/// neurons, each half's output times its scale, patches of 20 pixels in squares of 2 x 2, a table of 32 x 32 places read bilinearly, a class row before
/// them, a LayerNorm before the layers and none after, the pairwise rotary from place 1, and a projector of 4,096 neurons with no norm and no bias; the
/// image's rows after the embedding's norm, at the template's own turn. The kernels run it.
fn inkling2_tower_is(d: &super::describe::Described, out: usize) {
    use super::kinds::{Act, Angles, ImagePositions, PatchEmbed, Patches, Projector, Splice, TowerLayer, TowerMixer, TowerOut};
    let t = d.tower.as_ref().expect("no tower");
    assert_eq!((t.hidden, t.patches), (1024, Patches { channels: 3, patch: 20, frames: 1, merge: 2, frame_major: false, channel_last: true }));
    assert_eq!(t.embed, PatchEmbed::LinearEdgeTable { side: 32, eps: Some(1e-5), class: true });
    let mixer = TowerMixer::Scaled { heads: 16, act: Act::Gelu, theta: 10_000.0, first: 1, angles: Angles::Exact };
    assert_eq!(t.layers, vec![TowerLayer { mixer, inter: 4096, eps: 1e-5 }; 23]);
    let p = Projector {
        norm_eps: 0.0,
        hidden: 4096,
        act: Act::Gelu,
        out,
        bias: false,
        merged_norm: None,
        merging: false,
        post_norm: None,
        post_rms: None,
        bare: true,
        out_rms: None,
    };
    assert_eq!(t.projector, TowerOut::Mlp(p));
    let place = super::describe::INKLING2_IMAGE_PLACE;
    assert_eq!(t.splice, Splice { image_token: 200_054, place, positions: ImagePositions::Sequence, marks: None, after_norm: true });
    assert_eq!((t.set_layers(), t.embed.prefix(), t.tiles.is_none() && t.slices.is_none()), (Some(vec![0]), 1, true));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len()), (8, 23));
    assert_eq!(roles.tensor(None, "class_pos").unwrap(), "model.visual.backbone.embeddings.cls_position_embedding");
    assert_eq!(roles.tensor(Some(22), "scale_in").unwrap(), "model.visual.backbone.layers.22.ls_1.gamma");
}

/// Inkling 2 Mini's recorded header (`thinkingmachines/Inkling-2-Mini`, decoded as the engine reads it) describes the same tower into its text model's
/// 2,304, every one of its tensors read at its shape; a config that says no tower, or a checkpoint that holds none of its tensors, is the text model
/// alone; a tower of another kind is refused in words.
#[test]
fn inkling2s_two_sizes_have_one_tower() {
    let h = fixture("headers/Inkling-2-Mini.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let stored: crate::quantized::Tensors =
        header_tensors(&h).into_iter().map(|(n, (t, shape, _))| (n, (t, shape.iter().map(|x| *x as u64).collect()))).collect();
    let (made, t) = crate::quantized::decoded_record(&h, &stored).unwrap_or((cfg, stored));
    let d = describe(&made).unwrap_or_else(|e| panic!("{}", e.msg));
    inkling2_tower_is(&d, 2304);
    let tower: Vec<&String> = t.keys().filter(|n| n.starts_with("model.visual.")).collect();
    let read = d.names();
    assert_eq!(tower.len(), 422);
    for n in tower {
        assert!(read.contains(n), "{n}: not read");
        assert_eq!(d.shapes.get(n), Some(&t[n].1.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    let text: std::collections::BTreeSet<String> = t.keys().filter(|n| !n.starts_with("model.visual.")).cloned().collect();
    assert!(super::describe::describe_held(&made, &text).unwrap().tower.is_none());
    let with = |key: &str, v: serde_json::Value| {
        let mut c = made.clone();
        c["vision_config"][key] = v;
        c
    };
    let mut none = made.clone();
    none.as_object_mut().unwrap().remove("vision_config");
    assert!(describe(&none).unwrap().tower.is_none());
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(with("num_attention_heads", 15.into()), "not a tower of this kind");
    refused(with("hidden_act", "silu".into()), "takes a GELU");
    refused(with("text_hidden_size", 99.into()), "text_hidden_size");
    refused(with("patch_size", 16.into()), "two names of one value");
    // (a key nobody knows leaves the text model, which reads no images)
    text_alone_by(&made, "zz");
    let mut far = made.clone();
    far["image_token_id"] = 9_999_999.into();
    refused(far, "one of the vocabulary's");
}

/// The Inkling 2 builder reads a config as transformers' reader does (its small model's, tests/fixtures/inkling2_tiny_manifest.json): the sliding layers by
/// `layer_types`, else `local_layer_ids`, else every layer but each sixth; the groups of the residuals' mix by `n_layers_per_attn_res_block`; the experts'
/// width by `intermediate_size` or its other name; the first layer's attention reads the embedding (no query), a full layer three mixes, every other block
/// one; the clips, the temperature's floor and the caps as given. It refuses in words a part transformers builds whatever its key says turned off, shared
/// experts, a tied head, a key it does not know, the experts' width by two names that differ, and another stored format than the release's.
#[test]
fn inkling2_reads_its_config_as_transformers_does() {
    use super::kinds::{Body, DepthMixP, L2Clip, Mixer, Residual};
    let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling2_tiny_manifest.json")).unwrap();
    let base: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
    let with = |keys: serde_json::Value| {
        let mut c = base.clone();
        for (k, v) in keys.as_object().unwrap() {
            let t = c["text_config"].as_object_mut().unwrap();
            match v {
                serde_json::Value::Null => t.remove(k),
                v => t.insert(k.clone(), v.clone()),
            };
        }
        c
    };
    // (each attention's heads, window, temperature and mixes; each block's group start)
    let attn = |d: &super::describe::Described| -> Vec<(usize, Option<usize>, Option<(f32, f32)>, usize)> {
        d.desc
            .blocks
            .iter()
            .filter_map(|b| match (&b.body, &b.residual) {
                (Body::Mixer(Mixer::Attention(a)), Residual::DepthMix(r)) => Some((a.heads, a.window, a.log_scale, r.queries)),
                _ => None,
            })
            .collect()
    };
    let starts = |d: &super::describe::Described| -> Vec<bool> {
        d.desc.blocks.iter().map(|b| matches!(b.residual, Residual::DepthMix(DepthMixP { starts: true, normed: true, .. }))).collect()
    };
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let tensors: std::collections::BTreeSet<String> = m["tensors"].as_array().unwrap().iter().map(|e| e[0].as_str().unwrap().to_string()).collect();
    d.check(&tensors, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let (sl, fl) = ((4, Some(16), None, 1), (4, None, Some((0.5, 8.0)), 3));
    assert_eq!(attn(&d), [sl, fl, sl, fl]);
    assert_eq!(starts(&d), [true, false, false, false, false, false, true, false]);
    assert!(!d.blocks[0].iter().any(|(r, _)| r == "mix_query") && d.blocks[2].iter().any(|(r, _)| r == "mix_query"));
    let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[2].body else { panic!() };
    assert_eq!((a.clip, a.rel.map(|r| r.extent), a.conv.map(|c| (c.taps, c.scaled))), (Some(L2Clip { qk: 3.0, rel: 3.0 }), Some(32), Some((4, true))));
    assert_eq!(d.shapes.get("model.llm.layers.1.mlp.experts.w13_weight"), Some(&vec![8, 256, 256]));
    assert_eq!(d.shapes.get("model.llm.attn_res.attn_queries.0"), Some(&vec![3, 256]));
    // (`layer_types` over `local_layer_ids`; neither: each sixth layer full; groups of 2)
    let typed = describe(&with(serde_json::json!({"layer_types": ["hybrid", "hybrid_sliding", "hybrid", "hybrid"]}))).unwrap();
    assert_eq!(attn(&typed), [fl, sl, fl, fl], "a full first layer: three inputs, each the embedding as it is");
    assert_eq!(attn(&describe(&with(serde_json::json!({"local_layer_ids": null}))).unwrap()), [sl, sl, sl, sl]);
    let two = describe(&with(serde_json::json!({"n_layers_per_attn_res_block": 2}))).unwrap();
    assert_eq!(starts(&two), [true, false, false, false, true, false, false, false]);
    // (the experts' width by its other name; the two names agreeing)
    let other = describe(&with(serde_json::json!({"intermediate_size": null, "moe_intermediate_size": 64}))).unwrap();
    assert_eq!(other.shapes.get("model.llm.layers.0.mlp.experts.w2_weight"), Some(&vec![8, 256, 64]));
    assert!(describe(&with(serde_json::json!({"moe_intermediate_size": 128}))).is_ok());
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    for (key, v) in [("attn_res_normalize_values", false), ("use_value_norm_no_gamma", false), ("use_gate_bias", false), ("final_norm_pre_affine", true)] {
        refused(with(serde_json::json!({ key: v })), &format!("{key} = {v}"));
    }
    refused(with(serde_json::json!({"n_shared_experts": 2})), "n_shared_experts");
    refused(with(serde_json::json!({"moe_intermediate_size": 64})), "two names of the experts' width");
    refused(with(serde_json::json!({"tie_word_embeddings": true})), "tied");
    refused(with(serde_json::json!({"qk_l2_clip_threshold": 0.0})), "each above 0");
    refused(with(serde_json::json!({"zz_new": 1})), "zz_new");
    let mut q = base.clone();
    q["quantization_config"] = serde_json::json!({"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128], "scale_fmt": "ue8m0",
        "modules_to_not_convert": ["model.llm.unembed", "model.llm.layers.*.attn.*"]});
    refused(q.clone(), "weight_block_size");
    q["quantization_config"]["weight_block_size"] = serde_json::json!([1, 32]);
    let fp8 = describe(&q).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(fp8.scales.get("model.llm.layers.3.mlp.experts.w2_weight").map(String::as_str), Some("model.llm.layers.3.mlp.experts.w2_weight_scale"));
    q["quantization_config"]["modules_to_not_convert"] = serde_json::json!(["model.llm.unembed"]);
    refused(q, "the release's FP8 matrices are its experts' alone");
}

/// Inkling 2 Mini (`inkling2_loop`; its small model's config, tests/fixtures/inkling2_mini_tiny_manifest.json): Inkling 2's layers, and its looped run
/// by the release's `loop_config` or by the keys transformers' class reads, the two agreeing where both are given. The run is the layers' blocks
/// (`kinds::Looped`, layers 2 to 6: blocks 4 to 12) in three passes with `Between::Messages` of the gate's rank; a layer of the run names its four
/// gates (the attention's block three, the experts' block one) by the release's `controllers`, a layer outside it none, and the model names the
/// messages' queries, each [2 layers of the run, hidden]. Every tensor of the small model is read. Its classes' own defaults where a key is not
/// given (24 heads, a floor of 8,192, 128 experts of 1,152; a run of layers 6 to 18 in 3 passes at rank 64). A run that runs once is no loop. Refused in
/// words: a run that is not whole groups of layers after the first, a key of `loop_config` it does not know, `is_varloop`, two names of one value
/// that differ, and the release's stored form (modelopt's).
#[test]
fn inkling2_mini_reads_its_looped_layers() {
    use super::kinds::{Between, Body, Looped, Mixer, PassCache};
    let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling2_mini_tiny_manifest.json")).unwrap();
    let base: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
    let with = |keys: serde_json::Value| {
        let mut c = base.clone();
        for (k, v) in keys.as_object().unwrap() {
            let t = c["text_config"].as_object_mut().unwrap();
            match v {
                serde_json::Value::Null => t.remove(k),
                v => t.insert(k.clone(), v.clone()),
            };
        }
        c
    };
    let lp =
        |a: usize, b: usize, passes: usize, rank: usize| Looped { blocks: (2 * a, 2 * b), passes, between: Between::Messages { rank }, cache: PassCache::Own };
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let tensors: std::collections::BTreeSet<String> = m["tensors"].as_array().unwrap().iter().map(|e| e[0].as_str().unwrap().to_string()).collect();
    d.check(&tensors, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.names().len(), tensors.len(), "every tensor of the small model is read");
    assert_eq!((d.desc.blocks.len(), d.looped), (16, Some(lp(2, 6, 3, 16))));
    assert_eq!(d.order().len(), 32);
    let tensor = |b: usize, role: &str| d.blocks[b].iter().find(|(r, _)| r == role).map(|(_, s)| s.names().join(","));
    assert_eq!(tensor(4, "msg_down").as_deref(), Some("model.llm.layers.2.controllers.attn.down_weight"));
    assert_eq!(tensor(4, "msg_k_forget").as_deref(), Some("model.llm.layers.2.controllers.k.forget_weight"));
    assert_eq!(tensor(6, "msg_v_gain").as_deref(), Some("model.llm.layers.3.controllers.v.gain_weight"));
    assert_eq!(tensor(11, "msg_gain").as_deref(), Some("model.llm.layers.5.controllers.mlp.gain_weight"));
    assert_eq!(
        (tensor(5, "msg_k_down"), tensor(2, "msg_down"), tensor(3, "msg_down"), tensor(12, "msg_down"), tensor(13, "msg_down")),
        (None, None, None, None, None)
    );
    assert_eq!(d.blocks.iter().flatten().filter(|(r, _)| r.starts_with("msg")).count(), 4 * (9 + 3));
    let extra = |role: &str| d.extra.iter().find(|(r, _)| r == role).map(|(_, s)| s.names().join(","));
    assert_eq!(extra("msg_queries").as_deref(), Some("model.llm.middle_cycle_cross_pass_queries"));
    assert_eq!(extra("msg_kv_queries").as_deref(), Some("model.llm.middle_cycle_cross_pass_kv_queries"));
    assert_eq!(d.shapes.get("model.llm.middle_cycle_cross_pass_kv_queries"), Some(&vec![8, 256]));
    assert_eq!(d.shapes.get("model.llm.layers.4.controllers.k.down_weight"), Some(&vec![16, 512]));
    assert_eq!(d.shapes.get("model.llm.layers.4.controllers.mlp.forget_weight"), Some(&vec![256, 16]));
    // (transformers' keys in the place of the release's, and both where they agree; the class's defaults with neither)
    let keys = serde_json::json!({"loop_config": null, "loop_layer_index_start": 4, "loop_layer_index_end": 6, "loop_num_passes": 2, "loop_gate_rank": 8});
    assert_eq!(describe(&with(keys)).unwrap().looped, Some(lp(4, 6, 2, 8)));
    assert_eq!(describe(&with(serde_json::json!({"loop_layer_index_start": 2, "loop_gate_rank": 16}))).unwrap().looped, Some(lp(2, 6, 3, 16)));
    let wide = with(serde_json::json!({"loop_config": null, "num_hidden_layers": 24, "n_layers_per_attn_res_block": 6, "local_layer_ids": null,
        "num_attention_heads": null, "swa_num_attention_heads": null, "log_scaling_n_floor": null, "intermediate_size": null, "n_routed_experts": null}));
    let wide = describe(&wide).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(wide.looped, Some(lp(6, 18, 3, 64)));
    let (Body::Mixer(Mixer::Attention(sl)), Body::Mixer(Mixer::Attention(fl)), Body::Ffn(super::kinds::Ffn::Moe(e))) =
        (&wide.desc.blocks[0].body, &wide.desc.blocks[10].body, &wide.desc.blocks[1].body)
    else {
        panic!()
    };
    assert_eq!((sl.heads, fl.heads, fl.log_scale, e.experts), (24, 24, Some((0.5, 8192.0)), 128));
    assert_eq!(wide.shapes.get("model.llm.layers.0.mlp.experts.w2_weight"), Some(&vec![128, 256, 1152]));
    // (a run that runs once is no loop: Inkling 2's layers, and no gate or query read)
    let once =
        describe(&with(serde_json::json!({"loop_config": {"core_start": 2, "core_end": 6, "num_passes": 1, "gate_rank": 16, "is_varloop": false}}))).unwrap();
    assert_eq!(once.looped, None);
    assert!(!once.blocks.iter().flatten().chain(&once.extra).any(|(r, _)| r.starts_with("msg")));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    let loop_of = |a: usize, b: usize, passes: usize, rank: usize, var: bool| {
        with(serde_json::json!({"loop_config": {"core_start": a, "core_end": b, "num_passes": passes, "gate_rank": rank, "is_varloop": var}}))
    };
    for (a, b, passes, rank) in [(0, 4, 3, 16), (3, 6, 3, 16), (2, 5, 3, 16), (2, 10, 3, 16), (4, 4, 3, 16), (2, 6, 0, 16), (2, 6, 3, 0)] {
        refused(loop_of(a, b, passes, rank, false), "whole groups of 2 layers after the first");
    }
    refused(loop_of(2, 6, 3, 16, true), "is_varloop = true");
    refused(with(serde_json::json!({"loop_num_passes": 2})), "num_passes = 3 beside loop_num_passes = 2");
    refused(with(serde_json::json!({"loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 16, "is_varloop": false, "zz": 1}})), "zz");
    refused(with(serde_json::json!({"loop_config": 3})), "is not an object");
    let mut stored = base.clone();
    stored["quantization_config"] = serde_json::json!({"quant_method": "modelopt", "quant_algo": "NVFP4"});
    refused(stored, super::describe::INKLING2_MODELOPT_NOT_READ);
    // (the other size has no loop, whatever keys it is given)
    let mut small = base.clone();
    small["model_type"] = "inkling2".into();
    small["text_config"]["model_type"] = "inkling2_text".into();
    refused(small, "loop_config");
}

/// The Inkling builder reads a config as transformers' reader does: the sliding layers by `layer_types`, else `local_layer_ids`, else every layer but each
/// sixth; the dense layers by `mlp_layer_types`, else the first `dense_mlp_idx`; the widths by `dense_intermediate_size` (the checkpoints' form, beside which
/// `intermediate_size` is the experts') or by `intermediate_size` and `moe_intermediate_size`; no log-scaled temperature where `log_scaling_n_floor` is
/// unsaid; no shared experts with none. It refuses in words a part transformers builds whatever its key says turned off, a soft-cap transformers does not
/// apply, a tied head and a key it does not know.
#[test]
fn inkling_reads_its_config_as_transformers_does() {
    use super::kinds::{Body, Ffn, Mixer};
    let base = serde_json::json!({"architectures": ["InklingForConditionalGeneration"], "model_type": "inkling_mm_model", "eos_token_id": 2,
        "text_config": {"hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "swa_head_dim": 64, "sliding_window_size": 8, "d_rel": 4, "rel_extent": 16,
        "log_scaling_n_floor": 4, "log_scaling_alpha": 0.5, "local_layer_ids": [0, 2], "dense_mlp_idx": 1, "sconv_kernel_size": 3,
        "dense_intermediate_size": 512, "intermediate_size": 64, "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "route_scale": 2.0, "logits_mup_width_multiplier": 4.0, "use_embed_norm": true, "use_sconv": true}});
    let with = |keys: serde_json::Value| {
        let mut c = base.clone();
        for (k, v) in keys.as_object().unwrap() {
            let t = c["text_config"].as_object_mut().unwrap();
            match v {
                serde_json::Value::Null => t.remove(k),
                v => t.insert(k.clone(), v.clone()),
            };
        }
        c
    };
    let attn = |d: &super::describe::Described| -> Vec<(usize, Option<usize>, Option<(f32, f32)>)> {
        d.desc
            .blocks
            .iter()
            .filter_map(|b| match &b.body {
                Body::Mixer(Mixer::Attention(a)) => Some((a.heads, a.window, a.log_scale)),
                _ => None,
            })
            .collect()
    };
    let ffn = |d: &super::describe::Described| -> Vec<(bool, usize)> {
        d.desc
            .blocks
            .iter()
            .filter_map(|b| match &b.body {
                Body::Ffn(Ffn::Mlp(_)) => Some((true, 0)),
                Body::Ffn(Ffn::Moe(m)) => Some((false, m.sink)),
                _ => None,
            })
            .collect()
    };
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let (sl, fl) = ((4, Some(8), None), (2, None, Some((0.5, 4.0))));
    assert_eq!(attn(&d), [sl, fl, sl, fl]);
    assert_eq!(ffn(&d), [(true, 0), (false, 1), (false, 1), (false, 1)]);
    assert_eq!(d.shapes.get("model.llm.layers.0.mlp.w13_dn.weight"), Some(&vec![1024, 256]));
    assert_eq!(d.shapes.get("model.llm.layers.1.mlp.experts.w13_weight"), Some(&vec![8, 128, 256]));
    assert_eq!(d.shapes.get("model.llm.layers.1.mlp.gate.weight"), Some(&vec![9, 256]));
    // (`layer_types` over `local_layer_ids`; neither: each sixth layer full)
    let typed = describe(&with(serde_json::json!({"layer_types": ["hybrid", "hybrid_sliding", "hybrid", "hybrid"]}))).unwrap();
    assert_eq!(attn(&typed), [fl, sl, fl, fl]);
    assert_eq!(attn(&describe(&with(serde_json::json!({"local_layer_ids": null}))).unwrap()), [sl, sl, sl, sl]);
    // (`mlp_layer_types` over `dense_mlp_idx`; the widths without `dense_intermediate_size`; no shared experts)
    let m = describe(&with(serde_json::json!({"mlp_layer_types": ["sparse", "dense", "sparse", "dense"], "dense_intermediate_size": null,
        "intermediate_size": 384, "moe_intermediate_size": 32, "n_shared_experts": 0})))
    .unwrap();
    assert_eq!(ffn(&m), [(false, 0), (true, 0), (false, 0), (true, 0)]);
    assert_eq!(m.shapes.get("model.llm.layers.1.mlp.w13_dn.weight"), Some(&vec![768, 256]));
    assert_eq!(m.shapes.get("model.llm.layers.0.mlp.experts.w13_weight"), Some(&vec![8, 64, 256]));
    assert!(m.blocks[1].iter().all(|(r, _)| !r.starts_with("sink_")));
    assert!(attn(&describe(&with(serde_json::json!({"log_scaling_n_floor": null}))).unwrap()).iter().all(|a| a.2.is_none()));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    for key in ["use_embed_norm", "use_sconv", "shared_expert_sink", "norm_after_topk", "use_global_scale", "use_gate_bias"] {
        refused(with(serde_json::json!({ key: false })), &format!("{key} = false"));
    }
    refused(with(serde_json::json!({"final_logit_softcapping": 30.0})), "final_logit_softcapping");
    refused(with(serde_json::json!({"moe_intermediate_size": 32})), "moe_intermediate_size = 32 beside dense_intermediate_size");
    refused(with(serde_json::json!({"conv_kernel_size": 4})), "two names of one width");
    refused(with(serde_json::json!({"local_layer_ids": [0, 9]})), "past the 4 layers");
    refused(with(serde_json::json!({"tie_word_embeddings": true})), "tied");
    refused(with(serde_json::json!({"hidden_act": "gelu"})), "hidden_act");
    refused(with(serde_json::json!({"zz_new": 1})), "zz_new");
}

/// LongCat-Flash-Chat as released (its recorded header; its config names no model type, its architecture `LongcatFlashForCausalLM` does): 28 layers of
/// 6,144, each five blocks: a latent attention (64 heads, query latent 1,536 and key-value latent 512 each normed at 1e-5 and scaled by sqrt(6144 /
/// rank), heads of 128 + 64 rotated in interleaved pairs at 10,000,000, values of 128), a gated SiLU MLP of 12,288, the second attention and MLP, then
/// the shortcut experts on the first MLP's normed input: 512 gated SiLU experts of 2,048 and 256 identity experts, the softmax of the router's logits,
/// the best 12 of the scores plus the choice bias, unnormalized, times 6. Every norm is the release's (the normed value cast to bf16, then times the
/// weight) and the head's logits bf16. Every tensor of the checkpoint but the draft layer's is read at its shape, each once; the lowering of the latent
/// attention on plain residuals is the one that runs it (its parts the others refuse by name), a family of its own.
#[test]
fn longcat_flash_describes_its_release() {
    use super::kinds::{Act, Body, Ffn, Mixer, Mlp, Norm, NormKind, Residual, RopeStyle, Rounding, RouterScore};
    let h = fixture("headers/LongCat-Flash-Chat.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.looped), (140, false, 6144, 131_072, None));
    assert_eq!((d.desc.head.rounding, d.desc.final_norm.rounding), (Rounding::Once, Rounding::Twice));
    let n = Norm { rounding: Rounding::Twice, ..Norm::rms(1e-5) };
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert_eq!((b.norm_out, b.residual.clone()), (None, Residual::Add), "block {i}");
        match (i % 5, &b.body) {
            (0 | 2, Body::Mixer(Mixer::Mla(m))) => {
                assert_eq!(b.norm_in, n, "block {i}");
                assert_eq!(
                    (m.heads, m.q_lora, m.kv_lora, m.nope, m.rope_dim, m.v_dim, m.q_norm, m.kv_norm),
                    (64, Some(1536), 512, 128, 64, 128, n, n),
                    "block {i}"
                );
                let r = m.rope.as_ref().unwrap();
                assert_eq!(
                    (r.theta, r.dim, r.style, m.scale, m.indexer.is_none()),
                    (10_000_000.0, 64, RopeStyle::Interleaved, 192f32.powf(-0.5), true),
                    "block {i}"
                );
                assert_eq!(m.lora_scales, Some((2.0, 12f64.sqrt() as f32)), "block {i}");
            }
            (1 | 3, Body::Ffn(Ffn::Mlp(m))) => assert!(b.norm_in == n && *m == Mlp::gated(Act::Silu), "block {i}"),
            (4, Body::Ffn(Ffn::Moe(m))) => {
                assert_eq!(
                    (b.norm_in.kind, m.input_of, m.experts, m.zero_experts, m.shared.is_none()),
                    (NormKind::Identity, Some(i - 3), 512, 256, true),
                    "block {i}"
                );
                let r = &m.router;
                assert_eq!((r.score, r.bias, r.top_k, r.renorm, r.scale, r.groups), (RouterScore::Softmax, true, 12, false, 6.0, None), "block {i}");
            }
            (_, other) => panic!("block {i}: {other:?}"),
        }
    }
    assert_eq!(
        d.blocks[4].iter().map(|(r, s)| (r.as_str(), s.names().len())).collect::<Vec<_>>(),
        [("router", 1), ("choice_bias", 1), ("experts_gate_up", 1024), ("experts_down", 512)]
    );
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let drafts = have.iter().filter(|n| n.starts_with("model.mtp.")).count();
    assert_eq!((d.names().len(), have.len() - drafts), (43_739, 43_739));
    // (its parts no other lowering runs: the identity experts first, by name; the latent attention on plain residuals runs them)
    assert_eq!(crate::dynamic::split::not_run(&d), Some(super::kinds::Moe::ZERO_NOT_RUN));
    assert_eq!(crate::dynamic::split::not_run_except(&d, crate::dynamic::split::PLAIN_RUNS), None);
    assert!(crate::dynamic::split::loader(&d).is_ok());
    assert_eq!(crate::support::family(text, "LongCat-Flash-Chat").unwrap(), crate::support::Family::LongCat);
}

/// LongCat-Flash-Lite by its recorded header (meituan-longcat/LongCat-Flash-Lite, `LongcatFlashNgramForCausalLM`): LongCat-Flash's five blocks a layer
/// after the averaged n-gram embedding, its tables' sizes and the projections' shapes the checkpoint's, every tensor read but the draft layer's; every
/// lowering refuses it in the embedding's name, and its family is LongCat-Flash's. The small model's config (the logits checks') describes the same kind;
/// an n-gram embedding whose tables do not divide the width, of a ratio that makes no whole table, or with no end token is refused in words.
#[test]
fn longcat_flash_lite_describes_its_n_gram_embedding() {
    use super::kinds::{NgramMean, TableAt};
    let h = fixture("headers/LongCat-Flash-Lite.json");
    let text = h["config"].as_str().unwrap();
    let c: serde_json::Value = serde_json::from_str(text).unwrap();
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let (vocab, hidden) = (c["vocab_size"].as_u64().unwrap(), c["hidden_size"].as_u64().unwrap() as usize);
    let g = d.desc.embed.ngram.expect("an n-gram embedding");
    let (order, splits) = (c["emb_neighbor_num"].as_u64().unwrap() as usize, c["emb_split_num"].as_u64().unwrap() as usize);
    let base = (c["ngram_vocab_size_ratio"].as_f64().unwrap() * vocab as f64) as u64;
    let eos = c["eos_token_id"].as_u64().unwrap() as u32;
    assert_eq!(g, NgramMean { order, splits, base, radix: vocab, eos, table: TableAt::Host });
    assert_eq!((d.desc.blocks.len() % 5, d.desc.embed.table), (0, TableAt::Gpu));
    let roles: Vec<(&str, usize)> = d.extra.iter().map(|(r, s)| (r.as_str(), s.names().len())).collect();
    assert_eq!(roles, [("ngram", g.tables()), ("ngram_proj", g.tables())]);
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    let last = format!("model.ngram_embeddings.embedders.{}.weight", g.tables() - 1);
    assert_eq!(d.shapes[&last], vec![(base + 2 * g.tables() as u64 - 1) as usize, hidden / g.tables()]);
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(have.iter().filter(|n| !d.names().contains(*n)).all(|n| n.starts_with("model.mtp.")));
    assert_eq!(crate::dynamic::split::not_run(&d), Some(NgramMean::NOT_RUN));
    // (the lowering of the latent attention on plain residuals runs it, no other)
    assert_eq!(crate::dynamic::split::not_run_except(&d, crate::dynamic::split::PLAIN_RUNS), None);
    assert_eq!(crate::dynamic::split::not_run_except(&d, crate::dynamic::split::ERNIE_RUNS), Some(NgramMean::NOT_RUN));
    crate::dynamic::split::loader(&d).map(|_| ()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(crate::support::family(text, "LongCat-Flash-Lite").unwrap(), crate::support::Family::LongCat);
    // (the small model: 2 tables for each order of 2 to 5 over twice its vocabulary)
    let tiny: serde_json::Value = serde_json::from_str(fixture("longcat_lite_tiny_manifest.json")["config"].as_str().unwrap()).unwrap();
    let t = describe(&tiny).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(t.desc.embed.ngram, Some(NgramMean { order: 5, splits: 2, base: 8192, radix: 4096, eos: 2, table: TableAt::Host }));
    let with = |keys: serde_json::Value| {
        let mut c = tiny.clone();
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        describe(&c).map(|_| ()).unwrap_err().msg
    };
    assert!(with(serde_json::json!({"emb_split_num": 3})).contains("each a whole part of the width"));
    assert!(with(serde_json::json!({"ngram_vocab_size_ratio": 0.3})).contains("whole tables of whole rows"));
    assert!(with(serde_json::json!({"emb_neighbor_num": 1})).contains("an n-gram embedding of 2 tables for each order up to 1"));
    assert!(with(serde_json::json!({"eos_token_id": null})).contains("no eos_token_id"));
    assert!(with(serde_json::json!({"oe_split_num": 2})).contains("oe_split_num"));
}

/// The LongCat-Flash builder refuses in words what its readers read apart or what no kind holds: Flash-Lite-Sparse's indexer (by its architecture),
/// Flash-Lite's n-gram embedding without its keys and those keys in a model without it, `num_hidden_layers`, a scale of the latents turned off, an attention other than the latent one, a draft key
/// left alone; unsaid, the routed experts' scale is 6 and no identity expert is a model without them.
#[test]
fn longcat_flash_reads_its_config_as_its_readers_agree() {
    let base = serde_json::json!({"architectures": ["LongcatFlashForCausalLM"], "vocab_size": 64, "hidden_size": 256, "ffn_hidden_size": 512,
        "expert_ffn_hidden_size": 128, "num_layers": 2, "num_attention_heads": 2, "kv_lora_rank": 64, "q_lora_rank": 128, "qk_rope_head_dim": 32,
        "v_head_dim": 64, "qk_nope_head_dim": 64, "n_routed_experts": 4, "zero_expert_num": 2, "moe_topk": 2, "rope_theta": 1e6});
    let with = |keys: serde_json::Value| {
        let mut c = base.clone();
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let moe = |c: serde_json::Value| match describe(&c).unwrap_or_else(|e| panic!("{}", e.msg)).desc.blocks[4].body.clone() {
        super::kinds::Body::Ffn(super::kinds::Ffn::Moe(m)) => (m.router.scale, m.zero_experts, m.input_of),
        b => panic!("{b:?}"),
    };
    assert_eq!(moe(with(serde_json::json!({}))), (6.0, 2, Some(1)));
    assert_eq!(moe(with(serde_json::json!({"zero_expert_num": 0, "routed_scaling_factor": 2.5}))), (2.5, 0, Some(1)));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(with(serde_json::json!({"architectures": ["LongcatFlashNgramForCausalLM"]})), "without ngram_vocab_size_ratio");
    refused(with(serde_json::json!({"architectures": ["LongcatCausalLM"]})), super::describe::LONGCAT_SPARSE_NOT_DESCRIBED);
    refused(with(serde_json::json!({"ngram_vocab_size_ratio": 2})), "whose architecture has no n-gram embedding");
    refused(with(serde_json::json!({"num_hidden_layers": 4})), "num_hidden_layers");
    refused(with(serde_json::json!({"mla_scale_kv_lora": false})), "mla_scale_kv_lora = false");
    refused(with(serde_json::json!({"attention_method": "LSA"})), "attention_method");
    refused(with(serde_json::json!({"zero_expert_type": "zero"})), "zero_expert_type");
    refused(with(serde_json::json!({"moe_topk": 7})), "moe_topk = 7");
    refused(with(serde_json::json!({"zz_new": 1})), "zz_new");
}

/// Ripple as released (Ricursive's, its recorded header): 80 layers of 5,120, each an attention and a gated MLP of 40,960 between two norms; the attention
/// 80 query heads over 8 of 128, twice the hidden width, with normed queries and keys, an output gate of its own product and a value residual; its sliding
/// layers (four of every five) windowed to 1,024 positions with the plain rotary and every fifth over the whole context with no positions; the MLP's gate
/// and up held to 20; the embedding times 71.5, the bf16 of the config's 71.554. Every tensor of the checkpoint is read at its shape.
#[test]
fn ricursive_describes_its_release() {
    use super::kinds::{Act, Body, Clamp, Ffn, GateFrom, Mixer, Mlp, Norm, OutGate, Rope};
    let h = fixture("headers/Ripple-65B-Preview.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.desc.embed.scale), (160, false, 5120, 100_352, 71.5));
    let n = Norm::rms(1e-6);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == n && b.norm_out == Some(n) && b.residual == super::kinds::Residual::Add, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let sliding = (i / 2) % 5 != 4;
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.window, a.v_res), (80, 8, 128, 128, sliding.then_some(1024), true), "block {i}");
                assert_eq!((a.q_norm, a.k_norm, a.rope.clone()), (Some(n), Some(n), sliding.then(|| Rope::plain(10_000.0, 128))), "block {i}");
                assert_eq!(a.gate, Some(OutGate { act: Act::Sigmoid, from: GateFrom::Own, norm: None }), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => {
                assert_eq!(
                    *m,
                    Mlp { act: Act::Silu, gated: true, bias: false, clamp: Some(Clamp::Gate(20.0)), scales: None, norm: None, out_scale: false, conv: None },
                    "block {i}"
                )
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.names().len(), have.len()), (1203, 1203));
    assert_eq!(d.blocks[0].iter().find(|(r, _)| r == "v_res").map(|(_, s)| s.names()), Some(vec!["model.layers.0.self_attn.value_res_lambda".to_string()]));
}

/// The Ricursive builder reads a config as the release's class does: unsaid, layer i is full where i mod 5 is 4, the window 1,024, the output gated,
/// no value residual, no limit, no scale; a null window leaves the sliding layers every position and their rotary; a limit of 0 is none; without the
/// gate or the value residual their tensors are not read. What it does not take is refused in words that name it.
#[test]
fn ricursive_reads_its_config_as_the_class_does() {
    use super::kinds::{Body, Ffn, Mixer};
    let tiny = |keys: serde_json::Value| {
        let mut c = serde_json::json!({"architectures": ["RicursiveForCausalLM"], "model_type": "ricursive", "hidden_size": 256, "num_hidden_layers": 10,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 64, "intermediate_size": 512});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let attn = |d: &super::describe::Described| -> Vec<(Option<usize>, bool, bool, bool)> {
        let of = |b: &super::kinds::Block| match &b.body {
            Body::Mixer(Mixer::Attention(a)) => Some((a.window, a.rope.is_some(), a.gate.is_some(), a.v_res)),
            _ => None,
        };
        d.desc.blocks.iter().filter_map(of).collect()
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let want: Vec<_> = (0..10).map(|l| if l % 5 == 4 { (None, false, true, false) } else { (Some(1024), true, true, false) }).collect();
    assert_eq!(attn(&d), want);
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.clamp.is_none()) && d.desc.embed.scale == 1.0);
    assert!(d.names().iter().all(|n| !n.ends_with("value_res_lambda")) && d.names().iter().any(|n| n.ends_with("g_proj.weight")));
    let other = describe(&tiny(serde_json::json!({"sliding_window": null, "use_gated_attention": false, "use_valres": true, "ffn_clamp_threshold": 0,
        "embed_scale": 16.0, "is_hybrid_swa": true, "hybrid_layer_pattern": [1, 1, 1, 1, 0, 1, 1, 1, 1, 0], "gate_full_precision": false})))
    .unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(attn(&other), (0..10).map(|l| (None, l % 5 != 4, false, true)).collect::<Vec<_>>());
    assert!(matches!(&other.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(m)) if m.clamp.is_none()) && other.desc.embed.scale == 16.0);
    assert!(other.names().iter().all(|n| !n.ends_with("g_proj.weight")) && other.names().iter().any(|n| n.ends_with("value_res_lambda")));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(tiny(serde_json::json!({"hidden_act": "gelu"})), "hidden_act");
    refused(tiny(serde_json::json!({"ffn_clamp_threshold": -1.0})), "is not a limit");
    refused(tiny(serde_json::json!({"embed_scale": 0.0})), "is not a factor");
    refused(tiny(serde_json::json!({"hybrid_layer_pattern": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]})), "does not agree with layer_types");
    refused(tiny(serde_json::json!({"layer_types": vec!["full_attention"; 9]})), "layer_types has 9 entries");
    refused(tiny(serde_json::json!({"num_key_value_heads": 3})), "not whole heads a key head");
    refused(tiny(serde_json::json!({"zz_new": 1})), "zz_new");
}

/// The Kolibri-1 builder reads a config as transformers' class does: unsaid, layer i is full where i + 1 is a multiple of 5, the window 513, the choice not
/// renormalised; a null window leaves every layer over the whole context with the rotary; what it does not take is refused in words that name it.
#[test]
fn kolibri1_reads_its_config_as_the_class_does() {
    use super::kinds::{Body, Ffn, Mixer};
    let tiny = |keys: serde_json::Value| {
        let mut c = serde_json::json!({"architectures": ["Kolibri1ForCausalLM"], "model_type": "kolibri1", "hidden_size": 512, "num_hidden_layers": 10,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 64, "num_experts": 8, "num_experts_per_tok": 2,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 256, "rope_theta": 10000.0});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let attn = |d: &super::describe::Described| -> Vec<(Option<usize>, bool)> {
        d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some((a.window, a.rope.is_some())) } else { None }).collect()
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let want: Vec<(Option<usize>, bool)> = (0..10).map(|l| if (l + 1) % 5 == 0 { (None, false) } else { (Some(513), true) }).collect();
    assert_eq!(attn(&d), want);
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if !m.router.renorm && m.router.bias_on_logits) && d.scales.is_empty());
    let none = describe(&tiny(serde_json::json!({"sliding_window": null, "layer_types": vec!["full_attention"; 10]}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(attn(&none), vec![(None, true); 10]);
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(tiny(serde_json::json!({"sliding_window": null})), "sliding_window is null");
    refused(tiny(serde_json::json!({"attention_bias": true})), "attention_bias = true is not supported");
    refused(tiny(serde_json::json!({"head_dtype": "bfloat16"})), "head_dtype");
    refused(tiny(serde_json::json!({"layer_types": vec!["chunked_attention"; 10]})), "layer_types[0]");
    refused(tiny(serde_json::json!({"zz": 1})), "config key zz is not understood");
}

/// AliceAI as released (its recorded header): 48 layers of 2,048, three of the Kimi delta attention (32 heads of 128, convolutions of 4 taps, the forget
/// gate with no lower bound) then a gated full attention (16 query heads over 2 of 256, the rotary on a quarter of a head, queries and keys normed by one
/// plus their weight), each before 512 sigmoid-routed experts of 512, 10 a token with a choice bias, their scores over their sum, beside a gated shared
/// expert of 512; every block on the depth mix over groups of 4 layers, the first layer's attention with no mix of its own; the draft layer counted and
/// left by name. Every tensor of the checkpoint is read at its shape, or left.
#[test]
fn alice_ai_describes_its_release() {
    use super::kinds::{Act, Body, Collapse, Decay, DepthMixP, Ffn, GateFrom, LinearKind, Mixer, Norm, Residual, RouterScore};
    let h = fixture("headers/AliceAI-Foundation-80B-A3B-Base.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.mtp_layers), (96, false, 2048, 129_024, 1));
    assert_eq!((d.desc.head.collapse, d.desc.final_norm, d.desc.mtp.len()), (Collapse::DepthMix, Norm::rms_plus_one(1e-6), 0));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        assert!(b.norm_in == Norm::rms_plus_one(1e-6) && b.norm_out.is_none(), "block {i}");
        assert_eq!(b.residual, Residual::DepthMix(DepthMixP::kimi(i % 2 == 0 && l % 4 == 0)), "block {i}");
        // (the first layer's attention reads the embedding: no mix of its own)
        assert_eq!(d.blocks[i].iter().any(|(r, _)| r == "mix_norm" || r == "mix_proj"), i != 0, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Linear(x)) => {
                assert!(l % 4 != 3, "block {i}");
                assert_eq!((x.kind, x.k_heads, x.v_heads, x.k_dim, x.v_dim, x.conv), (LinearKind::KimiDelta, 32, 32, 128, 128, 4), "block {i}");
                assert_eq!((x.decay, x.gate_act, x.norm_eps), (Decay::Softplus, Act::Sigmoid, 1e-6), "block {i}");
            }
            Body::Mixer(Mixer::Attention(a)) => {
                assert!(l % 4 == 3, "block {i}");
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.window, a.sinks), (16, 2, 256, None, false), "block {i}");
                assert_eq!(a.gate.map(|g| (g.act, g.from)), Some((Act::Sigmoid, GateFrom::InQuery)), "block {i}");
                let r = a.rope.as_ref().unwrap();
                assert_eq!((r.theta, r.dim, r.freqs, a.q_norm, a.k_norm), (1e6, 64, 32, Some(Norm::rms_plus_one(1e-6)), Some(Norm::rms_plus_one(1e-6))));
            }
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!((m.experts, r.top_k, r.score, r.bias, r.bias_on_logits, r.renorm, r.scale), (512, 10, RouterScore::Sigmoid, true, false, true, 1.0));
                assert!(m.shared.is_some() && m.shared_gate && m.latent.is_none() && r.groups.is_none(), "block {i}");
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the draft layer's 20 tensors are the checkpoint's the description leaves)
    assert_eq!((d.names().len(), have.iter().filter(|n| n.starts_with("mtp.")).count(), have.len()), (1287, 20, 1307));
    assert_eq!(
        d.extra.iter().map(|(r, s)| (r.as_str(), s.names())).collect::<Vec<_>>(),
        [("out_mix_norm", vec!["model.attnres_final.res_norm_weight".to_string()]), ("out_mix_proj", vec!["model.attnres_final.res_proj.weight".to_string()])]
    );
}

/// The AliceAI builder reads a config as the family's one reader does: the layers' kinds by `layer_types` alone, the delta attention's forget gate with no
/// lower bound whatever the config says of none, the experts' scores over their sum unless `norm_topk_prob` says not; and what the reader refuses, or
/// the builder does not take, is refused in words that name it.
#[test]
fn alice_ai_reads_its_config_as_its_reader_does() {
    use super::kinds::{Body, Decay, Ffn, Mixer};
    let tiny = |keys: serde_json::Value| {
        let mut c = serde_json::json!({"architectures": ["AliceAIForCausalLM"], "model_type": "alice_ai", "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256, "vocab_size": 64, "rope_theta": 1000000.0, "partial_rotary_factor": 0.25,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"], "block_attn_res_block_size": 2,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_value_head_dim": 128,
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.desc.blocks.len(), 8);
    assert!(matches!(&d.desc.blocks[0].body, Body::Mixer(Mixer::Linear(x)) if x.decay == Decay::Softplus));
    assert!(matches!(&d.desc.blocks[2].body, Body::Mixer(Mixer::Attention(a)) if a.rope.as_ref().is_some_and(|r| r.dim == 64)));
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.router.renorm && m.shared_gate));
    // (no shared expert where its width is 0: no gate of it either)
    let bare = describe(&tiny(serde_json::json!({"shared_expert_intermediate_size": 0, "norm_topk_prob": false}))).unwrap();
    assert!(matches!(&bare.desc.blocks[1].body, Body::Ffn(Ffn::Moe(m)) if m.shared.is_none() && !m.shared_gate && !m.router.renorm));
    assert!(!bare.blocks[1].iter().any(|(r, _)| r.starts_with("shared_")));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(tiny(serde_json::json!({"kda_allow_negative_eigenvalues": true})), "kda_allow_negative_eigenvalues = true is not supported");
    refused(tiny(serde_json::json!({"router_score_function": "softmax"})), "router_score_function");
    refused(tiny(serde_json::json!({"router_bias_correction": false})), "router_bias_correction = false is not supported");
    refused(tiny(serde_json::json!({"linear_num_value_heads": 4})), "value heads are not its key heads");
    refused(tiny(serde_json::json!({"layer_types": ["linear_attention"]})), "1 layer_types for 4 layers");
    refused(
        tiny(serde_json::json!({"layer_types": ["linear_attention", "sliding_attention", "linear_attention", "full_attention"]})),
        "layer type sliding_attention at layer 1",
    );
    refused(tiny(serde_json::json!({"num_experts": 0})), "no experts");
    refused(tiny(serde_json::json!({"block_attn_res_block_size": 0})), "block_attn_res_block_size 0");
    refused(tiny(serde_json::json!({"zz": 1})), "config key zz is not understood");
}

/// Intern-S2-Mobius as released (its recorded header): the Qwen3.5 layout, 40 layers of 2,048, three Gated DeltaNet layers (16 key heads and 32
/// value heads of 128) then a gated full attention (16 query heads over 2 of 256), each with its own gated shared expert of 512; its routers and routed
/// experts in 4 banks of 2,560 experts of 512, 8 a token by the softmax over the experts, layer l reading bank l mod 4. A bank is named once, in its
/// first reader's feed-forward block (layers 0 to 3), and the others read that block's (`Moe::experts_from`); no layer scale. The vision tower is the
/// Qwen-VL one, read where the checkpoint holds it; the draft layer is left by name. Every tensor of the checkpoint is read at its shape, or left. The Qwen3.5 layout's lowering alone runs the banks: a later
/// reader's operation names its bank's block (`MoeOp::bank`), and a stage that holds a reader and not its bank is refused.
#[test]
fn interns2_mobius_describes_its_release() {
    use super::kinds::{Body, Ffn, Mixer, RouterScore};
    let h = fixture("headers/Intern-S2-Mobius.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.mtp_layers), (80, false, 2048, 251_392, 1));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        let l = i / 2;
        assert!(b.norm_out.is_none(), "block {i}: no layer scale in the release");
        let has = |r: &str| d.blocks[i].iter().any(|(x, _)| x == r);
        match &b.body {
            Body::Mixer(Mixer::Linear(x)) => assert_eq!((l % 4 != 3, x.k_heads, x.v_heads, x.k_dim), (true, 16, 32, 128), "block {i}"),
            Body::Mixer(Mixer::Attention(a)) => assert_eq!((l % 4, a.heads, a.kv_heads, a.head_dim), (3, 16, 2, 256), "block {i}"),
            Body::Ffn(Ffn::Moe(m)) => {
                assert_eq!((m.experts, m.router.top_k, m.router.score, m.router.renorm, m.shared_gate), (2560, 8, RouterScore::Softmax, true, true));
                // (a bank's first reader names it; a later reader names the block that does: the feed-forward block of layer l mod 4)
                assert_eq!(m.experts_from, (l >= 4).then_some(2 * (l % 4) + 1), "block {i}");
                assert_eq!((has("router"), has("experts_gate_up"), has("experts_down")), (l < 4, l < 4, l < 4), "block {i}");
                assert!(has("shared_gate") && has("shared_up") && has("shared_down") && has("shared_router") && has("norm_in"), "block {i}");
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let bank = |r: &str| d.blocks[5].iter().find(|(x, _)| x == r).map(|(_, s)| s.names());
    assert_eq!(bank("router"), Some(vec!["model.language_model.meta_mlp.2.gate.weight".to_string()]));
    assert_eq!(bank("experts_gate_up"), Some(vec!["model.language_model.meta_mlp.2.experts.gate_up_proj".to_string()]));
    assert_eq!(d.shapes.get("model.language_model.meta_mlp.2.experts.down_proj"), Some(&vec![2560, 2048, 512]));
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the tower: Qwen3-VL's, with no deepstack merger; an image's tokens turn by the rows' and columns' positions, the sections interleaved)
    let v = d.desc.vision.as_ref().expect("its tower");
    assert_eq!((v.blocks, v.hidden, v.heads, v.inter, v.patch, v.frames, v.merge, v.table), (27, 1152, 16, 4304, 16, 2, 2, 48));
    assert_eq!((v.mid, v.out, v.centred, v.image_token, v.sets()), (4608, 2048, false, 248_056, 1));
    assert_eq!(d.desc.rope.as_ref().map(|r| (r.mrope, r.alternate)), Some((Some([11, 11, 10]), false)));
    assert!(crate::vision::Tower::takes(v).is_ok() && !d.unread.iter().any(|n| n.starts_with("model.visual")), "{:?}", d.unread);
    let text_alone: BTreeSet<String> = have.iter().filter(|n| !n.starts_with("model.visual.")).cloned().collect();
    let t = super::describe::describe_held(&serde_json::from_str(text).unwrap(), &text_alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(t.desc.vision.is_none() && t.unread.iter().any(|n| n == "model.visual."), "{:?}", t.unread);
    assert!(t.desc.blocks == d.desc.blocks && t.desc.rope == d.desc.rope);
    // (each bank's three tensors once: 12 of the names, where 40 layers of their own would name 120)
    assert_eq!(d.names().iter().filter(|n| n.contains(".meta_mlp.")).count(), 12);
    // (the bank is the Qwen3.5 layout's lowering's alone: refused by its name for the others)
    use crate::dynamic::{split, Op, Stage};
    assert_eq!(split::not_run(&d), Some(super::kinds::Moe::BANK_NOT_RUN));
    assert_eq!(split::not_run_except(&d, split::GATED_DELTA_RUNS), None);
    // (which runs it: a later reader's experts are its bank's block's, by that block's number among the stage's blocks of experts, layer l mod 4's)
    let low = crate::dynamic::lower::qwen35(&d, Vec::new(), 4096, &Stage::whole(40)).unwrap_or_else(|e| panic!("{}", e.msg));
    let banks: Vec<(usize, Option<usize>)> =
        low.layers.iter().flat_map(|ops| ops.iter().filter_map(|op| if let Op::Moe(m) = op { Some((m.block, m.bank)) } else { None })).collect();
    assert_eq!(banks, (0..40).map(|l| (l, (l >= 4).then_some(l % 4))).collect::<Vec<_>>());
    // (a stage numbers the bank among its own blocks; one that holds a reader and not its bank is refused by name)
    let first = crate::dynamic::lower::qwen35(&d, Vec::new(), 4096, &Stage { layers: (0, 6), first: true, last: false }).unwrap();
    let held: Vec<Option<usize>> = first.layers[..6].iter().flatten().filter_map(|op| if let Op::Moe(m) = op { Some(m.bank) } else { None }).collect();
    assert_eq!(held, [None, None, None, None, Some(0), Some(1)]);
    let late = crate::dynamic::lower::qwen35(&d, Vec::new(), 4096, &Stage { layers: (2, 40), first: false, last: true }).map(|_| ()).unwrap_err().msg;
    assert!(late.contains(super::kinds::Moe::BANK_APART_NOT_RUN) && late.contains("layer 4"), "{late}");
    // (and the operation says its bank only where it reads one: the other descriptions' operations read as they did)
    assert!(format!("{:?}", first.layers[4]).contains("bank: 0"));
    assert!(!format!("{:?}", first.layers[0]).contains("bank"));
}

/// Intern-S2-Mobius's banks on the CPU reference, by the Qwen3.8 experts fixture's model (four layers of 8 experts, transformers' logits recorded): its
/// tensors under the banks' names, each bank's experts stacked. With a bank a layer (`num_blocks` 4) the model is the fixture's and its logits are
/// transformers'. With two banks, layers 2 and 3 read the router and experts of layers 0 and 1 and keep their own shared experts: the logits are those
/// of the Qwen3.5 layout's description of the same weights with those tensors under both layers' names, bit for bit, and not the fixture's. A layer
/// scale of zeros changes nothing (each part's output times one plus it), another one does; and the Qwen3.5 layout's lowering alone takes a bank, none a
/// layer scale.
#[test]
fn interns2_mobius_banks_run_on_the_reference() {
    use super::kinds::{Body, Ffn, Moe, Norm};
    let f = Fixture::load("qwen38_moe_model");
    let toks: Vec<u32> = f.j["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let (layers, experts) = (4usize, 8usize);
    let config = |banks: usize, scale: bool| {
        let mut c = f.j["config"].clone();
        c["model_type"] = "interns2_mobius_text".into();
        c["num_blocks"] = banks.into();
        if scale {
            c["layer_scale"] = true.into();
        }
        c
    };
    // (a bank's tensors of the fixture's layer of its number: the router as it is, each expert's gate and up rows and its down matrix stacked)
    let stack = |b: &str, parts: &[&str]| -> (Vec<usize>, Vec<f32>) {
        let mut v = Vec::new();
        let (mut rows, mut cols) = (0, 0);
        for e in 0..experts {
            rows = 0;
            for p in parts {
                let (s, t) = f.tensor(&format!("model.layers.{b}.mlp.experts.{e}.{p}.weight"));
                (rows, cols) = (rows + s[0], s[1]);
                v.extend(t);
            }
        }
        (vec![experts, rows, cols], v)
    };
    let scales = std::cell::Cell::new(0.0f32);
    let src = |n: &str| -> Option<(Vec<usize>, Vec<f32>)> {
        if n.ends_with("_layer_scale") {
            return Some((vec![1, 1, 64], vec![scales.get(); 64]));
        }
        match n.strip_prefix("model.meta_mlp.").and_then(|r| r.split_once('.')) {
            Some((b, "gate.weight")) => Some(f.tensor(&format!("model.layers.{b}.mlp.gate.weight"))),
            Some((b, "experts.gate_up_proj")) => Some(stack(b, &["gate_proj", "up_proj"])),
            Some((b, "experts.down_proj")) => Some(stack(b, &["down_proj"])),
            Some(_) => None,
            None => f.j["tensors"].get(n).map(|_| f.tensor(n)),
        }
    };
    let run = |cfg: &serde_json::Value| -> (super::describe::Described, Vec<f32>) {
        let mut d = describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.f32_arithmetic();
        let out = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg)).forward(&toks, 0).unwrap_or_else(|e| panic!("{}", e.msg)).concat();
        (d, out)
    };
    // (a bank a layer: the fixture's model)
    let (own, got) = run(&config(layers, false));
    assert!(own.desc.blocks.iter().all(|b| !matches!(&b.body, Body::Ffn(Ffn::Moe(Moe { experts_from: Some(_), .. })))));
    assert_close(&got, &f.f32s("output"), MODEL_TOL, "a bank a layer");
    // (two banks: layers 2 and 3 read blocks 1 and 3's)
    let (two, banked) = run(&config(2, false));
    let from: Vec<Option<usize>> =
        two.desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.experts_from) } else { None }).collect();
    assert_eq!(from, [None, None, Some(1), Some(3)]);
    assert_eq!(two.names().len() + 2 * 3, own.names().len());
    // (the same weights as the Qwen3.5 layout's description reads them: layers 2 and 3's routers and experts those of layers 0 and 1)
    let again = |n: &str| -> Option<(Vec<usize>, Vec<f32>)> {
        let m = match n.strip_prefix("model.layers.").and_then(|r| r.split_once('.')) {
            Some((l, rest)) if (rest.starts_with("mlp.experts.") || rest == "mlp.gate.weight") && l.parse::<usize>().is_ok_and(|l| l >= 2) => {
                format!("model.layers.{}.{rest}", l.parse::<usize>().unwrap() - 2)
            }
            _ => n.to_string(),
        };
        f.j["tensors"].get(&m).map(|_| f.tensor(&m))
    };
    let mut q = describe(&f.j["config"]).unwrap();
    q.desc.f32_arithmetic();
    let want = RefModel::load(&q, &again).unwrap().forward(&toks, 0).unwrap().concat();
    assert!(banked.len() == want.len() && banked.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "two banks against the same weights a layer");
    assert!(super::reference::testing::rel(&banked, &f.f32s("output")) > 1e-3, "the banks change the model");
    // (a token at a time, as a decode step runs it: the same rows)
    let mut m = RefModel::load(&two, &src).unwrap();
    let steps: Vec<f32> = toks.iter().enumerate().flat_map(|(t, &tok)| m.forward(&[tok], t as u32).unwrap().concat()).collect();
    assert_close(&steps, &banked, MODEL_TOL, "two banks, a token at a time");
    // (the layer scale: a part's output times one plus its weight)
    let (scaled, zeros) = run(&config(2, true));
    assert!(scaled.desc.blocks.iter().all(|b| b.norm_out == Some(Norm { kind: super::kinds::NormKind::Identity, ..Norm::rms_plus_one(0.0) })));
    assert!(zeros.iter().zip(&banked).all(|(a, b)| a.to_bits() == b.to_bits()), "a layer scale of zeros");
    assert_eq!(scaled.names().len(), two.names().len() + 2 * layers);
    scales.set(0.25);
    assert!(super::reference::testing::rel(&run(&config(2, true)).1, &banked) > 1e-3, "a layer scale of a quarter");
    // (the executor: a bank is the Qwen3.5 layout's lowering's alone and a layer scale is refused, each by its name; a bank a layer with no scale is the
    // layout's own blocks of experts)
    assert_eq!(crate::dynamic::split::not_run(&two), Some(Moe::BANK_NOT_RUN));
    assert_eq!(crate::dynamic::split::not_run_except(&two, crate::dynamic::split::GATED_DELTA_RUNS), None);
    assert_eq!(crate::dynamic::split::not_run(&describe(&config(layers, true)).unwrap()), Some(Norm::SCALE_OUT_NOT_RUN));
    assert_eq!(crate::dynamic::split::not_run(&own), None);
    // (what the builder does not take, in words)
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(config(0, false), "num_blocks 0");
    refused(config(5, false), "5 banks of experts for 4 layers");
    let mut bare = config(2, false);
    bare["shared_expert_intermediate_size"] = 0.into();
    refused(bare, "no shared expert");
    let mut qwen = f.j["config"].clone();
    qwen["num_blocks"] = 2.into();
    refused(qwen, "config key num_blocks is not understood");
}

/// The Apertus 1.5 builder reads its wrapper's config as transformers' classes do, the release's (`swiss-ai/Apertus-v1.5-8B`'s, as published beside its
/// processor) and a small one: 32 layers of 4,096, 32 query heads over 8 of 128 with normed queries and keys, the llama3 rotary at a base of 4e6 (factor 32
/// over 8,192), the MLP up, xIELU, down of 21,504 with its four numbers a layer, the embedding of 266,752 rows and the head of the first 131,072; and what
/// it does not take is refused in words that name it.
#[test]
fn apertus1p5_reads_its_config_as_the_classes_do() {
    use super::kinds::{Act, Body, Ffn, Mixer, Mlp, RopeScaling};
    let c: serde_json::Value = serde_json::json!({
        "architectures": ["Apertus1p5ForConditionalGeneration"], "model_type": "apertus1p5", "dtype": "bfloat16", "audio_token_id": 131085,
        "audio_token_offset": 262344, "image_token_id": 131079, "image_token_offset": 131272, "tie_word_embeddings": false,
        "audio_config": {"model_type": "wavtokenizer_encoder"}, "vision_config": {"model_type": "apertus1p5_vision_tokenizer"},
        "text_config": {"attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 1, "dtype": "bfloat16", "eos_token_id": [2, 68, 72],
            "hidden_act": "xielu", "hidden_dropout": 0.0, "hidden_size": 4096, "initializer_range": 0.02, "intermediate_size": 21504,
            "max_position_embeddings": 262144, "mlp_bias": false, "model_type": "apertus1p5_text", "num_attention_heads": 32, "num_hidden_layers": 32,
            "num_key_value_heads": 8, "output_vocab_size": 131072, "pad_token_id": 3, "post_norm": false, "qk_norm": true, "rms_norm_eps": 1e-05,
            "rope_parameters": {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192,
                "rope_theta": 4000000, "rope_type": "llama3"},
            "tie_word_embeddings": false, "use_cache": true, "vocab_size": 266752}
    });
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.convention), (64, 4096, 131_072, false, "Apertus 1.5"));
    assert_eq!((d.shapes[&d.embed].clone(), d.shapes[d.head.as_ref().unwrap()].clone()), (vec![266_752, 4096], vec![131_072, 4096]));
    assert_eq!(d.embed, "model.language_model.embed_tokens.weight");
    assert!(d.unread.iter().any(|u| u == "model.vision_tokenizer.") && d.unread.iter().any(|u| u == "model.audio_tokenizer."));
    match (&d.desc.blocks[0].body, &d.desc.blocks[1].body) {
        (Body::Mixer(Mixer::Attention(a)), Body::Ffn(Ffn::Mlp(m))) => {
            assert_eq!((a.heads, a.kv_heads, a.head_dim, a.q_norm.is_some(), a.k_norm.is_some(), a.window), (32, 8, 128, true, true, None));
            let r = a.rope.as_ref().unwrap();
            assert!(r.theta == 4e6 && r.dim == 128 && matches!(r.scaling, RopeScaling::Llama3 { factor, original_max: 8192, .. } if factor == 32.0), "{r:?}");
            assert_eq!(*m, Mlp { act: Act::Xielu, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None });
        }
        other => panic!("{other:?}"),
    }
    let roles: Vec<&str> = d.blocks[1].iter().map(|(r, _)| r.as_str()).collect();
    assert_eq!(roles, ["norm_in", "up", "down", "act_alpha_p", "act_alpha_n", "act_beta", "act_eps"]);
    assert_eq!(d.shapes["model.language_model.layers.31.mlp.act_fn.eps"], Vec::<usize>::new());
    assert_eq!(crate::runtime::config::ModelConfig::parse(&c.to_string()).unwrap().family(), Some(crate::support::Family::Layers));
    // (unsaid: the class's rotary, llama3 at 1.2e7, factor 8; a head of the whole vocabulary)
    let mut unsaid = c.clone();
    for k in ["rope_parameters", "output_vocab_size"] {
        unsaid["text_config"].as_object_mut().unwrap().remove(k);
    }
    let u = describe(&unsaid).unwrap_or_else(|e| panic!("{}", e.msg));
    let Body::Mixer(Mixer::Attention(a)) = &u.desc.blocks[0].body else { panic!() };
    assert!(matches!(a.rope.as_ref().unwrap().scaling, RopeScaling::Llama3 { factor, .. } if factor == 8.0) && a.rope.as_ref().unwrap().theta == 1.2e7);
    assert_eq!(u.desc.vocab, 266_752);
    let refused = |keys: serde_json::Value, words: &str| {
        let mut x = c.clone();
        x["text_config"].as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        let e = describe(&x).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(serde_json::json!({"hidden_act": "silu"}), "hidden_act");
    refused(serde_json::json!({"post_norm": true}), "post_norm");
    refused(serde_json::json!({"qk_norm": false}), "qk_norm");
    refused(serde_json::json!({"output_vocab_size": 300000}), "output_vocab_size 300000");
    refused(serde_json::json!({"tie_word_embeddings": true}), "tie_word_embeddings true");
    refused(serde_json::json!({"zz": 1}), "config key zz is not understood");
    let mut top = c.clone();
    top["zz_top"] = 1.into();
    assert!(describe(&top).unwrap_err().msg.contains("apertus1p5: config key zz_top is not understood"));
}

/// A.X-K2 as released (its recorded header): 61 layers of 7,168, each a latent attention and a feed-forward on a plain residual. Every attention's norm
/// before it is gated (rank 16), and the norm before the experts of the 60 layers that have them; the first layer's MLP's is plain. The attention: 64
/// heads, a query latent of 1,536 whose normed and raw values one product reads, giving a head its 192 query values and then its 128 gate values; latents of
/// 512 with a shared key part of 64 under YaRN in interleaved pairs; its indexer of 64 heads of 128 keeping 2,048 tokens, a key a token, turning in halves.
/// 256 experts of 2,048, 8 a token inside the best 4 of 8 groups, the others at a rank of 0, beside a shared expert. The products FP8 with their block
/// scales; the gated norms' two products, the indexer's head weights, the routers, the norms, the embedding and the head bf16. Every tensor of the
/// checkpoint is read at its shape.
#[test]
fn axk2_describes_its_release() {
    use super::kinds::{Act, Body, Ffn, GateFrom, IndexForm, Mixer, Norm, NormKind, OutGate, RopeScaling, RopeStyle, Rounding};
    let h = fixture("headers/A.X-K2.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.fp8_block), (122, false, 7168, 163_840, Some(128)));
    let plain = Norm { rounding: Rounding::Twice, ..Norm::rms(1e-6) };
    let gated = Norm { kind: NormKind::GatedRms, ..plain };
    assert_eq!((d.desc.final_norm, d.desc.mtp.len(), d.mtp_layers), (plain, 0, 0));
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_out.is_none() && b.residual == super::kinds::Residual::Add, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Mla(a)) => {
                assert_eq!(b.norm_in, gated, "block {i}");
                assert_eq!((a.heads, a.q_lora, a.kv_lora, a.nope, a.rope_dim, a.v_dim, a.q_raw), (64, Some(1536), 512, 128, 64, 128, true), "block {i}");
                assert_eq!(a.gate, Some(OutGate { act: Act::Sigmoid, from: GateFrom::InQuery, norm: None }), "block {i}");
                assert_eq!((a.q_norm, a.kv_norm), (plain, plain), "block {i}");
                let r = a.rope.as_ref().unwrap();
                assert!(
                    r.style == RopeStyle::Interleaved
                        && r.dim == 64
                        && r.theta == 1e6
                        && matches!(r.scaling, RopeScaling::Yarn { factor, .. } if factor == 2.0)
                );
                // (YaRN's factor of every dimension, at a factor of 2: (0.1 ln 2 + 1)^2 over the root of the key's width)
                let ms = 0.1 * 2f64.ln() + 1.0;
                assert_eq!(a.scale, (192f32).powf(-0.5) * (ms * ms) as f32, "block {i}");
                let x = a.indexer.as_ref().unwrap();
                assert_eq!((x.heads, x.head_dim, x.top_k, x.block, x.shared, x.rope, x.rope_style), (64, 128, 2048, 1, false, 64, Some(RopeStyle::Half)));
                assert!(x.form == IndexForm::LAYER_KEYS && x.q_in.is_none() && !x.pos_scale, "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => assert!(i == 1 && b.norm_in == plain && m.gated && m.act == Act::Silu, "block {i}"),
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!(b.norm_in, gated, "block {i}");
                assert_eq!(
                    (m.experts, r.top_k, r.bias, r.groups, r.groups_zero, r.renorm, r.scale, m.shared.is_some(), m.shared_gate),
                    (256, 8, true, Some((8, 4)), true, true, 2.5, true, false)
                );
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names().iter().filter(|n| !n.ends_with("_scale_inv")) {
        let r = table.rows.iter().find(|r| &r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.names().len(), have.len());
    // (FP8 with its scales: the attention's five products and its indexer's two, the first layer's MLP's three, each expert's three and the shared
    // expert's three; the indexer's head weights, the gated norms' products and the router are bf16)
    assert_eq!(d.scales.len(), 61 * 7 + 3 + 60 * (256 * 3 + 3));
    assert!(d.scales.contains_key("model.layers.7.self_attn.q_b_proj.weight") && d.scales.contains_key("model.layers.7.self_attn.indexer.wk.weight"));
    for bf16 in ["self_attn.indexer.weights_proj.weight", "input_layernorm.W_down.weight", "post_attention_layernorm.W_up.weight", "mlp.gate.weight"] {
        assert!(!d.scales.contains_key(&format!("model.layers.7.{bf16}")) && have.contains(&format!("model.layers.7.{bf16}")), "{bf16}");
    }
    assert_eq!(d.shapes["model.layers.7.self_attn.q_b_proj.weight"], vec![64 * (192 + 128), 2 * 1536]);
    assert_eq!(d.shapes["model.layers.0.post_attention_layernorm.weight"], vec![7168]);
    // (the lowering of the latent attention on plain residuals takes it whole: a gate after each gated norm, the queries' product with its gate's rows)
    let low = crate::dynamic::split::lowered_described(&d, 61, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    let gates = |l: usize| low.layers[l].iter().filter(|o| matches!(o, crate::dynamic::Op::NormGate { rank: 16, .. })).count();
    assert_eq!(((0..61).map(gates).collect::<Vec<_>>(), low.family), ([vec![1], vec![2; 60]].concat(), "a latent attention model"));
    for ops in &low.layers {
        let a = ops.iter().find_map(|o| if let crate::dynamic::Op::Mla(a) = o { Some(a) } else { None }).unwrap();
        assert!(a.q_raw && a.q_gate && a.parts.index_half && a.rot.is_some_and(|r| r.index == 64) && a.indexer.is_some());
        assert_eq!((low.mats[a.q_b].rows, low.mats[a.q_b].cols, a.q_rank), (20_480, 3072, 1536));
    }
}

/// The A.X-K2 builder reads a config as transformers' class does: unsaid, no groups (the Light releases'), 16 index heads, a rank of 16, the first layer
/// dense and the others experts; `mlp_layer_types` says each layer's sort itself; what it does not take is refused in words that name it.
#[test]
fn axk2_reads_its_config_as_the_class_does() {
    use super::kinds::{Body, Ffn, Mixer, NormKind};
    let tiny = |keys: serde_json::Value| {
        let mut c = serde_json::json!({"architectures": ["AXK2ForCausalLM"], "model_type": "axk2", "hidden_size": 256, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": 64, "q_lora_rank": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32, "v_head_dim": 32, "intermediate_size": 512, "moe_intermediate_size": 128, "n_routed_experts": 16,
            "num_experts_per_tok": 2, "max_position_embeddings": 4096,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 2.0, "original_max_position_embeddings": 2048}});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let sorts: Vec<(bool, bool)> =
        d.desc.blocks.chunks(2).map(|b| (matches!(b[1].body, Body::Ffn(Ffn::Moe(_))), b[1].norm_in.kind == NormKind::GatedRms)).collect();
    assert_eq!(sorts, [(false, false), (true, true), (true, true), (true, true)]);
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[3].body else { panic!() };
    assert_eq!((m.router.groups, m.router.groups_zero, m.router.scale, m.router.renorm), (None, false, 2.5, true));
    let Body::Mixer(Mixer::Mla(a)) = &d.desc.blocks[0].body else { panic!() };
    let x = a.indexer.as_ref().unwrap();
    assert_eq!((x.heads, x.head_dim, x.top_k, a.q_raw), (16, 128, 2048, true));
    assert_eq!(d.shapes["model.layers.1.post_attention_layernorm.W_down.weight"], vec![16, 256]);
    assert!(d.scales.is_empty() && d.fp8_block.is_none());
    let typed = describe(&tiny(serde_json::json!({"mlp_layer_types": ["sparse", "dense", "sparse", "dense"], "n_group": 4, "topk_group": 2})))
        .unwrap_or_else(|e| panic!("{}", e.msg));
    let sorts: Vec<bool> = typed.desc.blocks.chunks(2).map(|b| matches!(b[1].body, Body::Ffn(Ffn::Moe(_)))).collect();
    assert_eq!(sorts, [true, false, true, false]);
    let Body::Ffn(Ffn::Moe(m)) = &typed.desc.blocks[1].body else { panic!() };
    assert_eq!((m.router.groups, m.router.groups_zero), (Some((4, 2)), true));
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(tiny(serde_json::json!({"q_lora_rank": null})), "q_lora_rank");
    refused(tiny(serde_json::json!({"gated_norm": false})), "gated_norm");
    refused(tiny(serde_json::json!({"attn_gate_fused": false})), "attn_gate_fused");
    refused(tiny(serde_json::json!({"n_group": 4})), "both or neither");
    refused(tiny(serde_json::json!({"n_group": 3, "topk_group": 2})), "both or neither");
    refused(tiny(serde_json::json!({"num_key_value_heads": 2})), "num_key_value_heads");
    refused(tiny(serde_json::json!({"num_nextn_predict_layers": 1})), "num_nextn_predict_layers");
    refused(tiny(serde_json::json!({"layer_types": vec!["full_attention"; 4]})), "layer_types");
    refused(tiny(serde_json::json!({"zz": 1})), "config key zz is not understood");
}

/// Beam as released (its recorded header): 52 layers of 5,120, each an attention and a feed-forward between two norms, added by a residual of two factors
/// of its depth. The attention 48 query heads over 8 of 128 with normed queries and keys, gated a channel with a bias a head; its sliding layers windowed
/// to 512 positions with the rotary, and every sixth layer and the last over the whole context with none, their queries scaled by position. The first
/// three layers a gated MLP of 20,480, the others 256 experts of 2,560, 8 a token inside the best 4 of 8 groups, with no shared expert; the head
/// soft-capped at 30. Every tensor of the checkpoint is read at its shape, and the dense lowering takes it.
#[test]
fn beam_describes_its_release() {
    use super::kinds::{Act, Body, Ffn, GateFrom, Mixer, Norm, OutGate, Residual, Rope};
    let h = fixture("headers/Beam-1.0-501B-A23B.json");
    let text = h["config"].as_str().unwrap();
    let d = describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.head.tied, d.desc.hidden, d.desc.vocab, d.desc.head.softcap), (104, false, 5120, 151_936, Some(30.0)));
    assert!(d.scales.is_empty() && d.fp8_block.is_none());
    let n = Norm::rms(1e-6);
    for (i, b) in d.desc.blocks.iter().enumerate() {
        assert!(b.norm_in == n && b.norm_out == Some(n), "block {i}");
        // (add number i + 2: the layer's attention 2 (layer + 1), its feed-forward one more)
        let k = (i + 2) as f64;
        assert_eq!(b.residual, Residual::Mixed { keep: ((k - 1.0) / k).sqrt() as f32, add: (1.0 / k.sqrt()) as f32 }, "block {i}");
        match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                let l = i / 2;
                let sliding = (l + 1) % 6 != 0 && l != 51;
                assert_eq!((a.heads, a.kv_heads, a.head_dim, a.sinks, a.window), (48, 8, 128, false, sliding.then_some(512)), "block {i}");
                assert_eq!((a.q_norm, a.k_norm, a.rope.clone()), (Some(n), Some(n), sliding.then(|| Rope::plain(10_000.0, 128))), "block {i}");
                assert_eq!(a.q_pos_scale, (!sliding).then_some((2048.0, 0.1)), "block {i}");
                assert_eq!(a.gate, Some(OutGate { act: Act::Sigmoid, from: GateFrom::OwnBias, norm: None }), "block {i}");
            }
            Body::Ffn(Ffn::Mlp(m)) => assert!(i / 2 < 3 && m.gated && m.act == Act::Silu, "block {i}"),
            Body::Ffn(Ffn::Moe(m)) => {
                let r = &m.router;
                assert_eq!(
                    (i / 2 >= 3, m.experts, r.top_k, r.bias, r.groups, r.groups_zero, r.renorm, r.scale, m.shared.is_some()),
                    (true, 256, 8, true, Some((8, 4)), false, true, 2.5, false)
                );
            }
            other => panic!("block {i}: {other:?}"),
        }
    }
    let have = header_names(&h);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    for n in d.names() {
        let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{n}: not in the checkpoint"));
        assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{n}");
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.names().len(), have.len());
    assert_eq!(d.blocks[0].iter().find(|(r, _)| r == "g_head_bias").map(|(_, s)| s.names()), Some(vec!["model.layers.0.self_attn.gate_bias".to_string()]));
    // (the dense lowering takes it whole: each layer's two residuals of two factors, a full layer's queries scaled, every gate's bias named)
    let low = crate::dynamic::lower::dense(&d, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((low.layers.len(), low.softcap, low.final_norm.is_none()), (52, 30.0, true));
    for (l, ops) in low.layers.iter().enumerate() {
        let a = ops.iter().find_map(|o| if let crate::dynamic::Op::Attn(a) = o { Some(a) } else { None }).unwrap();
        let sliding = (l + 1) % 6 != 0 && l != 51;
        assert_eq!((a.window, a.rope.is_some(), a.q_pos_scale), (if sliding { 512 } else { 0 }, sliding, (!sliding).then_some((2048.0, 0.1))), "layer {l}");
        assert!(a.gate_bias.is_some_and(|i| low.small[i] == format!("model.layers.{l}.self_attn.gate_bias")), "layer {l}");
        assert_eq!(ops.iter().filter(|o| matches!(o, crate::dynamic::Op::GatedResidual { .. })).count(), 2, "layer {l}");
    }
}

/// The Beam builder reads a config as transformers' class does: unsaid, every sixth layer and the last are full, the first three layers dense, the sliding
/// layers turn at theta 10,000 and the full ones have no positions, the window 512, 8 groups of which 4 are kept, the head capped at 30; a layer type's
/// rotary is the config's by the type; what it does not take is refused in words that name it.
#[test]
fn beam_reads_its_config_as_the_class_does() {
    use super::kinds::{Body, Ffn, Mixer};
    let tiny = |keys: serde_json::Value| {
        let mut c = serde_json::json!({"architectures": ["BeamForCausalLM"], "model_type": "beam", "hidden_size": 256, "num_hidden_layers": 13,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 64, "intermediate_size": 512, "num_experts": 16, "num_experts_per_tok": 2,
            "moe_intermediate_size": 128});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        c
    };
    let attn = |d: &super::describe::Described| -> Vec<(Option<usize>, bool, bool)> {
        let of = |b: &super::kinds::Block| match &b.body {
            Body::Mixer(Mixer::Attention(a)) => Some((a.window, a.rope.is_some(), a.q_pos_scale.is_some())),
            _ => None,
        };
        d.desc.blocks.iter().filter_map(of).collect()
    };
    let d = describe(&tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let want: Vec<_> = (0..13).map(|l| if (l + 1) % 6 == 0 || l == 12 { (None, false, true) } else { (Some(512), true, false) }).collect();
    assert_eq!(attn(&d), want);
    let sparse: Vec<bool> = d.desc.blocks.chunks(2).map(|b| matches!(b[1].body, Body::Ffn(Ffn::Moe(_)))).collect();
    assert_eq!(sparse, (0..13).map(|l| l >= 3).collect::<Vec<_>>());
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[7].body else { panic!() };
    assert_eq!((m.router.groups, m.router.scale, m.router.renorm, m.shared.is_none(), d.desc.head.softcap), (Some((8, 4)), 2.5, true, true, Some(30.0)));
    // (both layer types with a rotary: no layer scales its queries; no cap where the key is null)
    let both = serde_json::json!({"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "default", "rope_theta": 500000.0}}, "final_logit_softcapping": null});
    let d = describe(&tiny(both)).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(attn(&d).iter().all(|a| a.1 && !a.2) && d.desc.head.softcap.is_none());
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(tiny(serde_json::json!({"sliding_window": null})), "sliding_window");
    refused(tiny(serde_json::json!({"attention_bias": true})), "attention_bias");
    refused(tiny(serde_json::json!({"n_group": 3})), "n_group = 3");
    refused(tiny(serde_json::json!({"layer_types": vec!["chunked_attention"; 13]})), "layer_types[0]");
    refused(tiny(serde_json::json!({"rope_parameters": {"sliding_attention": null, "other": null}})), "other");
    refused(tiny(serde_json::json!({"zz": 1})), "config key zz is not understood");
}

/// MiniCPM-V (its releases' recorded headers: MiniCPM-V 4.7 at 1B and 35B-A3B, MiniCPM-OCR 1.0) describes its text model alone, as the Qwen3.5 layout
/// reads it under `model.language_model.` (`names::MINICPM`): the 1B and OCR 24 layers of 1,024, three Gated DeltaNet layers then a gated full attention
/// (8 query heads over 2 of 256, the rotary on a quarter of each head), each with a gated MLP of 3,584; the 35B-A3B 40 layers of 2,048, its feed-forwards
/// 256 experts of 512, 8 a token, beside a gated shared expert of 512, stacked a layer as released. The 1B's head is its own, the OCR's the embedding. The
/// checkpoint is read whole: MiniCPM-V 4.7's with its vision tower (`minicpm_v_tower`), MiniCPM-OCR's but the parts left by name, the vision tower (its
/// window-attention merger inside it) and the merger into the text model's width, 459 tensors; the configs count a draft layer the releases do not hold.
/// Its family is the Qwen3.5 layout's row.
#[test]
fn minicpm_v_describes_its_text_model_and_leaves_its_tower() {
    use super::kinds::{Body, Ffn, Mixer};
    for (name, layers, hidden, tied, experts, read, total) in [
        ("MiniCPM-V-4.7-1B", 24, 1024, false, 0, 780, 780),
        ("MiniCPM-OCR-1.0", 24, 1024, true, 0, 763, 779),
        ("MiniCPM-V-4.7-35B-A3B", 40, 2048, false, 256, 1152, 1152),
    ] {
        let h = fixture(&format!("headers/{name}.json"));
        let text = h["config"].as_str().unwrap();
        let cfg: serde_json::Value = serde_json::from_str(text).unwrap();
        let have = header_names(&h);
        let d = super::describe::describe_held(&cfg, &have).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.head.tied, d.convention), (2 * layers, hidden, tied, "MiniCPM-V"), "{name}");
        assert_eq!((d.embed.as_str(), d.head.as_deref()), ("model.language_model.embed_tokens.weight", (!tied).then_some("lm_head.weight")), "{name}");
        let towered = name.starts_with("MiniCPM-V-4.7") || name.starts_with("MiniCPM-OCR");
        assert!(d.desc.vision.is_none() && d.vision.is_some() == towered && d.tower.is_some() == towered && d.desc.mtp.is_empty(), "{name}");
        let count = |f: &dyn Fn(&Body) -> bool| d.desc.blocks.iter().filter(|b| f(&b.body)).count();
        assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Attention(a)) if a.heads == 8 * hidden / 1024 && a.head_dim == 256)), layers / 4, "{name}");
        assert_eq!(count(&|b| matches!(b, Body::Mixer(Mixer::Linear(_)))), 3 * layers / 4, "{name}");
        assert_eq!(
            count(&|b| matches!(b, Body::Ffn(Ffn::Moe(m)) if m.experts == experts && m.router.top_k == 8 && m.shared.is_some())),
            layers * (experts > 0) as usize,
            "{name}"
        );
        assert_eq!((d.names().len(), have.len()), (read, total), "{name}");
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let names = d.names();
        let left: Vec<&String> = have.iter().filter(|n| !names.contains(*n)).collect();
        // (MiniCPM-OCR's "4x" mode skips the window merge: its 16 tensors are left by name)
        let ocr = name.starts_with("MiniCPM-OCR");
        let want = match (ocr, towered) {
            (true, _) => 16,
            (false, true) => 0,
            _ => 459,
        };
        let parts =
            |n: &&String| (n.starts_with("model.vision_tower.") || n.starts_with("model.merger.")) && (!ocr || n.starts_with("model.vision_tower.vit_merger."));
        assert!(left.len() == want && left.iter().all(parts), "{name}: {left:?}");
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Qwen35), "{name}");
    }
}

/// A small config of MiniCPM-V 4.7's wrapper over a Qwen3.5 text model 1,024 wide (four layers), and `top` over its own keys.
fn minicpm_tiny(top: serde_json::Value) -> serde_json::Value {
    let mut c = serde_json::json!({
        "architectures": ["MiniCPMV4_7ForConditionalGeneration"], "model_type": "minicpmv4_7", "tie_word_embeddings": false, "insert_layer_id": 6,
        "downsample_mode": "16x", "mrope_mode": "canvas", "image_token_id": 248056, "image_start_id": 248078, "newline_id": 198, "version": 4.7,
        "vision_config": {"hidden_size": 1152, "model_type": "minicpmv4_7_vision"},
        "text_config": {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 64, "num_attention_heads": 8,
            "num_key_value_heads": 2, "head_dim": 256, "intermediate_size": 3584, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_value_head_dim": 128, "rms_norm_eps": 1e-6, "tie_word_embeddings": false,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}},
    });
    c.as_object_mut().unwrap().extend(top.as_object().unwrap().clone());
    c
}

/// The MiniCPM-V builder's text model is the Qwen3.5 layout's description, to the tensor, under its wrapper's names; and what it does not take is refused in
/// words that name it: a top key of the wrapper no reader takes, and another text model under the wrapper.
#[test]
fn minicpm_v_reads_its_wrapper_as_the_releases_code_does() {
    let d = describe(&minicpm_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    let mut q = minicpm_tiny(serde_json::json!({}));
    q["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]);
    q["model_type"] = "qwen3_5".into();
    let mut q = describe(&q).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the same text model without the draft head, which no MiniCPM-V release holds)
    assert!(d.desc.mtp.is_empty());
    q.leave_heads();
    assert_eq!(
        (format!("{:?}", d.desc), d.names(), d.unread.clone()),
        (format!("{:?}", q.desc), q.names(), vec!["model.vision_tower.".to_string(), "model.merger.".into(), "mtp.".into()])
    );
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(minicpm_tiny(serde_json::json!({"zz_top": 1})), "minicpmv4_7: config key zz_top is not understood");
    let mut other = minicpm_tiny(serde_json::json!({}));
    other["text_config"]["model_type"] = "qwen3".into();
    refused(other, "where its text_config is one of the Qwen3.5 layout");
}

/// MiniCPM-V 4.7's tower (its 1B release's recorded header): a tower of slices (crops of about 448 x 448 pixels in blocks of 56, up to 9 slices, the
/// marks the config names), patches of 14 with a bias and a table of 70 x 70 bucketed places, 27 plain layers of 16 heads and 4,304 neurons with the
/// window merge (16 heads, 17,216 neurons) after the seventh, the tower's last norm and the merger (blocks of 2 x 2, its own norm, 4,608 neurons, a
/// GELU) into the text's 1,024; the image's tokens at canvas positions. Every tensor of it is the checkpoint's at its shape, and the kernels take it.
/// Refused in words: the "4x" mode beside canvas positions, another mode, two rounds of the merger, windows of 3, another positions mode, a mark past
/// the vocabulary. A config that leaves out a mark is the text model alone, its tower left by name.
#[test]
fn minicpm_v_describes_its_tower_of_slices() {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, SliceMarks, Slices, Splice, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/MiniCPM-V-4.7-1B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1152, Patches { channels: 3, patch: 14, frames: 1, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::BiasBuckets { side: 70 })
    );
    let plain = TowerLayer { mixer: TowerMixer::Plain { heads: 16, act: Act::GeluTanh }, inter: 4304, eps: 1e-6 };
    let mut layers = vec![plain; 28];
    layers[7] = TowerLayer { mixer: TowerMixer::WindowMerge { heads: 16, window: 2, act: Act::GeluTanh }, inter: 17216, eps: 1e-6 };
    assert_eq!(t.layers, layers);
    assert_eq!(
        t.projector,
        TowerOut::Mlp(Projector {
            norm_eps: 1e-6,
            hidden: 4608,
            act: Act::Gelu,
            out: 1024,
            bias: true,
            merged_norm: Some(1e-6),
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        })
    );
    assert_eq!(t.splice, Splice { image_token: 248_056, place: "<|image_pad|>\n", positions: ImagePositions::Canvas, marks: None, after_norm: false });
    assert_eq!(
        t.slices,
        Some(Slices { scale: 448, most: 9, block: 56, marks: Some(SliceMarks { image: [248_078, 248_079], slice: [248_088, 248_089], newline: 198 }) })
    );
    assert_eq!((t.tiles.is_none(), t.shrunk_after(6), t.shrunk_after(7), t.shrunk_after(27)), (true, 1, 2, 2));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    for (layer, role, name) in [
        (None, "pos", "model.vision_tower.embeddings.position_embedding.weight"),
        (None, "proj_norm", "model.vision_tower.post_layernorm.weight"),
        (None, "proj_merged_norm", "model.merger.mlp.0.pre_norm.weight"),
        (None, "proj_down", "model.merger.mlp.0.linear_2.weight"),
        (Some(6), "up", "model.vision_tower.encoder.layers.6.mlp.fc1.weight"),
        (Some(7), "up", "model.vision_tower.vit_merger.linear_1.weight"),
        (Some(7), "norm_ffn", "model.vision_tower.vit_merger.pre_norm.weight"),
        (Some(8), "q", "model.vision_tower.encoder.layers.7.self_attn.q_proj.weight"),
        (Some(27), "down_bias", "model.vision_tower.encoder.layers.26.mlp.fc2.bias"),
    ] {
        assert_eq!(roles.tensor(layer, role).unwrap(), name, "{layer:?} {role}");
    }
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let read = d.names();
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    let with = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = base.clone();
        f(&mut c);
        describe(&c).map_err(|e| e.msg)
    };
    for (e, word) in [
        (with(&|c| c["downsample_mode"] = "4x".into()), "\"4x\" beside canvas positions"),
        (with(&|c| c["downsample_mode"] = "8x".into()), "only \"16x\" (the window merge) and \"4x\""),
        (with(&|c| c["merger_times"] = 2.into()), "one round"),
        (with(&|c| c["vision_config"]["window_kernel_size"] = serde_json::json!([3, 3])), "windows of 2 x 2"),
        (with(&|c| c["mrope_mode"] = "plain".into()), "only \"canvas\""),
        (with(&|c| c["image_start_id"] = 300_000.into()), "one of the vocabulary's"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {:?}", e.map(|_| ()));
    }
    let d = with(&|c| c["slice_start_id"] = serde_json::Value::Null).unwrap_or_else(|e| panic!("{e}"));
    assert!(d.tower.is_none() && d.vision.is_none() && d.unread.contains(&"model.vision_tower.".to_string()), "{:?}", d.unread);
}

/// MiniCPM-OCR's tower (its 1.0 release's recorded header): MiniCPM-V 4.6's class in the "4x" mode, the config's (`downsample_mode`, its class's
/// default too): the same SigLIP tower of 27 plain layers with no window merge (its tensors left by name), the tower's last norm and the merger of
/// blocks of 2 x 2 patches into the text's 1,024; crops in blocks of 28 pixels, the marks the tokenizer's (the config says none), the image's tokens
/// at their places in the sequence on the text's plain rotary. Every tensor read is the checkpoint's at its shape, and the kernels take it. Refused
/// in words: M-RoPE sections in the text's rotary, a positions mode; the "16x" mode reads the window merge after `insert_layer_id`.
#[test]
fn minicpm_ocr_describes_its_tower_of_slices_without_the_window_merge() {
    use super::kinds::{Act, ImagePositions, PatchEmbed, Patches, Projector, Slices, Splice, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/MiniCPM-OCR-1.0.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1152, Patches { channels: 3, patch: 14, frames: 1, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::BiasBuckets { side: 70 })
    );
    assert_eq!(t.layers, vec![TowerLayer { mixer: TowerMixer::Plain { heads: 16, act: Act::GeluTanh }, inter: 4304, eps: 1e-6 }; 27]);
    assert_eq!(
        t.projector,
        TowerOut::Mlp(Projector {
            norm_eps: 1e-6,
            hidden: 4608,
            act: Act::Gelu,
            out: 1024,
            bias: true,
            merged_norm: Some(1e-6),
            merging: false,
            post_norm: None,
            post_rms: None,
            bare: false,
            out_rms: None,
        })
    );
    assert_eq!(t.splice, Splice { image_token: 248_056, place: "<|image_pad|>\n", positions: ImagePositions::Sequence, marks: None, after_norm: false });
    let s = t.slices.as_ref().expect("its slices");
    assert_eq!((s, s.cell(14), t.shrunk_after(26)), (&Slices { scale: 448, most: 9, block: 28, marks: None }, 2, 1));
    assert!(s.marks().is_err());
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.unread.contains(&"model.vision_tower.vit_merger.".to_string()), "{:?}", d.unread);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let read = d.names();
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    let with = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = base.clone();
        f(&mut c);
        describe(&c).map_err(|e| e.msg)
    };
    for (e, word) in [
        (with(&|c| c["mrope_mode"] = "canvas".into()), "at their places in the sequence on the plain rotary"),
        (with(&|c| c["text_config"]["rope_parameters"]["mrope_section"] = serde_json::json!([11, 11, 10])), "at their places in the sequence"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {:?}", e.map(|_| ()));
    }
    // (the "16x" mode: the window merge after the configured layer, crops in blocks of 56)
    let d = with(&|c| c["downsample_mode"] = "16x".into()).unwrap_or_else(|e| panic!("{e}"));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!((t.layers.len(), t.slices.as_ref().map(|s| s.block), t.shrunk_after(6), t.shrunk_after(7)), (28, Some(56), 1, 2));
    assert!(!d.unread.iter().any(|u| u.starts_with("model.vision_tower.")), "{:?}", d.unread);
}

/// Unlimited OCR's text model: baidu/Unlimited-OCR (its recorded header) describes as 12 layers of plain attention and a feed-forward under the
/// release's names (`model.`, the head `lm_head`): 10 heads of 128 over 10 key heads, no norms on the queries and keys, the rotary over the whole head
/// in halves at base 10,000 with no scaling (the config says neither: the class's), the scores x 1 / sqrt(128), and on every layer a window of 128
/// positions that keeps the prompt; the first layer's feed-forward the gated SiLU MLP of 6,848, the other eleven 64 experts of 896, 6 a token by the
/// softmax of their logits with no choice bias, not divided by their sum and not scaled, beside the two shared experts as one MLP of 1,792; and its two
/// towers and what follows them (`unlimited_ocr_tower_is`). Every tensor read is the checkpoint's at its shape; the one left is CLIP's own patch
/// product, which no reader runs. The release's `model.safetensors` is a second copy of its one shard and is not in the record's table
/// (`hub::second_copy`).
#[test]
fn unlimited_ocr_describes_its_text_model_and_its_towers() {
    use super::kinds::{Act, Body, Ffn, Mixer, Residual, RopeScaling, RopeStyle, RouterScore};
    let h = fixture("headers/Unlimited-OCR.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.head.as_deref()), (24, 1280, 129_280, false, Some("lm_head.weight")));
    assert_eq!(
        (d.embed.as_str(), d.final_norm.as_str(), d.convention, d.desc.final_norm.eps),
        ("model.embed_tokens.weight", "model.norm.weight", "Unlimited OCR", 1e-6)
    );
    assert_eq!((d.desc.embed.scale, d.desc.head.scale, d.desc.vision.is_none(), d.mtp_layers), (1.0, 1.0, true, 0));
    assert!(d.desc.blocks.iter().all(|b| b.residual == Residual::Add && b.norm_out.is_none() && b.norm_in == super::kinds::Norm::rms(1e-6)));
    // (every layer's attention the same, its window the one that keeps the prompt)
    for (l, b) in d.desc.blocks.iter().step_by(2).enumerate() {
        let Body::Mixer(Mixer::Attention(a)) = &b.body else { panic!("layer {l}: {:?}", b.body) };
        let r = a.rope.as_ref().unwrap();
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.window, a.prompt_kept), (10, 10, 128, 128, Some(128), true), "layer {l}");
        assert_eq!(
            (a.scale, a.sinks, a.bias, a.q_norm.is_none(), a.k_norm.is_none(), a.gate.is_none(), a.indexer.is_none()),
            (128f32.powf(-0.5), false, false, true, true, true, true)
        );
        assert_eq!((r.theta, r.dim, r.freqs, &r.scaling, r.style), (1e4, 128, 64, &RopeScaling::None, RopeStyle::Half), "layer {l}");
        assert!(format!("{a:?}").ends_with("prompt_kept: true }"), "layer {l}");
    }
    // (the feed-forwards: the first layer dense, the others the experts)
    for (l, b) in d.desc.blocks.iter().skip(1).step_by(2).enumerate() {
        match (&b.body, l) {
            (Body::Ffn(Ffn::Mlp(m)), 0) => assert_eq!((m.act, m.gated, m.bias), (Act::Silu, true, false)),
            (Body::Ffn(Ffn::Moe(m)), 1..) => {
                let r = &m.router;
                assert_eq!(
                    (m.experts, r.top_k, r.score, r.bias, r.renorm, r.scale, r.groups, r.routers),
                    (64, 6, RouterScore::Softmax, false, false, 1.0, None, 1)
                );
                assert_eq!(
                    (m.expert.act, m.expert.gated, m.shared.map(|s| (s.act, s.gated)), m.shared_average, m.sink),
                    (Act::Silu, true, Some((Act::Silu, true)), false, 0)
                );
            }
            (other, _) => panic!("layer {l}: {other:?}"),
        }
    }
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let (have, read) = (header_names(&h), d.names());
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the embedding, the final norm and the head; six tensors a layer's attention and norms; the first layer's MLP; a router, a shared MLP and 64
    // experts of three matrices in each of the others; the towers')
    assert_eq!((read.len(), have.len()), (3 + 12 * 6 + 3 + 11 * (1 + 3 + 64 * 3) + UNLIMITED_TOWER_TENSORS, 2710));
    assert_eq!(d.shapes["model.layers.0.mlp.gate_proj.weight"], vec![6848, 1280]);
    assert_eq!(d.shapes["model.layers.11.mlp.shared_experts.down_proj.weight"], vec![1280, 1792]);
    assert_eq!(d.shapes["model.layers.1.mlp.gate.weight"], vec![64, 1280]);
    let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
    assert_eq!(left, ["model.vision_model.embeddings.patch_embedding.weight"]);
    unlimited_ocr_tower_is(&d, 32, false);
    // (a checkpoint of the text model's tensors alone, the wrapper's config: no tower, its names left)
    let m = crate::runtime::config::ModelConfig::from_value(&cfg).unwrap();
    let text: BTreeSet<String> = have.iter().filter(|n| !UNLIMITED_TOWER_PARTS.iter().any(|p| n.starts_with(p))).cloned().collect();
    let bare = super::describe::describe_config_in(&m, Some(&text)).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(bare.tower.is_none() && bare.vision.is_none() && bare.unread.contains(&"model.sam_model.".to_string()));
    // (a tower of another kind is refused in words)
    for (at, v, want) in [
        ("/vision_config/model_name", serde_json::json!("other"), "model_name"),
        ("/vision_config/image_size", serde_json::json!(1000), "image_size 1000"),
        ("/vision_config/width/sam_vit_b/global_attn_indexes", serde_json::json!([2, 5, 8]), "whole at [2, 5, 8]"),
        ("/vision_config/width/sam_vit_b/downsample_channels", serde_json::json!([512]), "two convolutions' channels"),
        ("/vision_config/width/clip-l-14-224/heads", serde_json::json!(15), "15 heads over 1024"),
        ("/projector_config/projector_type", serde_json::json!("downsample_mlp_gelu"), "projector_type"),
        ("/projector_config/input_dim", serde_json::json!(1024), "input_dim"),
        ("/tile_tag", serde_json::json!("1D"), "tile_tag"),
        ("/global_view_pos", serde_json::json!("tail"), "global_view_pos"),
    ] {
        let mut c = cfg.clone();
        *c.pointer_mut(at).unwrap_or_else(|| panic!("{at}")) = v;
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(want), "{at}: {e}");
    }
    // (the record: the two files the Hub lists, one tensor table)
    let listed: Vec<&str> = h["listed_safetensors"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap()).collect();
    assert_eq!(listed, ["model-00001-of-000001.safetensors", "model.safetensors"]);
    // (the family is one of described layers)
    assert_eq!(crate::runtime::config::ModelConfig::from_value(&cfg).unwrap().family(), Some(crate::support::Family::Layers));
}

/// A small config of Unlimited OCR's wrapper (`unlimited_ocr`), its text model's keys in `language_config` with `keys` over them, and `top` at the top.
fn unlimited_ocr_tiny(keys: serde_json::Value, top: serde_json::Value) -> serde_json::Value {
    let mut lc = serde_json::json!({
        "architectures": ["DeepseekOCRForCausalLM"], "hidden_size": 256, "num_hidden_layers": 3, "vocab_size": 61, "num_attention_heads": 4,
        "num_key_value_heads": 4, "use_mla": false, "qk_nope_head_dim": 0, "qk_rope_head_dim": 0, "v_head_dim": 64, "kv_lora_rank": null,
        "q_lora_rank": null, "intermediate_size": 96, "moe_intermediate_size": 32, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "n_shared_experts": 2, "first_k_dense_replace": 1, "sliding_window_size": 8, "max_position_embeddings": 4096, "lm_head": true, "rm_head": false,
    });
    lc.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    let mut c = serde_json::json!({
        "architectures": ["UnlimitedOCRForCausalLM"], "model_type": "unlimited_ocr", "language_config": lc, "vision_config": {"model_type": "vision"},
        "projector_config": {"model_type": "mlp_projector"}, "tile_tag": "2D", "global_view_pos": "head", "candidate_resolutions": [[1024, 1024]],
    });
    c.as_object_mut().unwrap().extend(top.as_object().unwrap().clone());
    c
}

/// Unlimited OCR's defaults are its text config class's (DeepSeek-V2's, as the release's readers hold them): a config that says nothing of them has
/// norms at 1e-6, a rotary at base 10,000 with no scaling, SiLU, experts from the first layer on (`first_k_dense_replace` 0, `moe_layer_freq` 1) weighed
/// by their softmax scores as they are, no shared expert, and with no experts every layer the gated MLP; the keys the release repeats at the top are
/// read where `language_config` leaves them out, and a config with no `language_config` holds every key at the top. A rotary's scaling is the
/// config's (`rope_scaling`, with its `rope_theta`). The window is whichever key says it.
#[test]
fn unlimited_ocr_defaults_are_its_text_config_classs() {
    use super::kinds::{Body, Ffn, Mixer, RopeScaling};
    let j = |v: serde_json::Value| v;
    let none = || j(serde_json::json!({}));
    let attn = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        b => panic!("{b:?}"),
    };
    let moes = |d: &super::describe::Described| d.desc.blocks.iter().map(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_)))).collect::<Vec<bool>>();
    let d = describe(&unlimited_ocr_tiny(none(), none())).unwrap_or_else(|e| panic!("{}", e.msg));
    let a = attn(&d, 0);
    assert_eq!((d.desc.blocks.len(), d.desc.final_norm.eps, a.heads, a.kv_heads, a.head_dim, a.window, a.prompt_kept), (6, 1e-6, 4, 4, 64, Some(8), true));
    assert_eq!((a.rope.as_ref().unwrap().theta, &a.rope.as_ref().unwrap().scaling), (1e4, &RopeScaling::None));
    assert_eq!(moes(&d), [false, false, false, true, false, true]);
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[3].body else { panic!() };
    assert_eq!((m.experts, m.router.top_k, m.router.renorm, m.router.scale, m.shared.is_some()), (8, 2, false, 1.0, true));
    assert_eq!(d.shapes["model.layers.1.mlp.shared_experts.gate_proj.weight"], vec![64, 256]);
    assert_eq!(
        (d.shapes["model.layers.0.mlp.up_proj.weight"].clone(), d.shapes["model.layers.2.mlp.experts.7.down_proj.weight"].clone()),
        (vec![96, 256], vec![256, 32])
    );
    assert!(!d.names().iter().any(|n| n.contains("e_score_correction_bias")), "a softmax's best has no choice bias");
    // (the class's defaults: experts in every layer, no shared one; no experts at all; grouped key heads; the scores divided by their sum)
    let d =
        describe(&unlimited_ocr_tiny(j(serde_json::json!({"first_k_dense_replace": null, "n_shared_experts": null, "norm_topk_prob": true})), none())).unwrap();
    let Body::Ffn(Ffn::Moe(m)) = &d.desc.blocks[1].body else { panic!() };
    assert_eq!((moes(&d), m.shared.is_none(), m.router.renorm), (vec![false, true, false, true, false, true], true, true));
    assert!(!d.names().iter().any(|n| n.contains("shared_experts")));
    let d =
        describe(&unlimited_ocr_tiny(j(serde_json::json!({"n_routed_experts": null, "num_experts_per_tok": null, "num_key_value_heads": 2})), none())).unwrap();
    assert_eq!((moes(&d), attn(&d, 2).kv_heads, d.shapes["model.layers.2.self_attn.k_proj.weight"].clone()), (vec![false; 6], 2, vec![128, 256]));
    let d = describe(&unlimited_ocr_tiny(j(serde_json::json!({"moe_layer_freq": 2, "first_k_dense_replace": 0})), none())).unwrap();
    assert_eq!(moes(&d), [false, true, false, false, false, true]);
    // (a key at the top where `language_config` is silent, as the release's `rms_norm_eps` would be; every key at the top with no `language_config`)
    let d = describe(&unlimited_ocr_tiny(none(), j(serde_json::json!({"rms_norm_eps": 1e-5, "hidden_size": 256, "sliding_window": 8})))).unwrap();
    assert_eq!((d.desc.final_norm.eps, attn(&d, 1).window), (1e-5, Some(8)));
    let mut flat = unlimited_ocr_tiny(none(), none());
    let lc = flat.as_object_mut().unwrap().remove("language_config").unwrap();
    flat.as_object_mut().unwrap().extend(lc.as_object().unwrap().iter().filter(|(k, _)| *k != "architectures").map(|(k, v)| (k.clone(), v.clone())));
    let d = describe(&flat).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), attn(&d, 0).window, attn(&d, 0).prompt_kept, moes(&d)[3]), (6, Some(8), true, true));
    // (the window by any of its keys: the top's `sliding_window` alone, vLLM's `rswa_window` alone)
    for top in [serde_json::json!({"sliding_window": 16}), serde_json::json!({"rswa_window": 16})] {
        let d = describe(&unlimited_ocr_tiny(j(serde_json::json!({"sliding_window_size": null})), top)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(attn(&d, 0).window, Some(16));
    }
    // (a scaled rotary is the config's: the second release's YaRN, with its base)
    let yarn = serde_json::json!({"rope_theta": 500000.0, "rope_scaling": {"rope_type": "yarn", "type": "yarn", "factor": 4.0, "attention_factor": 1.0,
        "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 1024}});
    let d = describe(&unlimited_ocr_tiny(yarn, none())).unwrap_or_else(|e| panic!("{}", e.msg));
    let r = attn(&d, 0).rope.unwrap();
    assert!(r.theta == 5e5 && matches!(r.scaling, RopeScaling::Yarn { factor, original_max: 1024, .. } if factor == 4.0), "{r:?}");
}

/// What Unlimited OCR's builder does not take is refused in words that name the key: latent attention (the class's own default), heads that do not
/// divide the width, a tied head or none, biases, another activation, scoring, choice or grouping of the experts, a scale of their sum, experts with no
/// count a token, no window or windows that differ, a key the top and `language_config` say differently, a text model in `text_config`, and a key
/// nobody knows, at the top or in `language_config`.
#[test]
fn unlimited_ocr_refuses_what_it_does_not_take_by_name() {
    let refused = |keys: serde_json::Value, top: serde_json::Value, word: &str| {
        let e = describe(&unlimited_ocr_tiny(keys, top)).map(|_| ()).unwrap_err().msg;
        assert!(e.starts_with("unlimited_ocr: ") && e.contains(word), "{word}: {e}");
    };
    let none = || serde_json::json!({});
    for (keys, word) in [
        (serde_json::json!({"use_mla": true}), "latent attention"),
        (serde_json::json!({"use_mla": null}), "use_mla true where unsaid"),
        (serde_json::json!({"qk_rope_head_dim": 64}), "qk_rope_head_dim 64"),
        (serde_json::json!({"qk_nope_head_dim": null}), "qk_nope_head_dim 128"),
        (serde_json::json!({"num_attention_heads": 3}), "3 heads over 4 key heads"),
        (serde_json::json!({"num_key_value_heads": 3}), "4 heads over 3 key heads"),
        (serde_json::json!({"tie_word_embeddings": true}), "tie_word_embeddings"),
        (serde_json::json!({"lm_head": false}), "lm_head"),
        (serde_json::json!({"rm_head": true}), "rm_head"),
        (serde_json::json!({"attention_bias": true}), "attention_bias"),
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act"),
        (serde_json::json!({"scoring_func": "sigmoid"}), "scoring_func"),
        (serde_json::json!({"topk_method": "noaux_tc"}), "topk_method \"noaux_tc\""),
        (serde_json::json!({"n_group": 2}), "n_group"),
        (serde_json::json!({"topk_group": 2}), "topk_group"),
        (serde_json::json!({"routed_scaling_factor": 2.5}), "routed_scaling_factor"),
        (serde_json::json!({"num_experts_per_tok": null}), "num_experts_per_tok = None of 8 experts"),
        (serde_json::json!({"num_experts_per_tok": 9}), "num_experts_per_tok = Some(9) of 8 experts"),
        (serde_json::json!({"moe_layer_freq": 0}), "moe_layer_freq = 0"),
        (serde_json::json!({"sliding_window_size": null}), "no sliding_window_size"),
        (serde_json::json!({"sliding_window_size": 0}), "a window of [(\"sliding_window_size\", 0)]"),
        (serde_json::json!({"zz_new_setting": 1}), "config key zz_new_setting"),
    ] {
        refused(keys, none(), word);
    }
    refused(none(), serde_json::json!({"sliding_window": 128}), "a window of [(\"sliding_window_size\", 8), (\"sliding_window\", 128)]");
    refused(none(), serde_json::json!({"hidden_size": 512}), "hidden_size is 512 at the top and 256 in language_config");
    refused(none(), serde_json::json!({"zz_image_mode": 1}), "config key zz_image_mode");
    refused(none(), serde_json::json!({"language_config": 3}), "language_config = 3 is not a config");
    // (a greedy choice under the class's own spelling; the keys that name the two classes may differ)
    assert!(describe(&unlimited_ocr_tiny(serde_json::json!({"topk_method": "gready", "routed_scaling_factor": 1.0}), none())).is_ok());
    assert!(describe(&unlimited_ocr_tiny(none(), serde_json::json!({"torch_dtype": "bfloat16", "max_position_embeddings": 8192}))).is_ok());
    // (a text model in `text_config` is another wrapper's)
    let nested = serde_json::json!({"model_type": "unlimited_ocr", "text_config": {"model_type": "deepseek_v2", "hidden_size": 256}});
    assert!(describe(&nested).unwrap_err().msg.contains("language_config and at the top"));
}

/// The tensors of Unlimited OCR's towers and what follows them that are read: 19 of their own, 14 of each of the first tower's 12 layers and 12 of each of
/// the second's 24.
const UNLIMITED_TOWER_TENSORS: usize = 19 + 12 * 14 + 24 * 12;
const UNLIMITED_TOWER_PARTS: [&str; 5] = ["model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator"];

/// What Unlimited OCR's image towers are in its releases (`describe::unlimited_ocr_tower`): a tower of 12 layers 768 wide of 12 heads over windows of 14
/// patches of 16 pixels, every third over the whole square, brought down to 1,024 channels; 24 layers 1,024 wide of 16 heads and 4,096 neurons of quick
/// GELU after it, with CLIP's table of 16 x 16 places; both towers' rows side by side through one product into the text's 1,280; an overview of 1,024
/// pixels and up to `most` crops of 640, of every image of a prompt (`each`) or of one alone. The kernels run it.
fn unlimited_ocr_tower_is(d: &super::describe::Described, most: usize, each: bool) {
    use super::kinds::{Act, Beside, DeepStem, PatchEmbed, TowerLayer, TowerMixer, TowerOut, Views};
    let t = d.tower.as_ref().expect("no tower");
    let stem =
        DeepStem { hidden: 768, layers: 12, heads: 12, inter: 3072, window: 14, every: 3, neck: 256, mid: 512, side: 64, eps: 1e-6, table: 16, pre_eps: 1e-5 };
    assert_eq!((t.hidden, t.patches.patch, t.embed), (1024, 16, PatchEmbed::Deep(stem)));
    assert_eq!(t.layers, vec![TowerLayer { mixer: TowerMixer::Plain { heads: 16, act: Act::QuickGelu }, inter: 4096, eps: 1e-5 }; 24]);
    assert_eq!((&t.projector, t.views), (&TowerOut::Beside(Beside { out: 1280 }), Some(Views { whole: 1024, side: 640, most, each })));
    let (place, positions) = match each {
        true => ("<PAGE><image>", super::kinds::ImagePositions::Pages { marker: 128_827 }),
        false => ("<image>", super::kinds::ImagePositions::Sequence),
    };
    assert_eq!((t.splice.image_token, t.splice.place, t.splice.positions), (128_815, place, positions));
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len()), (19 + 12 * 14, 24));
    assert_eq!(roles.tensor(None, "stem.11.rel_w").unwrap(), "model.sam_model.blocks.11.attn.rel_pos_w");
    assert_eq!(roles.tensor(Some(23), "qkv_bias").unwrap(), "model.vision_model.transformer.layers.23.self_attn.qkv_proj.bias");
}

/// Unlimited OCR re-saved by transformers' own class (`JW-Hubs/Unlimited-OCR-W4A16-GPTQ`, 2026-10-20: its text model `unlimited_ocr_text` in `text_config`,
/// its matrices GPTQ INT4 in groups of 32, decoded to 16 bits at load) describes as the original release does, its layers and names the same: the
/// keys transformers' class writes (`head_dim`, `mlp_bias`, `rope_parameters`, `layer_types`, `mlp_layer_types`) are read and held to the rest (#549).
/// It was refused for keeping its text model in `text_config`. Its towers, under that class's names, are left.
#[test]
fn unlimited_ocr_as_transformers_class_saves_it_describes_as_the_release() {
    let quantized = fixture("headers/Unlimited-OCR-W4A16-GPTQ.json");
    let stored: crate::quantized::Tensors =
        header_tensors(&quantized).into_iter().map(|(n, (d, shape, _))| (n, (d, shape.iter().map(|x| *x as u64).collect()))).collect();
    let (cfg, t) = crate::quantized::decoded_record(&quantized, &stored).expect("a GPTQ checkpoint the engine decodes");
    let have: BTreeSet<String> = t.into_keys().collect();
    let d = super::describe::describe_held(&cfg, &have).unwrap_or_else(|e| panic!("{}", e.msg));
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let release = fixture("headers/Unlimited-OCR.json");
    let r = describe(&serde_json::from_str(release["config"].as_str().unwrap()).unwrap()).unwrap();
    let text = |d: &super::describe::Described| d.names().into_iter().filter(|n| !UNLIMITED_TOWER_PARTS.iter().any(|p| n.starts_with(p))).collect::<Vec<_>>();
    assert_eq!((format!("{:?}", d.desc), text(&d)), (format!("{:?}", r.desc), text(&r)));
    assert!(d.tower.is_none() && r.tower.is_some());
    // (a key of the class that says another model than the keys around it is refused by name)
    let text: serde_json::Value = serde_json::from_str(quantized["config"].as_str().unwrap()).unwrap();
    for (key, v, words) in [
        ("layer_types", serde_json::json!(vec!["full_attention"; 12]), "layer_types"),
        ("mlp_layer_types", serde_json::json!(vec!["sparse"; 12]), "mlp_layer_types"),
        ("head_dim", serde_json::json!(64), "head_dim 64"),
        ("mlp_bias", serde_json::json!(true), "mlp_bias"),
    ] {
        let mut c = text.clone();
        c["text_config"][key] = v;
        c.as_object_mut().unwrap().remove("quantization_config");
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{key}: {e}");
    }
}

/// Unlimited OCR's second release: baidu/Unlimited-OCR-2 (its recorded header, type `unlimited-ocr`) describes as the first's 12 layers under the
/// same names, each attention DASH sparse attention: 10 heads of 128 over 10 key heads, the scores x 1 / sqrt(128), the window that keeps the prompt
/// the local one (4 blocks of 32 positions: 128, which `sliding_window_size` and `_ring_window` say too); the rotary DASH's own at page 0, 63 of a
/// head's 64 pairs turned by the position at base 10,000 with exponents over those 63 ("resample") and the last, the page's, with no frequency (the
/// config's `rope_theta` 500,000 and its YaRN scaling are read by no attention); a router of one head of 128 a layer, normed by one plus a weight at
/// 1e-6, reading 12 remote blocks of the 16 best, its scale 128 and its floor 1e-4 in every layer, sigma 1, one page pair at base 256 folded modulo
/// 2, the remote blocks an image's of the query's page where any is. The feed-forwards are the first release's. Every tensor read is the
/// checkpoint's at its shape: the first release's, its towers' too, and five of the router's a layer. Left by name: two of CLIP's own that no reader
/// runs, and a layer's four tensors of the earlier indexer the readers drop. The dense lowering takes it; any other names DASH as the part it lacks.
#[test]
fn unlimited_ocr_2_describes_its_dash_attention_and_its_towers() {
    use super::kinds::{Body, Dash, Ffn, IndexForm, Mixer, Norm, PageAxis, RopeScaling, RopeStyle};
    let h = fixture("headers/Unlimited-OCR-2.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.head.as_deref()), (24, 1280, 129_280, false, Some("lm_head.weight")));
    assert_eq!(
        (d.embed.as_str(), d.final_norm.as_str(), d.convention, d.desc.final_norm.eps, d.desc.vision.is_none()),
        ("model.embed_tokens.weight", "model.norm.weight", "Unlimited OCR (DASH)", 1e-6, true)
    );
    let dash = Dash {
        norm: Norm::rms_plus_one(1e-6),
        local: 4,
        top_m: 16,
        scale: 128.0,
        floor: 1e-4,
        sigma: 1.0,
        pages: PageAxis { pairs: 1, theta: 256.0, modulo: 2 },
        image_only: true,
    };
    for (l, b) in d.desc.blocks.iter().step_by(2).enumerate() {
        let Body::Mixer(Mixer::Attention(a)) = &b.body else { panic!("layer {l}: {:?}", b.body) };
        let r = a.rope.as_ref().unwrap();
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.window, a.prompt_kept), (10, 10, 128, 128, Some(128), true), "layer {l}");
        assert_eq!((a.scale, a.sinks, a.bias, a.q_norm.is_none(), a.k_norm.is_none(), a.gate.is_none()), (128f32.powf(-0.5), false, false, true, true, true));
        assert_eq!(
            (r.theta, r.dim, r.freqs, r.freq_dim, &r.scaling, r.style, r.mrope),
            (1e4, 128, 63, 126, &RopeScaling::None, RopeStyle::Half, None),
            "layer {l}"
        );
        let ix = a.indexer.as_ref().unwrap();
        assert_eq!(
            (ix.heads, ix.head_dim, ix.top_k, ix.block, ix.shared, ix.rope, ix.form),
            (1, 128, 12 * 32, 32, false, 0, IndexForm::Dash(dash)),
            "layer {l}"
        );
    }
    assert_eq!(d.desc.rope.as_ref().map(|r| (r.theta, r.freqs, r.freq_dim)), Some((1e4, 63, 126)));
    // (the feed-forwards: the first layer dense, the others 64 experts, 6 a token)
    for (l, b) in d.desc.blocks.iter().skip(1).step_by(2).enumerate() {
        match (&b.body, l) {
            (Body::Ffn(Ffn::Mlp(_)), 0) => {}
            (Body::Ffn(Ffn::Moe(m)), 1..) => assert_eq!((m.experts, m.router.top_k, m.router.renorm, m.shared.is_some()), (64, 6, false, true)),
            (other, _) => panic!("layer {l}: {other:?}"),
        }
    }
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let (have, read) = (header_names(&h), d.names());
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the first release's tensors, and five of the router's a layer)
    assert_eq!((read.len(), have.len()), (3 + 12 * 6 + 3 + 11 * (1 + 3 + 64 * 3) + 12 * 5 + UNLIMITED_TOWER_TENSORS, 2819));
    assert_eq!(d.shapes["model.layers.0.self_attn.dash_router.q_proj.weight"], vec![128, 1280]);
    assert_eq!(d.shapes["model.layers.11.self_attn.dash_router.k_proj.weight"], vec![128, 1280]);
    for part in ["q_norm.weight", "k_norm.weight", "head_cls"] {
        assert_eq!(d.shapes[&format!("model.layers.5.self_attn.dash_router.{part}")], vec![128], "{part}");
    }
    let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
    let earlier = |n: &str| ["q_proj", "k_proj", "q_norm", "k_norm"].iter().any(|p| n.ends_with(&format!(".self_attn.indexer.{p}.weight")));
    let clip: Vec<&str> = left.iter().map(|n| n.as_str()).filter(|n| !earlier(n)).collect();
    assert_eq!(clip, ["model.vision_model.embeddings.patch_embedding.weight", "model.vision_model.embeddings.position_ids"]);
    unlimited_ocr_tower_is(&d, 16, true);
    assert_eq!(left.iter().filter(|n| earlier(n)).count(), 12 * 4);
    // (its type is the described layers' row's: the dense lowering runs it, and every other refuses it by DASH's name; `plan.rs` holds what `fit` says)
    assert_eq!(crate::runtime::config::ModelConfig::from_value(&cfg).unwrap().family(), Some(crate::support::Family::Layers));
    assert_eq!(crate::dynamic::split::not_run(&d), Some(Dash::NOT_RUN));
    // (the first release is as it was: no router, its own rotary)
    let first: serde_json::Value = serde_json::from_str(fixture("headers/Unlimited-OCR.json")["config"].as_str().unwrap()).unwrap();
    let f = describe(&first).unwrap();
    assert!(f.convention == "Unlimited OCR" && f.desc.rope.as_ref().is_some_and(|r| r.freqs == 64 && r.freq_dim == 128));
}

/// The small DASH model's config (the logits checks' random one's, tests/fixtures/unlimited_ocr_2_tiny_manifest.json) with `keys` over its
/// `sparse_attention_config` (a null takes a key out) and `top` over its top.
fn unlimited_ocr_2_tiny(keys: serde_json::Value, top: serde_json::Value) -> serde_json::Value {
    let mut c: serde_json::Value = serde_json::from_str(fixture("unlimited_ocr_2_tiny_manifest.json")["config"].as_str().unwrap()).unwrap();
    let sp = c["sparse_attention_config"].as_object_mut().unwrap();
    for (k, v) in keys.as_object().unwrap() {
        if v.is_null() {
            sp.remove(k);
        } else {
            sp.insert(k.clone(), v.clone());
        }
    }
    c.as_object_mut().unwrap().extend(top.as_object().unwrap().clone());
    c
}

/// DASH's settings as the family's readers read them. The small model's: blocks of 4 positions, 2 the window (8 positions, the window that keeps the
/// prompt), 3 remote blocks read of 16, a scale and a floor a layer from the lists (layer l's the l-th), one page pair. A key both readers default the
/// same way may be left out (the router's width and head count, sigma, the rotary's bases and fold, the router's exponents); with no list a layer the
/// scale and floor are the one for all; "truncate" exponents are over the head; the first release's type with the settings is described the same; the
/// window's keys may all be left out (the local window, vLLM's default).
#[test]
fn unlimited_ocr_2s_settings_are_its_readers() {
    use super::kinds::{Body, Dash, IndexForm, Mixer, PageAxis};
    let j = |v: serde_json::Value| v;
    let none = || serde_json::json!({});
    let routers = |c: &serde_json::Value| -> Vec<(super::kinds::Attn, Dash)> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc
            .blocks
            .iter()
            .filter_map(|b| match &b.body {
                Body::Mixer(Mixer::Attention(a)) => match a.indexer.as_ref().map(|ix| ix.form) {
                    Some(IndexForm::Dash(x)) => Some((a.clone(), x)),
                    other => panic!("{other:?}"),
                },
                _ => None,
            })
            .collect()
    };
    let own = routers(&unlimited_ocr_2_tiny(none(), none()));
    assert_eq!(own.len(), 4);
    assert_eq!(own.iter().map(|(_, x)| (x.scale, x.floor)).collect::<Vec<_>>(), vec![(16.0, 1e-4), (12.0, 1e-3), (20.0, 1e-4), (16.0, 1e-2)]);
    for (a, x) in &own {
        let (ix, r) = (a.indexer.as_ref().unwrap(), a.rope.as_ref().unwrap());
        assert_eq!((a.window, a.prompt_kept, ix.heads, ix.head_dim, ix.block, ix.top_k), (Some(8), true, 1, 128, 4, 12));
        assert_eq!((x.local, x.top_m, x.sigma, x.pages, x.image_only), (2, 16, 1.0, PageAxis { pairs: 1, theta: 256.0, modulo: 2 }, true));
        assert_eq!((r.theta, r.dim, r.freqs, r.freq_dim), (1e4, 128, 63, 126));
    }
    // (the keys both readers default alike, left out)
    let bare = routers(&unlimited_ocr_2_tiny(
        j(serde_json::json!({"sparse_index_dim": null, "sparse_num_index_heads": null, "dash_sigma": null, "sparse_rope_tok_theta": null,
            "sparse_rope_page_theta": null, "sparse_rope_page_mod": null, "sparse_rope_tok_freq_mode": null, "dash_router": null, "sparse_rope_page_span": null})),
        none(),
    ));
    assert_eq!(bare[0].1, Dash { pages: PageAxis { pairs: 1, theta: 256.0, modulo: 0 }, ..own[0].1 });
    assert_eq!(bare[0].0.rope, own[0].0.rope);
    // (no list a layer: the one for all)
    let flat = routers(&unlimited_ocr_2_tiny(
        j(serde_json::json!({"dash_scale_per_layer": null, "dash_floor_per_layer": [], "dash_scaling_factor": 24.0, "dash_prior_floor": 0.5})),
        none(),
    ));
    assert!(flat.iter().all(|(_, x)| (x.scale, x.floor) == (24.0, 0.5)));
    // (the exponents over the head, three page pairs, other bases, 16 said)
    let other = routers(&unlimited_ocr_2_tiny(
        j(serde_json::json!({"sparse_main_rope_tok_freq_mode": "truncate", "sparse_rope_tok_freq_mode": "truncate", "sparse_rope_page_pairs": 3,
            "sparse_rope_tok_theta": 500.0, "sparse_rope_page_theta": 64.0, "sparse_rope_page_mod": 0, "dash_infer_topm": 16, "dash_sigma": 2.0})),
        none(),
    ));
    let r = other[0].0.rope.as_ref().unwrap();
    assert_eq!((r.theta, r.dim, r.freqs, r.freq_dim), (500.0, 128, 61, 128));
    assert_eq!((other[0].1.pages, other[0].1.sigma), (PageAxis { pairs: 3, theta: 64.0, modulo: 0 }, 2.0));
    // (the first release's type with the settings; no key that says the window)
    assert_eq!(routers(&unlimited_ocr_2_tiny(none(), j(serde_json::json!({"model_type": "unlimited_ocr"}))))[1].1, own[1].1);
    let mut unsaid = unlimited_ocr_2_tiny(none(), j(serde_json::json!({"sliding_window_size": null, "_ring_window": null})));
    unsaid["language_config"].as_object_mut().unwrap().remove("sliding_window_size");
    assert_eq!(routers(&unsaid)[0].0.window, Some(8));
    // (the config's own rotary keys are read by no attention: a YaRN scaling moves nothing)
    let yarn = serde_json::json!({"rope_theta": 500000.0, "rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}});
    let mut scaled = unlimited_ocr_2_tiny(none(), yarn.clone());
    scaled["language_config"].as_object_mut().unwrap().extend(yarn.as_object().unwrap().clone());
    assert_eq!(routers(&scaled)[0].0.rope, own[0].0.rope);
}

/// What the second release's builder does not take is refused in words that name it: a setting vLLM's reader requires otherwise or unsaid, a layer
/// with no DASH, a router of another width or more heads, a key the two readers default differently left out (the blocks read, the page pairs, the
/// attention's exponents, the scale or the floor with no list), an entmax over another count than 16, the attention's exponents not the router's,
/// lists of another length, a window that is not the local one, a key of the settings nobody knows, and the release's type with no settings.
#[test]
fn unlimited_ocr_2_refuses_what_it_does_not_take_by_name() {
    let refused = |keys: serde_json::Value, top: serde_json::Value, word: &str| {
        let e = describe(&unlimited_ocr_2_tiny(keys, top)).map(|_| ()).unwrap_err().msg;
        assert!(e.starts_with("unlimited-ocr: ") && e.contains(word), "{word}: {e}");
    };
    let none = || serde_json::json!({});
    for (keys, word) in [
        (serde_json::json!({"use_sparse_attention": false}), "sparse_attention_config: use_sparse_attention = false is not supported (only true"),
        (serde_json::json!({"training_stage": "warmup"}), "training_stage = \"warmup\""),
        (serde_json::json!({"dash_stage0": "indexer"}), "dash_stage0 = \"indexer\""),
        (serde_json::json!({"dash_stage0": null}), "dash_stage0 = null"),
        (serde_json::json!({"dash_router": "sinkhorn"}), "dash_router"),
        (serde_json::json!({"sparse_main_rope_mode": "1d"}), "sparse_main_rope_mode"),
        (serde_json::json!({"sparse_rope_mode": null}), "sparse_rope_mode = null"),
        (serde_json::json!({"sparse_rope_page_span": 64}), "sparse_rope_page_span"),
        (serde_json::json!({"dash_image_only": false}), "dash_image_only"),
        (serde_json::json!({"image_bucket_constraint": false}), "image_bucket_constraint"),
        (serde_json::json!({"sparse_attention_freq": [1, 0, 1, 1]}), "sparse_attention_freq[1] = 0 is not supported: DASH in every layer"),
        (serde_json::json!({"sparse_attention_freq": [1, 1]}), "sparse_attention_freq has 2 entries for 4 layers"),
        (serde_json::json!({"sparse_index_dim": 64}), "a router of 1 heads of 64 beside attention heads of 128"),
        (serde_json::json!({"sparse_num_index_heads": 2}), "a router of 2 heads"),
        (serde_json::json!({"dash_topk_blocks": null}), "no dash_topk_blocks, which the family's readers give different defaults"),
        (serde_json::json!({"sparse_rope_page_pairs": null}), "no sparse_rope_page_pairs, which the family's readers give different defaults"),
        (serde_json::json!({"sparse_main_rope_tok_freq_mode": null}), "no sparse_main_rope_tok_freq_mode"),
        (serde_json::json!({"dash_scale_per_layer": null, "dash_scaling_factor": null}), "no dash_scaling_factor"),
        (serde_json::json!({"dash_floor_per_layer": null, "dash_prior_floor": null}), "no dash_prior_floor"),
        (serde_json::json!({"dash_scale_per_layer": [16.0]}), "dash_scale_per_layer has 1 entries for 4 layers"),
        (serde_json::json!({"dash_floor_per_layer": [0.1, 0.0, 0.1, 0.1]}), "layer 1's scale 12 and floor 0"),
        (serde_json::json!({"dash_infer_topm": 8}), "dash_infer_topm is not supported other than 16"),
        (serde_json::json!({"dash_topk_blocks": 17}), "17 remote ones read of the 16 best"),
        (serde_json::json!({"sparse_local_block": 0}), "0 of them local"),
        (serde_json::json!({"dash_sigma": 0.0}), "sigma 0"),
        (serde_json::json!({"sparse_rope_page_pairs": 64}), "sparse_rope_page_pairs = 64 of a head's 64 pairs"),
        (serde_json::json!({"sparse_main_rope_tok_freq_mode": "truncate"}), "the attention's rotary's exponents (truncate) are not the router's (resample)"),
        (serde_json::json!({"sparse_rope_tok_freq_mode": "linear"}), "sparse_rope_tok_freq_mode \"linear\""),
        (
            serde_json::json!({"sparse_block_size": 8}),
            "a window of [(\"sliding_window_size\", 8), (\"_ring_window\", 8)] is not supported beside DASH's local window of 16",
        ),
        (serde_json::json!({"zz_router_setting": 1}), "sparse_attention_config: config key zz_router_setting"),
    ] {
        refused(keys, none(), word);
    }
    refused(none(), serde_json::json!({"_ring_window": 128}), "is not supported beside DASH's local window of 8 positions");
    refused(none(), serde_json::json!({"rswa_window": 0}), "(\"rswa_window\", 0)");
    refused(none(), serde_json::json!({"sparse_attention_config": 3}), "sparse_attention_config = 3 is not a config");
    refused(none(), serde_json::json!({"zz_image_mode": 1}), "config key zz_image_mode");
    // (the release's type with no settings: its attention is DASH's; the first release's type with none is the first release)
    refused(none(), serde_json::json!({"sparse_attention_config": null}), "no sparse_attention_config");
    let mut first = unlimited_ocr_2_tiny(none(), serde_json::json!({"sparse_attention_config": null, "model_type": "unlimited_ocr"}));
    first.as_object_mut().unwrap().remove("_ring_window");
    let d = describe(&first).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.convention, "Unlimited OCR");
    // (and the ring's key is the second release's alone: the first release's builder does not know it)
    let ring = unlimited_ocr_2_tiny(none(), serde_json::json!({"sparse_attention_config": null, "model_type": "unlimited_ocr"}));
    assert!(describe(&ring).unwrap_err().msg.contains("config key _ring_window"));
}

/// Step5 as released: stepfun-ai/Step-5-Preview (its recorded header, the wrapper `step5_vl` over a `step5` text model) describes as 92 layers under
/// Hugging Face's names, three sliding then one full, each an attention then a feed-forward on RMS norms times one plus their weight at 1e-5. Every
/// attention has 64 heads of 192 over 4 key-value heads, its queries and keys normed a head, the scores x 1 / sqrt(192) and a gate of a value a head; a
/// sliding layer a window of 512 and the rotary over the whole head at theta 10,000; a full layer no window, the rotary over a third of the head (64
/// channels) at 10,000,000, the release's llama3 scaling of factor 1 described as none, and the indexer over closed regions: 16 index heads of 256
/// whose first 32 channels turn, regions of 8 positions, the 512 best kept, the queries normed as every norm and the key by a LayerNorm. The first
/// three layers and the last are the gated MLP of 13,824, the 88 between 352 sigmoid-routed experts of 1,536, 8 a token, with a choice bias, their
/// scores divided by their sum and times 3, beside a shared expert of 1,536; every SwiGLU held to 7 on its activated gate. The routed experts are
/// three stacks a layer, the gate's and the up's read as each expert's gate rows then its up rows; layers 3 to 87's are FP8 with a scale a block of
/// 128 of each expert's matrix, layers 88 to 90's bf16, as the config's list says. Every tensor read is the checkpoint's at its shape. Left by name:
/// the vision encoder, its projector, a full layer's `ssmax_s`, and the three draft layers after the model's. No lowering takes it: the part it
/// lacks is the regions indexer's, by name.
#[test]
fn step5_describes_its_layers_and_its_tower() {
    use super::describe::{stack_members, Source};
    use super::kinds::Rounding;
    use super::kinds::{Act, Body, Clamp, Ffn, GateFrom, IndexForm, Indexer, Mixer, Norm, NormKind, NormWeight, OutGate, RopeScaling, RopeStyle, RouterScore};
    let h = fixture("headers/Step-5-Preview.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied, d.head.as_deref()), (184, 4096, 128_896, false, Some("lm_head.weight")));
    let n = Norm::rms_plus_one(1e-5);
    assert_eq!(
        (d.embed.as_str(), d.final_norm.as_str(), d.convention, d.desc.final_norm, d.desc.vision.is_none(), d.mtp_layers, d.desc.mtp.len()),
        ("model.embed_tokens.weight", "model.norm.weight", "Step5", n, true, 3, 0)
    );
    let regions = IndexForm::Regions { query: n, key: Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: 1e-5, rounding: Rounding::F32 } };
    let limit = Some(Clamp::Activated(7.0));
    for l in 0..92 {
        let full = l % 4 == 3;
        let (ab, fb) = (&d.desc.blocks[2 * l], &d.desc.blocks[2 * l + 1]);
        assert_eq!((ab.norm_in, fb.norm_in, ab.norm_out, fb.norm_out), (n, n, None, None), "layer {l}");
        let Body::Mixer(Mixer::Attention(a)) = &ab.body else { panic!("layer {l}: {:?}", ab.body) };
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.v_head_dim, a.window), (64, 4, 192, 192, (!full).then_some(512)), "layer {l}");
        assert_eq!((a.q_norm, a.k_norm, a.v_norm, a.scale, a.sinks, a.bias), (Some(n), Some(n), None, 192f32.powf(-0.5), false, false), "layer {l}");
        assert_eq!(a.gate, Some(OutGate { act: Act::Sigmoid, from: GateFrom::Head, norm: None }), "layer {l}");
        let r = a.rope.as_ref().unwrap();
        let want = if full { (1e7, 64, 32, 64) } else { (1e4, 192, 96, 192) };
        assert_eq!(
            (r.theta, r.dim, r.freqs, r.freq_dim, &r.scaling, r.style, r.mrope),
            (want.0, want.1, want.2, want.3, &RopeScaling::None, RopeStyle::Half, None)
        );
        match (&a.indexer, full) {
            (None, false) => {}
            (Some(ix), true) => assert_eq!(
                ix,
                &Indexer {
                    heads: 16,
                    head_dim: 256,
                    top_k: 512 * 8,
                    block: 8,
                    shared: false,
                    form: regions,
                    rope: 32,
                    rope_style: None,
                    q_in: None,
                    pos_scale: false,
                    rope_tail: false,
                    key_eps_other: None
                },
                "layer {l}"
            ),
            (other, _) => panic!("layer {l}: {other:?}"),
        }
        match (&fb.body, (3..=90).contains(&l)) {
            (Body::Ffn(Ffn::Mlp(m)), false) => assert_eq!((m.act, m.gated, m.bias, m.clamp), (Act::Silu, true, false, limit), "layer {l}"),
            (Body::Ffn(Ffn::Moe(m)), true) => {
                let r = &m.router;
                assert_eq!(
                    (m.experts, r.top_k, r.score, r.bias, r.renorm, r.scale, r.groups),
                    (352, 8, RouterScore::Sigmoid, true, true, 3.0, None),
                    "layer {l}"
                );
                assert_eq!((m.expert.clamp, m.shared.map(|s| s.clamp), m.shared_gate, m.sink), (limit, Some(limit), false, 0), "layer {l}");
            }
            (other, _) => panic!("layer {l}: {other:?}"),
        }
    }
    assert_eq!(d.desc.rope.as_ref().map(|r| (r.theta, r.dim)), Some((1e4, 192)));
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let (have, read) = (header_names(&h), d.names());
    for r in table.rows.iter().filter(|r| read.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    // (the model's three, a layer's attention's eight, a full layer's indexer's seven, a dense layer's four, a layer of experts' nine, and a scale for
    // each FP8 stack; the vision encoder's and its projector's 667)
    assert_eq!((read.len(), have.len()), (3 + 92 * 8 + 23 * 7 + 4 * 4 + 88 * 9 + 85 * 3 + 667, 2704));
    // (the experts' stacks: the gate's and the up's one role, each expert's rows of the one then of the other; the FP8 layers' scales)
    let role = |l: usize, r: &str| d.blocks[2 * l + 1].iter().find(|(x, _)| x == r).map(|(_, s)| s.clone()).unwrap();
    let (gate, up, down) =
        ("model.layers.3.moe.gate_proj.weight".to_string(), "model.layers.3.moe.up_proj.weight".to_string(), "model.layers.3.moe.down_proj.weight".to_string());
    assert!(matches!(role(3, "experts_gate_up"), Source::Rows(v) if v == [gate.clone(), up.clone()]));
    assert!(matches!(role(3, "experts_down"), Source::Tensor(t) if t == down));
    assert_eq!((&d.shapes[&gate], &d.shapes[&up], &d.shapes[&down]), (&vec![352, 1536, 4096], &vec![352, 1536, 4096], &vec![352, 4096, 1536]));
    let shape = |name: &str| d.shapes.get(name).cloned();
    let each = stack_members(&role(3, "experts_gate_up"), &shape, 352).unwrap().unwrap();
    assert_eq!((each.len(), each[0].clone()), (352, vec![format!("{gate}[0..1536]"), format!("{up}[0..1536]")]));
    assert_eq!(each[351], vec![format!("{gate}[539136..540672]"), format!("{up}[539136..540672]")]);
    assert_eq!(crate::weights::member_shape(&each[7][1], &shape), Some((1536, 4096)));
    assert!(stack_members(&role(3, "experts_gate_up"), &shape, 351).unwrap_err().msg.contains("where the matrices of 351 experts are stacked"));
    assert!(d.experts_stacked());
    assert_eq!((d.fp8_block, d.scales.len()), (Some(128), 85 * 3));
    assert_eq!(d.scales[&gate], format!("{gate}_scale_inv"));
    assert_eq!((&d.shapes[&format!("{gate}_scale_inv")], &d.shapes[&format!("{down}_scale_inv")]), (&vec![352, 12, 32], &vec![352, 32, 12]));
    assert!((88..=90).all(|l| ["gate", "up", "down"].iter().all(|m| !d.scales.contains_key(&format!("model.layers.{l}.moe.{m}_proj.weight")))));
    assert_eq!(d.shapes["model.layers.91.self_attn.sparse_indexer_q.weight"], vec![4096, 4096]);
    assert_eq!(d.shapes["model.layers.3.self_attn.sparse_indexer_w.weight"], vec![16, 4096]);
    // (what is left, by name)
    let left: Vec<&String> = have.iter().filter(|n| !read.contains(*n)).collect();
    let parts = ["model.layers.92.", "model.layers.93.", "model.layers.94."];
    assert!(left.iter().all(|n| parts.iter().any(|p| n.starts_with(p)) || n.ends_with(".self_attn.ssmax_s")), "{left:?}");
    assert_eq!(parts.map(|p| left.iter().filter(|n| n.starts_with(p)).count()), [17, 17, 17]);
    step5_tower_is(&d);
    assert_eq!(have.iter().filter(|n| n.starts_with("vision_model.") || n.starts_with("vit_large_projector.")).count(), 667);
    // (a checkpoint of the text model's tensors alone, the wrapper's config: no tower, its names left)
    let text: BTreeSet<String> = have.iter().filter(|n| n.starts_with("model.") || n.starts_with("lm_head.")).cloned().collect();
    let m = crate::runtime::config::ModelConfig::from_value(&cfg).unwrap();
    let bare = super::describe::describe_config_in(&m, Some(&text)).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(bare.tower.is_none() && bare.vision.is_none() && bare.unread.contains(&"vision_model.".to_string()));
    // (a tower of another kind is refused in words)
    let refused = |at: &str, key: &str, v: serde_json::Value, want: &str| {
        let mut c = cfg.clone();
        match at {
            "" => c[key] = v,
            at => c[at][key] = v,
        }
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(want), "{key}: {e}");
    };
    refused("vision_config", "use_cls_token", true.into(), "use_cls_token");
    refused("vision_config", "use_ln_post", true.into(), "use_ln_post");
    refused("vision_config", "hidden_act", "relu2".into(), "hidden_act");
    refused("vision_config", "image_size", 700.into(), "image_token_len 169");
    // (a key nobody knows leaves the text model, which reads no images)
    text_alone_by(&cfg, "window_size");
    refused("", "patch_token_len", 80.into(), "patch_token_len 80");
    refused("", "projector_bias", true.into(), "projector_bias");
    refused("", "understand_projector_stride", 1.into(), "understand_projector_stride");
    assert_eq!(left.iter().filter(|n| n.ends_with(".self_attn.ssmax_s")).count(), 23);
    // (its type is the described layers' row's, for the row's words: every lowering refuses it by the indexer's name, `plan.rs` holds what `fit` says)
    assert_eq!(crate::runtime::config::ModelConfig::from_value(&cfg).unwrap().family(), Some(crate::support::Family::Layers));
    assert_eq!(crate::dynamic::split::not_run(&d), Some(Indexer::REGIONS_NOT_RUN));
    // (the text model alone, its type its own: the same layers; its stacks' formats are the wrapper's key's, which it has not)
    let alone = describe(&cfg["text_config"]).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(format!("{:?}", alone.desc), format!("{:?}", d.desc));
    assert!(alone.scales.is_empty() && alone.blocks.len() == d.blocks.len());
}

/// What Step 5's image tower is in its release (`describe::step5_tower`): 47 layers 1,536 wide of 16 heads and 8,960 neurons of quick GELU, each half's
/// output times its scale, patches of 14 pixels, the overview's table of 52 x 52 places read bilinearly, a LayerNorm before the layers and none after,
/// the pairwise rotary from place 0 of angles rounded first, an overview of 728 pixels and crops of 504, and the two convolutions into 3,072 and 6,144
/// channels before the product into the text's 4,096. The kernels run it.
fn step5_tower_is(d: &super::describe::Described) {
    use super::kinds::{Act, Angles, Convs, Crops, ImagePositions, PatchEmbed, Patches, Splice, TowerLayer, TowerMixer, TowerOut};
    let t = d.tower.as_ref().expect("no tower");
    assert_eq!((t.hidden, t.patches), (1536, Patches { channels: 3, patch: 14, frames: 1, merge: 4, frame_major: false, channel_last: false }));
    assert_eq!(t.embed, PatchEmbed::LinearEdgeTable { side: 52, eps: Some(1e-5), class: false });
    let mixer = TowerMixer::Scaled { heads: 16, act: Act::QuickGelu, theta: 10_000.0, first: 0, angles: Angles::Rounded };
    assert_eq!(t.layers, vec![TowerLayer { mixer, inter: 8960, eps: 1e-5 }; 47]);
    assert_eq!(t.projector, TowerOut::Convs(Convs { mid: 3072, wide: 6144, out: 4096 }));
    assert_eq!(t.crops, Some(Crops { whole: 728, side: 504 }));
    assert_eq!(t.splice, Splice { image_token: 128_001, place: "<im_patch>", positions: ImagePositions::Sequence, marks: None, after_norm: false });
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    assert_eq!((roles.own.len(), roles.blocks.len()), (9, 47));
    assert!(!d.unread.iter().any(|u| ["vision_model.", "vit_large_projector."].contains(&u.as_str())), "{:?}", d.unread);
    assert_eq!(roles.tensor(None, "conv2_bias").unwrap(), "vision_model.vit_downsampler2.bias");
    assert_eq!(roles.tensor(Some(46), "qkv_bias").unwrap(), "vision_model.transformer.resblocks.46.attn.in_proj_bias");
}

/// The small Step5 model's config (the logits checks' random one's, tests/fixtures/step5_tiny_manifest.json) with `text` over its text model's keys,
/// `sparse` over its `sparse_config`'s and `top` over the wrapper's (a null takes a key out).
fn step5_tiny(text: serde_json::Value, sparse: serde_json::Value, top: serde_json::Value) -> serde_json::Value {
    let mut c: serde_json::Value = serde_json::from_str(fixture("step5_tiny_manifest.json")["config"].as_str().unwrap()).unwrap();
    let over = |m: &mut serde_json::Map<String, serde_json::Value>, keys: &serde_json::Value| {
        for (k, v) in keys.as_object().unwrap() {
            if v.is_null() {
                m.remove(k);
            } else {
                m.insert(k.clone(), v.clone());
            }
        }
    };
    over(c["text_config"]["sparse_config"].as_object_mut().unwrap(), &sparse);
    over(c["text_config"].as_object_mut().unwrap(), &text);
    over(c.as_object_mut().unwrap(), &top);
    c
}

/// Step5's settings as the family's readers read them. The small model's: layers sliding, full, sliding, full; a sliding layer 4 heads over a window
/// of 8, a full one 8 heads and the indexer (8 index heads of 64, 16 channels turned, regions of 4, the 255 best kept); experts in layers 1 and 2. The
/// defaults are vLLM's class's. Where the family's two readers take a setting from different keys, or one refuses what the other runs differently, the
/// config must say one thing; what a reader's kernels alone are written for is not held.
#[test]
fn step5s_settings_are_its_readers() {
    use super::kinds::{Attn, Body, Clamp, Ffn, IndexForm, Mixer, RopeScaling};
    let none = || serde_json::json!({});
    let j = |v: serde_json::Value| v;
    let attns = |c: &serde_json::Value| -> Vec<Attn> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some(a.clone()) } else { None }).collect()
    };
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).err().unwrap_or_else(|| panic!("described, where refused in the words {words:?}")).msg;
        assert!(e.contains(words), "{e}");
    };
    let own = attns(&step5_tiny(none(), none(), none()));
    assert_eq!(
        own.iter().map(|a| (a.heads, a.kv_heads, a.head_dim, a.window)).collect::<Vec<_>>(),
        [(4, 4, 64, Some(8)), (8, 4, 64, None), (4, 4, 64, Some(8)), (8, 4, 64, None)]
    );
    assert_eq!(
        own.iter().map(|a| a.rope.as_ref().map(|r| (r.theta, r.dim, r.freqs))).collect::<Vec<_>>(),
        [Some((1e4, 64, 32)), Some((1e7, 32, 16)), Some((1e4, 64, 32)), Some((1e7, 32, 16))]
    );
    assert!(own.iter().all(|a| a.rope.as_ref().is_some_and(|r| r.scaling == RopeScaling::None)));
    for (l, a) in own.iter().enumerate() {
        match (&a.indexer, l % 2) {
            (None, 0) => {}
            (Some(ix), 1) => {
                assert_eq!((ix.heads, ix.head_dim, ix.top_k, ix.block, ix.rope, matches!(ix.form, IndexForm::Regions { .. })), (8, 64, 255 * 4, 4, 16, true))
            }
            (other, _) => panic!("layer {l}: {other:?}"),
        }
    }
    let d = describe(&step5_tiny(none(), none(), none())).unwrap();
    assert_eq!(
        d.desc.blocks.iter().map(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_)))).collect::<Vec<_>>(),
        [false, false, false, true, false, true, false, false]
    );
    assert!(d.scales.is_empty() && d.fp8_block.is_none() && d.mtp_layers == 0 && d.experts_stacked());
    // (the layer types: required, and the name vLLM saves the whole list under says the same)
    refused(step5_tiny(j(serde_json::json!({"layer_types": null})), none(), none()), "no layer_types");
    let saved = serde_json::json!(["sliding_attention", "full_attention", "sliding_attention", "full_attention", "full_attention"]);
    assert_eq!(attns(&step5_tiny(j(serde_json::json!({"layer_types": null, "layer_types_with_mtp": saved.clone()})), none(), none())), own);
    refused(
        step5_tiny(j(serde_json::json!({"layer_types_with_mtp": ["full_attention", "full_attention", "full_attention", "full_attention"]})), none(), none()),
        "name the model's 4 layers differently",
    );
    refused(
        step5_tiny(j(serde_json::json!({"layer_types": ["sliding_attention", "full_attention"]})), none(), none()),
        "layer_types has 2 entries for 4 layers",
    );
    refused(step5_tiny(j(serde_json::json!({"sliding_window": null})), none(), none()), "sliding_window = None");
    // (the sliding layers' heads: any of the three keys, the same where more than one says them; none: the model's)
    let alike = j(serde_json::json!({"num_sliding_attention_heads": null, "attention_other_setting": null, "swa_num_attention_heads": 4}));
    assert_eq!(attns(&step5_tiny(alike, none(), none())), own);
    let unsaid = j(serde_json::json!({"num_sliding_attention_heads": null, "attention_other_setting": null, "head_dim_sliding_attention": null}));
    assert!(attns(&step5_tiny(unsaid, none(), none())).iter().all(|a| a.heads == 8));
    refused(
        step5_tiny(j(serde_json::json!({"swa_num_attention_heads": 8})), none(), none()),
        "swa_num_attention_heads = 8 beside num_sliding_attention_heads = 4",
    );
    let wide = serde_json::json!({"attention_type": "sliding_attention", "num_attention_heads": 4, "num_attention_groups": 4, "head_dim": 128});
    refused(step5_tiny(j(serde_json::json!({"attention_other_setting": wide})), none(), none()), "head_dim = 128 beside the model's head_dim of Some(64)");
    let full = serde_json::json!({"attention_type": "full_attention", "num_attention_heads": 4});
    refused(step5_tiny(j(serde_json::json!({"attention_other_setting": full})), none(), none()), "attention_type = \"full_attention\" is not supported");
    refused(
        step5_tiny(j(serde_json::json!({"num_attention_groups_full_attention": 2})), none(), none()),
        "num_attention_groups_full_attention = 2 is not supported (only 4)",
    );
    refused(step5_tiny(j(serde_json::json!({"zero_centered": false})), none(), none()), "zero_centered = false is not supported");
    // (the rotary: a part of the head that is no whole even number of channels is refused; a scaling that moves a frequency stays, on the full
    // layers alone, which `yarn_only_types` names; a layer with no positions has none, and a full layer's indexer needs them)
    refused(
        step5_tiny(j(serde_json::json!({"partial_rotary_factors": [1.0, 0.3, 1.0, 0.5]})), none(), none()),
        "layer 1's rotary over 0.3 of a head of 64 (19 channels",
    );
    let twice =
        serde_json::json!({"rope_type": "llama3", "factor": 2.0, "original_max_position_embeddings": 32768, "low_freq_factor": 1.0, "high_freq_factor": 32.0});
    let scaled = attns(&step5_tiny(j(serde_json::json!({"rope_scaling": twice})), none(), none()));
    assert_eq!(scaled.iter().map(|a| a.rope.as_ref().unwrap().scaling.name()).collect::<Vec<_>>(), ["default", "llama3", "default", "llama3"]);
    let everywhere = attns(&step5_tiny(j(serde_json::json!({"rope_scaling": twice, "yarn_only_types": null})), none(), none()));
    assert!(everywhere.iter().all(|a| a.rope.as_ref().unwrap().scaling.name() == "llama3"));
    // (a scaling kept from the full layers: one reader turns their indexer by it all the same; one that moves no frequency is no such difference)
    let sliding_only = serde_json::json!({"rope_scaling": twice, "yarn_only_types": ["sliding_attention"]});
    refused(step5_tiny(sliding_only, none(), none()), "a rotary scaling that yarn_only_types keeps from the full layers");
    assert_eq!(attns(&step5_tiny(j(serde_json::json!({"yarn_only_types": ["sliding_attention"]})), none(), none())), own);
    let still = attns(&step5_tiny(j(serde_json::json!({"use_rope_layers": [false, true, true, true], "rope_theta": 500.0})), none(), none()));
    assert_eq!(still.iter().map(|a| a.rope.as_ref().map(|r| r.theta)).collect::<Vec<_>>(), [None, Some(500.0), Some(500.0), Some(500.0)]);
    refused(
        step5_tiny(j(serde_json::json!({"use_rope_layers": [true, false, true, true]})), none(), none()),
        "layer 1 is a full layer with the sparse indexer and no rotary",
    );
    // (the gate, where the config has none)
    assert!(attns(&step5_tiny(j(serde_json::json!({"use_head_wise_attn_gate": null})), none(), none())).iter().all(|a| a.gate.is_none()));
    // (the sparse section: no section, full layers over every key; the checkpoint's name for the groups or the reader's; the settings held)
    assert!(attns(&step5_tiny(j(serde_json::json!({"sparse_config": null})), none(), none())).iter().all(|a| a.indexer.is_none()));
    assert_eq!(attns(&step5_tiny(none(), j(serde_json::json!({"num_provider_groups": 2, "index_tp_size": 4})), none())), own);
    refused(step5_tiny(none(), j(serde_json::json!({"num_provider_groups": 2})), none()), "8 index heads in 2 groups beside 4 key-value heads");
    refused(step5_tiny(none(), j(serde_json::json!({"softmax_variant": "ssmax"})), none()), "softmax_variant is not supported");
    refused(step5_tiny(none(), j(serde_json::json!({"enabled": false})), none()), "enabled = false is not supported");
    refused(step5_tiny(none(), j(serde_json::json!({"apply_to_layer_types": ["sliding_attention"]})), none()), "apply_to_layer_types");
    refused(
        step5_tiny(none(), j(serde_json::json!({"sparse_indexer_k_norm_type": "rmsnorm"})), none()),
        "sparse_indexer_k_norm_type = \"rmsnorm\" is not supported",
    );
    refused(step5_tiny(none(), j(serde_json::json!({"sparse_indexer_softmax_variant": "entmax"})), none()), "sparse_indexer_softmax_variant \"entmax\"");
    refused(step5_tiny(none(), j(serde_json::json!({"sparse_indexer_rope_dim": 15})), none()), "15 channels turned");
    refused(step5_tiny(none(), j(serde_json::json!({"dsa_gate": true})), none()), "config key dsa_gate");
    refused(step5_tiny(j(serde_json::json!({"step5_sparse_config": {"enabled": true}})), none(), none()), "step5_sparse_config is not supported");
    let bare = serde_json::json!({"sparse_indexer_softmax_variant": null, "sparse_indexer_ssmax_s_granularity": null, "sparse_indexer_use_rope": null,
        "compression_method": null, "attention_impl": null, "apply_to_layer_types": null, "enabled": null, "sparse_indexer_num_k_heads": null});
    assert_eq!(attns(&step5_tiny(none(), bare, none())), own);
    // (the experts' layers: the string's, which the list repeats; the list alone is one reader's)
    refused(step5_tiny(j(serde_json::json!({"moe_layers_enum": null})), none(), none()), "moe_layer_list with no moe_layers_enum");
    refused(step5_tiny(j(serde_json::json!({"moe_layers_enum": "1,3"})), none(), none()), "moe_layers_enum and moe_layer_list name different layers");
    let first = describe(&step5_tiny(j(serde_json::json!({"moe_layers_enum": null, "moe_layer_list": null})), none(), none())).unwrap();
    assert_eq!(first.desc.blocks.iter().skip(1).step_by(2).map(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_)))).collect::<Vec<_>>(), [false, true, true, true]);
    refused(step5_tiny(j(serde_json::json!({"use_moe_router_bias": null})), none(), none()), "use_moe_router_bias is not true");
    refused(step5_tiny(j(serde_json::json!({"need_fp32_gate": false})), none(), none()), "need_fp32_gate is not true");
    refused(step5_tiny(j(serde_json::json!({"num_experts_per_tok": 2})), none(), none()), "num_experts_per_tok = 2 is not supported (only 4)");
    refused(step5_tiny(j(serde_json::json!({"moe_router_activation": "softmax"})), none(), none()), "moe_router_activation");
    // (the limits: 0 and null are none, a list covers every layer; the routed experts' and the shared one's are two lists)
    let limits =
        describe(&step5_tiny(j(serde_json::json!({"swiglu_limits": [7.0, 0, 5.0, 7.0], "swiglu_limits_shared": [null, 6.0, 7.0, 0.0]})), none(), none()))
            .unwrap();
    let clamps: Vec<_> = limits
        .desc
        .blocks
        .iter()
        .skip(1)
        .step_by(2)
        .map(|b| match &b.body {
            Body::Ffn(Ffn::Mlp(m)) => (None, m.clamp),
            Body::Ffn(Ffn::Moe(m)) => (Some(m.expert.clamp), m.shared.and_then(|s| s.clamp)),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        clamps,
        [(None, None), (Some(None), Some(Clamp::Activated(6.0))), (Some(Some(Clamp::Activated(5.0))), Some(Clamp::Activated(7.0))), (None, None)]
    );
    refused(step5_tiny(j(serde_json::json!({"swiglu_limits_shared": [7.0]})), none(), none()), "swiglu_limits_shared has 1 entries for 4 layers");
    // (draft layers after the model's: counted and left by their numbers, the lists a layer running on over them)
    let drafts = serde_json::json!({"num_nextn_predict_layers": 2, "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention",
        "full_attention", "full_attention"], "rope_theta": [10000.0, 10000000.0, 10000.0, 10000000.0, 10000.0, 10000.0], "moe_layers_enum": "1,2,5", "moe_layer_list": [1, 2, 5]});
    let dd = describe(&step5_tiny(drafts, none(), none())).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((dd.mtp_layers, dd.desc.blocks.len(), dd.desc.mtp.len()), (2, 8, 0));
    assert!(
        dd.unread.contains(&"model.layers.4.".to_string())
            && dd.unread.contains(&"model.layers.5.".to_string())
            && !dd.unread.contains(&"model.layers.3.".to_string())
    );
    refused(step5_tiny(j(serde_json::json!({"moe_layers_enum": "1,2,4", "moe_layer_list": [1, 2, 4]})), none(), none()), "moe_layers_enum names layer 4 of 4");
    // (the stored formats: a layer's stacks FP8 with a scale a block of each expert's matrix, but those the list names by vLLM's names of them)
    let quant = serde_json::json!({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["model.layers.2.moe.experts.w13_weight", "vision_model.transformer.resblocks.0.attn.q_proj"]}});
    let q = describe(&step5_tiny(none(), none(), quant)).unwrap_or_else(|e| panic!("{}", e.msg));
    let mut scaled: Vec<&str> = q.scales.keys().map(String::as_str).collect();
    scaled.sort_unstable();
    assert_eq!(
        scaled,
        [
            "model.layers.1.moe.down_proj.weight",
            "model.layers.1.moe.gate_proj.weight",
            "model.layers.1.moe.up_proj.weight",
            "model.layers.2.moe.down_proj.weight"
        ]
    );
    assert_eq!(
        (&q.shapes["model.layers.1.moe.gate_proj.weight_scale_inv"], &q.shapes["model.layers.2.moe.down_proj.weight_scale_inv"], q.fp8_block),
        (&vec![16, 1, 4], &vec![16, 4, 1], Some(128))
    );
    let odd = serde_json::json!({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [96, 96]}});
    refused(step5_tiny(none(), none(), odd), "in FP8 blocks of 96");
    // (the wrapper's keys: a key of its own that nobody knows is named)
    refused(step5_tiny(none(), none(), j(serde_json::json!({"audio_config": {}}))), "config key audio_config");
    refused(step5_tiny(j(serde_json::json!({"tie_word_embeddings": true})), none(), none()), "tie_word_embeddings = true is not supported");
}

/// Alpamayo 2 (its three releases' recorded headers) describes the text model of its vision-language model alone, under `vlm.model.language_model.` with its
/// head at `vlm.lm_head` (`names::ALPAMAYO`):
///  - Edge's, Cosmos3-Edge's: 28 layers of 2,048, an attention of 16 query heads over 8 of 128 with no biases and no q or k norm, the rotary M-RoPE of
///    sections 24, 20 and 20 over the whole head at base 1e8, the MLP fc1, relu(x)^2, fc2 with no gate, 9,216 wide;
///  - Edge for Robotics' (`alpamayo2_edge_robotics`, 2026-11-30), the same text model under the same names, beside an action expert of its own (#549);
///  - Super's, Qwen3-VL's: 64 layers of 5,120, 64 query heads over 8 of 128 with their q and k norms, its M-RoPE of the same sections at base 5e6, a gated
///    SiLU MLP of 25,600.
/// The two Edge releases' vision tower and its projector are Cosmos3-Edge's (`cosmos_tower_is`, 443 tensors under `vlm.model`), Super's vision tower
/// Qwen3-VL's (`qwen3_vl_tower_is`, 351 under `vlm.model.visual`). Each tensor it reads is at the checkpoint's shape, and the checkpoint is read whole but
/// the part left by name, the action expert. Its family is one of described layers.
#[test]
fn alpamayo2_describes_its_text_model_and_its_tower_and_leaves_its_expert() {
    use super::kinds::{Act, Body, Ffn, Mixer, Rope};
    for (name, layers, hidden, heads, theta, read, total) in [
        ("Alpamayo2-Edge", 28, 2048, 16, 1e8, 227 + 443, 907),
        ("Alpamayo2-Edge-Robotics", 28, 2048, 16, 1e8, 227 + 443, 916),
        ("Alpamayo2-Super", 64, 5120, 64, 5e6, 707 + 351, 1775),
    ] {
        let h = fixture(&format!("headers/{name}.json"));
        let text = h["config"].as_str().unwrap();
        let cfg: serde_json::Value = serde_json::from_str(text).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.head.tied, d.convention), (2 * layers, hidden, false, "Alpamayo 2"), "{name}");
        assert_eq!(
            (d.embed.as_str(), d.final_norm.as_str(), d.head.as_deref()),
            ("vlm.model.language_model.embed_tokens.weight", "vlm.model.language_model.norm.weight", Some("vlm.lm_head.weight")),
            "{name}"
        );
        assert!(d.desc.mtp.is_empty() && d.scales.is_empty(), "{name}");
        let rope = Rope { mrope: Some([24, 20, 20]), ..Rope::plain(theta, 128) };
        let edge = name.contains("Edge");
        match edge {
            true => cosmos_tower_is(&d, "vlm.model"),
            false => qwen3_vl_tower_is(&d, "vlm.model.visual.", 5120),
        }
        assert!(crate::runtime::config::ModelConfig::parse(text).unwrap().has_vision(), "{name}: the wrapped model's vision_config");
        for (i, b) in d.desc.blocks.iter().enumerate() {
            match &b.body {
                Body::Mixer(Mixer::Attention(a)) => {
                    assert_eq!((a.heads, a.kv_heads, a.head_dim, a.bias, a.window, a.q_norm.is_some()), (heads, 8, 128, false, None, !edge), "{name} {i}");
                    assert_eq!(a.rope.as_ref(), Some(&rope), "{name} {i}");
                }
                Body::Ffn(Ffn::Mlp(m)) => assert_eq!((m.act, m.gated), if edge { (Act::Relu2, false) } else { (Act::Silu, true) }, "{name} {i}"),
                other => panic!("{name} {i}: {other:?}"),
            }
        }
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let have = header_names(&h);
        assert_eq!((d.names().len(), have.len()), (read, total), "{name}");
        for n in d.names() {
            let r = table.rows.iter().find(|r| r.name == n).unwrap_or_else(|| panic!("{name}: {n}: not in the checkpoint"));
            assert_eq!(d.shapes.get(&n), Some(&r.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), "{name}: {n}");
        }
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let names = d.names();
        let left: Vec<&String> = have.iter().filter(|n| !names.contains(*n)).collect();
        assert!(left.len() == total - read && left.iter().all(|n| n.starts_with("expert.")), "{name}");
        assert!(left.iter().any(|n| n.starts_with("expert.expert.layers.")), "{name}: the action expert's layers");
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers), "{name}");
    }
}

/// The Alpamayo 2 builder reads its policy's config as the release's code does: a key of the policy, of its vision-language model or of its text model that
/// no reader takes is refused by name, and so is a vision-language model of another type than its release's.
#[test]
fn alpamayo2_reads_its_policys_config_as_the_releases_code_does() {
    let h = fixture("headers/Alpamayo2-Edge.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let refused = |c: serde_json::Value, words: &str| {
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    let mut top = cfg.clone();
    top["zz_top"] = 1.into();
    refused(top, "alpamayo2_edge: config key zz_top is not understood");
    let mut vlm = cfg.clone();
    vlm["vlm_config"]["zz_vlm"] = 1.into();
    refused(vlm, "alpamayo2_edge: vlm_config: config key zz_vlm is not understood");
    let mut text = cfg.clone();
    text["vlm_config"]["text_config"]["zz_text"] = 1.into();
    refused(text, "config key zz_text is not understood");
    let mut other = cfg.clone();
    other["vlm_config"]["model_type"] = "qwen3_vl".into();
    refused(other, "where its vlm_config is a cosmos3_edge model over a cosmos3_edge_text one");
    // (the action expert's own text model is not the policy's: a change to it changes nothing of the description)
    let mut expert = cfg.clone();
    expert["expert_config"]["llm_config"]["hidden_size"] = 1024.into();
    assert_eq!(format!("{:?}", describe(&expert).unwrap().desc), format!("{:?}", describe(&cfg).unwrap().desc));
}

/// Alpamayo 2 Super's trajectory tokens are a prompt's alone: `traj_vocab_size` entries from the lower of `traj_ids`'s `history_id0` and `future_id0`
/// are never written (`Head::masked`, the range vLLM's reader masks), in the release and the small model; a config with no such ids masks nothing, as
/// that reader; a range that leaves the vocabulary is refused. Alpamayo 2 Edge, which no reader masks, is left as it was.
#[test]
fn alpamayo_2_supers_trajectory_tokens_are_never_written() {
    let config = |name: &str| -> serde_json::Value { serde_json::from_str(fixture(name)["config"].as_str().unwrap()).unwrap() };
    let release = config("headers/Alpamayo2-Super.json");
    assert_eq!(describe(&release).unwrap().desc.head.masked, Some((151_669, 155_669)));
    assert_eq!(describe(&config("alpamayo2_super_tiny_manifest.json")).unwrap().desc.head.masked, Some((2048, 4048)));
    assert_eq!(describe(&config("headers/Alpamayo2-Edge.json")).unwrap().desc.head.masked, None);
    let mut none = release.clone();
    none["traj_ids"].as_object_mut().unwrap().remove("future_id0");
    assert_eq!(describe(&none).unwrap().desc.head.masked, None);
    let mut past = release.clone();
    past["traj_vocab_size"] = 5000.into();
    let e = describe(&past).map(|_| ()).unwrap_err().msg;
    assert!(e.contains("alpamayo2_super: 5000 trajectory tokens from id 151669, in a vocabulary of 155776"), "{e}");
}

/// A save of a model whose release stacks a layer's experts in one tensor a matrix reads them a pack an expert (`Described::as_saved`, what a loader
/// describes a save by): each routed expert's matrix named by its rows of the stack seen as [experts rows, cols] (`weights::rows_member`), those rows
/// turned where the stack's every matrix is stored turned (Ergo's, `weights::turned_member`) and put back from their halves where its gate and up rows
/// are interleaved (Inkling's, `weights::halves_member`); `weights::member_shape` of each name the expert's matrix as the stack's description gives it.
/// Granite Swash's stacks as stored, and Intern-S2's banks, by their small models' configs; every other role (a router, the experts every token takes,
/// kept stacked as released) as it is.
#[test]
fn a_save_names_each_stacked_experts_rows() {
    use super::describe::Source;
    use super::kinds::{Body, Ffn};
    use crate::weights::{halves_member, member_shape, rows_member, turned_member};
    for (manifest, forms) in
        [("granite_moe_tiny_manifest.json", 2), ("ergo_tiny_manifest.json", 2), ("inkling_tiny_manifest.json", 2), ("intern_tiny_manifest.json", 2)]
    {
        let cfg: serde_json::Value = serde_json::from_str(fixture(manifest)["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{manifest}: {}", e.msg));
        let saved = d.as_saved().unwrap();
        let shape = |n: &str| d.shapes.get(n).cloned();
        let mut stacks = 0;
        for (b, blk) in d.desc.blocks.iter().enumerate() {
            let Body::Ffn(Ffn::Moe(m)) = &blk.body else { continue };
            for ((r, s), (r2, s2)) in d.blocks[b].iter().zip(&saved.blocks[b]) {
                assert_eq!(r, r2);
                let (n, turned, halves) = match s {
                    Source::Tensor(n) | Source::Transposed(n) | Source::Deinterleaved(n) if r.starts_with("experts_") => {
                        (n, matches!(s, Source::Transposed(_)), matches!(s, Source::Deinterleaved(_)))
                    }
                    _ => {
                        assert_eq!(s, s2, "{manifest}: block {b}'s {r}");
                        continue;
                    }
                };
                let [e, rows, cols] = shape(n).unwrap()[..] else { panic!("{manifest}: {n}: not a stack") };
                assert_eq!(e, m.experts, "{manifest}: {n}");
                let Source::Experts(v) = s2 else { panic!("{manifest}: block {b}'s {r}: {s2:?}") };
                for (x, members) in v.iter().enumerate() {
                    let at = rows_member(n, x * rows, (x + 1) * rows);
                    let want = if turned {
                        turned_member(&at)
                    } else if halves {
                        halves_member(&at)
                    } else {
                        at
                    };
                    assert_eq!(members, std::slice::from_ref(&want), "{manifest}: {n}: expert {x}");
                    let got = member_shape(&want, &|t: &str| saved.shapes.get(t).cloned()).unwrap();
                    assert_eq!(got, if turned { (cols, rows) } else { (rows, cols) }, "{manifest}: {want}");
                }
                stacks += 1;
            }
        }
        assert!(stacks >= forms, "{manifest}: {stacks} stacks");
    }
}

/// The entries a head never writes (`Head::masked`), as each family's readers leave them out: Inkling's and Inkling 2's rows past `unpadded_vocab_size`
/// (transformers cuts the logits there; llama.cpp's vocabulary ends there), from the releases' configs and the small models'; none where the key is
/// unsaid or says the whole vocabulary; a size of none or past the vocabulary refused. The description's text says the range only where there is one.
#[test]
fn the_inklings_padded_head_rows_are_never_written() {
    for name in ["Inkling", "Inkling-Small", "Inkling-2-Small-MXFP8"] {
        let cfg: serde_json::Value = serde_json::from_str(fixture(&format!("headers/{name}.json"))["config"].as_str().unwrap()).unwrap();
        let d = describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.vocab, d.desc.head.masked), (201_024, Some((200_058, 201_024))), "{name}");
        assert!(format!("{:?}", d.desc.head).contains("masked: (200058, 201024)"), "{name}");
    }
    for name in ["inkling_tiny_manifest.json", "inkling2_tiny_manifest.json", "inkling2_mini_tiny_manifest.json"] {
        let cfg: serde_json::Value = serde_json::from_str(fixture(name)["config"].as_str().unwrap()).unwrap();
        assert_eq!(describe(&cfg).unwrap_or_else(|e| panic!("{name}: {}", e.msg)).desc.head.masked, Some((4000, 4096)), "{name}");
        let with = |v: serde_json::Value| {
            let mut c = cfg.clone();
            let t = c["text_config"].as_object_mut().unwrap();
            match v {
                serde_json::Value::Null => t.remove("unpadded_vocab_size"),
                v => t.insert("unpadded_vocab_size".into(), v),
            };
            describe(&c)
        };
        for whole in [serde_json::Value::Null, 4096.into()] {
            let d = with(whole).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            assert!(d.desc.head.masked.is_none() && !format!("{:?}", d.desc.head).contains("masked"), "{name}");
        }
        for bad in [0, 4097] {
            let e = with(bad.into()).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(&format!("unpadded_vocab_size = {bad} of vocab_size = 4096")), "{name}: {e}");
        }
    }
}

/// A release's config (its recorded header's), and its text model's keys: the top level's, a `text_config`'s or a policy's `vlm_config`'s.
fn release_config(name: &str) -> serde_json::Value {
    serde_json::from_str(fixture(&format!("headers/{name}.json"))["config"].as_str().unwrap()).unwrap()
}

fn text_keys(c: &mut serde_json::Value) -> &mut serde_json::Map<String, serde_json::Value> {
    let at = if c.get("vlm_config").is_some() {
        &mut c["vlm_config"]["text_config"]
    } else if c.get("text_config").is_some() {
        &mut c["text_config"]
    } else {
        c
    };
    at.as_object_mut().unwrap()
}

/// `c` with the text model's `keys` set, a null taking the key out.
fn config_with(c: &serde_json::Value, keys: serde_json::Value) -> serde_json::Value {
    let mut c = c.clone();
    for (k, v) in keys.as_object().unwrap() {
        match v {
            serde_json::Value::Null => text_keys(&mut c).remove(k),
            v => text_keys(&mut c).insert(k.clone(), v.clone()),
        };
    }
    c
}

fn described_text(c: &serde_json::Value) -> String {
    let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
    format!("{:?} {:?}", d.desc, d.shapes)
}

fn refused_in(c: &serde_json::Value, words: &str) {
    let e = describe(c).map(|_| ()).unwrap_err().msg;
    assert!(e.contains(words), "{words}: {e}");
}

/// LongCat-Flash with a key unsaid is the class's model, as transformers' and SGLang's configs of the family make it: a rotary base of 10,000,000 (not
/// 10,000) and 256 experts that are the identity (not none).
#[test]
fn longcat_unsaid_keys_are_its_classs() {
    let c = release_config("LongCat-Flash-Chat");
    let base = config_with(&c, serde_json::json!({"rope_theta": null}));
    assert_eq!(described_text(&base), described_text(&config_with(&c, serde_json::json!({"rope_theta": 10_000_000.0}))));
    assert_ne!(described_text(&base), described_text(&config_with(&c, serde_json::json!({"rope_theta": 10_000.0}))));
    let identity = config_with(&c, serde_json::json!({"zero_expert_num": null}));
    assert_eq!(described_text(&identity), described_text(&config_with(&c, serde_json::json!({"zero_expert_num": 256}))));
    assert_ne!(described_text(&identity), described_text(&config_with(&c, serde_json::json!({"zero_expert_num": 0}))));
}

/// Alpamayo 2 with a key unsaid is its vision-language model's class's: Super's (Qwen3-VL's text model) a rotary base of 500,000 and heads of 128;
/// Edge's (Cosmos3-Edge's) heads of 128, and hidden / heads where the key is null, as that class makes it.
#[test]
fn alpamayo_unsaid_keys_are_its_classes() {
    let c = release_config("Alpamayo2-Super");
    let base = config_with(&c, serde_json::json!({"rope_theta": null}));
    assert_eq!(described_text(&base), described_text(&config_with(&c, serde_json::json!({"rope_theta": 500_000.0}))));
    assert_ne!(described_text(&base), described_text(&config_with(&c, serde_json::json!({"rope_theta": 10_000.0}))));
    // (heads of 128 whatever the width: a model 2,560 wide of 64 heads is not one of heads of 40; no tower, whose rows are the release's width)
    let blind = |c: &serde_json::Value| {
        let mut c = c.clone();
        c["vlm_config"].as_object_mut().unwrap().remove("vision_config");
        c
    };
    let b = blind(&c);
    let narrow = serde_json::json!({"hidden_size": 2560, "head_dim": null});
    assert_eq!(described_text(&config_with(&b, narrow.clone())), described_text(&config_with(&b, serde_json::json!({"hidden_size": 2560, "head_dim": 128}))));
    let e = blind(&release_config("Alpamayo2-Edge"));
    let unsaid = config_with(&e, serde_json::json!({"hidden_size": 1024, "head_dim": null}));
    assert_eq!(described_text(&unsaid), described_text(&config_with(&e, serde_json::json!({"hidden_size": 1024, "head_dim": 128}))));
    let mut null = config_with(&e, serde_json::json!({"hidden_size": 2048}));
    text_keys(&mut null).insert("head_dim".into(), serde_json::Value::Null);
    assert_eq!(described_text(&null), described_text(&e));
}

/// dots3.note: what transformers' class decides for a config that no release writes is refused in words, not guessed: `use_dsa` false beside layers
/// the config names indexed, one rotary for every layer type (`rope_parameters` not keyed by type, a `rope_scaling`), two keys of the shared experts'
/// width that disagree. The two keys agreeing, or either alone, are that width.
#[test]
fn dots_refuses_what_its_class_alone_decides() {
    let c = release_config("dots3-note-prev");
    let layers = c["num_hidden_layers"].as_u64().unwrap() as usize;
    let mut types = vec!["sliding_attention"; layers];
    types[0] = "indexed_attention";
    refused_in(
        &config_with(&c, serde_json::json!({"use_dsa": false, "layer_types": types})),
        "use_dsa = false beside layer_types that name indexed_attention layers",
    );
    refused_in(
        &config_with(&c, serde_json::json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}})),
        "rope_parameters not keyed by layer type",
    );
    refused_in(
        &config_with(&c, serde_json::json!({"rope_scaling": {"rope_type": "default", "rope_theta": 1e6}})),
        "a rope_scaling, which transformers' class gives every layer type",
    );
    let both = |a: u64, b: u64| config_with(&c, serde_json::json!({"shared_experts_intermediate_size": a, "moe_shared_expert_intermediate_size": b}));
    refused_in(&both(1024, 2048), "shared_experts_intermediate_size = 1024 beside moe_shared_expert_intermediate_size = 2048");
    let one = config_with(&c, serde_json::json!({"shared_experts_intermediate_size": 1024, "moe_shared_expert_intermediate_size": null}));
    let other = config_with(&c, serde_json::json!({"shared_experts_intermediate_size": null, "moe_shared_expert_intermediate_size": 1024}));
    assert_eq!(described_text(&both(1024, 1024)), described_text(&one));
    assert_eq!(described_text(&one), described_text(&other));
}

/// Ricursive: the width, the depth, the heads and the MLP's width must be said (the readers' classes default them differently), and a window of 0
/// is refused (one reader refuses it, another passes it on).
#[test]
fn ricursive_requires_what_its_readers_default_differently() {
    let c = release_config("Ripple-65B-Preview");
    for key in ["hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size"] {
        let mut keys = serde_json::Map::new();
        keys.insert(key.into(), serde_json::Value::Null);
        refused_in(&config_with(&c, serde_json::Value::Object(keys)), &format!("no {key}"));
    }
    refused_in(&config_with(&c, serde_json::json!({"sliding_window": 0})), "sliding_window = 0");
}

/// Nanbeige: the loops and the rotary's base must be said, and a bias on the attention is refused: the family's readers differ on each.
#[test]
fn nanbeige_requires_what_its_readers_default_differently() {
    let c = release_config("Nanbeige4.2-3B");
    refused_in(&config_with(&c, serde_json::json!({"num_loops": null})), "no num_loops");
    refused_in(&config_with(&c, serde_json::json!({"rope_theta": null})), "no rope_theta, where the family's readers take a base of 50,000 and of 10,000");
    refused_in(&config_with(&c, serde_json::json!({"attention_bias": true})), "attention_bias = true");
}

/// Nanbeige4.3 as released on 2026-12-08 (its recorded headers): the 4.2 layout at a rotary base of 120,000,000, its config writing training's dropout
/// (`embd_pdrop`, `resid_pdrop`), which no reader takes; every tensor read once. Its FP8 release is the same model with each product FP8 E4M3 in blocks
/// of 128, its scales beside it, the embedding and the head bf16 as its config leaves them. The forms its INT8 and INT4 releases are stored in, and its
/// DFlash drafter, are refused by name.
#[test]
fn nanbeige43_releases_describe() {
    use super::kinds::{Between, Body, Looped, Mixer, Rope};
    for (name, tensors, scales) in [("Nanbeige4.3-3B", 201, 0), ("Nanbeige4.3-3B-FP8", 355, 154)] {
        let (h, c) = (fixture(&format!("headers/{name}.json")), release_config(name));
        let d = describe(&c).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.desc.blocks.len(), d.looped, d.named_layers(44)), (44, Some(Looped::whole(44, 2, Between::FinalNorm)), 22), "{name}");
        let Body::Mixer(Mixer::Attention(a)) = &d.desc.blocks[0].body else { panic!("{name}") };
        assert_eq!((a.heads, a.kv_heads, a.head_dim, a.rope.clone()), (48, 8, 128, Some(Rope::plain(120_000_000.0, 128))), "{name}");
        let have = header_names(&h);
        d.check(&have, true).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        assert_eq!((d.names().len(), have.len(), d.scales.len()), (tensors, tensors, scales), "{name}");
        // (the same model either way: the FP8 release's description is the bf16 one's, its stored formats aside)
        assert_eq!(d.desc, describe(&release_config("Nanbeige4.3-3B")).unwrap().desc, "{name}");
    }
    let fp8 = describe(&release_config("Nanbeige4.3-3B-FP8")).unwrap();
    assert_eq!(fp8.fp8_block, Some(128));
    assert_eq!(fp8.scales.get("model.layers.21.mlp.down_proj.weight").map(String::as_str), Some("model.layers.21.mlp.down_proj.weight_scale_inv"));
    assert!(!fp8.scales.contains_key("lm_head.weight") && !fp8.scales.contains_key("model.embed_tokens.weight"));
    // (dropout: set aside where it is a probability, refused in another form)
    let c = release_config("Nanbeige4.3-3B");
    assert_eq!(described_text(&config_with(&c, serde_json::json!({"embd_pdrop": 0.1, "resid_pdrop": null}))), described_text(&c));
    refused_in(&config_with(&c, serde_json::json!({"resid_pdrop": 1.5})), "resid_pdrop = 1.5, where a dropout is a probability from 0 to 1");
    refused_in(&config_with(&c, serde_json::json!({"embd_pdrop": "0"})), "embd_pdrop is not a number");
    // (the INT8 and INT4 releases' forms, each by its name)
    let int8 = serde_json::json!({"quantization_config": {"quant_method": "w8a8_int8", "is_dynamic": true, "ignore": ["lm_head"]}});
    refused_in(&config_with(&c, int8), "quantization_config w8a8_int8 (int8 weights with a scale a row, int8 activations a token)");
    let int4 = serde_json::json!({"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized"}});
    refused_in(&config_with(&c, int4), "quantization_config compressed-tensors (pack-quantized)");
    // (its DFlash drafter, a `qwen3` config of the keys that say what it is, small: by name, in the words `glyd run` and `glyd fit` give it too)
    let drafter = serde_json::json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "vocab_size": 61, "block_size": 8, "draft_vocab_size": 61,
        "num_target_layers": 4, "layer_types": ["full_attention", "full_attention"],
        "dflash_config": {"attention_mode": "gqa", "mask_token_id": 60, "target_layer_ids": [1, 2]},
    });
    for class in super::drafter::CLASSES {
        let one = config_with(&drafter, serde_json::json!({"architectures": [class]}));
        let said = super::describe::block_drafter_alone("qwen3", class);
        assert!(said.contains(class), "{said}");
        assert_eq!(describe(&one).unwrap_err().msg, said);
        assert_eq!(crate::cli::supported("Nanbeige4.3-3B-Dflash2", &one.to_string()).map(|_| ()).unwrap_err().what, format!("Nanbeige4.3-3B-Dflash2: {said}"));
    }
}

/// Nanbeige4.2's first-party FP8 release (Nanbeige4.2-3B-FP8 at e0c88bc0): its config is the bf16 release's and the 4.2 class's every part, each off
/// (n-gram embeddings, hyper-connections, depth attention, the queries' and keys' norms), which no reference engine reads. Read off, they leave the 4.2
/// release's model; each turned on is refused by name, and a part's setting in another form than one value. Its stored form, FP8 with a scale a channel
/// under compressed-tensors, is refused by name.
#[test]
fn nanbeige42_fp8_reads_its_parts_switched_off() {
    // (the keys the FP8 release's config writes besides the bf16 release's, each as written: nulls held, not taken out)
    let written = serde_json::json!({"depth_attention_recent_window": 0, "depth_attention_static_anchor_once": true, "depth_attention_stride": null,
        "emb_neighbor_num": null, "emb_split_num": null, "emb_tp_num": null, "enable_depth_attention": false, "enable_double_loop_split": false,
        "enable_h_res_identity": false, "enable_hyper_connection": false, "enable_mhc": false, "insert_ngram_layer_idx": [], "loop_middle_layers": null,
        "loop_share_kv": false, "mhc_diff_for_loop": false, "mhc_double_stream_position_for_loop": null, "mhc_identity_nohresparam": false,
        "mhc_init_gating_factor": 0.01, "mhc_sinkhorn_iterations": 20, "mlp_bias": false, "ngram_compressed_tokenizer": false,
        "ngram_embedding_hidden_size": null, "ngram_fused_mode": "average", "ngram_insert_all_layers": false, "ngram_layer_downproject_size": null,
        "ngram_mod_force_prime": false, "ngram_vocab_size_ratio": null, "num_residual_streams": 4, "qk_layernorm": false, "skip_ngram_for_input": false,
        "dtype": "bfloat16"});
    let bf16 = release_config("Nanbeige4.2-3B");
    let mut plain = bf16.clone();
    plain.as_object_mut().unwrap().extend(written.as_object().unwrap().clone());
    assert_eq!(described_text(&plain), described_text(&bf16));
    let quant = serde_json::json!({"quantization_config": {"quant_method": "compressed-tensors", "format": "float-quantized"}});
    refused_in(&config_with(&plain, quant), "quantization_config compressed-tensors (float-quantized)");
    let on = [
        ("emb_neighbor_num", serde_json::json!(3), "n-gram embeddings beside the token embedding"),
        ("emb_split_num", serde_json::json!(2), "n-gram embeddings"),
        ("ngram_vocab_size_ratio", serde_json::json!(4), "n-gram embeddings"),
        ("insert_ngram_layer_idx", serde_json::json!([0, 3]), "the n-gram embeddings' fusion into the layers"),
        ("ngram_insert_all_layers", serde_json::json!(true), "the n-gram embeddings' fusion"),
        ("enable_hyper_connection", serde_json::json!(true), "hyper-connections"),
        ("enable_mhc", serde_json::json!(true), "hyper-connections"),
        ("enable_h_res_identity", serde_json::json!(true), "hyper-connections"),
        ("mhc_identity_nohresparam", serde_json::json!(true), "hyper-connections"),
        ("mhc_diff_for_loop", serde_json::json!(true), "hyper-connections"),
        ("mhc_double_stream_position_for_loop", serde_json::json!("mid"), "hyper-connections"),
        ("qk_layernorm", serde_json::json!(true), "an RMS norm a head on the queries and the keys"),
        ("loop_middle_layers", serde_json::json!(11), "the middle run of the double-loop split"),
    ];
    assert_eq!(on.len(), super::describe::NANBEIGE_OFF.len());
    for (key, v, part) in on {
        let mut keys = serde_json::Map::new();
        keys.insert(key.into(), v.clone());
        refused_in(&config_with(&plain, serde_json::Value::Object(keys)), &format!("{key} = {v}: {part}"));
    }
    refused_in(&config_with(&plain, serde_json::json!({"num_residual_streams": [4]})), "num_residual_streams = [4], where a setting of hyper-connections");
    refused_in(&config_with(&plain, serde_json::json!({"depth_attention_stride": {"a": 1}})), "a setting of depth attention");
    // (a part's settings are set aside whatever one value they hold)
    let set = config_with(&plain, serde_json::json!({"num_residual_streams": 8, "ngram_fused_mode": "concat", "depth_attention_stride": 4}));
    assert_eq!(described_text(&set), described_text(&plain));
}

/// Inkling: a config that gives `dense_intermediate_size` and no `intermediate_size` has experts of the class's own `intermediate_size`, 24,576, as
/// transformers' class makes them.
#[test]
fn inklings_experts_width_unsaid_is_its_classs() {
    let c = release_config("Inkling-Small");
    assert!(text_keys(&mut c.clone()).contains_key("dense_intermediate_size"));
    let unsaid = config_with(&c, serde_json::json!({"intermediate_size": null}));
    assert_eq!(described_text(&unsaid), described_text(&config_with(&c, serde_json::json!({"intermediate_size": 24_576}))));
}

/// A key a config leaves out is read as the family's own config class reads it where the reference engines run that default, and is refused in words
/// where they differ or have none: never a default of the engine's own. Each is held on a released config, or a small one, with the key removed.
mod absent_keys {
    use super::super::describe::describe;
    use super::super::kinds::*;
    use super::fixture;
    use serde_json::{json, Value};

    /// `c`'s text config (the whole of a config with none).
    fn text(c: &mut Value) -> &mut serde_json::Map<String, Value> {
        if c.get("text_config").is_some() {
            c["text_config"].as_object_mut().unwrap()
        } else {
            c.as_object_mut().unwrap()
        }
    }

    fn without(mut c: Value, keys: &[&str]) -> Value {
        for k in keys {
            text(&mut c).remove(*k);
        }
        c
    }

    fn with(mut c: Value, key: &str, v: Value) -> Value {
        text(&mut c).insert(key.to_string(), v);
        c
    }

    fn refused(c: &Value, what: &str) {
        let e = describe(c).err().unwrap_or_else(|| panic!("not refused: {what}")).msg;
        assert!(e.contains(what), "{e}");
    }

    /// The routers' scales and the experts' clamps of a description, a block of experts each.
    fn experts(c: &Value) -> Vec<(f32, Option<Clamp>)> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some((m.router.scale, m.expert.clamp)) } else { None }).collect()
    }

    /// The layers' attentions of a description.
    fn attentions(c: &Value) -> Vec<Attn> {
        let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
        d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some(a.clone()) } else { None }).collect()
    }

    /// GLM-5.3-Flash: `routed_scaling_factor` 2.5 and `swiglu_limit` 10 (`Glm5NextTextConfig`'s), and with no `layer_types` and no
    /// `linear_attn_config` the delta attention on every layer but each fourth.
    #[test]
    fn glm53_flash() {
        let c = fixture("glm5_next_config.json");
        let was = experts(&c);
        assert!(!was.is_empty() && was.iter().all(|(s, l)| *s == 2.5 && matches!(l, Some(Clamp::Gate(x)) if *x == 10.0)));
        let now = experts(&without(c.clone(), &["routed_scaling_factor", "swiglu_limit"]));
        assert!(now.len() == was.len() && now.iter().all(|(s, l)| *s == 2.5 && matches!(l, Some(Clamp::Gate(x)) if *x == 10.0)));
        let kinds = |c: &Value| -> Vec<bool> {
            let d = describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
            d.desc.blocks.iter().filter_map(|b| if let Body::Mixer(m) = &b.body { Some(matches!(m, Mixer::Linear(_))) } else { None }).collect()
        };
        // (the release's own schedule is the class's: its `layer_types` and its `linear_attn_config` say what the absent keys read as)
        let released = kinds(&c);
        assert_eq!(released, (0..released.len()).map(|l| l % 4 != 3).collect::<Vec<_>>());
        // (neither schedule: transformers' flat keys for the delta attention's sizes, no `layer_types`, no `linear_attn_config`)
        let block = c["text_config"]["linear_attn_config"].clone();
        let mut bare = without(c.clone(), &["layer_types", "linear_attn_config"]);
        for (flat, key) in [("linear_num_heads", "num_heads"), ("linear_head_dim", "head_dim"), ("linear_conv_kernel_dim", "short_conv_kernel_size")] {
            bare = with(bare, flat, block[key].clone());
        }
        assert_eq!(kinds(&bare), released);
        // (the release's block with its lists of layers gone: the same)
        let mut listless = without(c, &["layer_types"]);
        let lac = text(&mut listless).get_mut("linear_attn_config").and_then(Value::as_object_mut).unwrap();
        lac.remove("kda_layers");
        lac.remove("full_attn_layers");
        assert_eq!(kinds(&listless), released);
    }

    /// GLM-5 and GLM-5.3 (`glm_moe_dsa`): `routed_scaling_factor` 2.5 (`GlmMoeDsaConfig`'s); the class has no clamp.
    #[test]
    fn glm5() {
        let c = fixture("glm_moe_dsa_config.json");
        let now = experts(&without(c.clone(), &["routed_scaling_factor"]));
        assert!(!now.is_empty() && now.iter().all(|(s, l)| *s == 2.5 && l.is_none()));
        assert!(experts(&with(c, "routed_scaling_factor", json!(1.0))).iter().all(|(s, _)| *s == 1.0));
    }

    /// DeepSeek-V4.1 has no config class in transformers and its readers no shared default: a config without the router's scale or the clamp is refused.
    #[test]
    fn deepseek_v41() {
        let c = fixture("deepseek_v41_config.json");
        assert!(!experts(&c).is_empty());
        refused(&without(c.clone(), &["routed_scaling_factor"]), "no routed_scaling_factor");
        refused(&without(c, &["swiglu_limit"]), "no swiglu_limit");
    }

    fn dense(mt: &str) -> Value {
        json!({"model_type": mt, "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 64, "num_key_value_heads": 16, "head_dim": 4,
            "intermediate_size": 96, "vocab_size": 61, "max_position_embeddings": 4096, "sliding_window": null})
    }

    /// The dense reading's heads: an absent `num_key_value_heads` is 32 in Qwen2's and Qwen3's classes and 8 in Mistral's, a null one and Llama's the
    /// heads' count; an absent `head_dim` is 128 in Qwen3's class and hidden / heads in the others.
    #[test]
    fn dense_heads() {
        let heads = |c: &Value| attentions(c).iter().map(|a| (a.kv_heads, a.head_dim)).collect::<Vec<_>>();
        for (mt, kv) in [("qwen3", 32), ("qwen2", 32), ("mistral", 8), ("llama", 64)] {
            assert_eq!(heads(&dense(mt)), [(16, 4); 2], "{mt}");
            assert_eq!(heads(&without(dense(mt), &["num_key_value_heads"])), [(kv, 4); 2], "{mt}");
            assert_eq!(heads(&with(dense(mt), "num_key_value_heads", Value::Null)), [(64, 4); 2], "{mt}");
            let hd = if mt == "qwen3" { 128 } else { 2 };
            assert_eq!(heads(&without(dense(mt), &["head_dim"])), [(16, hd); 2], "{mt}");
        }
    }

    /// A release in a dense type's layout whose class is its own code's and by its name reads both ways or ranks in a way of its own is refused by that name, as
    /// no key of its config says it. Read as the type: any other class of a release's own code (a cut model, a quantized one, a draft model), the type's own
    /// class where the release brings code for it, and such a name that no `auto_map` maps to.
    #[test]
    fn a_dense_release_of_a_class_of_its_own() {
        let of = |mt: &str, class: &str, own: &str| {
            let map = json!({"AutoModel": format!("modeling_own.{own}"), "AutoConfig": "configuration_own.OwnConfig"});
            with(with(dense(mt), "architectures", json!([class])), "auto_map", map)
        };
        for (mt, class) in [
            ("mistral", "MistralBiModel"),
            ("mistral", "MistralBiForMNTP"),
            ("qwen2", "Qwen2BiForSequenceClassification"),
            ("qwen3", "Qwen3BidirectionalModel"),
            ("llama", "BidirLlamaModel"),
            ("llama", "OwnDiffusionForMaskedLM"),
            ("qwen3", "JinaForRanking"),
        ] {
            refused(&of(mt, class, class), &format!("the release's class is {class}, code of its own"));
        }
        for (mt, class) in [
            ("mistral", "MistralModel"),
            ("qwen2", "AWQCompatibleQwen2ForCausalLM"),
            ("qwen3", "BilgeFP8ForCausalLM"),
            ("qwen3", "OwnDraftModel"),
            ("llama", "PrunedLlamaForCausalLM"),
        ] {
            assert_eq!(attentions(&of(mt, class, class)).len(), 2, "{class}");
        }
        assert_eq!(attentions(&of("mistral", "MistralBiModel", "AnotherModel")).len(), 2);
        assert_eq!(attentions(&with(dense("mistral"), "architectures", json!(["MistralBiModel"]))).len(), 2);
    }

    /// The dense reading's windows. Qwen: none where `use_sliding_window` is false, whatever `layer_types` says; with it, the layers from
    /// `max_window_layers` (or the sliding ones of `layer_types`), and a config that leaves `sliding_window` or the layers out is refused. Mistral: a
    /// number is every layer's window, null none, and an absent key is refused (its class reads 4096, other readers none).
    #[test]
    fn dense_windows() {
        let windows = |c: &Value| attentions(c).iter().map(|a| a.window).collect::<Vec<_>>();
        let sliding = json!(["sliding_attention", "sliding_attention"]);
        for mt in ["qwen2", "qwen3"] {
            let c = with(dense(mt), "sliding_window", json!(32));
            assert_eq!(windows(&with(c.clone(), "layer_types", sliding.clone())), [None, None], "{mt}");
            assert_eq!(windows(&with(with(c.clone(), "layer_types", sliding.clone()), "use_sliding_window", json!(false))), [None, None], "{mt}");
            let on = with(c, "use_sliding_window", json!(true));
            assert_eq!(windows(&with(on.clone(), "max_window_layers", json!(1))), [None, Some(32)], "{mt}");
            assert_eq!(windows(&with(on.clone(), "layer_types", sliding.clone())), [Some(32), Some(32)], "{mt}");
            refused(&on, "no max_window_layers");
            refused(&without(with(on.clone(), "max_window_layers", json!(1)), &["sliding_window"]), "no sliding_window");
            assert_eq!(windows(&with(with(on, "max_window_layers", json!(1)), "sliding_window", Value::Null)), [None, None], "{mt}");
        }
        assert_eq!(windows(&dense("mistral")), [None, None]);
        assert_eq!(windows(&with(dense("mistral"), "sliding_window", json!(32))), [Some(32), Some(32)]);
        refused(&without(dense("mistral"), &["sliding_window"]), "no sliding_window");
        // (Llama's class has no window key: none is no window)
        assert_eq!(windows(&without(dense("llama"), &["sliding_window"])), [None, None]);
    }

    /// Granite Swash: an absent `num_key_value_heads` is 4 in the dense class (`GraniteSWAConfig`) and the heads' count in the experts' class; a null
    /// one the heads' count in both.
    #[test]
    fn granite_swash() {
        let kv = |c: &Value| attentions(c).iter().map(|a| a.kv_heads).collect::<Vec<_>>();
        let c = super::granite_tiny(json!({"num_attention_heads": 8}));
        assert_eq!(kv(&c), [2, 2]);
        assert_eq!(kv(&without(c.clone(), &["num_key_value_heads"])), [4, 4]);
        assert_eq!(kv(&with(c, "num_key_value_heads", Value::Null)), [8, 8]);
    }

    /// Mellum's and Aion's reading: an absent `num_key_value_heads` is the class's count; a null one is refused.
    #[test]
    fn layer_typed() {
        let c = super::mellum_tiny(json!({}));
        assert!(describe(&c).is_ok());
        refused(&with(c, "num_key_value_heads", Value::Null), "num_key_value_heads is null");
    }

    /// Nemotron-H: an absent `head_dim` is the class's 128, not hidden / heads; the norms' eps is `layer_norm_epsilon`'s, 1e-5 where it is absent,
    /// and another number under `norm_eps` alone is refused.
    #[test]
    fn nemotron_h() {
        let c = fixture("nemotron_h_config.json");
        let heads = |c: &Value| attentions(c).iter().map(|a| a.head_dim).collect::<Vec<_>>();
        let was = heads(&c);
        assert!(!was.is_empty());
        let halved = with(without(c.clone(), &["head_dim"]), "num_attention_heads", json!(text(&mut c.clone())["num_attention_heads"].as_u64().unwrap() * 2));
        assert!(heads(&halved).iter().all(|&h| h == 128));
        let only = with(without(c.clone(), &["layer_norm_epsilon"]), "norm_eps", json!(1e-6));
        refused(&only, "with no layer_norm_epsilon");
        assert!(describe(&with(without(c, &["layer_norm_epsilon"]), "norm_eps", json!(1e-5))).is_ok());
    }
}

/// What a description would drop without a word is named or refused. `attention_bias` true in Llama's, Mistral's and Qwen3's classes puts a bias on
/// the attention's output product as well as on q, k and v: the description names it (the role `o_bias`, which the CPU reference adds to the product
/// as it does any product's bias), at the width of the model, so a checkpoint's is read; Qwen2's own form has none on o. And DeepSeek-V4.1's Engram
/// tables in a format other than the release's FP8 (MXFP4 rows, which another reader takes), or under a key of the quantization block that is not
/// read, are refused by name.
#[test]
fn what_would_be_dropped_unread_is_named_or_refused() {
    use super::kinds::*;
    let dense = |mt: &str, keys: serde_json::Value| {
        let mut c = serde_json::json!({"model_type": mt, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "intermediate_size": 96, "vocab_size": 61, "max_position_embeddings": 4096, "sliding_window": null});
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        describe(&c).unwrap_or_else(|e| panic!("{mt}: {}", e.msg))
    };
    let biases = |d: &super::describe::Described| -> Vec<String> {
        d.names().into_iter().filter(|n| n.contains("layers.1.self_attn.") && n.ends_with(".bias")).map(|n| n.rsplit('.').nth(1).unwrap().to_string()).collect()
    };
    for mt in ["llama", "mistral", "qwen3"] {
        assert!(biases(&dense(mt, serde_json::json!({}))).is_empty(), "{mt}");
        assert!(biases(&dense(mt, serde_json::json!({"attention_bias": false}))).is_empty(), "{mt}");
        let d = dense(mt, serde_json::json!({"attention_bias": true}));
        assert_eq!(biases(&d), ["k_proj", "o_proj", "q_proj", "v_proj"], "{mt}");
        let o = d.names().into_iter().find(|n| n.ends_with("layers.0.self_attn.o_proj.bias")).unwrap();
        assert_eq!(d.shapes.get(&o), Some(&vec![64]), "{mt}");
        assert!(d.desc.blocks.iter().all(|b| !matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if !a.bias)), "{mt}");
    }
    assert_eq!(biases(&dense("qwen2", serde_json::json!({}))), ["k_proj", "q_proj", "v_proj"]);

    let v41 = |keys: serde_json::Value| {
        let mut c = fixture("deepseek_v41_config.json");
        let q = if c.get("quantization_config").is_some() { &mut c["quantization_config"] } else { &mut c["text_config"]["quantization_config"] };
        q.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        describe(&c)
    };
    let layers = fixture("deepseek_v41_config.json")["text_config"]["engram_layer_ids"].clone();
    assert!(layers.is_array());
    assert!(v41(serde_json::json!({})).is_ok());
    let said =
        serde_json::json!({"engram_embed_quant": "fp8", "engram_embed_block_size": 32, "engram_embed_scale_dtype": "ue8m0", "engram_embed_layers": layers});
    v41(said).unwrap_or_else(|e| panic!("{}", e.msg));
    for (keys, what) in [
        (serde_json::json!({"engram_embed_quant": "mxfp4"}), "engram_embed_quant \"mxfp4\""),
        (serde_json::json!({"engram_embed_block_size": 16}), "engram_embed_block_size 16"),
        (serde_json::json!({"engram_embed_scale_dtype": "float32"}), "engram_embed_scale_dtype"),
        (serde_json::json!({"engram_embed_layers": [0]}), "engram_embed_layers"),
        (serde_json::json!({"engram_embed_rows": 4}), "engram_embed_rows is not a key"),
    ] {
        let e = v41(keys).err().unwrap_or_else(|| panic!("not refused: {what}")).msg;
        assert!(e.contains(what), "{e}");
    }
}

/// Hunyuan's two releases with `swiglu_limit` removed from their configs: the routed experts are clamped at 10, the default of every reader's config
/// class, as the released configs say; they ran with no clamp. A limit of 0 is still none.
#[test]
fn hunyuans_absent_swiglu_limit_is_the_readers_ten() {
    use super::kinds::*;
    for f in ["headers/Hy4-flash.json", "headers/Hy4-preview.json"] {
        let h = fixture(f);
        let c: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let clamps = |c: &serde_json::Value| -> Vec<Option<Clamp>> {
            let d = describe(c).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            d.desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.expert.clamp) } else { None }).collect()
        };
        let edited = |v: Option<serde_json::Value>| {
            let mut c = c.clone();
            let t = if c.get("text_config").is_some() { c["text_config"].as_object_mut().unwrap() } else { c.as_object_mut().unwrap() };
            assert!(t.remove("swiglu_limit").is_some(), "{f}: the release says the key");
            if let Some(v) = v {
                t.insert("swiglu_limit".into(), v);
            }
            c
        };
        let was = clamps(&c);
        assert!(!was.is_empty() && was.iter().all(|l| l.is_some()), "{f}");
        assert!(clamps(&edited(None)) == was, "{f}");
        assert!(clamps(&edited(Some(0.0.into()))).iter().all(|l| l.is_none()), "{f}");
    }
}

/// Ling's released config describes; the two keys of the quantization block that another reader takes for other releases of the family (MXFP4
/// routed experts, FP8 scales stored as a byte's power of two) are refused by name: they were not read, and such a release would have been described
/// as the FP8 of this one.
#[test]
fn lings_other_stored_forms_are_refused_by_name() {
    let h = fixture("headers/Ling-3.2-air.json");
    let c: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let with = |key: &str, v: serde_json::Value| {
        let mut c = c.clone();
        let q = if c.get("quantization_config").is_some() { &mut c["quantization_config"] } else { &mut c["text_config"]["quantization_config"] };
        q.as_object_mut().unwrap().insert(key.into(), v);
        describe(&c)
    };
    assert!(with("routed_experts_quant_method", "mxfp4".into()).err().unwrap().msg.contains("routed_experts_quant_method \"mxfp4\""));
    assert!(with("scale_fmt", "ue8m0".into()).err().unwrap().msg.contains("scale_fmt \"ue8m0\""));
    assert!(with("routed_experts_quant_method", serde_json::Value::Null).is_ok() && with("scale_fmt", serde_json::Value::Null).is_ok());
}

/// MiniMax M3's FP8 scales under either name: `X.weight_scale_inv` as released, or `X.weight_scale` as a newer export of the same format names the
/// same tensor (a byte's power of two a run of 32, what a code is multiplied by under both names). A description held to a checkpoint's index reads
/// the name the checkpoint holds, every FP8 product's; the routed experts' NVFP4 scales, which are `weight_scale` in both, are as they were.
#[test]
fn minimax_fp8_scales_are_read_under_either_name() {
    let h = fixture("headers/MiniMax-M3.1-Flash.json");
    let cfg: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let have = header_names(&h);
    let released = super::describe::describe_held(&cfg, &have).unwrap_or_else(|e| panic!("{}", e.msg));
    let fp8: Vec<&String> = released.scales.values().filter(|n| n.ends_with(".weight_scale_inv")).collect();
    assert!(!fp8.is_empty() && fp8.iter().all(|n| have.contains(*n)));
    assert_eq!(describe(&cfg).unwrap().scales, released.scales, "the config alone names the released form");
    // (the newer export: each FP8 scale renamed)
    let newer: BTreeSet<String> = have.iter().map(|n| n.strip_suffix(".weight_scale_inv").map_or(n.clone(), |x| format!("{x}.weight_scale"))).collect();
    let d = super::describe::describe_held(&cfg, &newer).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(!d.scales.values().any(|n| n.ends_with("_scale_inv")));
    assert!(d.scales.values().all(|n| newer.contains(n)), "every scale named is in the checkpoint");
    let renamed = |m: &std::collections::BTreeMap<String, String>| -> std::collections::BTreeMap<String, String> {
        m.iter().map(|(k, v)| (k.clone(), v.strip_suffix(".weight_scale_inv").map_or(v.clone(), |x| format!("{x}.weight_scale")))).collect()
    };
    assert_eq!(d.scales, renamed(&released.scales));
    released.check(&have, false).unwrap_or_else(|e| panic!("{}", e.msg));
    d.check(&newer, false).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.check(&newer, true).is_ok(), released.check(&have, true).is_ok());
}

/// Four families' keys that were given a default no reader of the family agrees on, or read where a reader stops: each is refused in words on the
/// release's config with the key removed (or nulled), and the release's own config describes.
#[test]
fn a_key_no_reader_defaults_alike_is_refused_where_it_is_left_out() {
    let config = |f: &str| -> serde_json::Value { serde_json::from_str(fixture(f)["config"].as_str().unwrap()).unwrap() };
    let refused = |c: &serde_json::Value, what: &str| {
        let e = describe(c).err().unwrap_or_else(|| panic!("not refused: {what}")).msg;
        assert!(e.contains(what), "{e}");
    };
    // AliceAI: the head's width and the rotary's share of it
    let alice = config("headers/AliceAI-Foundation-80B-A3B-Base.json");
    describe(&alice).unwrap_or_else(|e| panic!("{}", e.msg));
    for (key, what) in [("head_dim", "no head_dim"), ("partial_rotary_factor", "no partial_rotary_factor")] {
        let mut c = alice.clone();
        c.as_object_mut().unwrap().remove(key).unwrap();
        refused(&c, what);
    }
    // ERNIE: the compressing layers' rotary base and the count of dense layers
    let ernie = config("headers/ERNIE-5.5-Flash-Preview-BF16.json");
    describe(&ernie).unwrap_or_else(|e| panic!("{}", e.msg));
    for key in ["compress_rope_theta", "first_k_dense_replace"] {
        let mut c = ernie.clone();
        c.as_object_mut().unwrap().remove(key).unwrap();
        refused(&c, &format!("no {key}"));
    }
    // Beam: a layer type left out of rope_parameters (null still says none: the release's full layers)
    let beam = config("headers/Beam-1.0-501B-A23B.json");
    describe(&beam).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(beam["rope_parameters"]["full_attention"].is_null());
    for ty in ["full_attention", "sliding_attention"] {
        let mut c = beam.clone();
        c["rope_parameters"].as_object_mut().unwrap().remove(ty).unwrap();
        refused(&c, &format!("rope_parameters has no {ty}"));
    }
    // Cohere: a null window (an absent one is the class's 4096)
    describe(&cohere2_moe_tiny(serde_json::json!({}))).unwrap_or_else(|e| panic!("{}", e.msg));
    refused(&cohere2_moe_tiny(serde_json::json!({"sliding_window": null})), "sliding_window is null");
    let mut absent = cohere2_moe_tiny(serde_json::json!({}));
    absent.as_object_mut().unwrap().remove("sliding_window");
    let d = describe(&absent).unwrap_or_else(|e| panic!("{}", e.msg));
    let windows: BTreeSet<Option<usize>> = d
        .desc
        .blocks
        .iter()
        .filter_map(|b| if let super::kinds::Body::Mixer(super::kinds::Mixer::Attention(a)) = &b.body { Some(a.window) } else { None })
        .collect();
    assert!(windows.iter().flatten().all(|&w| w == 4097 || w == 4096), "{windows:?}");
}

/// Nemotron 3 Embed's config (`ministral3`, Ministral3Model, its released keys, 2 layers here): the plain dense kind read alone, its tensors at the base
/// model's names with no prefix, its head the embedding; the yarn rotary with `apply_yarn_scaling` and the queries' scale by position read; a Ministral 3
/// that writes text and a scale said twice apart are refused by name. Inside Mistral 3's vision-language wrapper (Nemotron 3.5 Rerank's), its text model is
/// read alone, the tower, the projector and the score head left by name.
#[test]
fn nemotron_3_embed_is_the_dense_kind_read_both_ways_and_alone() {
    let config = || {
        serde_json::json!({
            "architectures": ["Ministral3Model"], "attention_dropout": 0.0, "bos_token_id": 1, "dtype": "bfloat16", "eos_token_id": 2, "head_dim": 128,
            "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144, "is_causal": false,
            "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 16384}, "max_position_embeddings": 262144, "model_type": "ministral3",
            "nemo_version": "0.3.0rc0", "num_attention_heads": 24, "num_hidden_layers": 2, "num_key_value_heads": 8, "pad_token_id": 11, "pooling": "avg",
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"apply_yarn_scaling": false, "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0,
                "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384, "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn"},
            "rope_theta": 1000000.0, "sliding_window": null, "tie_word_embeddings": true, "transformers_version": "5.5.0", "use_cache": true, "vocab_size": 131072
        })
    };
    let c = config();
    assert_eq!(super::config::family_of(&c.to_string()), Some(crate::support::Family::Qwen3));
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let names = d.names();
    assert!(names.contains("embed_tokens.weight") && names.contains("norm.weight") && names.contains("layers.1.self_attn.q_proj.weight"), "{names:?}");
    assert!(d.head.is_none() && !names.iter().any(|n| n.starts_with("model.")), "{names:?}");
    let Some(super::kinds::Rope { scaling: super::kinds::RopeScaling::Yarn { factor, original_max, .. }, .. }) = &d.desc.rope else {
        panic!("{:?}", d.desc.rope)
    };
    assert_eq!((*factor, *original_max), (16.0, 16384));
    let refused = |c: serde_json::Value, said: &str| {
        let e = describe(&c).err().unwrap_or_else(|| panic!("{said}: described"));
        assert!(e.msg.contains(said), "{said}: {}", e.msg);
    };
    let writes_text = || {
        let mut c = config();
        c["is_causal"] = serde_json::json!(true);
        c
    };
    refused(writes_text(), "as a model that writes text is not read yet");
    let mut apart = config();
    apart["llama_4_scaling"]["beta"] = serde_json::json!(0.2);
    refused(apart, "llama_4_scaling");
    let mut mscale = config();
    mscale["rope_parameters"]["mscale"] = serde_json::json!(0.707);
    refused(mscale, "apply_yarn_scaling false");
    // (inside Mistral 3's vision-language wrapper, as Nemotron 3.5 Rerank is released: the text model alone under the wrapper's names, the tower, the
    // projector and the release's score head left by name; one that writes text refused there too, and another wrapper)
    let wrapped = |text: serde_json::Value| {
        serde_json::json!({"architectures": ["Mistral3ForSequenceClassification"], "model_type": "mistral3", "text_config": text, "vision_config": {},
            "is_causal": false, "tie_word_embeddings": true})
    };
    let d = describe(&wrapped(config())).unwrap_or_else(|e| panic!("{}", e.msg));
    let names = d.names();
    assert!(names.contains("model.language_model.embed_tokens.weight") && names.contains("model.language_model.layers.1.mlp.down_proj.weight"), "{names:?}");
    assert!(d.head.is_none() && names.iter().all(|n| n.starts_with("model.language_model.")), "{names:?}");
    for part in ["model.vision_tower.", "model.multi_modal_projector.", "language_model.score."] {
        assert!(d.unread.iter().any(|u| u == part), "{part}: {:?}", d.unread);
    }
    // (the wrapper's base model saved alone, as Nemotron 3.5 Embed is released: the text model under `language_model.`, the tower and projector with no
    // `model.` before them)
    let mut base = wrapped(config());
    base["architectures"] = serde_json::json!(["Mistral3Model"]);
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let names = d.names();
    assert!(names.contains("language_model.embed_tokens.weight") && names.contains("language_model.layers.1.mlp.down_proj.weight"), "{names:?}");
    assert!(d.head.is_none() && names.iter().all(|n| n.starts_with("language_model.")), "{names:?}");
    for part in ["vision_tower.", "multi_modal_projector."] {
        assert!(d.unread.iter().any(|u| u == part), "{part}: {:?}", d.unread);
    }
    refused(wrapped(writes_text()), "as a model that writes text is not read yet");
    let mut other = wrapped(config());
    other["model_type"] = serde_json::json!("pixtral_wrapper");
    refused(other, "other than Mistral 3's");
}

/// Muse Spark's vision tower (the release's recorded header): patches of 14 two frames deep, a frame's channels in turn, in blocks of 2 x 2; the patch
/// product with no bias and the table of 32 x 32 resampled, then `ln_pre`; 50 layers of 16 heads of 96 and 8,960 neurons, each fourth and the last over
/// the image and the rest over windows of 32 x 32 patches, the axial rotary at 10,000; the adapter (`ln_post`, blocks of 2 x 2 interleaved, 4,096
/// neurons, a GELU after each of its two products) and the projection into the text's 8,192; the image's tokens between the marks the tokenizer
/// names, at their places in the sequence. Its 809 tensors are the release's, by name and shape (the tower's six, 16 a layer, the adapter's two and
/// the projection), and the kernels take it. Refused in words: a table that is not square, a rotary that is not axial, a layer of
/// another type, merged rows other than the tower's width in blocks. A config with no vision_config is the text model alone, its tower left by name.
#[test]
fn muse_spark_describes_its_tower_of_windows() {
    use super::kinds::{Act, Adapter, ImagePositions, PatchEmbed, Patches, Splice, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/Muse-Spark-Open-816B-A42B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (
            1536,
            Patches { channels: 3, patch: 14, frames: 2, merge: 2, frame_major: true, channel_last: false },
            PatchEmbed::LinearTable { side: 32, eps: 1e-5 }
        )
    );
    let layer = |window| TowerLayer { mixer: TowerMixer::Windowed { heads: 16, act: Act::Gelu, theta: 10_000.0, window }, inter: 8960, eps: 1e-5 };
    let want: Vec<TowerLayer> = (0..50).map(|i| layer(if (i + 1) % 4 == 0 || i == 49 { 0 } else { 32 })).collect();
    assert_eq!(t.layers, want);
    assert_eq!(t.projector, TowerOut::Adapter(Adapter { norm_eps: 1e-5, hidden: 4096, act: Act::Gelu, out: 8192 }));
    assert_eq!(
        t.splice,
        Splice {
            image_token: 200_092,
            place: "<|patch|>",
            positions: ImagePositions::Sequence,
            marks: Some(["<|image_start|>", "<|image_end|>"]),
            after_norm: false
        }
    );
    assert!(t.tiles.is_none() && t.slices.is_none() && t.head_dim() == 96);
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    let own = [
        "patch_embedder.patch_embedding.weight",
        "patch_embedder.position_embedding_table.weight",
        "ln_pre.weight",
        "ln_pre.bias",
        "ln_post.weight",
        "ln_post.bias",
    ];
    let per = [
        "norm1.weight",
        "norm1.bias",
        "attn.q_proj.weight",
        "attn.q_proj.bias",
        "attn.k_proj.weight",
        "attn.k_proj.bias",
        "attn.v_proj.weight",
        "attn.v_proj.bias",
        "attn.proj.weight",
        "attn.proj.bias",
        "norm2.weight",
        "norm2.bias",
        "mlp.fc1.weight",
        "mlp.fc1.bias",
        "mlp.fc2.weight",
        "mlp.fc2.bias",
    ];
    let mut released: std::collections::BTreeSet<String> = own.iter().map(|n| format!("model.vision_tower.{n}")).collect();
    released.extend((0..50).flat_map(|l| per.iter().map(move |n| format!("model.vision_tower.layers.{l}.{n}"))));
    released.extend(["model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight", "model.vision_projection.weight"].map(String::from));
    let named: std::collections::BTreeSet<String> = roles
        .own
        .iter()
        .chain(roles.blocks.iter().flatten())
        .map(|(_, s)| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!((named.len(), &named), (809, &released));
    // (every tower tensor the description reads is the release's at its shape, as its header records them)
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let rows: Vec<_> = table.rows.iter().filter(|r| released.contains(&r.name)).collect();
    assert_eq!(rows.len(), 809);
    for r in rows {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!((d.shapes.get(&r.name), r.dtype.as_str()), (Some(&want), "BF16"), "{}", r.name);
    }
    for (name, shape) in [
        ("model.vision_tower.patch_embedder.patch_embedding.weight", vec![1536, 1176]),
        ("model.vision_tower.patch_embedder.position_embedding_table.weight", vec![1024, 1536]),
        ("model.vision_tower.layers.7.mlp.fc1.weight", vec![8960, 1536]),
        ("model.vision_adapter.fc1.weight", vec![4096, 6144]),
        ("model.vision_adapter.fc2.weight", vec![4096, 4096]),
        ("model.vision_projection.weight", vec![8192, 4096]),
    ] {
        assert_eq!(d.shapes.get(name), Some(&shape), "{name}");
    }
    // (the vision tower, its adapter and its projection are no longer left by name, nor the audio tower)
    assert!(d.unread.is_empty(), "{:?}", d.unread);
    let refused = |edit: &dyn Fn(&mut serde_json::Value), words: &str| {
        let mut c = base.clone();
        edit(&mut c);
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(&|c| c["vision_config"]["pos_emb_width"] = 16.into(), "a learned table of 32 x 16 rows");
    refused(&|c| c["vision_config"]["rope_parameters"]["rope_type"] = "yarn".into(), "rope_type \"yarn\"");
    refused(&|c| c["vision_config"]["layer_types"][3] = "sliding_attention".into(), "layer 3 is \"sliding_attention\"");
    refused(&|c| c["out_hidden_size"] = 4096.into(), "out_hidden_size 4096");
    let mut text_alone = base.clone();
    text_alone.as_object_mut().unwrap().remove("vision_config");
    let d = describe(&text_alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.tower.is_none() && d.unread.contains(&"model.vision_tower.".to_string()));
}

/// Muse Glimmer's vision tower (the release's recorded header) is Muse Spark's class: the same 50 layers of 16 heads of 96 over windows of 32 x 32
/// patches, every fourth and the last over the image, the learned table of 32 x 32 rows, the adapter of 4,096; its projection into the text's 6,656.
/// The release's config says the rotary's type `default`, which the class reads as its own `axial` (transformers' rope standardisation). Its 809
/// tensors are the release's, by name and shape, and the kernels take it; nothing is left by name. A config with no vision_config leaves the tower
/// by name, as before.
#[test]
fn muse_glimmer_describes_its_tower_of_windows() {
    use super::kinds::{Act, Adapter, ImagePositions, PatchEmbed, Patches, Splice, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/Muse-Glimmer-30B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    assert_eq!(base["vision_config"]["rope_parameters"]["rope_type"], "default");
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (
            1536,
            Patches { channels: 3, patch: 14, frames: 2, merge: 2, frame_major: true, channel_last: false },
            PatchEmbed::LinearTable { side: 32, eps: 1e-5 }
        )
    );
    let layer = |window| TowerLayer { mixer: TowerMixer::Windowed { heads: 16, act: Act::Gelu, theta: 10_000.0, window }, inter: 8960, eps: 1e-5 };
    let want: Vec<TowerLayer> = (0..50).map(|i| layer(if (i + 1) % 4 == 0 || i == 49 { 0 } else { 32 })).collect();
    assert_eq!(t.layers, want);
    assert_eq!(t.projector, TowerOut::Adapter(Adapter { norm_eps: 1e-5, hidden: 4096, act: Act::Gelu, out: 6656 }));
    assert_eq!(
        t.splice,
        Splice {
            image_token: 200_092,
            place: "<|patch|>",
            positions: ImagePositions::Sequence,
            marks: Some(["<|image_start|>", "<|image_end|>"]),
            after_norm: false
        }
    );
    assert!(t.tiles.is_none() && t.slices.is_none() && t.head_dim() == 96);
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    // (every tower tensor of the release is read, at its recorded shape)
    let roles = d.vision.as_ref().expect("its roles");
    let named: std::collections::BTreeSet<String> = roles
        .own
        .iter()
        .chain(roles.blocks.iter().flatten())
        .map(|(_, s)| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let released: std::collections::BTreeSet<String> = table
        .rows
        .iter()
        .filter(|r| ["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."].iter().any(|p| r.name.starts_with(p)))
        .map(|r| r.name.clone())
        .collect();
    assert_eq!((named.len(), &named), (809, &released));
    for r in table.rows.iter().filter(|r| released.contains(&r.name)) {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!((d.shapes.get(&r.name), r.dtype.as_str()), (Some(&want), "BF16"), "{}", r.name);
    }
    assert_eq!(d.shapes.get("model.vision_projection.weight"), Some(&vec![6656, 4096]));
    assert!(d.unread.is_empty(), "{:?}", d.unread);
    let mut odd = base.clone();
    odd["vision_config"]["rope_parameters"]["rope_type"] = "yarn".into();
    let e = describe(&odd).map(|_| ()).unwrap_err().msg;
    assert!(e.contains("rope_type \"yarn\""), "{e}");
    let mut text_alone = base.clone();
    text_alone.as_object_mut().unwrap().remove("vision_config");
    let d = describe(&text_alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.tower.is_none() && d.unread.contains(&"model.vision_tower.".to_string()));
}

/// The model of the config `cfg` with a key `key` in its vision part that no builder reads: its text model as `cfg`'s is, no tower, and the key as why it
/// reads no images (`Described::blind`).
fn text_alone_by(cfg: &serde_json::Value, key: &str) {
    let mut c = cfg.clone();
    c["vision_config"][key] = 1.into();
    let (seen, d) = (describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg)), describe(&c).unwrap_or_else(|e| panic!("{key}: {}", e.msg)));
    assert!(seen.blind.is_none() && d.blind.as_ref().is_some_and(|why| why.contains(key)), "{key}: {:?}", d.blind);
    assert!(d.vision.is_none() && d.tower.is_none(), "{key}: a tower");
    assert_eq!((&d.embed, format!("{:?}", d.blocks)), (&seen.embed, format!("{:?}", seen.blocks)), "{key}");
}

/// Muse Glimmer 1.5's config says two things of its vision part that Muse Glimmer's does not (`use_ij_pos_encoding`: which side of an image's grid goes with
/// which side of the learned table; `video_compression_ratio`): its text model is described as Muse Glimmer's is, tensor for tensor, and the model reads no
/// images, with both keys as why. A key of the text model or of the top level that no builder reads is refused as before, and so is a vision part refused
/// for anything but such a key.
#[test]
fn a_key_of_the_vision_part_nobody_knows_leaves_the_text_model() {
    let h = fixture("headers/Muse-Glimmer-30B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let seen = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(seen.blind.is_none() && seen.tower.is_some());
    let mut newer = base.clone();
    newer["vision_config"]["use_ij_pos_encoding"] = true.into();
    newer["vision_config"]["video_compression_ratio"] = 4.into();
    let d = describe(&newer).unwrap_or_else(|e| panic!("{}", e.msg));
    let why = d.blind.as_deref().expect("why it reads no images");
    assert!(why.contains("use_ij_pos_encoding and video_compression_ratio"), "{why}");
    assert!(d.tower.is_none() && d.vision.is_none() && d.audio.is_none() && d.unread.contains(&"model.vision_tower.".to_string()));
    assert_eq!((&d.embed, &d.final_norm, &d.head), (&seen.embed, &seen.final_norm, &seen.head));
    assert_eq!((format!("{:?}", d.blocks), format!("{:?}", d.desc)), (format!("{:?}", seen.blocks), format!("{:?}", seen.desc)));
    // (the release's own tensors hold the text model whole)
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let have: std::collections::BTreeSet<String> = table.rows.iter().map(|r| r.name.clone()).collect();
    super::describe::describe_held(&newer, &have).unwrap().check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
    let refused = |f: &dyn Fn(&mut serde_json::Value), words: &str| {
        let mut c = newer.clone();
        f(&mut c);
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(&|c| c["text_config"]["zz_text"] = 1.into(), "config key zz_text is not understood");
    refused(&|c| c["zz_top"] = 1.into(), "config key zz_top is not understood");
    refused(&|c| c["vision_config"]["rope_parameters"]["rope_type"] = "yarn".into(), "rope_type \"yarn\"");
}

/// Muse Spark's audio tower (the release's recorded header): four stages folding 16, 6, 5 and 4 rows (1,920 samples a token, 80 ms at 24,000 a second),
/// widths 256, 512, 1,024 and 2,048, two blocks each of a depthwise causal convolution of 7 taps and an MLP of four times the width with the GELU, the
/// projection into the text's 8,192; the clip's tokens between the tokenizer's marks. Its 72 tensors are the release's, by name and shape, and the
/// kernels take it. Refused in words: lists of other lengths than the stages', a projection that is not the text's width. A config with no audio_config
/// leaves the audio tower by name.
#[test]
fn muse_spark_describes_its_audio_tower() {
    use super::kinds::{Act, AudioDesc, AudioStage};
    let h = fixture("headers/Muse-Spark-Open-816B-A42B.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let (a, roles) = d.audio.as_ref().expect("its audio tower");
    let stage = |patch, width| AudioStage { patch, width, depth: 2, kernel: 7, inter: 4 * width };
    assert_eq!(
        *a,
        AudioDesc {
            stages: vec![stage(16, 256), stage(6, 512), stage(5, 1024), stage(4, 2048)],
            eps: 1e-6,
            act: Act::Gelu,
            out: 8192,
            rate: 24_000,
            audio_token: 200_038,
            place: "<|audio|>",
            marks: ["<|soft_audio_start|>", "<|soft_audio_end|>"],
        }
    );
    assert_eq!((a.samples_per_token(), a.tokens(24_000), a.tokens(1)), (1920, 13, 1));
    crate::audio::takes(a).unwrap_or_else(|e| panic!("{}", e.msg));
    for (stage, role, name) in [
        (None, "post_norm", "model.audio_tower.post_proj_norm.weight"),
        (Some(0), "patch", "model.audio_tower.layers.0.patch_embedder.proj.weight"),
        (Some(3), "b1.down_bias", "model.audio_tower.layers.3.conv_blocks.1.mlp.fc2.bias"),
    ] {
        assert_eq!(roles.tensor(stage, role).unwrap(), name, "{stage:?} {role}");
    }
    let named: std::collections::BTreeSet<String> = roles
        .own
        .iter()
        .chain(roles.blocks.iter().flatten())
        .map(|(_, s)| match s {
            super::describe::Source::Tensor(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let released: Vec<_> = table.rows.iter().filter(|r| r.name.starts_with("model.audio_tower.")).collect();
    assert_eq!((named.len(), released.len()), (72, 72));
    for r in released {
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert!(named.contains(&r.name), "{}", r.name);
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    let refused = |edit: &dyn Fn(&mut serde_json::Value), words: &str| {
        let mut c = base.clone();
        edit(&mut c);
        let e = describe(&c).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(words), "{words}: {e}");
    };
    refused(&|c| c["audio_config"]["depths"] = serde_json::json!([2, 2, 2]), "one of each a stage");
    refused(&|c| c["audio_config"]["out_hidden_size"] = 4096.into(), "out_hidden_size 4096");
    let mut alone = base.clone();
    alone.as_object_mut().unwrap().remove("audio_config");
    let d = describe(&alone).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(d.audio.is_none() && d.unread == vec!["model.audio_tower.".to_string()]);
}

/// EmbeddingGemma 2's released config (google/embeddinggemma-2's, its towers' keys cut): the text encoder, 24 layers of Gemma 4's kinds under
/// `language_model.` (the wrapper's base model saved alone), the sliding layers' window two-sided and one more than the release's inclusive radius, the
/// global layers' heads of 512 over one key-value head of their own products, the per-layer inputs projection-only under `ple.` and their branch under
/// `ple_block.`; the towers and the projection after the final norm left by name; the family a description's whole. Its shapes are the release's
/// (google/embeddinggemma-2's safetensors header, read 2026-12-17).
#[test]
fn embeddinggemma_2_is_gemma_4_read_both_ways() {
    use super::kinds::{Body, Mixer};
    let sw = |i: usize| if i % 6 == 5 { "full_attention" } else { "sliding_attention" };
    let types: Vec<&str> = (0..24).map(sw).collect();
    let full = serde_json::json!({"head_dim": 512, "num_key_value_heads": 1});
    let config = serde_json::json!({
        "architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2", "dtype": "bfloat16", "initializer_range": 0.02,
        "audio_token_id": 258881, "boa_token_id": 256000, "boi_token_id": 255999, "eoa_token_index": 258883, "eoi_token_id": 258882, "image_token_id": 258880,
        "text_config": {"attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 2, "dtype": "bfloat16", "embedding_dim": 768, "eos_token_id": 1,
            "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 512, "hidden_size_per_layer_input": 512, "initializer_range": 0.02,
            "intermediate_size": 2048, "layer_types": types, "max_position_embeddings": 262144, "model_type": "embedding_gemma2_text",
            "num_attention_heads": 4, "num_hidden_layers": 24, "num_key_value_heads": 2, "pad_token_id": 0,
            "per_layer_config": {"05": full, "11": full, "17": full, "23": full}, "rms_norm_eps": 1e-06,
            "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
            "sliding_window": 512, "vocab_size": 262144}
    });
    assert_eq!(super::config::family_of(&config.to_string()), Some(crate::support::Family::Layers));
    let d = describe(&config).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.desc.blocks.len(), 72);
    let attn = |l: usize| match &d.desc.blocks[3 * l].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        b => panic!("{b:?}"),
    };
    let (s, g) = (attn(0), attn(5));
    assert_eq!((s.window, s.two_sided, s.heads, s.kv_heads, s.head_dim, s.scale), (Some(513), true, 4, 2, 256, 1.0));
    assert_eq!((s.rounding, g.rounding), (super::kinds::AttnRounding::Sdpa, super::kinds::AttnRounding::Sdpa));
    assert_eq!((g.window, g.two_sided, g.kv_heads, g.head_dim, g.k_eq_v), (None, false, 1, 512, false));
    assert!(matches!(d.desc.blocks[2].body, Body::PerLayer(p) if p.layer == 0) && matches!(d.desc.blocks[71].body, Body::PerLayer(p) if p.layer == 23));
    let pl = d.desc.embed.per_layer.unwrap();
    assert_eq!((pl.dim, pl.layers, pl.own), (512, 24, false));
    let names = d.names();
    for n in [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
        "language_model.layers.5.self_attn.v_proj.weight",
        "language_model.layers.23.ple_block.per_layer_input_gate.weight",
        "language_model.layers.23.layer_scalar",
        "language_model.ple.per_layer_model_projection.weight",
        "language_model.ple.per_layer_projection_norm.weight",
    ] {
        assert!(names.contains(n), "{n}");
    }
    assert!(!names.iter().any(|n| n.contains("embed_tokens_per_layer") || n.contains("embedding_projection")), "{names:?}");
    for t in ["vision_tower.", "audio_tower.", "embed_vision.", "embed_audio.", "language_model.embedding_projection."] {
        assert!(d.unread.iter().any(|u| u == t), "{t}: {:?}", d.unread);
    }
    // (the release's shapes)
    for (n, s) in [
        ("language_model.layers.0.self_attn.q_proj.weight", vec![1024, 512]),
        ("language_model.layers.0.self_attn.k_proj.weight", vec![512, 512]),
        ("language_model.layers.5.self_attn.q_proj.weight", vec![2048, 512]),
        ("language_model.layers.5.self_attn.k_proj.weight", vec![512, 512]),
        ("language_model.layers.5.self_attn.o_proj.weight", vec![512, 2048]),
        ("language_model.layers.5.self_attn.q_norm.weight", vec![512]),
        ("language_model.layers.0.ple_block.per_layer_projection.weight", vec![512, 512]),
        ("language_model.ple.per_layer_model_projection.weight", vec![12288, 512]),
        ("language_model.ple.per_layer_projection_norm.weight", vec![512]),
        ("language_model.embed_tokens.weight", vec![262144, 512]),
    ] {
        assert_eq!(d.shapes.get(n), Some(&s), "{n}");
    }
    // (an encoder of no embedding width, or per-layer inputs from a table, is not this model)
    let mut c = config.clone();
    c["text_config"]["vocab_size_per_layer_input"] = serde_json::json!(262144);
    assert!(describe(&c).unwrap_err().msg.contains("per-layer inputs"));
}

/// EmbeddingGemma 2 on the CPU reference, a random small one (three layers: two sliding of a radius of 2, then a global one): its input read both ways
/// (`RefModel::hidden_rows`), so the first token's row moves with a later token where in order it does not; its sliding attention two-sided, so a row
/// reads the keys within the radius on either side and nothing else (its row the same bits when the keys past it change, and the same bits as a run of
/// those keys alone); its per-layer inputs the normed projection alone, by hand for a token.
#[cfg(feature = "dev")]
#[test]
fn embeddinggemma_2_reads_both_ways_on_the_reference() {
    use super::reference::model::checkpoint_tensor;
    use super::reference::{matvec, norm::norm};
    let text = r#"{"architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2",
        "text_config": {"model_type": "embedding_gemma2_text", "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 32, "per_layer_config": {"2": {"head_dim": 64, "num_key_value_heads": 1}}, "intermediate_size": 64, "vocab_size": 256,
        "rms_norm_eps": 1e-6, "sliding_window": 2, "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
        "hidden_size_per_layer_input": 16, "embedding_dim": 48, "max_position_embeddings": 4096, "hidden_activation": "gelu_pytorch_tanh",
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}}}}"#;
    let dir = std::env::temp_dir().join(format!("glyd-eg2-ref-{}", std::process::id()));
    crate::logits::gemma4_shaped_random(&dir, text, 0x2026_1217_0e92).unwrap();
    let d = super::describe::describe_dir(&dir).unwrap().0;
    let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
    let src = |n: &str| checkpoint_tensor(&ck, n);
    let mut m = RefModel::load(&d, &src).unwrap();
    let differs = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-4 * y.abs().max(1.0));
    let toks = [2u32, 17, 40, 77, 91, 120, 33, 1];
    let mut later = toks;
    later[6] = 99;
    let (both, both_later) = (m.hidden_rows(&toks, true).unwrap(), m.hidden_rows(&later, true).unwrap());
    assert!(both.len() == 8 && both.iter().flatten().all(|v| v.is_finite()) && both[0].len() == 64);
    assert!(differs(&both[0], &both_later[0]), "both ways: the first row reads the seventh token");
    let (once, once_later) = (m.hidden_rows(&toks, false).unwrap(), m.hidden_rows(&later, false).unwrap());
    assert_eq!(once[0], once_later[0], "in order: the first row reads no token after it");
    assert!(differs(&both[0], &once[0]));
    // (the sliding block alone, its window a radius of 2: row t reads the keys of rows t - 2 ..= t + 2)
    let x: Vec<f32> = (0..8 * 64).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 2.0).collect();
    let run = |m: &mut RefModel, x: &[f32], at: u32| {
        let mut y = x.to_vec();
        let n = x.len() / 64;
        let pos: Vec<u32> = (at..at + n as u32).collect();
        m.layers[0].forward_both(&pos, 7, &toks[..n], &mut y).unwrap();
        y
    };
    let whole = run(&mut m, &x, 0);
    let mut moved = x.clone();
    moved[6 * 64..7 * 64].iter_mut().for_each(|v| *v += 0.75);
    let after = run(&mut m, &moved, 0);
    assert_eq!(&whole[..4 * 64], &after[..4 * 64], "rows 0 to 3 read no key of row 6");
    assert!(differs(&whole[4 * 64..5 * 64], &after[4 * 64..5 * 64]), "row 4 reads row 6's key");
    assert_eq!(&run(&mut m, &x[..3 * 64], 0)[..64], &whole[..64], "row 0: the keys of rows 0 to 2 alone");
    assert_eq!(&run(&mut m, &x[64..6 * 64], 1)[2 * 64..3 * 64], &whole[3 * 64..4 * 64], "row 3: the keys of rows 1 to 5 alone");
    // (token 9's per-layer inputs by hand: the scaled embedding's product, times hidden^-0.5, normed a layer at a time; no table, no blend)
    let get = |r: &str| match &d.extra.iter().find(|(n, _)| n == r).unwrap().1 {
        super::describe::Source::Tensor(n) => src(n).unwrap().1,
        s => panic!("{s:?}"),
    };
    let e = src(&d.embed).unwrap().1;
    let row: Vec<f32> = e[9 * 64..][..64].iter().map(|&x| x * d.desc.embed.scale).collect();
    let ctx: Vec<f32> = matvec(&get("ple_proj"), 64, &row).iter().map(|v| v / 8.0).collect();
    let (pl, w) = (d.desc.embed.per_layer.unwrap(), get("ple_norm"));
    let want: Vec<f32> = ctx.chunks(16).flat_map(|c| norm(&pl.norm, c, Some(&w), None)).collect();
    assert_eq!(m.per_layer_input(9).unwrap(), want);
    let _ = std::fs::remove_dir_all(&dir);
}

/// ModernBERT's encoder by its releases' configs (hindsight-ai/hs-embed-1's and hs-rerank-1's, OPI-PIB/PolDense-400M's of the class's older keys, read
/// 2026-12-22): alone its names have no prefix, under a head's class `model.`, the head left by name; the embedding through a LayerNorm; the first
/// attention with no norm; q, k and v rows of one matrix and the gate and up of another; the sliding layers' window its radius to either side; a rotary for
/// each kind of layer. Its shapes are hs-embed-1's (its safetensors header). Refused in words: a bias, a layer of another kind.
#[test]
fn modernbert_is_an_encoder_of_layer_norms() {
    use super::kinds::{Act, Body, Ffn, Mixer, NormKind};
    let config: serde_json::Value = serde_json::from_str(
        r#"{
        "architectures": ["ModernBertModel"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 2, "classifier_activation": "gelu",
        "classifier_bias": false, "classifier_dropout": 0.0, "classifier_pooling": "mean", "cls_token_id": 1, "decoder_bias": true,
        "deterministic_flash_attn": false, "dtype": "float32", "embedding_dropout": 0.0, "eos_token_id": 1, "global_attn_every_n_layers": 3,
        "gradient_checkpointing": false, "hidden_activation": "gelu", "hidden_size": 384, "initializer_cutoff_factor": 2.0, "initializer_range": 0.02,
        "intermediate_size": 1152, "layer_norm_eps": 1e-05,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "local_attention": 128, "mask_token_id": 4, "max_position_embeddings": 8192, "mlp_bias": false, "mlp_dropout": 0.0, "model_type": "modernbert",
        "norm_bias": false, "norm_eps": 1e-05, "num_attention_heads": 6, "num_hidden_layers": 7, "pad_token_id": 0, "position_embedding_type": "sans_pos",
        "repad_logits_with_grad": false, "rope_parameters": {"full_attention": {"rope_theta": 160000, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 160000, "rope_type": "default"}}, "sep_token_id": 1, "sparse_pred_ignore_index": -100,
        "sparse_prediction": false, "tie_word_embeddings": true, "transformers_version": "5.16.1", "vocab_size": 256000, "global_rope_theta": 160000.0,
        "local_rope_theta": 160000.0
    }"#,
    )
    .unwrap();
    assert_eq!(super::config::family_of(&config.to_string()), Some(crate::support::Family::Layers));
    let d = describe(&config).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((d.desc.blocks.len(), d.desc.hidden, d.desc.vocab, d.desc.head.tied), (14, 384, 256_000, true));
    let attn = |d: &super::describe::Described, l: usize| match &d.desc.blocks[2 * l].body {
        Body::Mixer(Mixer::Attention(a)) => a.clone(),
        b => panic!("{b:?}"),
    };
    let (g, s) = (attn(&d, 0), attn(&d, 1));
    assert_eq!((g.window, g.two_sided, g.heads, g.head_dim, g.rope.as_ref().unwrap().theta), (None, false, 6, 64, 160_000.0));
    assert_eq!((s.window, s.two_sided, s.rope.as_ref().unwrap().theta), (Some(65), true, 160_000.0));
    assert_eq!(
        (d.desc.blocks[0].norm_in.kind, d.desc.blocks[1].norm_in.kind, d.desc.blocks[2].norm_in.kind),
        (NormKind::Identity, NormKind::Layer, NormKind::Layer)
    );
    assert_eq!((d.desc.embed.norm, d.desc.final_norm.eps), (Some(d.desc.final_norm), 1e-5));
    assert!(matches!(&d.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(p)) if p.gated && p.act == Act::Gelu));
    for (n, s) in [
        ("embeddings.tok_embeddings.weight", vec![256_000, 384]),
        ("embeddings.norm.weight", vec![384]),
        ("layers.0.attn.Wqkv.weight", vec![1152, 384]),
        ("layers.0.attn.Wo.weight", vec![384, 384]),
        ("layers.0.mlp_norm.weight", vec![384]),
        ("layers.0.mlp.Wi.weight", vec![2304, 384]),
        ("layers.0.mlp.Wo.weight", vec![384, 1152]),
        ("layers.6.attn_norm.weight", vec![384]),
        ("final_norm.weight", vec![384]),
    ] {
        assert_eq!(d.shapes.get(n), Some(&s), "{n}");
    }
    assert!(!d.shapes.contains_key("layers.0.attn_norm.weight"));
    assert_eq!((d.shapes.len(), d.names().len()), (3 + 7 * 5 + 6, 3 + 7 * 5 + 6));
    // (under a head's class: the names' prefix, and the head's tensors left by name; the older keys, with no list of the layers' kinds)
    let mut c = config.clone();
    for k in ["layer_types", "rope_parameters"] {
        c.as_object_mut().unwrap().remove(k);
    }
    c["architectures"] = serde_json::json!(["ModernBertForSequenceClassification"]);
    c["hidden_activation"] = serde_json::json!("gelu_pytorch_tanh");
    c["local_rope_theta"] = serde_json::json!(10000.0);
    c["is_causal"] = serde_json::json!(false);
    c["causal_mask"] = serde_json::json!(false);
    let r = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(r.shapes.contains_key("model.layers.1.attn_norm.weight") && r.unread.iter().any(|u| u == "head.") && r.unread.iter().any(|u| u == "classifier."));
    let kinds: Vec<(bool, f64)> = (0..7).map(|l| (attn(&r, l).two_sided, attn(&r, l).rope.unwrap().theta)).collect();
    let (f, w) = ((false, 160_000.0), (true, 10_000.0));
    assert_eq!(kinds, [f, w, w, f, w, w, f]);
    assert!(matches!(&r.desc.blocks[1].body, Body::Ffn(Ffn::Mlp(p)) if p.act == Act::GeluTanh));
    for (k, v) in [("norm_bias", serde_json::json!(true)), ("layer_types", serde_json::json!(["linear_attention"])), ("is_causal", serde_json::json!(true))] {
        let mut c = config.clone();
        c[k] = v;
        let e = describe(&c).unwrap_err();
        assert!(e.msg.contains(if k == "layer_types" { "layer type" } else { k }), "{k}: {}", e.msg);
    }
}

/// ModernBERT's small encoder on the CPU reference: every token's row reads the tokens after it, a sliding layer's within its radius alone.
#[cfg(feature = "dev")]
#[test]
fn modernbert_reads_both_ways_on_the_reference() {
    let dir = std::env::temp_dir().join(format!("glyd-mbert-ref-{}", std::process::id()));
    crate::logits::modernbert_random(&dir).unwrap();
    let d = super::describe::describe_dir(&dir).unwrap().0;
    let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
    let mut m = RefModel::load(&d, &|n: &str| super::reference::model::checkpoint_tensor(&ck, n)).unwrap();
    let toks: Vec<u32> = (0..24).map(|i| 5 + i * 31).collect();
    let mut later = toks.clone();
    later[20] = 9;
    let (a, b) = (m.hidden_rows(&toks, true).unwrap(), m.hidden_rows(&later, true).unwrap());
    assert!(a.len() == 24 && a.iter().flatten().all(|v| v.is_finite()));
    assert_ne!(a[0], b[0], "the first row reads the 21st token (the full layers do)");
    // (layer 1's attention block alone, a radius of 8: row 11 reads no key of row 20, row 12 does)
    let x: Vec<f32> = (0..24 * 256).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 2.0).collect();
    let mut moved = x.clone();
    moved[20 * 256..21 * 256].iter_mut().for_each(|v| *v = -*v + 0.25);
    let pos: Vec<u32> = (0..24).collect();
    let run = |m: &mut RefModel, x: &[f32]| {
        let mut y = x.to_vec();
        m.layers[2].forward_both(&pos, 23, &toks, &mut y).unwrap();
        y
    };
    let (whole, after) = (run(&mut m, &x), run(&mut m, &moved));
    assert_eq!(whole[..12 * 256], after[..12 * 256], "rows 0 to 11 read no key of row 20");
    assert_ne!(whole[12 * 256..13 * 256], after[12 * 256..13 * 256], "row 12 reads row 20's key");
    let _ = std::fs::remove_dir_all(&dir);
}

/// GLM-5.3's vision tower (its Flash release's recorded header): patches of 14 two frames deep through a product with a bias, 24 layers of 16 heads of
/// 64 with their q, k and v one product with a bias, the heads normed and turned by the 2-D rotary, an MLP of 4,096 clamped at 10, the 2 x 2
/// convolution into the text's 4,096 and the merger of 10,240; the image's tokens at their places in the sequence, `<|image|>` between the template's
/// marks. Every tensor of it is the checkpoint's at its shape, and the kernels take it. Refused in words: another rotary, a merger's width that is not
/// the text's, an image token past the vocabulary. The text model alone (`glm5_next_text`) and the toy's config (no tower) read no tower.
#[test]
fn glm5_next_describes_its_vision_tower() {
    use super::kinds::{Downsample, ImagePositions, PatchEmbed, Patches, Splice, TowerLayer, TowerMixer, TowerOut};
    let h = fixture("headers/GLM-5.3-Flash.json");
    let base: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
    let d = describe(&base).unwrap_or_else(|e| panic!("{}", e.msg));
    let t = d.tower.as_ref().expect("its tower");
    assert_eq!(
        (t.hidden, t.patches, t.embed),
        (1024, Patches { channels: 3, patch: 14, frames: 2, merge: 2, frame_major: false, channel_last: false }, PatchEmbed::LinearBias)
    );
    assert_eq!(t.layers, vec![TowerLayer { mixer: TowerMixer::Clamped { heads: 16, theta: 10_000.0, limit: 10.0 }, inter: 4096, eps: 1e-5 }; 24]);
    assert_eq!(t.projector, TowerOut::Downsample(Downsample { rms_eps: 1e-5, ln_eps: 1e-5, inter: 10_240, limit: 10.0, out: 4096 }));
    assert_eq!(
        t.splice,
        Splice {
            image_token: 154_854,
            place: "<|begin_of_image|><|image|><|end_of_image|>",
            positions: ImagePositions::Sequence,
            marks: None,
            after_norm: false
        }
    );
    crate::tower::takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
    let roles = d.vision.as_ref().expect("its roles");
    for (layer, role, name) in [
        (None, "patch", "model.visual.patch_embed.proj.weight"),
        (None, "proj_merge", "model.visual.downsample.weight"),
        (None, "proj_mid", "model.visual.merger.up_proj.weight"),
        (Some(3), "qkv_bias", "model.visual.blocks.3.attn.qkv.bias"),
        (Some(23), "down_bias", "model.visual.blocks.23.mlp.down_proj.bias"),
    ] {
        assert_eq!(roles.tensor(layer, role).unwrap(), name, "{layer:?} {role}");
    }
    assert!(!d.unread.iter().any(|u| u == "model.visual."), "{:?}", d.unread);
    let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
    let read = d.names();
    let visual: Vec<_> = table.rows.iter().filter(|r| r.name.starts_with("model.visual.")).collect();
    assert_eq!(visual.len(), 347);
    for r in visual {
        assert!(read.contains(&r.name), "{} is not read", r.name);
        let want: Vec<usize> = r.shape.iter().map(|&x| x as usize).collect();
        assert_eq!(d.shapes.get(&r.name), Some(&want), "{}", r.name);
    }
    let with = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut c = base.clone();
        f(&mut c);
        describe(&c).map_err(|e| e.msg)
    };
    for (e, word) in [
        (with(&|c| c["vision_config"]["rope_parameters"] = serde_json::json!({"rope_type": "default"})), "only the axial rotary"),
        (with(&|c| c["vision_config"]["out_hidden_size"] = 2048.into()), "out_hidden_size 2048"),
        (with(&|c| c["image_token_id"] = 300_000.into()), "one of the vocabulary's"),
    ] {
        assert!(e.as_ref().is_err_and(|e| e.contains(word)), "{word}: {:?}", e.map(|_| ()));
    }
    let toy = describe(&fixture("glm5_next_toy_config.json")).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(toy.tower.is_none() && toy.vision.is_none());
}

/// LLaDA2's small config: two layers, a dense one and one of experts that a block of 4 tokens chooses together (3 of 6, two a token).
fn llada2_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["LLaDA2MoeModelLM"], "model_type": "llada2_moe", "hidden_size": 16, "num_hidden_layers": 2, "vocab_size": 156896,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "hidden_act": "silu",
        "use_bias": false, "use_qkv_bias": false, "use_qk_norm": true, "rope_theta": 10000.0, "max_position_embeddings": 256, "intermediate_size": 24,
        "num_experts": 6, "num_experts_per_tok": 2, "num_shared_experts": 1, "moe_intermediate_size": 12, "first_k_dense_replace": 1,
        "moe_router_enable_expert_bias": true, "score_function": "sigmoid", "norm_topk_prob": true, "routed_scaling_factor": 2.5,
        "block_size": 4, "expert_capacity": 3
    })
}

/// A small random LLaDA2 on the reference, its rows of whole blocks held to the model written out here: the attention of each token over every key up to the end
/// of its own block, half-turned rotary pairs, the norms a head; the experts a block's best three by their largest sigmoid and bias, a token's two of those,
/// divided by their sum and scaled, beside the shared expert. And what the last block holds changes no row before it; a pass of a token after another is refused.
#[test]
fn llada2_blocks_are_the_model_written_out() {
    let mut d = describe(&llada2_config()).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.steps, Some(super::kinds::BlockSteps { size: 4, mask: 156_895, edits: None }));
    assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), d.names(), "a shape for every tensor");
    d.desc.f32_arithmetic();
    let shapes = d.shapes.clone();
    let w = |n: &str| -> Vec<f32> {
        let len = shapes.get(n).unwrap_or_else(|| panic!("no tensor {n}")).iter().product();
        let (lo, hi) = if n.contains("norm") { (0.8, 1.2) } else { (-0.4, 0.4) };
        super::reference::testing::fill(n, len, lo, hi)
    };
    let mut m = RefModel::load(&d, &|n: &str| shapes.get(n).map(|s| (s.clone(), w(n)))).unwrap_or_else(|e| panic!("{}", e.msg));

    let mul = |a: &[f32], x: &[f32]| -> Vec<f32> { a.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect() };
    let norm = |g: &[f32], x: &[f32]| -> Vec<f32> {
        let s = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
        x.iter().zip(g).map(|(v, g)| v / s * g).collect()
    };
    let turn = |x: &mut [f32], p: usize| {
        for i in 0..4 {
            let (s, c) = (p as f32 / 10000f32.powf(2.0 * i as f32 / 8.0)).sin_cos();
            let (a, b) = (x[i], x[i + 4]);
            (x[i], x[i + 4]) = (a * c - b * s, b * c + a * s);
        }
    };
    let mlp = |at: &str, x: &[f32]| -> Vec<f32> {
        let (g, u) = (mul(&w(&format!("{at}.gate_proj.weight")), x), mul(&w(&format!("{at}.up_proj.weight")), x));
        mul(&w(&format!("{at}.down_proj.weight")), &g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect::<Vec<_>>())
    };
    let written = |toks: &[u32]| -> Vec<f32> {
        let embed = w("model.word_embeddings.weight");
        let mut x: Vec<Vec<f32>> = toks.iter().map(|&t| embed[t as usize * 16..][..16].to_vec()).collect();
        for l in 0..2 {
            let t = |n: &str| w(&format!("model.layers.{l}.{n}"));
            let (qkv, dense) = (t("attention.query_key_value.weight"), t("attention.dense.weight"));
            let (qn, kn, inn) = (t("attention.query_layernorm.weight"), t("attention.key_layernorm.weight"), t("input_layernorm.weight"));
            let rows: Vec<Vec<f32>> = x.iter().map(|h| mul(&qkv, &norm(&inn, h))).collect();
            // (4 query heads of 8, then 2 key heads and 2 value heads, each read by two query heads)
            let head = |p: usize, at: usize, g: &[f32]| {
                let mut v = norm(g, &rows[p][at * 8..][..8]);
                turn(&mut v, p);
                v
            };
            let add: Vec<Vec<f32>> = (0..x.len())
                .map(|p| {
                    let end = (p / 4 + 1) * 4;
                    let out: Vec<f32> = (0..4)
                        .flat_map(|h| {
                            let q = head(p, h, &qn);
                            let e: Vec<f32> =
                                (0..end).map(|j| (q.iter().zip(head(j, 4 + h / 2, &kn)).map(|(a, b)| a * b).sum::<f32>() / 8f32.sqrt()).exp()).collect();
                            let z: f32 = e.iter().sum();
                            (0..8).map(|c| (0..end).map(|j| e[j] / z * rows[j][(6 + h / 2) * 8 + c]).sum::<f32>()).collect::<Vec<_>>()
                        })
                        .collect();
                    mul(&dense, &out)
                })
                .collect();
            x.iter_mut().zip(&add).for_each(|(x, a)| x.iter_mut().zip(a).for_each(|(x, a)| *x += a));
            let post = t("post_attention_layernorm.weight");
            let hs: Vec<Vec<f32>> = x.iter().map(|h| norm(&post, h)).collect();
            let at = format!("model.layers.{l}.mlp");
            let add: Vec<Vec<f32>> = if l == 0 {
                hs.iter().map(|h| mlp(&at, h)).collect()
            } else {
                let (gate, bias) = (t("mlp.gate.weight"), t("mlp.gate.expert_bias"));
                let s: Vec<Vec<f32>> = hs.iter().map(|h| mul(&gate, h).iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()).collect();
                let best = |of: &dyn Fn(usize) -> f32, from: &[usize], k: usize| {
                    let mut o = from.to_vec();
                    o.sort_by(|&a, &b| of(b).total_cmp(&of(a)));
                    o.truncate(k);
                    o
                };
                (0..hs.len())
                    .map(|p| {
                        let block = p / 4 * 4..(p / 4 + 1) * 4;
                        let kept = best(&|e| block.clone().map(|j| s[j][e] + bias[e]).fold(f32::MIN, f32::max), &[0, 1, 2, 3, 4, 5], 3);
                        let own = best(&|e| s[p][e] + bias[e], &kept, 2);
                        let z: f32 = own.iter().map(|&e| s[p][e]).sum();
                        let mut y = mlp(&format!("{at}.shared_experts"), &hs[p]);
                        for e in own {
                            let v = mlp(&format!("{at}.experts.{e}"), &hs[p]);
                            y.iter_mut().zip(v).for_each(|(y, v)| *y += v * s[p][e] / z * 2.5);
                        }
                        y
                    })
                    .collect()
            };
            x.iter_mut().zip(&add).for_each(|(x, a)| x.iter_mut().zip(a).for_each(|(x, a)| *x += a));
        }
        let (last, head) = (w("model.norm.weight"), w("lm_head.weight"));
        x.iter().flat_map(|h| mul(&head, &norm(&last, h))).collect()
    };
    let mut toks = vec![5, 90, 17, 3000, 42, 7, 156_895, 156_895];
    let got = m.block_rows(&toks).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_close(&got.concat(), &written(&toks), 1e-4, "llada2's blocks");
    toks[7] = 11;
    let other = m.block_rows(&toks).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(other[..4] == got[..4], "a block reads nothing of the next");
    assert!(other[4] != got[4], "a token reads those after it in its block");
    assert_eq!(m.forward(&toks, 0).unwrap_err().msg, super::kinds::Attn::BLOCK_NOT_RUN);
}

/// LLaDA2.2-mini's config as released.
pub(crate) fn llada22_mini() -> serde_json::Value {
    serde_json::from_str(
        r#"{
        "architectures": ["LLaDA2MoeModelLM"], "attention_dropout": 0.0, "auto_map": {"AutoModelForCausalLM": "modeling_llada2_moe.LLaDA2MoeModelLM"},
        "num_hidden_layers": 20, "hidden_size": 2048, "intermediate_size": 5120, "first_k_dense_replace": 1, "hidden_act": "silu",
        "max_position_embeddings": 131072, "model_type": "llada2_moe", "moe_intermediate_size": 512, "norm_topk_prob": true, "num_experts_per_tok": 8,
        "expert_capacity": 48, "block_size": 32, "delete_token_id": 156930, "split_token_id": 156931, "norm_head": false, "num_attention_heads": 16,
        "num_experts": 256, "num_key_value_heads": 4, "rope_theta": 3000000, "rope_scaling": null, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        "transformers_version": "5.2.0", "use_bias": false, "use_rmsnorm": true, "rms_norm_eps": 1e-06, "head_dim": 128, "num_shared_experts": 1,
        "use_cache": false, "use_qk_norm": true, "use_qkv_bias": false, "embedding_dropout": 0.0, "norm_softmax": false, "output_dropout": 0.0,
        "vocab_size": 157184, "rotary_dim": 64, "using_split_qkv_in_self_attention": false, "router_dtype": "fp32", "moe_router_enable_expert_bias": true,
        "routed_scaling_factor": 2.5, "n_group": 8, "topk_group": 4, "score_function": "sigmoid", "initializer_range": 0.02, "max_window_layers": 28,
        "output_router_logits": false, "pad_token_id": 156892, "partial_rotary_factor": 0.5, "use_sliding_window": false
    }"#,
    )
    .unwrap()
}

/// It is read whole: its blocks of 32 with the two tokens that change a block's length, 48 experts a block of 256.
#[test]
fn llada22_minis_config_is_read() {
    let c = llada22_mini();
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(d.steps, Some(super::kinds::BlockSteps { size: 32, mask: 156_895, edits: Some(super::kinds::BlockEdits { delete: 156_930, split: 156_931 }) }));
    let text = format!("{:?}", d.desc);
    assert!(text.contains("capacity: (32, 48)") && !text.contains("groups: Some"), "{text}");
}

/// What LLaDA2's reader does not run is refused by the key that asks for it.
#[test]
fn llada2_refuses_what_its_reader_does_not_run() {
    for (key, v) in [
        ("use_bias", serde_json::json!(true)),
        ("mask_token_id", serde_json::json!(7)),
        ("block_size", serde_json::json!(6)),
        ("expert_capacity", serde_json::json!(1)),
        ("delete_token_id", serde_json::json!(9)),
        ("rope_scaling", serde_json::json!({"rope_type": "unknown"})),
        ("some_new_key", serde_json::json!(1)),
    ] {
        let mut c = llada2_config();
        c[key] = v;
        assert!(describe(&c).is_err(), "{key}");
    }
    let mut c = llada2_config();
    (c["delete_token_id"], c["split_token_id"]) = (9.into(), 10.into());
    assert_eq!(describe(&c).unwrap_or_else(|e| panic!("{}", e.msg)).steps.unwrap().edits, Some(super::kinds::BlockEdits { delete: 9, split: 10 }));
    // (a block's choice is among all the experts: a release that has both keys names groups its own reader does not use; without the block they count)
    let mut c = llada2_config();
    let plain = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    (c["n_group"], c["topk_group"]) = (3.into(), 2.into());
    let grouped = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(format!("{:?}", grouped.desc), format!("{:?}", plain.desc));
    c.as_object_mut().unwrap().remove("expert_capacity");
    c["block_size"] = 32.into();
    let alone = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    assert!(format!("{:?}", alone.desc).contains("groups: Some((3, 2))"));
}

/// LLaDA2 in the dense lowering: its blocks go with it, no 12-bit pages and no guesses, its router holds the block's capacity, and the lowerings that run a token at a time
/// refuse it by name.
#[test]
fn llada2_lowers_with_its_blocks() {
    use crate::dynamic::{experts, kv12, lower, split};
    let mut c = llada2_config();
    // (heads as wide as the kernels take)
    (c["head_dim"], c["hidden_size"], c["moe_intermediate_size"], c["intermediate_size"]) = (64.into(), 256.into(), 128.into(), 512.into());
    let d = describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
    let m = lower::dense(&d, vec![1], 256).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(m.blocks, d.steps);
    assert!(kv12::shapes(&m).iter().all(Option::is_none));
    let (_, moe, _) = experts::of_layers(&d, (0, 2), 2).next().expect("a layer of experts");
    let (c, _) = experts::cfg_shared(moe, 256, 128).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!((c.router.capacity, c.router.top_k), (Some((4, 3)), 2));
    assert_eq!(split::runs(&d).unwrap_err().msg, super::kinds::Attn::BLOCK_NOT_RUN);
    // (a layer whose tokens are mixed another way, or blocks the description does not say)
    let mut other = d.clone();
    other.steps = None;
    assert!(lower::dense(&other, vec![1], 256).is_err());
}
