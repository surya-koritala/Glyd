//! A layer's attention by its key-value heads across a group of GPUs (#195): each GPU runs the attention of its own heads and holds their keys and values
//! alone, 1/n of the cache, where a layer whose projection is sliced but whose attention is not (src/dynamic/tp.rs) gathers every head's queries, keys and
//! values on every GPU and holds the whole cache on each. The projection's product then makes this GPU's heads' rows and nothing is gathered after it; the
//! heads' outputs, which the output product reads side by side, are (`Op::GatherHeads`), fewer values than the queries, keys and values were.
//!
//! A head's arithmetic reads its own queries, keys and values and no other head's, and which kernel adds up its keys, in how many parts, is chosen by the
//! heads of every GPU (`AttnOp::kv_heads`), so the outputs are the bits of the attention whole.
//!
//! A latent attention's cache (`Op::Mla`) is one latent a token which every head reads, not a row a head: it stays whole on every GPU, as every operation does
//! that `cut` does not take.

use super::attn::AttnOp;
use super::tp::Slicer;
use super::{ModelDesc, Op, Slot};

/// The rows of a projection that are one GPU's heads': the first row and the rows of each of its products (the queries', the keys', the values', a gate's), in
/// the order the matrix holds them.
pub(crate) type Parts = Vec<(usize, usize)>;

/// The attention `a` of a group's GPU (`t`) over its own heads, and the rows of the projection they take, each run of rows whole blocks of `block`; None where
/// the heads do not share out, or the operation reads something that is not a head's own rows of the projection and the cache.
fn cut(a: &AttnOp, t: &Slicer, block: usize) -> Option<(AttnOp, Parts)> {
    // (every field named: one added to the operation is looked at here before a GPU runs its heads alone)
    let AttnOp {
        src: _,
        stride,
        q_step,
        k_off,
        v_off,
        d,
        dv,
        nq,
        nk,
        writes,
        ring: _,
        window: _,
        norm: _,
        v_norm: _,
        rope: _,
        q_scale: _,
        scale: _,
        softcap: _,
        gate,
        round: _,
        sbf16: _,
        picked,
        sinks,
        v_scale: _,
        q_pos_scale: _,
        gate_bias,
        shards,
        kept,
        q_chan,
        rel,
        log_scale: _,
        sink_col,
        prompt_kept,
        dash,
        two_sided: _,
        in_order,
        keys_alone,
        spread,
    } = *a;
    // (a small tensor of a value a head or a channel of every head, a mask or a pick made for the layer, another layer's keys, a block draft model's: as they are, whole)
    if !writes
        || picked
        || in_order
        || keys_alone
        || shards != 1
        || spread != 1
        || [sinks, gate_bias, kept, q_chan, sink_col, prompt_kept].iter().any(Option::is_some)
        || rel.is_some()
        || dash.is_some()
    {
        return None;
    }
    let n = t.n;
    if n < 2 || nk % n != 0 || nq % n != 0 || k_off != nq * q_step {
        return None;
    }
    let mut whole = vec![(0, k_off), (k_off, nk * d)];
    if let Some(v) = v_off {
        whole.push((v, nk * dv));
    }
    // (a gate in the queries' rows is its head's already; one of its own product is the rows after the others')
    let own_gate = gate.filter(|g| g.off >= k_off);
    match own_gate {
        Some(g) if g.head || g.step != d => return None,
        Some(g) => whole.push((g.off, nq * d)),
        None => {}
    }
    // (the products one after another, nothing between them or after)
    let end = whole.iter().try_fold(0, |at, &(o, rows)| (o == at).then_some(at + rows))?;
    let parts: Parts = whole.iter().map(|&(o, rows)| (o + t.rank * (rows / n), rows / n)).collect();
    if end != stride || parts.iter().any(|&(o, rows)| !o.is_multiple_of(block) || !rows.is_multiple_of(block)) {
        return None;
    }
    let own = AttnOp {
        stride: stride / n,
        k_off: k_off / n,
        v_off: v_off.map(|v| v / n),
        nq: nq / n,
        nk: nk / n,
        spread: n,
        gate: gate.map(|g| super::attn::GateAt { off: if own_gate.is_some() { g.off / n } else { g.off }, ..g }),
        ..a.clone()
    };
    Some((own, parts))
}

/// `d` as a group's GPU (`t`) runs it: each attention `cut` takes, over a ring no other operation touches, of a projection sliced across the group
/// (`Slicer::slices`) that nothing else multiplies by, its product read by the attention alone and its output by the product after it, is that of this GPU's
/// heads, its ring theirs, their outputs gathered after it. Of each matrix, the rows this GPU holds where it holds its heads' (None: as `Slicer::rows`, or
/// whole). `block`: the rows a matrix's blocks hold (a pack's 64, the FP8 format's 128). Of the description and the group's size alone, so a plan holds each
/// GPU to the room its loader takes.
pub(crate) fn by_heads(d: &mut ModelDesc, t: &Slicer, block: &dyn Fn(usize) -> usize) -> Vec<Option<Parts>> {
    let (mut uses, mut touches) = (vec![0usize; d.mats.len()], vec![0usize; d.rings.len()]);
    for op in std::iter::once(&d.first).chain(d.layers.iter().flatten()).chain(&d.context) {
        for k in op.mats() {
            // (a description a plan sizes may leave its matrices to the loader, which lists them: Nemotron-H's)
            uses.resize(uses.len().max(k + 1), 0);
            uses[k] += 1;
        }
        op.rings().into_iter().for_each(|r| touches[r] += 1);
    }
    let mut held: Vec<Option<Parts>> = vec![None; uses.len()];
    for ops in &mut d.layers {
        let mut i = 0;
        while i + 2 < ops.len() {
            i += 1;
            let (Op::Linear { w, y, .. }, Op::Attn(a), Op::Linear { x: Slot::Att, .. }) = (&ops[i - 1], &ops[i], &ops[i + 1]) else { continue };
            let (w, ring) = (*w, a.ring);
            let (rows, cols) = match d.mats.get(w) {
                Some(it) => (it.rows, it.cols),
                None if d.mats.is_empty() => (a.stride, d.hidden),
                None => continue,
            };
            // (the matrix's rows are the attention's row, and it is one the loader packs in blocks: held as saved, it is whole on every GPU)
            let packed = rows == a.stride && cols.is_multiple_of(16) && w != d.embed && w != d.lm;
            // (the plain dense kind's projection is in one slot, the Qwen3.5 layout's in another, which nothing after its attention reads either)
            if a.src != *y
                || !matches!(y, Slot::Proj | Slot::Mix)
                || uses[w] != 1
                || touches[ring] != 1
                || d.rings[ring].nk != a.nk
                || !packed
                || !t.slices(rows, cols)
            {
                continue;
            }
            let Some((own, parts)) = cut(a, t, block(w)) else { continue };
            let gather = Op::GatherHeads { own: own.nq * own.dv, whole: a.nq * a.dv };
            d.rings[ring].nk = own.nk;
            held[w] = Some(parts);
            ops[i] = Op::Attn(own);
            ops.insert(i + 1, gather);
        }
    }
    held
}

/// `d`'s attentions by heads as a plan sizes them: how many key-value rings each GPU of `n` holds its heads' part of, `d` then what each runs (`by_heads`).
/// `f8`: the release holds matrices in FP8 blocks.
pub(crate) fn planned(d: &mut ModelDesc, n: usize, f8: bool) -> usize {
    by_heads(d, &Slicer::of(n), &|_| if f8 { crate::f8::BLOCK } else { 64 }).iter().flatten().count()
}

#[cfg(test)]
mod tests {
    use super::super::attn::GateAt;
    use super::*;

    /// A plain dense decoder of two layers: 4 query heads over 2 key-value heads of 64, hidden 256 (test shapes, no release's).
    fn model() -> ModelDesc {
        let c = serde_json::json!({"architectures": ["X"], "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "hidden_act": "silu", "tie_word_embeddings": false});
        let d = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        super::super::lower::dense(&d, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    fn slicer(rank: usize, n: usize) -> Slicer {
        Slicer { rank, n, min_bytes: 0 }
    }

    /// A model's attention over two GPUs: each holds one of the two key-value heads and its two query heads, the rows of the projection that are theirs, its
    /// ring's room half of the whole's, its heads' outputs gathered before the output product; the two GPUs' rows are the matrix's, each once.
    #[test]
    fn each_gpu_runs_and_holds_its_own_heads() {
        let whole = model();
        let mut rows: Vec<usize> = Vec::new();
        for rank in 0..2 {
            let mut d = whole.clone();
            let held = by_heads(&mut d, &slicer(rank, 2), &|_| 64);
            assert!(d.rings.iter().all(|r| r.nk == 1) && whole.rings.iter().all(|r| r.nk == 2));
            for (l, ops) in d.layers.iter().enumerate() {
                let i = ops.iter().position(|o| matches!(o, Op::Attn(_))).unwrap();
                let [Op::Linear { w, .. }, Op::Attn(a), Op::GatherHeads { own: 128, whole: 256 }, Op::Linear { x: Slot::Att, .. }] = &ops[i - 1..i + 3] else {
                    panic!("layer {l}: {ops:?}")
                };
                assert_eq!((a.stride, a.k_off, a.v_off, a.nq, a.nk, a.d), (256, 128, Some(192), 2, 1, 64), "layer {l}");
                assert_eq!(a.kv_heads(), 2, "layer {l}");
                let parts = held[*w].as_ref().unwrap();
                assert_eq!(parts, &[(rank * 128, 128), (256 + rank * 64, 64), (384 + rank * 64, 64)], "layer {l}");
                assert_eq!(ops.len(), whole.layers[l].len() + 1);
                if l == 0 {
                    rows.extend(parts.iter().flat_map(|&(o, n)| o..o + n));
                }
            }
            assert_eq!(held.iter().flatten().count(), 2);
            let room = |d: &ModelDesc| super::super::layer_rooms(d, 4096, 64).iter().sum::<u64>();
            assert_eq!(2 * room(&d), room(&whole));
        }
        rows.sort_unstable();
        assert!(rows.into_iter().eq(0..512));
    }

    /// The Qwen3.5 layout's attention, whose projection is in the slot its linear attention's is in too, the gate in the queries' rows: its layers of
    /// attention are cut (the whole cache is theirs), its linear ones left as they are.
    #[test]
    fn the_qwen35_layouts_attention_is_cut_beside_its_linear_layers() {
        let c = serde_json::json!({"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 1024, "intermediate_size": 2048,
            "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 1024, "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 8, "linear_num_value_heads": 8, "linear_value_head_dim": 128, "hidden_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}, "max_position_embeddings": 4096,
            "tie_word_embeddings": false});
        let k = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        let whole = super::super::lower::qwen35(&k, vec![2], 4096, &super::super::Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        let mut d = whole.clone();
        assert_eq!(by_heads(&mut d, &slicer(1, 2), &|_| 64).iter().flatten().count(), 1);
        let a = d.layers[3].iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
        assert_eq!((a.src, a.nq, a.nk, a.kv_heads(), a.gate.map(|g| g.off)), (Slot::Mix, 4, 1, 2, Some(256)));
        assert_eq!((d.rings[a.ring].nk, whole.rings[a.ring].nk), (1, 2));
        assert_eq!(format!("{:?}", &d.layers[..3]), format!("{:?}", &whole.layers[..3]));
    }

    /// A description whose matrices are the loader's to list (as a plan sizes Nemotron-H's) is cut as the same one with them listed: the plan's room for the
    /// cache is the loader's.
    #[test]
    fn a_plan_without_the_matrices_cuts_as_the_loader_does() {
        let (mut with, mut without) = (model(), ModelDesc { mats: Vec::new(), ..model() });
        assert_eq!(by_heads(&mut with, &slicer(1, 2), &|_| 64).iter().flatten().count(), 2);
        assert_eq!(by_heads(&mut without, &slicer(1, 2), &|_| 64).iter().flatten().count(), 2);
        assert_eq!(format!("{:?}{:?}", with.layers, with.rings), format!("{:?}{:?}", without.layers, without.rings));
    }

    /// Which kernel adds up a decode row's keys is what it is for the attention whole: sixteen query heads to each of two key-value heads are the kind's own
    /// kernel's, on one GPU and where each of two holds one of the two (one key-value head that is the layer's only one is the GPU library's).
    #[test]
    fn a_gpus_heads_take_the_kernel_of_the_attention_whole() {
        let a = model().layers[0].iter().find_map(|o| if let Op::Attn(a) = o { Some(a.clone()) } else { None }).unwrap();
        let many = AttnOp { nq: 32, nk: 2, d: 128, dv: 128, q_step: 128, k_off: 4096, v_off: Some(4352), stride: 4608, ..a };
        let (own, _) = cut(&many, &slicer(0, 2), 64).unwrap();
        assert_eq!((own.nq, own.nk, own.kv_heads()), (16, 1, 2));
        assert!(!many.lib_decode() && !own.lib_decode() && AttnOp { spread: 1, ..own }.lib_decode());
    }

    /// The model stays as it is, its attention and cache whole on every GPU, where the heads do not share out among the GPUs, a GPU's heads are not whole blocks
    /// of the format the matrix is held in, or the matrix is too small to be sliced.
    #[test]
    fn heads_that_do_not_share_out_stay_whole() {
        let whole = model();
        for (t, block) in [(slicer(0, 4), 64), (slicer(0, 3), 64), (slicer(1, 2), 128), (Slicer { rank: 0, n: 2, min_bytes: 1 << 20 }, 64), (slicer(0, 1), 64)]
        {
            let mut d = whole.clone();
            assert!(by_heads(&mut d, &t, &|_| block).iter().all(Option::is_none), "{t:?}");
            assert_eq!(format!("{d:?}"), format!("{whole:?}"));
        }
    }

    /// A gate's rows go with their heads: in the query's rows as they are, of its own product cut beside the others. An attention that reads what is not its
    /// heads' own rows (a pick, a sink a head, a gate of one value a head, another layer's keys, a matrix stored in shards) is not cut.
    #[test]
    fn a_gate_goes_with_its_head_and_shared_parts_keep_an_attention_whole() {
        let d = model();
        let a = d.layers[0].iter().find_map(|o| if let Op::Attn(a) = o { Some(a.clone()) } else { None }).unwrap();
        let t = slicer(1, 2);
        let own = AttnOp { gate: Some(GateAt { off: 512, step: 64, norm: false, head: false }), stride: 768, ..a.clone() };
        let (got, parts) = cut(&own, &t, 64).unwrap();
        assert_eq!((got.gate.unwrap().off, got.stride, parts.last()), (256, 384, Some(&(640, 128))));
        let inq =
            AttnOp { gate: Some(GateAt { off: 64, step: 128, norm: true, head: false }), q_step: 128, k_off: 512, v_off: Some(640), stride: 768, ..a.clone() };
        let (got, parts) = cut(&inq, &t, 64).unwrap();
        assert_eq!((got.gate, got.stride, got.k_off, &parts[..]), (inq.gate, 384, 256, &[(256, 256), (576, 64), (704, 64)][..]));
        for other in [
            AttnOp { picked: true, ..a.clone() },
            AttnOp { sinks: Some(0), ..a.clone() },
            AttnOp { gate: Some(GateAt { off: 512, step: 1, norm: false, head: true }), stride: 516, ..a.clone() },
            AttnOp { writes: false, ..a.clone() },
            AttnOp { shards: 2, ..a.clone() },
            AttnOp { stride: 576, ..a.clone() },
        ] {
            assert!(cut(&other, &t, 64).is_none(), "{other:?}");
        }
    }
}
