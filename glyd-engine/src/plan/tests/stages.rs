//! Layers in stages over several GPUs: where stages begin, what each holds, the sequences they keep, one placement for a machine of several GPUs.
//! A part of src/plan.rs's tests (`plan::tests`), kept in a file of its own.

use super::*;

/// Each stage of a lossy plan in stages within its GPU's room: its layers' bytes besides the experts (each layer's own `dense`, the rest `base` with the stages that
/// hold it, `sizing::Ends`), its places of the experts and its share of the sequence, against the GPU's free memory less the reserve and the
/// lossy engine's work; the cuts ascending inside the layers, each where a stage may begin (`stage_starts`), the GPUs the machine's, one a stage.
fn stages_within_rooms(lp: &LoadPlan, c: &ModelConfig, devs: &[Target], layout: crate::weights::Layout) {
    let a = args(&["run", "m"]);
    let lv = sizing::level_of(&a, "m", "m", layout, c, None, None, None).unwrap();
    let (cut, sp) = (lv.layers.as_ref().unwrap(), lp.spread.as_ref().unwrap());
    let nl = cut.whole.len();
    let starts = sizing::stage_starts(c, nl);
    assert!(sp.cuts.windows(2).all(|w| w[0] < w[1]) && sp.cuts.iter().all(|&x| x > 0 && x < nl && starts.get(x).copied().unwrap_or(true)), "{:?}", sp.cuts);
    assert_eq!(sp.devices.len(), sp.cuts.len() + 1);
    let kv = crate::dynamic::layer_rooms(&cut.low, lp.context, lp.chunk);
    assert_eq!((lp.users, lp.kv), (1, kv.iter().sum::<u64>()), "one sequence, each layer its share");
    let src = lv.experts.as_ref().map(|e| e.as_ref().unwrap().clone());
    let (own, base) = match (&src, lp.experts) {
        (Some(s), Some(_)) => (s.dense.clone(), s.base),
        _ => (cut.whole.clone(), lv.weights - cut.whole.iter().sum::<u64>()),
    };
    let own = sizing::Ends::of(base, cut.embed, cut.head).on(&own);
    let bounds: Vec<usize> = std::iter::once(0).chain(sp.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
    for (k, w) in bounds.windows(2).enumerate() {
        let t = devs.iter().find(|t| t.ordinal == sp.devices[k]).expect("a GPU of the machine");
        let places = match (&src, sp.places.get(k)) {
            (Some(s), Some(&p)) => (w[0]..w[1]).filter(|&l| s.moe[l]).count() as u64 * p as u64 * s.place,
            _ => 0,
        };
        let held = (w[0]..w[1]).map(|l| own[l] + kv[l]).sum::<u64>() + places;
        let room = t.free - LOSSY_WORK - reserve_of(t.free);
        assert!(held <= room, "stage {k} on GPU {}: {} of {}", t.ordinal, crate::ui::gib(held), crate::ui::gib(room));
    }
    let distinct: std::collections::BTreeSet<i32> = sp.devices.iter().copied().collect();
    assert_eq!(distinct.len(), sp.devices.len(), "a GPU a stage");
}

/// What lies on one GPU of a model that is cut is counted there alone: the vision tower's room and the embedding with the first stage, the head with the last (the embedding again
/// where the two are one matrix, as the loader's stages hold it, `ModelDesc::wanted`). So two GPUs with the bytes of a cut and none to spare hold it, at a lossy level and at penguin,
/// and with 16 MiB less on either they do not.
#[test]
fn stages_take_what_lies_on_them_and_no_more() {
    use sizing::Ends;
    assert_eq!(Ends::of(100, 60, Some(30)), Ends { first: 70, last: 40, once: 10 });
    assert_eq!(Ends::of(100, 90, None), Ends { first: 100, last: 100, once: 10 });
    // (an embedding read on the host is on no GPU)
    assert_eq!(Ends::of(40, 0, Some(30)), Ends { first: 10, last: 40, once: 10 });
    assert_eq!(Ends { first: 5, last: 7, once: 0 }.on(&[1, 2, 3]), [6, 2, 10]);
    let t = |i: i32, free: u64| Target {
        ordinal: i,
        name: "NVIDIA GeForce RTX 4070".into(),
        cc: (8, 9),
        total: free + (1 << 30),
        free,
        host: Some(64 << 30),
        cublas: None,
        rate: 0.0,
        own_host: None,
    };
    let (step, big) = (16u64 << 20, 60u64 << 30);
    // (the free memory that leaves `need` bytes beside the reserve)
    let free_for = |need: u64| (0..8).fold(need, |f, _| need + reserve_of(f));
    let (mut tied, mut seeing) = (0, 0);
    let small = json::parse(&fixture("qwen35_configs.json")).unwrap();
    for name in ["MiniCPM-V-4.7-35B-A3B", "MiniCPM-V-4.7-1B", "Qwen/Qwen3.5-2B"] {
        let c = mc(&small.get(name).map_or_else(|| recorded_release(name).0, json::to_compact));
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        let tower = sizing::tower_room(&d, &c);
        (tied, seeing) = (tied + d.head.is_none() as usize, seeing + (tower > 1 << 30) as usize);
        let plan = |w: &[&str], devs: &[Target]| {
            sizing::lossy_plan_over(&args(w), "q", crate::weights::Layout::Int6, &c, None, devs[0].free, &devs[0].name, None, Some(0), devs)
        };
        let nl = c.layers().unwrap();
        let cut = (nl / 2).to_string();
        let run = ["run", "q", "--context", "4096"];
        let hand = [&run[..], &["--split", &cut, "--devices", "0,1"]].concat();
        let lp = plan(&hand, &[t(0, big), t(1, big)]).unwrap_or_else(|r| panic!("{name}: {r}"));
        let on = lp.spread.as_ref().unwrap().stage_bytes.clone();
        let lv = sizing::level_of(&args(&run), "q", "q", crate::weights::Layout::Int6, &c, None, None, Some(4096)).unwrap();
        let l = lv.layers.as_ref().unwrap();
        let rest = lv.weights - l.whole.iter().sum::<u64>();
        let head = l.head.unwrap_or(l.embed);
        // (each stage an engine's work, the tower's room once; what is neither embedding nor head in both stages' rooms and once in the weights)
        let once = Ends::of(rest, l.embed, l.head).once;
        assert_eq!((lp.work, on.iter().sum::<u64>()), (2 * LOSSY_WORK + tower, lp.weights + lp.kv + once), "{name}: {}", lp.text());
        assert!(l.embed > 0 && head > 0 && rest >= l.embed + l.head.unwrap_or(0) && rest < l.embed + l.head.unwrap_or(0) + (1 << 20), "{name}: {rest}");
        assert_eq!(lp.weights - lv.weights, if d.head.is_none() { l.embed } else { 0 }, "{name}: a tied embedding is on both");
        let exact = [free_for(on[0] + LOSSY_WORK + tower), free_for(on[1] + LOSSY_WORK)];
        // (by the plan's own rule, and by hand: the same cut)
        for w in [&run[..], &hand] {
            let held = plan(w, &[t(0, exact[0]), t(1, exact[1])]).unwrap_or_else(|r| panic!("{name} {w:?}: {r}"));
            let sp = held.spread.as_ref().unwrap();
            assert!(sp.cuts == [nl / 2] && sp.stage_bytes == on && held.experts.is_none(), "{name}: {}", held.text());
            for k in 0..2 {
                let mut less = exact;
                less[k] -= step;
                assert!(plan(w, &[t(0, less[0]), t(1, less[1])]).is_err(), "{name} {w:?}: GPU {k} with less");
            }
        }
    }
    assert_eq!((tied, seeing), (1, 2), "one has its embedding for a head, two have a tower that takes over a GiB");
}

/// #333: Qwen3.8-2.4T-A95B on its reference hardware, eight H100s. At penguin the machine is the limit (its experts held lossless take more than its 1,800 GiB
/// of memory): refused with the numbers. At wren, linnet and kestrel one GPU does not hold it, even with its experts in the computer's memory (88.6, 105.0 and
/// 121.5 GiB of one GPU's memory): its layers are cut into stages over the eight by the dynamic route's rule (`sizing::lossy_stages`), its experts in the
/// computer's memory and each stage's places of them, every stage within its GPU's room. `fit` prints that plan (before, each of these levels was refused);
/// one H100 still refuses them.
#[test]
fn the_largest_qwen_release_is_cut_into_stages_at_its_lossy_levels_on_eight_h100s() {
    let (config, table) = recorded_release("Qwen3.8-2.4T-A95B");
    let dir = model_dir("stages", "Qwen3.8-2.4T-A95B", &config);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let m = dir.to_str().unwrap().to_string();
    let fit = |level: &str, machine: &str| planned(&args(&["fit", &format!("{m}:{level}"), "--machine", machine])).unwrap();
    let r = fit("penguin", "8xh100").refusal.expect("penguin: the machine's memory is the limit");
    assert!(r.what.contains("they take 3444.5 GiB, and 1800.0 GiB is free"), "{r}");
    let mach = Machine::preset("8xh100").unwrap();
    let devs: Vec<Target> = mach.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(mach.ram_free))).collect();
    let c = mc(&config);
    // (linnet's 1,518 GiB of experts load on this machine's 1,800 GiB free with 4 GiB the server's own and 16 GiB kept, both at their most. Kestrel's
    // 1,794 GiB were held with exactly the 6 GiB then kept; it needs 1,814 GiB now, 14 more than are free, and is refused with the parts;
    // `--host-margin 2`, 1,800 GiB needed, loads it)
    let no = fit("kestrel", "8xh100").refusal.expect("kestrel: the computer's memory");
    assert!(no.what.contains("it needs 1814.0 GiB of the computer's memory (1794.0 GiB of experts, 4.0 GiB the server's own besides them and 16.0 GiB kept for the system, which --host-margin GIB sets)"), "{no}");
    let two = planned(&args(&["fit", &format!("{m}:kestrel"), "--machine", "8xh100", "--host-margin", "2"])).unwrap();
    assert!(two.refusal.is_none() && two.plan.chosen.is_some(), "{:?}", two.refusal);
    for (level, layout) in [("wren", crate::weights::Layout::Int4), ("linnet", crate::weights::Layout::Int5)] {
        let f = fit(level, "8xh100");
        assert!(f.refusal.is_none(), "{level}: {:?}", f.refusal);
        let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).expect("a plan");
        println!("{level}: {}", lp.text());
        let (sp, e) = (lp.spread.as_ref().expect("in stages"), lp.experts.expect("its experts in the computer's memory"));
        assert!(lp.level == level && sp.devices.len() > 1 && !sp.across, "{level}: {}", lp.text());
        assert!(e.slots >= 2 * 10 && e.slots < 512 && e.experts == 512 && e.layers == 92, "{level}: {e:?}");
        assert!(sp.host_bytes == e.host_bytes() && sp.host_bytes + host_own(sp.host_bytes) + HOST_MARGIN_MOST <= mach.ram_free, "{level}: {}", lp.text());
        assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes);
        assert!(lp.text().contains("stages from layer [0, "), "{}", lp.text());
        stages_within_rooms(&lp, &c, &devs, layout);
        assert!(fit(level, "h100").refusal.is_some(), "{level}: one H100");
    }
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// Layers over GPUs of different speeds (#200): the cuts are those of the least time a token takes through all of them, a faster GPU as full as its room
/// takes and every GPU a layer at least; GPUs about equally fast, a rate nobody knows and a model one GPU holds are cut by the memory alone, as before.
#[test]
fn layers_follow_the_gpus_measured_speed() {
    use sizing::plan_cuts_at;
    // (rates in GB a second)
    let plan_cuts_rated = |per: &[u64], base: u64, room: &[(i32, u64)], rates: &[f64], starts: &[bool]| {
        sizing::plan_cuts_rated(per, base, room, &rates.iter().map(|r| r * 1e9).collect::<Vec<_>>(), starts)
    };
    let per = [10u64; 10];
    // (100 bytes of layers and 4 of the rest over 90 and 90 bytes of room: half each by the memory; the fast one filled by the speed, first or last)
    let two = [(0, 90), (1, 90)];
    assert_eq!(plan_cuts_at(&per, 4, &two, &[]).unwrap(), (vec![5], vec![0, 1]));
    assert_eq!(plan_cuts_rated(&per, 4, &two, &[1000.0, 250.0], &[]).unwrap(), (vec![8], vec![0, 1]));
    assert_eq!(plan_cuts_rated(&per, 4, &two, &[250.0, 1000.0], &[]).unwrap(), (vec![2], vec![0, 1]));
    // (no more than its room, and never the whole model: a cluster's machine keeps a layer)
    assert_eq!(plan_cuts_rated(&per, 0, &[(0, 95), (1, 90)], &[1000.0, 10.0], &[]).unwrap().0, [9]);
    assert_eq!(plan_cuts_rated(&per, 0, &[(0, 99), (1, 90)], &[1000.0, 999.0], &[]), plan_cuts_at(&per, 0, &[(0, 99), (1, 90)], &[]));
    // (two fast ones and a slow one between them: the slow one a layer, the fast two as evenly full as whole layers allow)
    let (cuts, devices) = plan_cuts_rated(&per, 0, &[(0, 60), (1, 60), (2, 60)], &[1000.0, 200.0, 960.0], &[]).unwrap();
    assert_eq!(devices, [0, 1, 2]);
    assert_eq!(cuts[1] - cuts[0], 1);
    assert!((4..=5).contains(&cuts[0]), "{cuts:?}");
    // (a stage begins only where one may: layers 3 and 7 here)
    let starts: Vec<bool> = (0..10).map(|l| [0, 3, 7].contains(&l)).collect();
    assert_eq!(plan_cuts_rated(&per, 0, &two, &[1000.0, 250.0], &starts).unwrap().0, [7]);
    // (as before: about equally fast, a rate not known, no rates, one GPU that holds it; and what no cut holds is refused)
    for rates in [&[1000.0, 900.0][..], &[1000.0, 0.0], &[1000.0, f64::NAN], &[]] {
        assert_eq!(plan_cuts_rated(&per, 4, &two, rates, &[]), plan_cuts_at(&per, 4, &two, &[]), "{rates:?}");
    }
    assert_eq!(plan_cuts_rated(&per, 0, &[(0, 60), (1, 200)], &[1000.0, 100.0], &[]).unwrap(), (vec![], vec![1]));
    assert_eq!(plan_cuts_rated(&per, 4, &[(0, 40), (1, 40)], &[1000.0, 100.0], &[]), None);
    // (against every cut there is, on made-up models and GPUs: no cut that fits takes a token less time)
    let mut seed = 7u64;
    let mut draw = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for _ in 0..300 {
        let per: Vec<u64> = (0..7).map(|_| 1 + draw(20)).collect();
        let room: Vec<(i32, u64)> = (0..3).map(|d| (d, 20 + draw(40))).collect();
        let rates = [[100.0, 250.0, 700.0][draw(3) as usize], 400.0, [100.0, 1500.0][draw(2) as usize]];
        let base = draw(9);
        let held = |a: usize, b: usize| per[a..b].iter().sum::<u64>() + if a == 0 { base / 2 } else { 0 } + if b == 7 { base - base / 2 } else { 0 };
        let time = |i: usize, j: usize| held(0, i) as f64 / rates[0] + held(i, j) as f64 / rates[1] + held(j, 7) as f64 / rates[2];
        let fits = |i: usize, j: usize| held(0, i) <= room[0].1 && held(i, j) <= room[1].1 && held(j, 7) <= room[2].1;
        let least = (1..6).flat_map(|i| (i + 1..7).map(move |j| (i, j))).filter(|&(i, j)| fits(i, j)).map(|(i, j)| time(i, j)).fold(f64::INFINITY, f64::min);
        let got = plan_cuts_rated(&per, base, &room, &rates, &[]);
        match got {
            Some((c, _)) if c.len() == 2 => assert!(fits(c[0], c[1]) && time(c[0], c[1]) <= least * 1.000001, "{per:?} {room:?} {rates:?}: {c:?}"),
            // (one GPU holds it whole, or no cut over the three holds it)
            Some((c, _)) => assert!(c.is_empty() || least.is_infinite(), "{per:?} {room:?} {rates:?}: {c:?}"),
            None => assert!(least.is_infinite(), "{per:?} {room:?} {rates:?}"),
        }
    }
}

/// A lossy level's stages hold every expert where the GPUs hold them all (`plan_cuts_at`, as the dynamic route cuts a model it holds whole), the experts in
/// the computer's memory only where they do not; `--split CUTS --devices GPUS` cuts where it says, refused in words where the cuts are not the layers', a GPU
/// is not the machine's, or a GPU's stages take more than its room; a level whose layers its row does not cut (Gemma 4's) refuses `--split`.
#[test]
fn a_lossy_level_is_cut_into_stages_where_one_gpu_does_not_hold_it() {
    let q = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let c = mc(&json::to_compact(q.get("Qwen/Qwen3.5-35B-A3B").unwrap()));
    let t = |i: i32, free: u64| Target {
        ordinal: i,
        name: "NVIDIA GeForce RTX 4070".into(),
        cc: (8, 9),
        total: free + (1 << 30),
        free,
        host: Some(64 << 30),
        cublas: None,
        rate: 0.0,
        own_host: None,
    };
    let plan = |w: &[&str], devs: &[Target]| {
        sizing::lossy_plan_over(&args(w), "q", crate::weights::Layout::Int6, &c, None, devs[0].free, &devs[0].name, None, Some(64 << 30), devs)
    };
    // (kestrel: about 27 GiB of weights; one GPU of 20 GiB free does not hold it, two do, every expert on them)
    let two = [t(0, 20 << 30), t(1, 20 << 30)];
    let one = plan(&["run", "q"], &two[..1]).unwrap();
    assert!(one.spread.is_none() && one.experts.is_some(), "one GPU: its experts in the computer's memory, {}", one.text());
    let lp = plan(&["run", "q"], &two).unwrap();
    let sp = lp.spread.as_ref().expect("in stages");
    assert!(lp.experts.is_none() && sp.host_bytes == 0 && sp.places.is_empty() && sp.devices == [0, 1] && sp.cuts.len() == 1, "{}", lp.text());
    assert_eq!(lp.weights_on_gpu(), lp.weights);
    stages_within_rooms(&lp, &c, &two, crate::weights::Layout::Int6);
    // (a GPU that holds it whole: one GPU's plan, as before)
    let big = [t(0, 40 << 30), t(1, 40 << 30)];
    assert!(plan(&["run", "q"], &big).unwrap().spread.is_none());
    // (four GPUs of 5 GiB: not every expert; in the computer's memory, places a stage)
    let four = [t(0, 5 << 30), t(1, 5 << 30), t(2, 5 << 30), t(3, 5 << 30)];
    let lp = plan(&["run", "q"], &four).unwrap();
    assert!(lp.spread.is_some() && lp.experts.is_some(), "{}", lp.text());
    stages_within_rooms(&lp, &c, &four, crate::weights::Layout::Int6);
    // (--split: where it says, both stages on one GPU where it is named twice)
    let chosen = plan(&["run", "q", "--split", "20", "--devices", "0,0"], &big).unwrap();
    let sp = chosen.spread.as_ref().unwrap();
    assert!(sp.cuts == [20] && sp.devices == [0, 0] && chosen.users == 1 && chosen.experts.is_none(), "{}", chosen.text());
    // (two stages on one GPU: two engines' work, one GPU's reserve and free memory)
    assert_eq!((chosen.work, chosen.reserve, chosen.free), (2 * LOSSY_WORK, reserve_of(40 << 30), 40 << 30));
    let bad = |w: &[&str], devs: &[Target], said: &str| {
        let r = plan(w, devs).unwrap_err();
        assert!(r.what.contains(said), "{w:?}: {r}");
    };
    bad(&["run", "q", "--split", "20,10", "--devices", "0,0,0"], &big, "ascending cuts inside the layers");
    bad(&["run", "q", "--split", "40", "--devices", "0,1"], &big, "ascending cuts inside the layers");
    bad(&["run", "q", "--split", "20", "--devices", "0,7"], &big, "there is no GPU 7 here");
    bad(&["run", "q", "--split", "36", "--devices", "0,1"], &two[..], "GPU 0 takes about");
    let g = mc(&fixture("gemma4_12b_config.json"));
    let r = sizing::lossy_plan_over(&args(&["run", "g", "--split", "4"]), "g", crate::weights::Layout::Int6, &g, None, 40 << 30, "G", None, None, &big)
        .unwrap_err();
    assert!(r.what.contains("loads on one GPU at kestrel"), "{r}");
}

/// #614: a lossy level in stages holds a server's users as penguin's stages do, each user's keys, values and states of a stage's layers on its GPU
/// (`Dyn::add_seqs`): Qwen3.5-35B-A3B at kestrel on two GPUs of 20 GiB serves 4 users at 4,096 tokens, four times one user's bytes, each GPU within its room;
/// at the context where they do not fit beside the stages, one sequence, which `fit` says; a cut given by hand holds them too; `run` holds one.
#[test]
fn a_lossy_level_in_stages_holds_a_servers_users() {
    let q = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let c = mc(&json::to_compact(q.get("Qwen/Qwen3.5-35B-A3B").unwrap()));
    let t = |i: i32| Target {
        ordinal: i,
        name: "NVIDIA GeForce RTX 4070".into(),
        cc: (8, 9),
        total: 21 << 30,
        free: 20 << 30,
        host: Some(64 << 30),
        cublas: None,
        rate: 0.0,
        own_host: None,
    };
    let two = [t(0), t(1)];
    let plan = |w: &[&str]| {
        sizing::lossy_plan_over(&args(w), "q", crate::weights::Layout::Int6, &c, None, 20 << 30, &two[0].name, None, Some(64 << 30), &two)
            .unwrap_or_else(|r| panic!("{w:?}: {r}"))
    };
    let within = |lp: &LoadPlan| {
        let sp = lp.spread.as_ref().expect("in stages");
        assert!(sp.experts_per_layer == 0 && sp.places.is_empty() && sp.cuts.len() == 1 && sp.devices == [0, 1], "{}", lp.text());
        // (the final norm in the bytes of both ends' stages, once in the weights: `sizing::Ends::once`)
        let more = sp.stage_bytes.iter().sum::<u64>() - (lp.weights + lp.kv);
        assert!(more > 0 && more < 64 << 10, "{more}: {}", lp.text());
        for b in &sp.stage_bytes {
            assert!(*b <= (20 << 30) - LOSSY_WORK - reserve_of(20 << 30), "{}", lp.text());
        }
    };
    let one = plan(&["serve", "q", "--users", "1", "--context", "4096"]);
    let four = plan(&["serve", "q", "--users", "4", "--context", "4096"]);
    within(&one);
    within(&four);
    assert_eq!((one.users, four.users, four.kv, four.context), (1, 4, 4 * one.kv, 4096), "{}", four.text());
    assert_eq!(super::users_note(4, &four), None);
    // (64 users at 32,768 tokens each: not beside the stages; one sequence, and `fit` says so)
    let many = plan(&["serve", "q", "--users", "64", "--context", "32768"]);
    assert_eq!(many.users, 1, "{}", many.text());
    assert!(super::users_note(64, &many).is_some());
    // (a cut given by hand: the users where each GPU holds its stages with them)
    let hand = plan(&["serve", "q", "--users", "4", "--context", "4096", "--split", "20", "--devices", "0,1"]);
    assert_eq!((hand.users, hand.kv), (4, four.kv), "{}", hand.text());
    // (a run answers one prompt at a time)
    assert_eq!(plan(&["run", "q", "--context", "4096"]).users, 1);
}

/// Each stage's share of what the computer's memory holds goes by its layers' bytes there and adds up to all of it exactly, the rounding the last stage's; none
/// where nothing is there, all on the first where no layer holds any.
#[test]
fn the_stages_shares_of_the_computers_memory_add_up() {
    use sizing::stage_shares;
    assert_eq!(stage_shares(&[1, 1, 2, 2], &[2], 600), vec![200, 400]);
    assert_eq!(stage_shares(&[3, 3, 3], &[1, 2], 100), vec![33, 33, 34]);
    assert_eq!(stage_shares(&[0, 5, 5, 0], &[2], 1001).iter().sum::<u64>(), 1001);
    assert_eq!(stage_shares(&[0, 0], &[1], 9), vec![9, 0]);
    assert_eq!(stage_shares(&[4, 4], &[], 0), vec![0]);
    assert_eq!(stage_shares(&[u64::MAX / 2, u64::MAX / 2], &[1], u64::MAX - 1), vec![(u64::MAX - 1) / 2, (u64::MAX - 1) / 2]);
}

/// Qwen3.8-Flash-Next at penguin is cut over the GPUs as the route cuts any family's layers, its tables read by rows on the host as its description holds
/// them (src/dynamic/tables.rs: the n-gram tables and the embedding, none of the GPUs' bytes): a model of the release's shapes whose layers two GPUs hold
/// between them (its table of n-grams cut to one shard of the release's 128) is planned on two H200s in two stages, each inside its GPU's room without the
/// tables, and `--split` asking that cut is that plan; one H100 refuses it with the memory it needs. The release itself, from its files' headers: its 95 GiB of
/// n-gram tables and its embedding are the computer's (they were one layer's on a GPU, more than any holds), so eight H100s hold the rest of it; an RTX 4080
/// SUPER and an L4 refuse it for the GPU memory its experts need at penguin (every one on the GPU: the family's packs are `qwenserve`'s), the tables not in it.
#[test]
fn the_newest_qwen_family_is_cut_over_the_gpus_at_penguin() {
    let text = fixture("qwen4x_config.json");
    let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
    let released = json::parse(&fixture("qwen4x_tensors.json")).unwrap();
    let host: std::collections::HashSet<String> = crate::dynamic::tables::host_names(&mc(&text)).into_iter().collect();
    let size = |v: &Value, keep: &dyn Fn(&str) -> bool| -> u64 {
        let t = v.get("tensors").and_then(Value::as_object).unwrap();
        t.iter()
            .filter(|(n, _)| keep(n))
            .map(|(_, x)| {
                let a = x.as_array().unwrap();
                a[1].as_u64s().unwrap().iter().product::<u64>() * if a[0].as_str() == Some("I64") { 8 } else { 2 }
            })
            .sum()
    };
    // (the release's tables on the host: its 128 shards of n-grams and its embedding, 95.4 and 1.2 GiB)
    assert_eq!(host.len(), 129, "{host:?}");
    assert!(host.contains("model.language_model.embed_tokens.weight") && !host.contains("lm_head.weight"));
    let tables = size(&released, &|n| host.contains(n));
    assert_eq!(tables, 128 * 2_500_012 * 160 * 2 + 248_320 * 2_560 * 2);
    let mut cut = released.clone();
    if let Value::Object(top) = &mut cut {
        for (k, v) in top.iter_mut().filter(|(k, _)| k == "tensors") {
            let Value::Object(t) = v else { panic!("{k}") };
            t.retain(|(n, _)| !n.contains(".ngram_embedding.shard_") || n.ends_with(".shard_0.weight"));
        }
    }
    let dir = model_dir("qx-split", "Qwen3.8-Flash-Next", &text);
    header_only_checkpoint(&dir, &json::to_compact(&cut));
    let h200 = r#"{"name": "NVIDIA H200", "cc": [9, 0], "total_gib": 141, "free_gib": 139.5}"#;
    let two = dir.parent().unwrap().join("2xh200.json");
    std::fs::write(&two, format!(r#"{{"name": "2xh200", "gpus": [{h200}, {h200}], "ram_free_gib": 400}}"#)).unwrap();
    let penguin = format!("{}:penguin", dir.to_str().unwrap());
    let fit = |machine: &str, more: &[&str]| {
        let mut w = vec!["fit", penguin.as_str(), "--machine", machine];
        w.extend(more);
        planned(&args(&w)).unwrap()
    };
    let m = Machine::from_json(&std::fs::read_to_string(&two).unwrap()).unwrap();
    let f = fit(two.to_str().unwrap(), &[]);
    let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
    let sp = p.spread.as_ref().unwrap();
    assert_eq!((p.family, p.level, sp.devices.as_slice(), sp.cuts.len()), ("Qwen3.8-Flash-Next", "penguin", &[0, 1][..], 1));
    assert_eq!(p.tables, size(&cut, &|n| host.contains(n)), "the cut model's tables, the computer's");
    let bf16 = if sp.twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
    let (per, base) = crate::dynamic::split::layer_bytes_where(&dir, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !host.contains(n)).unwrap();
    let c = sp.cuts[0];
    for (k, held) in [per[..c].iter().sum::<u64>() + base / 2, per[c..].iter().sum::<u64>() + base - base / 2].into_iter().enumerate() {
        assert!(held <= crate::plan::dynamic_room_of(m.devices[k].free), "stage {k} holds {held}");
    }
    assert_eq!(per.iter().sum::<u64>() + base, p.weights_on_gpu(), "the stages hold the model but its tables");
    assert!(p.gpu_total() <= p.free && p.weights == p.weights_on_gpu() + p.tables);
    // (the cut asked for is the one loaded: the same plan)
    let asked = fit(two.to_str().unwrap(), &["--split", &c.to_string(), "--devices", "0,1"]);
    assert_eq!(asked.plan.chosen.and_then(|x| x.load), Some(p.clone()));
    let r = fit("h100", &[]).refusal.unwrap();
    assert!(r.what.contains("needs about") && r.what.contains("at penguin"), "{r:?}");
    let rel = model_dir("qx-release", "Qwen3.8-Flash-Next", &text);
    header_only_checkpoint(&rel, &json::to_compact(&released));
    let release = |machine: &str| planned(&args(&["fit", &format!("{}:penguin", rel.to_str().unwrap()), "--machine", machine])).unwrap();
    let f = release("8xh100");
    let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
    let sp = p.spread.as_ref().unwrap();
    assert!(p.tables == tables && sp.devices.len() > 1 && p.gpu_total() <= p.free, "{p:?}");
    assert!(p.weights_on_gpu() + tables <= size(&released, &|_| true), "the tables are not among the GPUs' bytes");
    let rest = (size(&released, &|_| true) - tables) as f64 / (1u64 << 30) as f64;
    for machine in ["rtx4080s", "l4"] {
        let r = release(machine).refusal.unwrap_or_else(|| panic!("{machine}: planned"));
        let need = r.what.split("needs about ").nth(1).and_then(|w| w.split(" GiB").next()).and_then(|g| g.parse::<f64>().ok()).unwrap();
        // (the GPU memory it asks is the release's but its tables, 238.7 GiB of bf16 (its experts' 229.7 GiB), packed: not the 335.3 GiB of the files)
        assert!(r.what.contains("of GPU memory at penguin") && need > 0.7 * rest && need < rest + 0.1, "{machine}: {r:?}");
    }
    let _ = (std::fs::remove_dir_all(dir.parent().unwrap()), std::fs::remove_dir_all(rel.parent().unwrap()));
}

/// A plan never holds silently less than asked: `fit --users 4` of DeepSeek-V4.1 on eight H100s (its layers in stages over GPUs, which hold one sequence
/// here) plans one sequence, and says so in words; a plan that holds the users asked says nothing.
#[test]
fn a_staged_plan_says_it_holds_one_sequence() {
    let (text, table) = recorded_release("DeepSeek-V4.1-Flash-1017");
    let dir = model_dir("staged-users", "DeepSeek-V4.1-Flash-1017", &text);
    table.write(&dir.join(crate::sizes::GGUF_TENSORS));
    let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "8xh100", "--users", "4"])).unwrap();
    let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
    assert!(lp.users == 1 && !lp.spread.as_ref().unwrap().cuts.is_empty(), "{lp:?}");
    assert_eq!(
        super::users_note(4, &lp).as_deref(),
        Some(
            "the plan holds 1 of the 4 users asked for at once: its layers in stages over GPUs hold one sequence here (every user's does not fit beside \
                 them, or its stages run one sequence at a time)"
        )
    );
    assert_eq!(super::users_note(1, &lp), None);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    let (qdir, _, _, _) = qx_release("staged-users-qx");
    let f = planned(&args(&["fit", &format!("{}:hummingbird", qdir.to_str().unwrap()), "--machine", "l4", "--users", "4"])).unwrap();
    let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap();
    assert_eq!((lp.users, super::users_note(4, &lp)), (4, None));
    let _ = std::fs::remove_dir_all(qdir.parent().unwrap());
}

/// #614: a model cut into stages holds every user's sequence where they fit beside the stages (each stage each user's keys, values and states of its layers,
/// `Dyn::add_seqs`), and one where they do not, which it says. Qwen3.5-9B at penguin on two 12 GB GeForce cards (a machine of no peer access, made up;
/// one 16 GB card holds it whole since the route's work is the executor's measured one, #1081): for 4 users its two stages hold 4 sequences, four times
/// one's bytes at the same context; for 64 they hold one, and `fit` says why.
#[test]
fn stages_hold_every_users_sequence_where_they_fit() {
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let dir = model_dir("staged-many", "Qwen3.5-9B", &json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap()));
    header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.5-9B").unwrap());
    let gpu = serde_json::json!({"name": "NVIDIA GeForce RTX 4070 SUPER", "cc": [8, 9], "total_gib": 12});
    let machine = dir.parent().unwrap().join("2x4070s.json");
    std::fs::write(&machine, serde_json::json!({"name": "2x4070s", "ram_free_gib": 56, "gpus": [gpu.clone(), gpu]}).to_string()).unwrap();
    let plan = |users: &str| -> LoadPlan {
        let words = ["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", machine.to_str().unwrap(), "--context", "8192", "--users", users];
        let f = planned(&args(&words)).unwrap();
        f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{users} users: {:?}", f.refusal))
    };
    let (one, four, many) = (plan("1"), plan("4"), plan("64"));
    for lp in [&one, &four, &many] {
        assert!(lp.spread.as_ref().is_some_and(|s| s.cuts.len() == 1 && s.devices == vec![0, 1] && !s.across), "{lp:?}");
    }
    assert_eq!((one.users, four.users, four.kv, four.context), (1, 4, 4 * one.kv, one.context));
    assert_eq!(super::users_note(4, &four), None);
    assert_eq!(many.users, 1);
    assert!(super::users_note(64, &many).is_some_and(|n| n.contains("its layers in stages over GPUs hold one sequence here")));
    // (the same cut given by hand, --split and --devices, holds them too; where every user's share does not fit beside its stages, one)
    let cut = four.spread.as_ref().unwrap().cuts[0].to_string();
    let (model, mach) = (format!("{}:penguin", dir.to_str().unwrap()), machine.to_str().unwrap());
    let by_hand = |users: &str| -> LoadPlan {
        let words = ["fit", &model, "--machine", mach, "--context", "8192", "--users", users, "--split", &cut, "--devices", "0,1"];
        let f = planned(&args(&words)).unwrap();
        f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{users} users at {cut}: {:?}", f.refusal))
    };
    let hand = by_hand("4");
    assert_eq!((hand.users, hand.kv), (4, four.kv), "{hand:?}");
    assert_eq!(by_hand("64").users, 1);
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

/// GLM-5.3's release (tests/fixtures/glm_moe_dsa_tensors.json, its headers): each layer's bytes count its latent attention's kv_b_proj and its indexer's
/// products, released in FP8, at the bf16 the loader holds them as (two bytes a value: 23.9 MB more on a layer with its own indexer, 14.7 MB on one
/// lent its picks); a stage begins only at a layer whose indexer is its own (layers 0, 1, 2, then every fourth: `stage_starts`), and the cuts over
/// eight GPUs of 136 GB are at such layers.
#[test]
fn glm53_stages_begin_where_an_indexer_picks() {
    let table = glm53_table();
    let (per, _) = crate::dynamic::split::layer_bytes_table(&table, 78, 100, 100, &|_| true);
    let raw = |l: usize| table.rows.iter().filter(|r| crate::sizes::layer_of(&r.name) == Some(l)).map(|r| r.bytes).sum::<u64>();
    assert_eq!((per[2] - raw(2), per[3] - raw(3)), (28672 * 512 + 4096 * 2048 + 128 * 6144, 28672 * 512));
    let text = fixture("glm_moe_dsa_config.json");
    let starts = sizing::stage_starts(&mc(&text), 78);
    let firsts: Vec<usize> = (0..78).filter(|&l| starts[l]).collect();
    assert_eq!(firsts, [0, 1, 2].into_iter().chain((6..78).step_by(4)).collect::<Vec<usize>>());
    let room: Vec<(i32, u64)> = (0..8).map(|g| (g, 136_000_000_000)).collect();
    let (_, cut, _, _) = crate::dynamic::split::fit_table_with(&table, 78, &room, &[], true, false, &[], &starts, None);
    let (cuts, devices) = cut.expect("eight GPUs of 136 GB hold it");
    assert!(devices.len() > 1 && cuts.iter().all(|&c| starts[c]), "{cuts:?}");
    // (R12, #232: where its GPUs do not hold it, eight of 80 GB (its 704 GiB with its draft layer, 684 of them its experts), its experts in the expert cache as released (its
    // row's `ExpertCache::Release`): every expert in the computer's memory, places for at least a token's on each GPU, each stage beginning at a layer
    // whose indexer is its own (a stage of few layers of experts may hold all of its own); refused with the numbers where the computer's memory does
    // not hold the experts)
    let m = Machine::preset("8xh100").unwrap();
    let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
    let plan = |host: u64| sizing::size_dynamic(&args(&["run", "GLM-5.3"]), "GLM-5.3", &table, None, &mc(&text), "GLM-5.3", &devs, Some(host), &|_| false);
    let p = plan(m.ram_free).unwrap();
    let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.expect("its experts in the computer's memory"));
    assert!(!sp.cuts.is_empty() && sp.cuts.iter().all(|&l| starts[l]), "{:?}", sp.cuts);
    let some = sp.places.iter().all(|&x| (8..=256).contains(&x)) && sp.places.iter().any(|&x| x < 256);
    assert!((c.experts, c.layers) == (256, 75) && some && sp.host_bytes > 600 << 30, "{c:?} {sp:?}");
    let r = plan(256 << 30).unwrap_err();
    // (the model's 75 layers of experts, 675 GiB: its draft layer's are not the model's)
    assert!(
        r.what.starts_with(
            "GLM-5.3 keeps the experts its GPUs do not hold in the computer's memory: they take 675.2 GiB, and 256.0 GiB is free, where it needs "
        ),
        "{r}"
    );
    assert!(r.what.contains(" kept for the system, which --host-margin GIB sets)"), "{r}");
    // (a split asked for at a layer that takes another stage's picks (7: the layer before it, 6, has its indexer's own) is refused by the plan in the loader's words, and one at a
    // layer with its own is not refused for that)
    let cut = |l: usize| {
        let a = args(&["run", "GLM-5.3", "--split", &l.to_string(), "--devices", "0,1"]);
        sizing::size_dynamic(&a, "GLM-5.3", &table, None, &mc(&text), "GLM-5.3", &devs, Some(m.ram_free), &|_| false).err().map(|r| r.what)
    };
    assert_eq!(cut(7).as_deref(), Some("a latent attention model: layer 7 takes the picks of a layer of another stage: a split must keep them together"));
    assert!(!cut(6).is_some_and(|w| w.contains("takes the picks")), "{:?}", cut(6));
}

/// DeepSeek-V4.1's release (tests/fixtures/headers/DeepSeek-V4.1-Flash-1017.json, its files' headers) on its reference machine, eight H100s: its Engram tables
/// (two of 384M rows of 256 in FP8 with their scales, 189 GiB) read by rows on the host, none of the GPUs' bytes; its 40 layers cut over the GPUs only where
/// no layer after a cut reads a compressed part of a layer before it (its kv sources 2, 8, 14, 20 and the candidate source 20: stages begin at 0, 1, 2, 8,
/// 14 or 20), and its experts, which the GPUs do not hold so cut (layers 20-39 are one stage), in the expert cache as released, every one in the computer's
/// memory. A computer of too little memory for its experts refuses it with the numbers.
#[test]
fn deepseek_v41_flash_plans_on_eight_h100s() {
    let h: Value = json::parse(&fixture("headers/DeepSeek-V4.1-Flash-1017.json")).unwrap();
    let text = h.get("config").and_then(Value::as_str).unwrap().to_string();
    let groups: Vec<crate::sizes::Group> = h
        .get("groups")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .map(|g| crate::sizes::Group {
            mask: g.get("mask").and_then(Value::as_str).unwrap().to_string(),
            dtype: g.get("dtype").and_then(Value::as_str).unwrap().to_string(),
            shape: g.get("shape").unwrap().as_u64s().unwrap(),
            bytes: g.get("bytes").and_then(Value::as_u64).unwrap(),
            layers: g.get("layers").unwrap().as_u64s().unwrap().into_iter().map(|l| l as usize).collect(),
            experts: g.get("experts").and_then(Value::as_u64).unwrap() as usize,
        })
        .collect();
    let table = crate::sizes::Table::expand(&groups);
    let starts = sizing::stage_starts(&mc(&text), 40);
    let firsts: Vec<usize> = (0..40).filter(|&l| starts[l]).collect();
    assert_eq!(firsts, [0, 1, 2, 8, 14, 20]);
    // (the tables on the host: both layers' rows and their scales, as stored)
    let host: u64 = table.rows.iter().filter(|r| r.name.contains(".engram.embed.")).map(|r| r.bytes).sum();
    assert_eq!(host, 98_305_579_008 + 3_072_049_344 + 98_308_270_592 + 3_072_133_456);
    assert_eq!(crate::dynamic::tables::off_gpu(&table, &mc(&text)).1, host);
    let m = Machine::preset("8xh100").unwrap();
    let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
    let name = "DeepSeek-V4.1-Flash-1017";
    let plan = |host: u64| sizing::size_dynamic(&args(&["run", name]), name, &table, None, &mc(&text), "DeepSeek-V4.1", &devs, Some(host), &|_| false);
    let p = plan(m.ram_free).unwrap_or_else(|r| panic!("{r:?}"));
    let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.expect("its experts in the computer's memory"));
    assert!(!sp.cuts.is_empty() && sp.cuts.iter().all(|&l| starts[l]), "{:?}", sp.cuts);
    assert!(p.tables == host && sp.devices.len() == sp.cuts.len() + 1 && sp.places.iter().all(|&x| (6..=384).contains(&x)), "{sp:?}");
    assert!((c.experts, c.layers) == (384, 40) && sp.host_bytes > 260 << 30, "{c:?}");
    assert!(p.gpu_total() <= p.free, "{p:?}");
    // (its experts, 40 layers of 384, 268.9 GiB: the computer's memory must hold them)
    let r = plan(200 << 30).unwrap_err();
    assert!(r.what.starts_with("DeepSeek-V4.1-Flash-1017 keeps the experts its GPUs do not hold in the computer's memory: they take "), "{r:?}");
    // (a split asked for inside the layers that read layer 20's parts is refused in the loader's words; one at 20 is not refused for that)
    let cut = |l: usize| {
        let a = args(&["run", name, "--split", &l.to_string(), "--devices", "0,1"]);
        sizing::size_dynamic(&a, name, &table, None, &mc(&text), "DeepSeek-V4.1", &devs, Some(m.ram_free), &|_| false).err().map(|r| r.what)
    };
    assert_eq!(cut(25), Some(crate::dynamic::lower_comp::split_apart_parts(25)));
    assert!(!cut(20).is_some_and(|w| w.contains("compressed part")), "{:?}", cut(20));
}

/// A cluster's machines each keep the experts of their own layers in their own memory (#194): DeepSeek-V4-Flash's 137 GiB of experts over two machines of 120
/// GiB free, where one computer of 120 GiB holds them on no number of GPUs; a machine of less memory is given fewer layers; memories that do not hold them,
/// each its own layers', are refused with what they hold.
#[test]
fn a_clusters_machines_keep_the_experts_of_their_own_layers() {
    let (text, table) = recorded_release("DeepSeek-V4-Flash-0731");
    let name = "DeepSeek-V4-Flash-0731";
    let plan = |rams: &[u64], own: bool| {
        let gpus: Vec<serde_json::Value> = rams
            .iter()
            .map(|r| {
                let mut g = serde_json::json!({"name": "NVIDIA L4", "vendor": "nvidia", "cc": [8, 9], "total_gib": 22.5, "free_gib": 22.0, "cublas": true});
                if own {
                    g["ram_free_gib"] = (*r).into();
                }
                g
            })
            .collect();
        let m = Machine::from_json(&serde_json::json!({"name": "c", "peer": false, "ram_free_gib": rams.iter().min(), "gpus": gpus}).to_string()).unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        sizing::size_dynamic(
            &args(&["serve", name, "--context", "4096", "--users", "1"]),
            name,
            &table,
            None,
            &mc(&text),
            "DeepSeek-V4",
            &devs,
            Some(m.ram_free),
            &|_| false,
        )
    };
    let within = |rams: &[u64]| {
        let p = plan(rams, true).unwrap_or_else(|r| panic!("{rams:?}: {r:?}"));
        let sp = p.spread.expect("in stages");
        assert_eq!((sp.devices.len(), sp.places.len(), sp.host_per_stage.len()), (rams.len(), rams.len(), rams.len()), "{sp:?}");
        assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes, "{sp:?}");
        for (held, ram) in sp.host_per_stage.iter().zip(rams) {
            assert!(*held > 0 && held + crate::plan::host_own(*held) + crate::plan::margin_there(ram << 30) <= ram << 30, "{rams:?}: {sp:?}");
        }
        sp
    };
    let even = within(&[120, 120]);
    // (the same GPUs in one computer: all of the experts in its one memory)
    assert!(plan(&[120, 120], false).unwrap_err().what.contains("keeps the experts its GPUs do not hold in the computer's memory: they take "));
    let uneven = within(&[120, 60]);
    assert!(uneven.cuts[0] > even.cuts[0] && uneven.host_per_stage[1] < even.host_per_stage[1], "{even:?} {uneven:?}");
    within(&[60, 60, 60, 60]);
    let r = plan(&[60, 60], true).unwrap_err();
    assert!(r.what.starts_with("DeepSeek-V4-Flash-0731: each machine keeps the experts of its own layers in its memory: they take "), "{r:?}");
}

/// The plan refuses a split by the rule the loader keeps: a stage begins at a layer whose indexer is its own. On GLM-5.3's random case (a layer of its own and one more, then
/// two that take its picks) `stage_starts` says what the loader says of the stage beginning at each layer, and the words are the loader's.
#[test]
fn the_plans_stage_starts_are_the_loaders() {
    use crate::dynamic::{
        lower::{latent_moe, split_apart_picks},
        Stage,
    };
    let text = fixture("glm_moe_dsa_toy_config.json");
    let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
    let starts = sizing::stage_starts(&mc(&text), 4);
    assert_eq!(starts, [true, true, false, false]);
    for c in 1..4 {
        let loaded = latent_moe(&kinds, vec![1], 4096, &Stage { layers: (c, 4), first: false, last: true });
        assert_eq!(loaded.is_err(), !starts[c], "a stage beginning at layer {c}");
        if let Err(e) = loaded {
            assert_eq!(e.msg, split_apart_picks(c));
        }
    }
}

/// A stage of the expert cache's plan begins only where one may (`places_plan_at`: the layers from each such layer to the next on one GPU), and where
/// every layer may, the plan is `places_plan`'s.
#[test]
fn the_caches_stages_begin_where_one_may() {
    let (dense, moe) = (vec![10u64; 8], (0..8).map(|l| l > 0).collect::<Vec<_>>());
    let room = [(0, 100), (1, 100)];
    let free = sizing::places_plan(&dense, 4, &moe, &room, 2, 64, 4);
    assert_eq!(free, Some((vec![4], vec![0, 1], vec![9, 7])));
    assert_eq!(sizing::places_plan_at(&dense, 4, &moe, &room, 2, 64, 4, &[true; 8]), free);
    let may: Vec<bool> = (0..8).map(|l| l != 4).collect();
    let (cuts, _, places) = sizing::places_plan_at(&dense, 4, &moe, &room, 2, 64, 4, &may).expect("two GPUs hold it");
    assert!(cuts.len() == 1 && cuts[0] != 4 && places.iter().all(|&p| p >= 4), "{cuts:?} {places:?}");
}

/// #194: one placement over a machine of several GPUs and its memory. Made-up machines (two 16 GB GeForce cards, two of 24 GB, four L4s, all three with no
/// peer access as their class has none; eight H100s, the preset; two H100s whose file says they have no peer access) and releases of the dense kinds and of
/// experts, from their recorded headers: a model one GPU holds is on one GPU, the others holding nothing; a larger one is cut into stages by the GPUs'
/// memory, each stage within its GPU's room, the stages' bytes the plan's; every layer across the GPUs only where they reach each other directly and no one
/// GPU holds the model; the experts the GPUs do not hold in the computer's memory. `fit` prints each GPU's part, and its JSON has them.
#[test]
fn a_machine_of_several_gpus_is_one_placement() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-placement-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let machine = |name: &str, gpu: &str, cc: [u32; 2], gib: u32, n: usize, ram: u32, peer: Option<bool>| -> String {
        let gpus: Vec<serde_json::Value> = (0..n).map(|_| serde_json::json!({"name": gpu, "cc": cc, "total_gib": gib})).collect();
        let mut v = serde_json::json!({"name": name, "ram_free_gib": ram, "ram_bandwidth": 60, "cores": 16, "gpus": gpus});
        if let Some(p) = peer {
            v["peer"] = p.into();
        }
        let f = dir.join(format!("{name}.json"));
        std::fs::write(&f, v.to_string()).unwrap();
        f.to_str().unwrap().to_string()
    };
    let geforce16 = machine("2x4080s", "NVIDIA GeForce RTX 4080 SUPER", [8, 9], 16, 2, 192, None);
    let geforce24 = machine("2x4090", "NVIDIA GeForce RTX 4090", [8, 9], 24, 2, 120, None);
    let l4 = machine("4xl4", "NVIDIA L4", [8, 9], 24, 4, 180, None);
    let h100_apart = machine("2xh100-apart", "NVIDIA H100 80GB HBM3", [9, 0], 80, 2, 400, Some(false));
    // (the class's word where a file does not say, the file's where it does; a machine read back as it is written; the presets by their class)
    for f in [&geforce16, &geforce24, &l4, &h100_apart] {
        let m = Machine::from_json(&std::fs::read_to_string(f).unwrap()).unwrap();
        assert!(!m.peer && !Machine::from_json(&m.json().to_string()).unwrap().peer, "{f}");
    }
    assert!(Machine::preset("8xh100").unwrap().peer && !Machine::preset("2x3090").unwrap().peer);
    // (the releases: the Qwen3.5 layout's dense 9B and 27B by their tensors, GLM-5.3-Flash's experts by theirs, DeepSeek-V4-Flash's and Kimi-K3.1-Pro's
    // experts by their recorded headers)
    let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
    let model = |name: &str| -> String {
        let text = match name {
            "Qwen3.5-9B" | "Qwen3.8-27B" => json::to_compact(q35.get(&format!("Qwen/{name}")).unwrap()),
            "GLM-5.3-Flash" => fixture("glm5_next_config.json"),
            _ => recorded_release(name).0,
        };
        let d = model_dir("placement", name, &text);
        match name {
            "Qwen3.5-9B" | "Qwen3.8-27B" => header_only_checkpoint(&d, &qwen35_tensors(name).unwrap()),
            "GLM-5.3-Flash" => header_only_checkpoint(&d, &released_tensors(name).unwrap()),
            _ => recorded_release(name).1.write(&d.join(crate::sizes::GGUF_TENSORS)),
        }
        d.to_str().unwrap().to_string()
    };
    let plan = |model: &str, machine: &str| -> (LoadPlan, Vec<GpuPart>, String, Machine) {
        let f = planned(&args(&["fit", &format!("{model}:penguin"), "--machine", machine])).unwrap();
        let c = f.plan.chosen.clone().unwrap_or_else(|| panic!("{model} on {machine}: {:?}", f.refusal));
        let lp = c.load.clone().expect("the loader's plan");
        let parts = placement_of(&lp, c.placement.as_ref(), &f.machine, f.shape.layers);
        let text = placement_text(Some(&c), &f.machine, f.shape.layers);
        println!("{} on {}:\n{}{text}", crate::cli::short_name(model), f.machine.name, lp.text());
        (lp, parts, text, f.machine)
    };
    let whole_on_one = |parts: &[GpuPart]| {
        parts.iter().filter(|p| p.holds == Holds::Whole).count() == 1 && parts.iter().all(|p| matches!(p.holds, Holds::Whole | Holds::Nothing))
    };
    // (each stage within its GPU's room, and the stages' bytes the plan's: its GPUs' weights and the sequence's bytes, the small tensors that are neither
    // embedding nor head with both ends' stages: `sizing::Ends::once`)
    let stages_fit = |lp: &LoadPlan, m: &Machine| {
        let sp = lp.spread.as_ref().unwrap();
        assert_eq!(sp.stage_bytes.len(), sp.devices.len());
        for (k, &d) in sp.devices.iter().enumerate() {
            assert!(sp.stage_bytes[k] <= dynamic_room_of(m.devices[d as usize].free), "stage {k} on GPU {d}: {} bytes", sp.stage_bytes[k]);
        }
        let more = sp.stage_bytes.iter().sum::<u64>() - (sp.gpu_bytes + lp.kv);
        assert!(more < 1 << 20, "{more}: {}", lp.text());
    };
    let q9 = model("Qwen3.5-9B");
    // (12 GiB of weights at penguin and the engine's work beside them: one 24 GB card holds it, the other nothing; on two 16 GB cards it is cut, both stages
    // within their room, handed over through the computer's memory, the embedding with the first stage and the head with the last)
    let (_, parts, text, _) = plan(&q9, &geforce24);
    assert!(whole_on_one(&parts) && text.contains(": nothing\n") && text.contains("they do not reach each other directly"), "{text}");
    let (lp, parts, text, m) = plan(&q9, &geforce16);
    let sp = lp.spread.clone().unwrap();
    assert!(!sp.across && sp.cuts.len() == 1 && sp.devices == vec![0, 1], "{sp:?}");
    stages_fit(&lp, &m);
    assert!(
        matches!(&parts[0].holds, Holds::Stages { embedding: true, head: false, .. })
            && matches!(&parts[1].holds, Holds::Stages { embedding: false, head: true, .. })
    );
    // (`--devices` alone: the GPUs the plan is made over. The one named holds the model; two named are cut as a machine of those two is; one the machine
    // does not have is refused in words)
    {
        let on = |devices: &str, machine: &str| planned(&args(&["fit", &format!("{q9}:penguin"), "--machine", machine, "--devices", devices]));
        let spread = |f: &Planned| f.plan.chosen.as_ref().unwrap().load.as_ref().unwrap().spread.clone().unwrap();
        let third = spread(&on("2", &l4).unwrap());
        assert!(third.cuts.is_empty() && third.devices == [2], "{third:?}");
        for machine in [&geforce16, &l4] {
            let f = on("0,1", machine).unwrap();
            let sp = spread(&f);
            assert!(!sp.across && sp.devices.len() == sp.cuts.len() + 1 && sp.devices.iter().all(|d| *d < 2), "{sp:?}");
            placement_text(f.plan.chosen.as_ref(), &f.machine, f.shape.layers);
        }
        assert_eq!(spread(&on("0,1", &geforce16).unwrap()), sp);
        // (the commands name the GPUs the plan is on; a pod has its GPUs alone, numbered from 0)
        let run = |f: &Planned| Launch::of(&q9, f.plan.chosen.as_ref().unwrap(), &f.machine).unwrap();
        let one = run(&on("2", &l4).unwrap());
        assert!(one.serve.unwrap().ends_with(" --devices 2") && !one.helm.unwrap().contains("--devices"));
        let q27 = planned(&args(&["fit", &format!("{}:penguin", model("Qwen3.8-27B")), "--machine", &l4, "--devices", "1,2,3"])).unwrap();
        let (cuts, two) = (spread(&q27).cuts, run(&q27));
        assert!(two.serve.unwrap().ends_with(&format!(" --split {},{} --devices 1,2,3", cuts[0], cuts[1])));
        let helm = two.helm.unwrap();
        assert!(helm.contains("gpu.count=3") && helm.contains("\"--devices\",\"0,1,2\""), "{helm}");
        let no = on("0,7", &l4).err().unwrap().what;
        assert!(no.starts_with("--devices names GPU 7: ") && no.ends_with(" has GPUs 0 to 3"), "{no}");
    }
    // (#194, `glyd fit --cluster`: the same model planned for two machines of 12 GiB of GPU memory each is cut in two stages, said a machine
    // a line as `glyd cluster up` gives each its layers; one machine that holds it whole needs no cluster; what the spec refuses)
    {
        let f = planned(&args(&["fit", &format!("{q9}:penguin"), "--cluster", "12:48,12:48"])).unwrap();
        let c = f.plan.chosen.clone().unwrap_or_else(|| panic!("{:?}", f.refusal));
        let (lpc, words) = (c.load.clone().unwrap(), placement_text(Some(&c), &f.machine, f.shape.layers));
        let spc = lpc.spread.clone().unwrap();
        assert!(!f.machine.peer && f.machine.name == CLUSTER_NAME && !spc.across && spc.cuts.len() == 1 && spc.devices == vec![0, 1], "{spc:?}");
        assert!(
            words.starts_with("Plan for a cluster of 2 machines, 2 of them with layers")
                && words.contains(&format!("  machine 1 (12.0 GiB free on its GPU): layers 0-{}, the embedding: ", spc.cuts[0] - 1))
                && words.contains(&format!("  machine 2 (12.0 GiB free on its GPU): layers {}-", spc.cuts[0]))
                && words.contains("hands its rows to the next over the network")
                && words.contains(&format!("  it holds {} request", lpc.users))
                && words.contains(&format!(" at once, each with {} tokens of context\n", lpc.context))
                && !words.contains("GPU 0"),
            "{words}"
        );
        // (#194: the commands that run the plans as planned: the cluster's for the machines, the server's with its cuts and GPUs for two cards of
        // one computer, the chart's; one GPU of one computer names neither cuts nor GPUs)
        let l = Launch::of(&q9, &c, &f.machine).unwrap();
        assert_eq!(
            l.cluster.as_deref(),
            Some(format!("glyd cluster up --model {q9}:penguin --machines 2 --context {} --sessions {}", lpc.context, lpc.users).as_str())
        );
        assert!(l.serve.is_none() && l.helm.is_none() && l.text().starts_with("To run this plan:\n  on the first machine"), "{l:?}");
        let two = planned(&args(&["fit", &format!("{q9}:penguin"), "--machine", &geforce16])).unwrap();
        let (c2, m2) = (two.plan.chosen.clone().unwrap(), two.machine.clone());
        let (l2, sp2) = (Launch::of(&q9, &c2, &m2).unwrap(), c2.load.as_ref().unwrap().spread.clone().unwrap());
        let serve = l2.serve.clone().unwrap();
        assert!(
            serve.starts_with(&format!("glyd serve {q9}:penguin --context ")) && serve.ends_with(&format!(" --split {} --devices 0,1", sp2.cuts[0])),
            "{serve}"
        );
        let helm = l2.helm.clone().unwrap();
        assert!(
            helm.contains("--set gpu.count=2") && helm.contains(&format!("server.extraArgs=[\"--split\",\"{}\",\"--devices\",\"0,1\"]", sp2.cuts[0])),
            "{helm}"
        );
        assert_eq!(l2.json()["serve"].as_str(), Some(serve.as_str()));
        let one = planned(&args(&["fit", &format!("{q9}:penguin"), "--machine", "rtx4090"])).unwrap();
        let l1 = Launch::of(&q9, one.plan.chosen.as_ref().unwrap(), &one.machine).unwrap();
        assert!(
            !l1.serve.as_deref().unwrap().contains("--devices") && l1.helm.as_deref().unwrap().contains("--set gpu.count=1") && l1.cluster.is_none(),
            "{l1:?}"
        );
        // (the same GPUs under the cluster's name and under a computer's, as `--machine` files: a cluster's stage keeps each session's recurrent states a second time
        // (`sizing::marked`), a stage of one computer does not; at a lossless level and at a lossy one)
        for (m, level) in [(&q9, "penguin"), (&model("Qwen3.8-27B"), "linnet")] {
            let [there, here] = [CLUSTER_NAME, "two cards"].map(|name| {
                let file = dir.join(format!("{name}.json"));
                std::fs::write(&file, Machine::cluster("12:48,12:48").unwrap().json().to_string().replace(CLUSTER_NAME, name)).unwrap();
                let f = planned(&args(&["fit", &format!("{m}:{level}"), "--machine", file.to_str().unwrap(), "--context", "4096", "--users", "2"])).unwrap();
                f.plan.chosen.unwrap_or_else(|| panic!("{:?}", f.refusal)).load.unwrap()
            });
            let c = ModelConfig::load(std::path::Path::new(m)).unwrap();
            let states = sizing::lowered("m", &c, 4096).unwrap().states.iter().sum::<usize>() as u64;
            assert!(states > 0 && [&there, &here].iter().all(|p| p.users == 2 && !p.spread.as_ref().unwrap().cuts.is_empty()), "{there:?} {here:?}");
            assert_eq!(there.kv - here.kv, 2 * states, "{level}");
        }
        let big = planned(&args(&["fit", &format!("{q9}:penguin"), "--cluster", "48,48,48"])).unwrap();
        let cb = big.plan.chosen.clone().unwrap();
        let wb = placement_text(Some(&cb), &big.machine, big.shape.layers);
        assert!(wb.contains("one machine holds the whole model: it needs no cluster") && wb.contains(": nothing\n"), "{wb}");
        for (spec, said) in [
            ("16", "1 machines: a cluster is of 2 to 16"),
            ("16,x", "machine 2: GPU memory \"x\" is not a number of GiB"),
            ("16:0,16", "machine 1: computer memory"),
        ] {
            let e = Machine::cluster(spec).unwrap_err();
            assert!(e.contains(said), "{spec}: {e}");
        }
        let both = planned(&args(&["fit", &format!("{q9}:penguin"), "--cluster", "16,16", "--machine", "h100"])).err().unwrap();
        assert!(both.what.contains("--cluster and --machine"), "{}", both.what);
        let three = Machine::cluster("16:32, 24:64 ,8").unwrap();
        assert_eq!((three.devices.len(), three.devices[1].free, three.ram_free), (3, 24 << 30, 32 << 30));
    }
    let cut = sp.cuts[0];
    assert!(
        text.contains("  GPU 0 (NVIDIA GeForce RTX 4080 SUPER, ")
            && text.contains(&format!("layers 0-{}, the embedding: ", cut - 1))
            && text.contains(&format!(": layers {cut}-"))
            && text.contains(", the head: ")
            && text.contains("through the computer's memory"),
        "{text}"
    );
    let q27 = model("Qwen3.8-27B");
    // (about 54 GB: four L4s cut it into stages by their memory; eight H100s hold it on one)
    let (lp, parts, _, m) = plan(&q27, &l4);
    let sp = lp.spread.clone().unwrap();
    assert!(
        !sp.across
            && sp.devices.len() >= 3
            && sp.devices.windows(2).all(|w| w[0] < w[1])
            && parts.iter().filter(|p| matches!(p.holds, Holds::Stages { .. })).count() == sp.devices.len(),
        "{sp:?}"
    );
    stages_fit(&lp, &m);
    // (`--collectives nccl`, #193: every layer across the same four, which do not reach each other, the memory NCCL takes set aside and its time counted; the
    // command says it, and a pod's image has none; a model one GPU holds stays on it, and layers cut by hand are not across)
    {
        let nccl = |name: &str, more: &[&str]| {
            let model = format!("{name}:penguin");
            planned(&args(&[&["fit", &model, "--machine", &l4, "--collectives", "nccl"], more].concat()))
        };
        let f = nccl(&q27, &[]).unwrap();
        let c = f.plan.chosen.as_ref().unwrap();
        let sp = c.load.as_ref().unwrap().spread.as_ref().unwrap();
        assert!(sp.across && sp.nccl && sp.cuts.is_empty() && sp.devices == [0, 1, 2, 3], "{sp:?}");
        let text = placement_text(Some(c), &f.machine, f.shape.layers);
        assert!(text.contains("a slice of every layer (1/4 of the rows") && text.contains("gathered on every GPU by NCCL"), "{text}");
        // (its attentions run by heads, #195: the four GPUs' keys and values are one GPU's, not four times them)
        let of_all = c.load.as_ref().unwrap();
        assert!(of_all.context == lp.context && of_all.users == lp.users && of_all.kv >= lp.kv && of_all.kv < 2 * lp.kv, "{} against {}", of_all.kv, lp.kv);
        let l = Launch::of(&q27, c, &f.machine).unwrap();
        assert!(l.serve.unwrap().ends_with(" --devices 0,1,2,3 --collectives nccl") && l.helm.is_none());
        let mut own = c.load.clone().unwrap();
        own.spread.as_mut().unwrap().nccl = false;
        let (with, without) = (speed_of(&f.shape, &f.machine, 0, c.load.as_ref().unwrap()), speed_of(&f.shape, &f.machine, 0, &own));
        assert!((1.0 / with - 1.0 / without - crate::nccl::step_s(f.shape.layers, 4)).abs() < 1e-9, "{with} {without}");
        let one = nccl(&q9, &[]).unwrap().plan.chosen.unwrap().load.unwrap().spread.unwrap();
        assert!(!one.across && !one.nccl && one.devices.len() == 1, "{one:?}");
        let why = |f: crate::ui::Done<Planned>| f.map_or_else(|r| r.what, |f| f.refusal.map(|r| r.what).unwrap_or_default());
        assert!(why(nccl(&q27, &["--split", "20", "--devices", "0,1"])).contains("--split cuts the layers"));
        let mpi = fit_report(&args(&["fit", &q27, "--machine", &l4, "--collectives", "mpi"])).err().unwrap();
        assert!(mpi.what.contains("own or nccl"), "{}", mpi.what);
        // (`--wide-experts`: the same four GPUs each with a quarter of a layer's experts whole and the exchange's room, more bytes with copies,
        // no speed and no command; copies past a GPU's room, a dense model and the options without each other refused)
        let moe = model("MiniCPM-V-4.7-35B-A3B");
        let of = |more: &[&str]| nccl(&moe, more).map(|f| (f.plan.chosen.as_ref().and_then(|c| c.load.clone()), f));
        let sliced = of(&[]).unwrap().0.unwrap().spread.unwrap();
        assert!(sliced.across && sliced.wide.is_none(), "{sliced:?}");
        let (lp, f) = of(&["--wide-experts"]).unwrap();
        let (lp, c) = (lp.unwrap(), f.plan.chosen.as_ref().unwrap());
        let sp = lp.spread.clone().unwrap();
        let w = sp.wide.unwrap();
        assert!(sp.across && (w.places, w.experts, w.copies) == (64, 256, 0) && w.room == crate::dynamic::wide::room_bytes(sizing::DYN_CHUNK * 8, 4), "{sp:?}");
        assert!(c.unmodelled == Some(WIDE_UNMODELLED) && Launch::of(&moe, c, &f.machine).is_none());
        assert!(lp.text().contains("64 whole experts a layer of 256 on each, 0 of them beside its share"), "{}", lp.text());
        let copied = of(&["--wide-experts", "--expert-copies", "2"]).unwrap().0.unwrap().spread.unwrap();
        assert!(copied.wide.unwrap().places == 66 && copied.stage_bytes[0] > sp.stage_bytes[0], "{copied:?}");
        assert!(why(nccl(&moe, &["--wide-experts", "--expert-copies", "192"])).contains("whole experts of a layer's 256"));
        assert!(why(nccl(&q27, &["--wide-experts"])).contains("it has no experts"));
        assert!(why(nccl(&moe, &["--expert-copies", "2"])).contains("is of --wide-experts"));
    }
    let (_, parts, _, _) = plan(&q27, "8xh100");
    assert!(whole_on_one(&parts) && parts.iter().filter(|p| p.holds == Holds::Nothing).count() == 7);
    // (GLM-5.3-Flash's experts, about 12 GB: on one 24 GB card)
    let (_, parts, _, _) = plan(&model("GLM-5.3-Flash"), &geforce24);
    assert!(whole_on_one(&parts));
    // (DeepSeek-V4-Flash, no one H100 holds it: every layer across the eight, which reach each other; across two that do not, never across; on two
    // 16 GB GeForce cards (192 GiB of memory beside them) its experts in the computer's memory)
    let v4 = model("DeepSeek-V4-Flash-0731");
    let (lp, parts, text, _) = plan(&v4, "8xh100");
    assert!(lp.spread.as_ref().unwrap().across && parts.iter().all(|p| p.holds == Holds::Slice { n: 8 }), "{text}");
    assert!(text.contains("a slice of every layer (1/8 of the rows") && text.contains("over their direct links"), "{text}");
    // (served to four users there: every GPU holds each user's keys, values and states whole beside its slice (#614), each GPU's bytes the plan's)
    let f = planned(&args(&["fit", &format!("{v4}:penguin"), "--machine", "8xh100", "--users", "4"])).unwrap();
    let lp4 = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).expect("a plan for four users");
    let sp4 = lp4.spread.as_ref().unwrap();
    assert!(sp4.across && lp4.users == 4 && lp4.kv == 4 * 8 * (lp.kv / 8), "{}", lp4.text());
    let (lp, _, text, _) = plan(&v4, &h100_apart);
    assert!(!lp.spread.as_ref().unwrap().across, "{text}");
    let (lp, _, text, _) = plan(&v4, &geforce16);
    assert!(!lp.spread.as_ref().unwrap().across && lp.ram_bytes() > 0 && text.contains("  the computer's memory: ") && text.contains(" of experts"), "{text}");
    // (Kimi-K3.1-Pro on eight H100s: every layer across them, its experts in the computer's memory; `fit` prints the parts once, its JSON each GPU's, with
    // the computer's memory and the margin kept for the system)
    let kimi = model("Kimi-K3.1-Pro");
    let (lp, _, _, _) = plan(&kimi, "8xh100");
    assert!(lp.spread.as_ref().unwrap().across && lp.ram_bytes() > 0);
    let r = fit_report(&args(&["fit", &format!("{kimi}:penguin"), "--machine", "8xh100"])).unwrap();
    assert!(
        r.text.matches("Placement on 8 of the 8 GPUs (they reach each other directly):\n").count() == 1 && r.text.contains("kept for the system"),
        "{}",
        r.text
    );
    let gpus = r.json["placement_gpus"]["devices"].as_array().unwrap();
    assert!(r.json["placement_gpus"]["peer"] == true && gpus.len() == 8 && gpus.iter().all(|g| g["holds"] == "slice" && g["bytes"].as_u64().is_some()));
    // (and nothing of it on a machine of one GPU)
    let r = fit_report(&args(&["fit", &format!("{q9}:penguin"), "--machine", "rtx4090"])).unwrap();
    assert!(!r.text.contains("Placement on") && r.json.get("placement_gpus").is_none());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(model_dir("placement", "x", "{}").parent().unwrap());
}

/// #194: a model of the described layers (Granite 4.2, whose row's loader is the dense lowering's) that one GPU does not hold is cut into stages over the
/// GPUs of a machine of several, at penguin and at the lossy levels, as `splitcheck` holds its stages to the one-GPU run's bits; not kept on one GPU with its
/// last layers in the computer's memory while the others hold nothing (what four A10Gs planned before). On one GPU its plan is that GPU's, as before (its last
/// layers there); and where the GPUs of a machine of several do not hold its stages either, one of them with its last layers there, which the placement says.
#[test]
fn described_layers_are_cut_over_gpus_where_one_does_not_hold_them() {
    let dir = std::env::temp_dir().join(format!("glyd-plan-described-machines-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let machine = |name: &str, gib: u32, n: usize| -> String {
        let gpus: Vec<serde_json::Value> = (0..n).map(|_| serde_json::json!({"name": "NVIDIA L4", "cc": [8, 9], "total_gib": gib})).collect();
        let f = dir.join(format!("{name}.json"));
        std::fs::write(&f, serde_json::json!({"name": name, "ram_free_gib": 180, "ram_bandwidth": 60, "cores": 16, "gpus": gpus}).to_string()).unwrap();
        f.to_str().unwrap().to_string()
    };
    let name = "granite-4.2-30b";
    let (text, table) = recorded_release(name);
    let d = model_dir("described-split", name, &text);
    table.write(&d.join(crate::sizes::GGUF_TENSORS));
    let model = d.to_str().unwrap().to_string();
    let plan = |level: &str, machine: &str| -> (LoadPlan, String) {
        let f = planned(&args(&["fit", &format!("{model}:{level}"), "--machine", machine])).unwrap();
        let c = f.plan.chosen.clone().unwrap_or_else(|| panic!("{level} on {machine}: {:?}", f.refusal));
        let lp = c.load.clone().expect("the loader's plan");
        let words = placement_text(Some(&c), &f.machine, f.shape.layers);
        println!("{level} on {}:\n{}{words}", f.machine.name, lp.text());
        (lp, words)
    };
    let staged =
        |lp: &LoadPlan| lp.spread.as_ref().is_some_and(|sp| !sp.cuts.is_empty() && sp.dense == 0 && !sp.across && sp.devices.windows(2).all(|w| w[0] < w[1]));
    // (four 24 GB cards: penguin, about 38 GiB, and every lossy level that one card does not hold, in stages; the placement names each GPU's layers)
    let four = machine("4xl4", 24, 4);
    let (lp, words) = plan("penguin", &four);
    assert!(staged(&lp), "{lp:?}");
    assert!(words.contains(": layers 0-") && words.contains(", the head: ") && !words.contains("the whole model"), "{words}");
    // (one 24 GB card: its last layers in the computer's memory, as before)
    let one = machine("1xl4", 24, 1);
    let (lp, _) = plan("penguin", &one);
    assert!(lp.spread.as_ref().is_some_and(|sp| sp.dense_only()), "{lp:?}");
    // (two 12 GB cards, which do not hold its stages: one of them with its last layers in the computer's memory, which the placement says, not "the whole model")
    let two = machine("2x12", 12, 2);
    let (lp, words) = plan("penguin", &two);
    let sp = lp.spread.clone().unwrap();
    assert!(sp.dense_only() && sp.devices.len() == 1, "{sp:?}");
    assert!(
        words.contains(&format!("every layer but the last {} layers' dense matrices", sp.dense)) && words.contains("of the last layers' dense matrices"),
        "{words}"
    );
    assert!(!words.contains("the whole model"), "{words}");
    // (a model of the described layers with experts, Mellum 2.1, about 15 GiB at penguin: on one 24 GB card whole, as before; on two 12 GB cards, which one
    // does not hold it, in stages with every expert on the GPUs, not on one of them with its experts in the computer's memory; on two 8 GB cards, whose stages do
    // not hold every expert, on one of them with its experts there, as before (no stage beside an expert cache: `Support::stages_cache_experts`); on one 12 GB card too)
    let mellum = "Mellum2.1-12B-A2.5B-Instruct";
    let (text, table) = recorded_release(mellum);
    let md = model_dir("described-split", mellum, &text);
    table.write(&md.join(crate::sizes::GGUF_TENSORS));
    let mellum_plan = |machine: &str| -> LoadPlan {
        let f = planned(&args(&["fit", &format!("{}:penguin", md.to_str().unwrap()), "--machine", machine])).unwrap();
        let lp = f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("Mellum on {machine}: {:?}", f.refusal));
        println!("Mellum penguin on {machine}:\n{}", lp.text());
        lp
    };
    let lp = mellum_plan(&one);
    assert!(lp.spread.as_ref().is_none_or(|sp| sp.cuts.is_empty()) && lp.experts.is_none(), "{}", lp.text());
    let lp = mellum_plan(&two);
    let sp = lp.spread.clone().unwrap_or_else(|| panic!("not in stages: {}", lp.text()));
    assert!(!sp.cuts.is_empty() && sp.host_bytes == 0 && lp.experts.is_none() && sp.devices == [0, 1], "{}", lp.text());
    // (cards whose stages do not hold every expert: never stages beside an expert cache; one of them with its experts in the computer's memory)
    let mut in_ram = 0;
    for m in [machine("2x9", 9, 2), machine("2x10", 10, 2), machine("1x12", 12, 1)] {
        let f = planned(&args(&["fit", &format!("{}:penguin", md.to_str().unwrap()), "--machine", &m])).unwrap();
        let Some(lp) = f.plan.chosen.and_then(|c| c.load) else { continue };
        println!("Mellum penguin on {m}:\n{}", lp.text());
        let cut = lp.spread.as_ref().is_some_and(|sp| !sp.cuts.is_empty());
        assert!(!cut || (lp.experts.is_none() && lp.spread.as_ref().is_some_and(|sp| sp.host_bytes == 0)), "{}", lp.text());
        in_ram += usize::from(!cut && lp.experts.is_some());
    }
    assert!(in_ram >= 2, "{in_ram}");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(d.parent().unwrap());
}
