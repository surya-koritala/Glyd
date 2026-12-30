//! Which GPUs take the kernels and the rules of passes that were written for a whole Hopper GPU, in one table: a GPU of that generation with fewer processors, and every other class, keeps what it had, and so
//! do exact replies. Each rule is said and tested where it is made; here is that none of them is missing one of the two.

use crate::fold::gpu_code;
use crate::kern::{causal_conv, glm, mamba2, mla_tiles, prompt_attn, qwen35, small_linear, step_attn};

/// A GPU: its compute capability, processors and name.
type Gpu = ((i32, i32), i32, &'static str);

/// A rule of the table: what it chooses, whether a GPU takes it, and the classes beside Hopper that take it too.
struct Part {
    name: &'static str,
    takes: fn(Gpu) -> bool,
    also: &'static [&'static str],
}

fn code((cc, _, name): Gpu) -> i64 {
    gpu_code(cc, name)
}

/// A layer of experts such as that launch takes.
const ROUND: crate::experts_tile::Layer = crate::experts_tile::Layer { layout: 0, experts: 128, hidden: 2688, inter: 1856, gated: false, second: true };

const PARTS: [Part; 23] = [
    Part { name: "the products of 1 to 16 rows by a shared tile", takes: |(cc, sms, _)| crate::skinny::first_measured(cc, sms), also: &[] },
    Part { name: "the products of 1 to 16 rows by the smaller matrices", takes: |(cc, sms, _)| crate::skinny::first_measured(cc, sms), also: &[] },
    Part {
        name: "the products of 17 to 128 rows by tiles of as many rows",
        takes: |(cc, sms, _)| crate::dense_hopper::tiled_steps(cc, sms, crate::dense_hopper::Steps::of(None)),
        also: &[],
    },
    Part { name: "the products of a prompt's many rows", takes: |(cc, sms, _)| crate::dense_hopper::measured(cc, sms), also: &[] },
    Part { name: "the experts' products of many rows", takes: |g| crate::experts_hopper::rows_of(code(g), g.1.into()).is_some(), also: &[] },
    Part {
        name: "the experts of a round of replies in one launch",
        takes: |g| crate::experts_tile::rows_of(code(g), g.1.into(), &ROUND, 6).is_some(),
        also: &[],
    },
    Part {
        name: "a layer's gated experts in one launch",
        takes: |g| crate::experts_core::pairs_an_expert(code(g), g.1.into()).is_some(),
        also: &["NVIDIA L4", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L40S"],
    },
    Part { name: "a draft head's passes behind the step", takes: |g| super::follow::behind_on(code(g), g.1.into()), also: &[] },
    Part { name: "the mix by parts", takes: |g| crate::mix_parts::rows_of(code(g), g.1.into()) > 0, also: &["NVIDIA GeForce RTX 4080 SUPER"] },
    Part { name: "the mix of a pass of many rows", takes: |g| crate::mix_parts::many::many_on(code(g), g.1.into()), also: &[] },
    Part { name: "the mix by matrices in plain bf16", takes: |g| crate::mix_parts::plain::plain_on(code(g), g.1.into()), also: &[] },
    Part { name: "a prompt's scan by chunks", takes: |(cc, sms, _)| mamba2::beside_on(cc, sms), also: &[] },
    Part {
        name: "a prompt's delta rule in two passes",
        takes: |g| qwen35::two_passes(code(g), g.1, false),
        also: &["NVIDIA L4", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L40S"],
    },
    Part { name: "a prompt's delta rule with a decay a channel in two passes", takes: |(cc, sms, _)| glm::two_passes(cc, sms, false), also: &[] },
    Part { name: "the attention of a step's rows", takes: |(cc, sms, _)| step_attn::class_takes(cc, sms), also: &[] },
    Part { name: "an attention over latents in tiles", takes: |(cc, sms, _)| mla_tiles::class_takes(cc, sms), also: &[] },
    Part {
        name: "a prompt's attention in tiles",
        takes: |g| prompt_attn::tiles_on(code(g), g.1),
        also: &["NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation"],
    },
    Part { name: "a prompt's rows under an indexer's budget in tiles", takes: |g| prompt_attn::by_position_on(code(g), g.1), also: &[] },
    Part { name: "prompts that share a pass by its cost", takes: |g| super::rows::shares_by_cost(code(g), g.1), also: &[] },
    Part {
        name: "a prompt's short convolutions in runs of its rows",
        takes: |g| causal_conv::across_rows(code(g), g.1.into()),
        also: &["NVIDIA L4", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L40S"],
    },
    Part {
        name: "eight rows a block of a small matrix's product",
        takes: |g| small_linear::many_rows(code(g), g.1.into()),
        also: &["NVIDIA L4", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L40S"],
    },
    Part {
        name: "the experts' prompt kernel",
        takes: |g| crate::fold::prompt_kernel_on(code(g), g.1.into()),
        also: &["NVIDIA L4", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation"],
    },
    Part { name: "every guess of a draft head for every sequence", takes: |g| super::takes_every_guess(code(g), g.1), also: &[] },
];

const OTHERS: [Gpu; 10] = [
    ((8, 9), 58, "NVIDIA L4"),
    ((8, 9), 80, "NVIDIA GeForce RTX 4080 SUPER"),
    ((8, 9), 142, "NVIDIA L40S"),
    ((8, 9), 142, "NVIDIA L40"),
    ((8, 9), 142, "NVIDIA RTX 6000 Ada Generation"),
    ((8, 0), 108, "NVIDIA A100-SXM4-40GB"),
    ((8, 6), 72, "NVIDIA A10G"),
    ((10, 0), 148, "NVIDIA B200"),
    ((12, 0), 168, "NVIDIA GeForce RTX 5090"),
    ((12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition"),
];

/// Every whole Hopper GPU takes each of them, none with fewer processors than an H100 PCIe does, and another class only what the table says it takes.
#[test]
fn a_part_for_a_whole_hopper_gpu_is_taken_by_no_other() {
    for p in &PARTS {
        for (name, sms) in [("NVIDIA H100 PCIe", 114), ("NVIDIA H100 80GB HBM3", 132), ("NVIDIA H200", 132), ("NVIDIA GH200 480GB", 132)] {
            assert!((p.takes)(((9, 0), sms, name)), "{}: {name}", p.name);
        }
        for sms in [16, 26, 46, 60, 78, 96, 113] {
            assert!(!(p.takes)(((9, 0), sms, "NVIDIA H100 PCIe")), "{}: a Hopper GPU of {sms} processors", p.name);
        }
        for g in OTHERS {
            assert_eq!((p.takes)(g), p.also.contains(&g.2), "{}: {}", p.name, g.2);
        }
    }
}

/// A card with the largest Ada chip is known by its generation, processors and memory bus, whatever it is called, and takes the choices an L40S's times made; no other card changes its own.
#[test]
fn a_large_ada_card_is_known_by_its_numbers() {
    use crate::fold::large_ada;
    for (name, sms, bus, large) in [
        ("NVIDIA L40S", 142, 384, true),
        ("NVIDIA L40", 142, 384, true),
        ("NVIDIA RTX 6000 Ada Generation", 142, 384, true),
        // (fewer processors, or a narrower bus, is another measurement)
        ("NVIDIA RTX 5880 Ada Generation", 110, 384, false),
        ("NVIDIA RTX 5000 Ada Generation", 100, 256, false),
        ("NVIDIA RTX 4500 Ada Generation", 60, 192, false),
        ("NVIDIA RTX 4000 SFF Ada Generation", 48, 160, false),
        ("NVIDIA L4", 58, 192, false),
        ("NVIDIA GeForce RTX 4090", 128, 384, false),
        ("NVIDIA GeForce RTX 4080 SUPER", 80, 256, false),
    ] {
        assert_eq!(large_ada(gpu_code((8, 9), name), sms, bus), large, "{name}");
    }
    for (cc, name, sms, bus) in
        [((8, 0), "NVIDIA A100-SXM4-80GB", 108, 5120), ((9, 0), "NVIDIA H200", 132, 6144), ((12, 0), "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188, 512)]
    {
        assert!(!large_ada(gpu_code(cc, name), sms, bus), "{name}");
    }
    for name in ["NVIDIA L40", "NVIDIA RTX 6000 Ada Generation"] {
        let code = gpu_code((8, 9), name);
        let experts = |by_chip| crate::experts_core::pairs_an_expert(crate::experts_core::code_with(code, by_chip), 142);
        let mix = |by_chip| crate::mix_parts::rows_with(crate::mix_parts::rows_of(code, 142), by_chip);
        assert_eq!((experts(false), mix(false)), (None, 0), "{name}: by its name");
        assert_eq!(experts(true), crate::experts_core::pairs_an_expert(gpu_code((8, 9), "NVIDIA L40S"), 142), "{name}");
        assert_eq!(mix(true), crate::mix_parts::ROWS_MOST, "{name}");
    }
}

/// Exact replies take none of those that move a sum's last bits by a rule of their own. (The matrices' products are another function there, `Dyn::lin_exact`, which asks none of these rules, and a model's drafts do not run.)
#[test]
fn exact_replies_take_no_part_of_other_bits() {
    for sms in [114, 132] {
        let h100 = gpu_code((9, 0), "NVIDIA H100 PCIe");
        assert!(!qwen35::two_passes(h100, sms, true) && !glm::two_passes((9, 0), sms, true));
        assert!(prompt_attn::exact_keeps(h100));
        let from = crate::experts_hopper::rows_of(h100, sms.into());
        for rows in [1, 16, 64, 256, 4096, 8192] {
            for (may, asked) in [(false, false), (true, false), (false, true), (true, true)] {
                assert!(!crate::experts_hopper::takes(from, rows, may, asked, true), "{rows} rows");
            }
        }
    }
    assert!(super::follow::never_follows(true).is_some());
}
