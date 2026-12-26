//! The prompts of a pass whose rows one launch of a recurrent layer's or an attention's kernels takes together: which rows of the pass are each one's and where its state is, in the launch's own arguments
//! (kernels/causal_conv.h `Prompts`), so that nothing is copied to the GPU for them. A block works on one prompt's rows and on that prompt's state, as in a launch for it alone, so a
//! prompt's outputs and its state after are the same bits however many share the launch. What it saves is the waiting: a launch for each prompt begins when the one before it has ended, though
//! each leaves half of a large GPU's shared memory unused.

use std::cmp::Reverse;

/// The most prompts a launch takes (kernels/causal_conv.h).
pub(crate) const PROMPTS: usize = 16;

/// A prompt's rows in a pass: the first of them, how many they are, and the address of the state they go on from; for an attention that of the sequence's block table (0: none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub row: usize,
    pub rows: usize,
    pub state: u64,
}

/// The rows of `runs`, in the order of the pass, as stretches of rows without a gap: the first row of each and how many, for a kernel that takes each row by itself.
pub(crate) fn adjoining(runs: &[Run]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for r in runs {
        match out.last_mut() {
            Some((row, rows)) if *row + *rows == r.row => *rows += r.rows,
            _ => out.push((r.row, r.rows)),
        }
    }
    out
}

/// The prompts of one launch, whose grid has an axis of places over the rows of all of them: a convolution's runs of rows, the delta rule's chunks.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prompts {
    k: i32,
    row: [i32; PROMPTS],
    rows: [i32; PROMPTS],
    first: [i32; PROMPTS + 1],
    state: [u64; PROMPTS],
}

const _: () = assert!(std::mem::size_of::<Prompts>() == 328, "kernels/causal_conv.h has the same");

impl Prompts {
    /// The launches that take `runs`, places of `cut` rows each: a launch takes the next of them while it has fewer than `PROMPTS` and no more than `room` places. The longest come first, so that of
    /// more prompts than the GPU holds beside one another a long one does not begin last.
    pub(crate) fn launches(runs: &[Run], cut: usize, room: usize) -> Vec<Prompts> {
        Prompts::launches_by(runs, |r| r.div_ceil(cut), room)
    }

    /// `launches` where a prompt of r rows has `places(r)` places.
    pub(crate) fn launches_by(runs: &[Run], places_of: impl Fn(usize) -> usize, room: usize) -> Vec<Prompts> {
        let mut runs = runs.to_vec();
        runs.sort_by_key(|r| Reverse(r.rows));
        let mut out: Vec<Prompts> = Vec::new();
        for r in runs {
            let places = places_of(r.rows);
            debug_assert!(places <= room, "a prompt of {} rows has {places} places where a launch has {room}", r.rows);
            if out.last().is_none_or(|p| p.k as usize == PROMPTS || p.places() as usize + places > room) {
                out.push(Prompts { k: 0, row: [0; PROMPTS], rows: [0; PROMPTS], first: [0; PROMPTS + 1], state: [0; PROMPTS] });
            }
            let p = out.last_mut().expect("one was put there");
            let i = p.k as usize;
            (p.row[i], p.rows[i], p.state[i]) = (r.row as i32, r.rows as i32, r.state);
            p.first[i + 1] = p.first[i] + places as i32;
            p.k += 1;
        }
        // (development: GLYD_ENGINE_PROMPTS_AT_ONCE=astray, a planted mistake: two prompts of a launch have a wrong state)
        if crate::tune!("GLYD_ENGINE_PROMPTS_AT_ONCE").as_deref() == Some("astray") {
            out.iter_mut().filter(|p| p.k > 1).for_each(|p| p.state.swap(0, 1));
        }
        out
    }

    /// The places of all of its prompts.
    pub(crate) fn places(&self) -> u32 {
        self.first[self.k as usize] as u32
    }

    /// Its prompts.
    pub(crate) fn count(&self) -> u32 {
        self.k as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(rows: &[usize]) -> Vec<Run> {
        let mut at = 0;
        let one = |(i, &n): (usize, &usize)| {
            at += n;
            Run { row: at - n, rows: n, state: 1000 + i as u64 }
        };
        rows.iter().enumerate().map(one).collect()
    }

    /// Every prompt is in one launch, once, with its own rows and its own state, and its places hold its rows; no launch has more than its room.
    #[test]
    fn every_prompt_is_in_one_launch_with_its_own_state() {
        let many: Vec<usize> = (0..40).map(|i| 65 + 37 * i % 900).collect();
        let few = [1100usize, 65, 300, 128];
        let sets = [(&few[..], 64, 32), (&few[..], 64, 18), (&many[..], 64, 32), (&many[..], 16, usize::MAX), (&[5, 2043, 1, 17][..], 16, usize::MAX)];
        for (rows, cut, room) in sets {
            let runs = runs(rows);
            let launches = Prompts::launches(&runs, cut, room);
            let mut seen = Vec::new();
            for p in &launches {
                assert!((1..=PROMPTS as u32).contains(&p.count()) && p.places() as usize <= room, "{p:?}");
                for i in 0..p.k as usize {
                    assert_eq!((p.first[i + 1] - p.first[i]) as usize, (p.rows[i] as usize).div_ceil(cut));
                    seen.push(Run { row: p.row[i] as usize, rows: p.rows[i] as usize, state: p.state[i] });
                }
            }
            assert!(seen.windows(2).all(|w| w[0].rows >= w[1].rows), "the longest first: {seen:?}");
            seen.sort_by_key(|r| r.row);
            assert_eq!(seen, runs);
        }
    }

    /// Two prompts that fit share a launch, and what does not fit is the next one's.
    #[test]
    fn a_launch_takes_as_many_as_it_has_room_for() {
        let counts = |rows: &[usize], room| Prompts::launches(&runs(rows), 64, room).iter().map(Prompts::count).collect::<Vec<_>>();
        assert_eq!(counts(&[1024, 1024], 32), [2]);
        assert_eq!(counts(&[1024, 1025], 32), [1, 1]);
        assert_eq!(counts(&[65; 17], 64), [16, 1]);
        assert!(counts(&[], 32).is_empty());
    }

    /// Of a pass's prompts with a gap where one runs by itself, the rows a kernel takes one by one: a stretch for those that adjoin, each row once.
    #[test]
    fn prompts_that_adjoin_are_one_stretch_of_rows() {
        let all = runs(&[130, 40, 200, 1, 90]);
        assert_eq!(adjoining(&all), [(0, 461)]);
        let some: Vec<Run> = all.iter().filter(|r| r.rows > 1).copied().collect();
        assert_eq!(adjoining(&some), [(0, 370), (371, 90)]);
        assert!(adjoining(&[]).is_empty());
    }

    /// An attention's launch: a prompt has as many places as its packed rows fill blocks, whatever stands beside it, and the prompts' table has room for its block table's address.
    #[test]
    fn an_attentions_blocks_are_each_prompts_own() {
        // (two query heads a key head, 64 packed rows a block)
        let all = runs(&[33, 32, 500]);
        let launches = Prompts::launches_by(&all, |rows| (2 * rows).div_ceil(64), usize::MAX);
        assert_eq!(launches.len(), 1);
        let p = &launches[0];
        assert_eq!((p.places(), &p.first[..4], &p.rows[..3]), (16 + 2 + 1, &[0, 16, 18, 19][..], &[500, 33, 32][..]));
        assert_eq!((&p.row[..3], &p.state[..3]), (&[65, 0, 33][..], &[1002, 1000, 1001][..]));
    }
}
