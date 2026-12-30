//! Launches of a pass beside others that need nothing of theirs: on a second stream, between an event that both come after and one that whatever reads them waits for (a graph's edges, where the pass is
//! captured). A layer's shared expert goes there beside its router, its choice and its routed experts, and a small product beside a larger one of the same input. The launches are the ones that the engine's own
//! stream has, on the same buffers, so every bit is the same.
//!
//! What a product adds up in memory it has there apart: the library's workspace and counts (`Room`), and the tiles' (`SkinnyKern::room_beside`). A kernel whose blocks wait for others of its own launch until
//! all of them have run (`DenseHopper::run_step`) never goes there: beside another launch that waits so, neither might have all its blocks on the processors. Which products do is src/dynamic/aside.rs's rule.

use crate::dev::{Buf, Ev, Side};
use crate::ffi::{Result, Stream};
#[cfg(feature = "dev")]
use check::Event;
use std::cell::Cell;

/// The most rows of a pass whose launches go beside others as the engine comes, and the most that a development build's GLYD_ENGINE_ASIDE_ROWS may ask for.
pub(crate) const ROWS: usize = 64;
pub(crate) const MOST: usize = 128;

/// The workspace and the counts that the library's products take.
pub type Room<'a> = (&'a Buf, &'a Buf);

/// Which launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// A layer's shared expert, beside its router and its routed experts.
    SharedExpert,
    /// A product beside a larger one of the same input.
    Product,
}

/// The places taken, [`Place`]: on a whole Hopper GPU (`hopper`), where they were made for, a layer's shared expert. Not a small product, though it was made for the same: neither the launch behind the fork nor the
/// one behind the join can begin before what is queued before it has ended, an event being no kernel, and those two waits are longer than a small product that begins early itself, one behind the other.
/// A shared expert's launches of 1 to 16 rows are such products too, and stay on the engine's own stream for the same reason (`few`; src/dynamic/aside.rs `aside_of`).
/// GLYD_ENGINE_ASIDE (a development build's): 0 none, `shared` and `products` each alone, 1 both on any GPU.
pub(crate) fn asked(switch: Option<&str>, hopper: bool) -> [bool; 2] {
    match switch {
        Some("0") => [false; 2],
        Some("shared") => [true, false],
        Some("products") => [false, true],
        Some("1") => [true; 2],
        _ => [hopper, false],
    }
}

/// Whether products that begin early by themselves go there all the same: only where the switch names the second stream.
fn few(switch: Option<&str>) -> bool {
    matches!(switch, Some("shared" | "1"))
}

/// The most rows of a pass that has launches there, by what a development build asks for.
pub(crate) fn rows(asked: Option<&str>) -> usize {
    asked.and_then(|v| v.parse().ok()).map_or(ROWS, |n: usize| n.min(MOST))
}

/// The second stream, its events and its room.
pub struct Aside {
    side: Side,
    fork: Ev,
    join: Ev,
    ws: Buf,
    done: Buf,
    places: [bool; 2],
    /// The most rows of a pass that has it (`ROWS`).
    rows: usize,
    few: Cell<bool>,
    #[cfg(feature = "dev")]
    check: check::Check,
}

impl Aside {
    /// With `ws` bytes of the library's workspace.
    pub(crate) fn new(places: [bool; 2], ws: usize) -> Result<Aside> {
        Ok(Aside {
            side: Side::new()?,
            fork: Ev::untimed()?,
            join: Ev::untimed()?,
            ws: Buf::zeroed(ws.max(16))?,
            done: Buf::zeroed(4 << 18)?,
            places,
            rows: rows(crate::tune!("GLYD_ENGINE_ASIDE_ROWS").as_deref()),
            few: Cell::new(few(crate::tune!("GLYD_ENGINE_ASIDE").as_deref())),
            #[cfg(feature = "dev")]
            check: Default::default(),
        })
    }

    pub(crate) fn has(&self, place: Place) -> bool {
        #[cfg(feature = "dev")]
        if self.check.off.get() {
            return false;
        }
        self.places[place as usize]
    }

    /// Whether a pass of `n` rows may have launches there. Which of its products may, their kernels say (src/dynamic/aside.rs `stands_aside`).
    pub(crate) fn takes(&self, n: usize) -> bool {
        (1..=self.rows).contains(&n)
    }

    /// Whether the engine was made with `place`, whether or not a check has its launches on the engine's own stream for now.
    pub(crate) fn made_for(&self, place: Place) -> bool {
        self.places[place as usize]
    }

    /// Whether launches go there that would begin early on the engine's own stream.
    pub(crate) fn has_early(&self) -> bool {
        self.few.get()
    }

    pub(crate) fn stream(&self) -> Stream {
        self.side.stream
    }

    pub(crate) fn room(&self) -> Room<'_> {
        (&self.ws, &self.done)
    }

    /// The second stream goes on behind everything that `s` holds by now.
    pub(crate) fn fork(&self, s: Stream, place: Place) -> Result<()> {
        #[cfg(feature = "dev")]
        if self.check.runs_ahead(place) {
            return self.fork.wait(self.side.stream);
        }
        self.fork.record(s)?;
        self.fork.wait(self.side.stream)?;
        #[cfg(feature = "dev")]
        self.check.hold_back(Event::Join, place, self.side.stream)?;
        let _ = place;
        Ok(())
    }

    /// What the second stream holds by now is what `join` waits for.
    pub(crate) fn end(&self) -> Result<()> {
        self.join.record(self.side.stream)
    }

    /// `s` goes on behind both.
    pub(crate) fn join(&self, s: Stream, place: Place) -> Result<()> {
        #[cfg(feature = "dev")]
        if self.check.puts_off(place) {
            return Ok(());
        }
        self.join.wait(s)?;
        #[cfg(feature = "dev")]
        self.check.hold_back(Event::Fork, place, s)?;
        let _ = place;
        Ok(())
    }

    /// `apart`'s launches beside `main`'s, then `read`'s, which read what both wrote; where there is no second stream for them (`a`), `main`'s, then `apart`'s on `s` with `room`, then `read`'s.
    ///
    /// # Safety
    /// Neither of `apart` and `main` reads or writes what the other writes.
    pub(crate) unsafe fn beside(
        a: Option<&Aside>,
        place: Place,
        (s, room): (Stream, Room),
        apart: &mut dyn FnMut(Stream, Room) -> Result<()>,
        main: &mut dyn FnMut() -> Result<()>,
        read: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let Some(a) = a else {
            main()?;
            apart(s, room)?;
            return read();
        };
        a.fork(s, place)?;
        apart(a.stream(), a.room())?;
        a.end()?;
        main()?;
        a.join(s, place)?;
        read()?;
        #[cfg(feature = "dev")]
        a.late(s)?;
        Ok(())
    }
}

/// What a check does with it (`earlycheck --of beside`, src/logits/early.rs).
#[cfg(feature = "dev")]
pub(crate) mod check {
    use super::{Aside, Place};
    use crate::dev::Buf;
    use crate::ffi::{err, Result, Stream};
    use std::cell::{Cell, OnceCell};

    /// A planted fault: one of the two events, and where.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Plant {
        pub place: Place,
        pub event: Event,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Event {
        /// The second stream goes on behind the last fork before this one, and the engine's own is held back behind every join, so that the second one's launches read an input that is not made yet.
        Fork,
        /// The engine's stream waits for the second one only after the launch that reads what it wrote, and the second one is held back long enough that it has not written it by then.
        Join,
    }

    impl Plant {
        /// Every plant, by the name it is asked for.
        pub(crate) const ALL: [(&'static str, Plant); 4] = [
            ("shared-fork", Plant { place: Place::SharedExpert, event: Event::Fork }),
            ("shared-join", Plant { place: Place::SharedExpert, event: Event::Join }),
            ("product-fork", Plant { place: Place::Product, event: Event::Fork }),
            ("product-join", Plant { place: Place::Product, event: Event::Join }),
        ];
    }

    impl Place {
        pub(crate) fn words(self) -> &'static str {
            match self {
                Place::SharedExpert => "a shared expert beside the routed ones",
                Place::Product => "a product beside a larger one",
            }
        }

        /// The stages after which a join that was put off is made up for: a shared expert is added in the next launch; a small product is read a few operations on (a delta rule's gates after its convolution).
        fn late_by(self) -> usize {
            match self {
                Place::SharedExpert => 1,
                Place::Product => 6,
            }
        }
    }

    /// The bytes a held-back stream fills, and how many times: some hundreds of microseconds.
    const FILL: usize = 16 << 20;
    const FILLS: usize = 48;

    #[derive(Default)]
    pub(super) struct Check {
        pub(super) off: Cell<bool>,
        plant: Cell<Option<Plant>>,
        /// Whether a fork was recorded in this pass.
        forked: Cell<bool>,
        /// The stages until a join that was put off is made up for.
        owed: Cell<usize>,
        /// What a stream is held back by, made before a pass: nothing is allocated while a graph is captured.
        slow: OnceCell<Buf>,
        ran: [Cell<usize>; 2],
    }

    impl Check {
        pub(super) fn runs_ahead(&self, place: Place) -> bool {
            let ran = &self.ran[place as usize];
            ran.set(ran.get() + 1);
            self.forked.replace(true) && self.plant.get() == Some(Plant { place, event: Event::Fork })
        }

        /// Under the plant of `event`: `s` has some work of its own first. The second stream there, where its place is the plant's; the engine's own behind the joins of every place, since the fork before the
        /// plant's may be another place's.
        pub(super) fn hold_back(&self, event: Event, place: Place, s: Stream) -> Result<()> {
            if !self.plant.get().is_some_and(|p| p.event == event && (event == Event::Fork || p.place == place)) {
                return Ok(());
            }
            let Some(b) = self.slow.get() else { return err("a stream held back by a buffer that was not made") };
            (0..FILLS).try_for_each(|_| b.fill_async(0, s))
        }

        pub(super) fn puts_off(&self, place: Place) -> bool {
            let off = self.plant.get() == Some(Plant { place, event: Event::Join });
            if off {
                self.owed.set(place.late_by());
            }
            off
        }
    }

    impl Aside {
        /// Nothing goes beside anything from here on, or again what did. A graph keeps the launches it was captured with.
        pub(crate) fn leave_out(&self, out: bool) {
            self.check.off.set(out);
        }

        /// From here on launches go beside others at 1 to 16 rows too, or as the switch says.
        pub(crate) fn early_too(&self, too: bool) {
            self.few.set(too || super::few(crate::tune!("GLYD_ENGINE_ASIDE").as_deref()));
        }

        pub(crate) fn plant(&self, plant: Option<Plant>) -> Result<()> {
            if plant.is_some() && self.check.slow.get().is_none() {
                let _ = self.check.slow.set(Buf::new(FILL)?);
            }
            self.check.plant.set(plant);
            Ok(())
        }

        /// How many times launches went beside others since this was asked last, by place.
        pub(crate) fn ran(&self) -> [(Place, usize); 2] {
            [Place::SharedExpert, Place::Product].map(|p| (p, self.check.ran[p as usize].take()))
        }

        /// A pass begins, or a graph's.
        pub(crate) fn begin(&self) {
            self.check.forked.set(false);
            self.check.owed.set(0);
        }

        /// A stage is over: a join that was put off is made up for once its reader has read.
        pub(crate) fn late(&self, s: Stream) -> Result<()> {
            match self.check.owed.get() {
                0 => Ok(()),
                n => {
                    self.check.owed.set(n - 1);
                    if n == 1 {
                        self.join.wait(s)
                    } else {
                        Ok(())
                    }
                }
            }
        }

        /// The pass's layers are over: nothing of the second stream is left behind.
        pub(crate) fn settle(&self, s: Stream) -> Result<()> {
            if self.check.owed.replace(0) > 0 {
                self.join.wait(s)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a whole Hopper GPU alone, unless a development build asks for one place, for both or for none.
    #[test]
    fn the_places_are_a_whole_hopper_gpus() {
        assert_eq!(asked(None, true), [true, false]);
        assert_eq!(asked(None, false), [false, false]);
        assert_eq!(asked(Some("0"), true), [false, false]);
        assert_eq!(asked(Some("shared"), true), [true, false]);
        assert_eq!(asked(Some("products"), true), [false, true]);
        assert_eq!(asked(Some("1"), false), [true, true]);
        assert_eq!([None, Some("0"), Some("products"), Some("shared"), Some("1")].map(few), [false, false, false, true, true]);
        assert_eq!((Place::SharedExpert as usize, Place::Product as usize), (0, 1), "`asked` names them in this order");
        assert_eq!([None, Some("96"), Some("128"), Some("176"), Some("0"), Some("many")].map(rows), [64, 96, 128, 128, 0, 64]);
    }
}
