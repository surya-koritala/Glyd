//! In how many rows the steps of rows that decode really ran: the size of the graph that each one took (`Dyn::rows_bucket`), and how many of its rows were tokens and no padding, in a development build asked for it
//! (GLYD_ENGINE_STEP_SIZES=1). Every `EVERY` steps the counts of those steps are said, a size after another.

use std::cell::RefCell;
use std::collections::BTreeMap;

/// The steps of a report.
const EVERY: usize = 256;

/// By size: the steps, and their rows together.
type Sizes = BTreeMap<usize, (usize, usize)>;

thread_local!(static SIZES: RefCell<(Option<bool>, Sizes)> = RefCell::default());

/// A step of `n` rows that decode ran in `size`.
pub fn step(n: usize, size: usize) {
    let said = SIZES.with_borrow_mut(|(on, sizes)| {
        if !*on.get_or_insert_with(|| std::env::var("GLYD_ENGINE_STEP_SIZES").is_ok_and(|v| v == "1")) {
            return None;
        }
        let of = sizes.entry(size).or_default();
        *of = (of.0 + 1, of.1 + n);
        (sizes.values().map(|s| s.0).sum::<usize>() == EVERY).then(|| words(&std::mem::take(sizes)))
    });
    if let Some(w) = said {
        eprintln!("{w}");
    }
}

/// The line of a report.
fn words(sizes: &Sizes) -> String {
    let of: Vec<String> = sizes.iter().map(|(size, (steps, rows))| format!("{size}: {steps} steps of {:.1} rows", *rows as f64 / *steps as f64)).collect();
    format!("glyd: the last {} steps by the rows they ran in: {}", sizes.values().map(|s| s.0).sum::<usize>(), of.join(", "))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_report_names_each_size_its_steps_and_their_rows() {
        let sizes = super::Sizes::from([(160, (2, 299)), (64, (1, 60))]);
        assert_eq!(super::words(&sizes), "glyd: the last 3 steps by the rows they ran in: 64: 1 steps of 60.0 rows, 160: 2 steps of 149.5 rows");
    }
}
