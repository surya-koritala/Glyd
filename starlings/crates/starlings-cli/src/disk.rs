//! What the disk of this machine costs a cluster: every key, member and permission is on it before
//! anybody is told of it, so a disk that takes long for each of these writes makes a start long.
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

/// The time of one synced write from which a person notices: a few milliseconds are usual, and a
/// new cluster makes some thirty of them.
const SLOW: Duration = Duration::from_millis(100);

/// `writes` synced writes to the state directory took `time`. Where that is long the screen says
/// so, once for each run of the program.
pub(crate) fn took(writes: u32, time: Duration) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if let Some(words) = words(writes, time)
        && !SAID.swap(true, Ordering::Relaxed)
    {
        println!("{words}");
    }
}
fn words(writes: u32, time: Duration) -> Option<String> {
    let each = time / writes.max(1);
    (each >= SLOW).then(|| {
        format!(
            "This computer's disk is slow now: it takes {:.1} s to save one thing safely, where a \
             few thousandths are usual. The cluster waits for it at each step, so this takes \
             longer; --state-dir puts the cluster's files on another disk.",
            each.as_secs_f64()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_disk_is_called_slow_by_the_time_of_one_write() {
        assert_eq!(words(2, Duration::from_millis(10)), None);
        assert_eq!(words(6, Duration::from_millis(590)), None);
        assert_eq!(words(0, Duration::ZERO), None);
        let said = words(2, Duration::from_millis(1400)).unwrap();
        assert!(said.contains("takes 0.7 s to save one thing"), "{said}");
    }
}
