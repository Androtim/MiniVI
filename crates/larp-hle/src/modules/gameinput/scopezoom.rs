//! The mouse wheel as a rifle scope's zoom.
//!
//! While the player looks through a scope (`super::mouse` decides), the
//! wheel's notches become presses of D-pad Up (zoom in) and Down (zoom out),
//! the title's own pad binds for it, in place of the D-pad Left / Right the
//! wheel sends otherwise. Each notch is one press, held long enough for a
//! frame to see it and released before the next. Nothing waits outside a
//! scope: D-pad Up there is the phone.

/// One notch of a wheel (`WHEEL_DELTA`); finer wheels send parts of it.
const NOTCH: i32 = 120;
const HOLD_US: u64 = 80_000;
const GAP_US: u64 = 50_000;
/// How long the scope has to be up before a press: its camera takes a moment.
const SETTLE_US: u64 = 150_000;
/// Notches kept waiting at most. Short, so a fast spin does not leave the title
/// a long run of presses to get through before it takes the other way.
const MOST: i32 = 3;

pub(super) struct ScopeZoom {
    up_since: Option<u64>,
    /// The part of a notch not yet made up.
    parts: i32,
    /// Notches not yet pressed: positive in, negative out.
    waiting: i32,
    /// The press held now: 1 in, -1 out, 0 none.
    pressing: i32,
    /// When the press held now began, or the last one ended.
    changed: u64,
}

impl ScopeZoom {
    pub(super) const fn new() -> Self {
        Self { up_since: None, parts: 0, waiting: 0, pressing: 0, changed: 0 }
    }

    /// The scope is down: what was waiting is dropped.
    pub(super) fn reset(&mut self) {
        *self = Self::new();
    }

    /// One poll with the scope up, `wheel` the movement since the last (in
    /// `WHEEL_DELTA` units): 1 to press zoom in, -1 zoom out, 0 neither.
    pub(super) fn poll(&mut self, wheel: i32, now: u64) -> i32 {
        let up_since = *self.up_since.get_or_insert(now);
        if now.saturating_sub(up_since) < SETTLE_US {
            return 0;
        }
        self.take(wheel, now);
        if self.pressing != 0 {
            if now.saturating_sub(self.changed) < HOLD_US {
                return self.pressing;
            }
            self.pressing = 0;
            self.changed = now;
            return 0;
        }
        if self.waiting != 0 && now.saturating_sub(self.changed) >= GAP_US {
            self.pressing = self.waiting.signum();
            self.waiting -= self.pressing;
            self.changed = now;
        }
        self.pressing
    }

    fn take(&mut self, wheel: i32, now: u64) {
        if wheel == 0 {
            return;
        }
        if self.parts.signum() != wheel.signum() {
            self.parts = 0;
        }
        self.parts = self.parts.saturating_add(wheel);
        let notches = self.parts / NOTCH;
        self.parts %= NOTCH;
        if notches == 0 {
            return;
        }
        if self.waiting.signum() != notches.signum() {
            self.waiting = 0;
        }
        if self.pressing != 0 && self.pressing != notches.signum() {
            self.pressing = 0;
            self.changed = now;
        }
        self.waiting = self.waiting.saturating_add(notches).clamp(-MOST, MOST);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u64 = 10_000_000;

    /// A scope that has been up long enough to take presses.
    fn settled() -> (ScopeZoom, u64) {
        let mut zoom = ScopeZoom::new();
        assert_eq!(zoom.poll(0, START), 0);
        (zoom, START + SETTLE_US)
    }

    /// The presses made over `for_us`, polled every 4 ms: (count in, count out).
    fn presses(zoom: &mut ScopeZoom, from: u64, for_us: u64) -> (u32, u32) {
        let (mut ins, mut outs, mut was) = (0, 0, 0);
        for at in (from..from + for_us).step_by(4_000) {
            let now = zoom.poll(0, at);
            if now != was {
                ins += u32::from(now == 1);
                outs += u32::from(now == -1);
                was = now;
            }
        }
        (ins, outs)
    }

    #[test]
    fn each_notch_is_one_press_with_a_release_between() {
        let (mut zoom, at) = settled();
        assert_eq!(zoom.poll(3 * NOTCH, at), 1);
        assert_eq!(zoom.poll(0, at + HOLD_US - 1), 1);
        assert_eq!(zoom.poll(0, at + HOLD_US), 0);
        assert_eq!(zoom.poll(0, at + HOLD_US + GAP_US - 1), 0);
        assert_eq!(presses(&mut zoom, at + HOLD_US + GAP_US, 1_000_000), (2, 0));
    }

    #[test]
    fn wheel_down_zooms_out_and_a_turn_back_drops_what_waited() {
        let (mut zoom, at) = settled();
        assert_eq!(zoom.poll(5 * NOTCH, at), 1);
        assert_eq!(zoom.poll(-NOTCH, at + 10_000), 0, "released before the other way");
        assert_eq!(presses(&mut zoom, at + 14_000, 1_000_000), (0, 1));
    }

    #[test]
    fn parts_of_a_notch_add_up_to_one() {
        let (mut zoom, at) = settled();
        assert_eq!(zoom.poll(NOTCH / 2, at), 0);
        assert_eq!(zoom.poll(NOTCH / 2, at + 4_000), 1);
    }

    #[test]
    fn no_press_while_the_scope_comes_in() {
        let mut zoom = ScopeZoom::new();
        assert_eq!(zoom.poll(NOTCH, START), 0);
        assert_eq!(zoom.poll(0, START + SETTLE_US), 0, "the early notch is gone");
    }

    #[test]
    fn nothing_is_left_once_the_scope_is_down() {
        let (mut zoom, at) = settled();
        assert_eq!(zoom.poll(8 * NOTCH, at), 1);
        zoom.reset();
        assert_eq!(presses(&mut zoom, at + 4_000, 2_000_000), (0, 0));
    }

    #[test]
    fn a_spun_wheel_queues_no_more_than_the_cap() {
        let (mut zoom, at) = settled();
        zoom.poll(100 * NOTCH, at);
        let (ins, outs) = presses(&mut zoom, at, 5_000_000);
        assert_eq!((ins, outs), (MOST as u32, 0));
    }
}
