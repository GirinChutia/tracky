//! Runs the core as a tracker would and checks what must hold on every frame.

mod common;

use common::{SEPARATED, Tracker, scene};
use tracky_core::overlap::Gating;
use tracky_core::tracks::{TrackState, Tracks};

/// Every field of every track, floats as bits.
fn snapshot(t: &Tracks) -> Vec<u64> {
    let mut all = Vec::new();
    for row in 0..t.len() {
        all.extend([
            t.id()[row] as u64,
            t.state()[row] as u64,
            u64::from(t.score()[row].to_bits()),
            t.class_id()[row] as u64,
            t.det_index()[row] as u64,
            u64::from(t.hits()[row]),
            t.start_time()[row].to_bits(),
            t.last_seen()[row].to_bits(),
        ]);
        for c in [t.cx(), t.cy(), t.w(), t.h()] {
            for v in [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv] {
                all.push(u64::from(v[row].to_bits()));
            }
        }
    }
    all
}

#[test]
fn a_few_hundred_frames_keep_the_invariants() {
    for seed in 0..3 {
        run(seed);
    }
}

fn run(seed: u64) {
    let mut all_pairs = Tracker::new(Gating::AllPairs);
    let mut sorted = Tracker::new(Gating::Sorted);
    let mut object_id = [None; SEPARATED];
    let mut previous: Vec<i64> = Vec::new();
    let mut newest = 0;
    let (mut lost, mut removed, mut recovered) = (0, 0, 0);
    let mut unseen = [false; SEPARATED];

    for (f, frame) in scene(seed, 400).iter().enumerate() {
        all_pairs.step(frame);
        sorted.step(frame);
        let t = &all_pairs.tracks;
        assert_eq!(
            snapshot(t),
            snapshot(&sorted.tracks),
            "gating differs at {f}"
        );

        assert!(t.id().windows(2).all(|w| w[0] < w[1]), "ids at {f}");
        for &id in t.id() {
            assert!(
                previous.contains(&id) || id > newest,
                "id {id} reused at {f}"
            );
        }
        removed += previous.iter().filter(|id| !t.id().contains(id)).count();
        previous.clear();
        previous.extend_from_slice(t.id());
        newest = newest.max(t.id().last().copied().unwrap_or(0));

        let mut taken = vec![false; frame.truth.len()];
        for &d in t.det_index() {
            if d >= 0 {
                assert!(!taken[d as usize], "detection {d} used twice at {f}");
                taken[d as usize] = true;
            }
        }
        assert!(taken.iter().all(|&x| x), "a detection was dropped at {f}");
        lost += t.state().iter().filter(|&&s| s == TrackState::Lost).count();

        all_pairs.tracks.write_boxes(&mut all_pairs.boxes);
        let b = all_pairs.boxes.as_ref();
        let t = &all_pairs.tracks;
        assert_eq!(b.len(), t.len());
        for i in 0..b.len() {
            let edges = [b.x1[i], b.y1[i], b.x2[i], b.y2[i]];
            assert!(edges.iter().all(|v| v.is_finite()), "box at {f}: {edges:?}");
            assert!(
                edges[2] > edges[0] && edges[3] > edges[1],
                "box at {f}: {edges:?}"
            );
        }

        let mut seen = [false; SEPARATED];
        for (d, &truth) in frame.truth.iter().enumerate() {
            let Some(k) = truth else { continue };
            seen[k] = true;
            let row = t.det_index().iter().position(|&x| x == d as i32);
            let id = t.id()[row.expect("every detection belongs to a track")];
            assert_eq!(
                *object_id[k].get_or_insert(id),
                id,
                "object {k} changed id at {f}"
            );
        }
        for k in 0..SEPARATED {
            recovered += usize::from(unseen[k] && seen[k]);
            unseen[k] = !seen[k];
        }
    }
    // The scene did exercise what it is meant to.
    assert!(lost > 100, "lost {lost}");
    assert!(removed > 100, "removed {removed}");
    assert!(recovered > 100, "recovered {recovered}");
}
