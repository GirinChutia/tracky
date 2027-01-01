//! Behaviour of the HOTA, CLEAR MOT and IDF1 evaluator.

#![allow(clippy::float_cmp)] // Exact counts and perfect scores are checked as 1.0.

use std::fs;
use std::path::PathBuf;

use tracky_eval::{
    Error, EvalConfig, Frame, Geometry, evaluate, evaluate_mot, evaluate_sequences,
    linear_sum_assignment, parse_mot_text,
};

fn config() -> EvalConfig {
    EvalConfig::default()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

fn approx(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() < tolerance,
        "{a} != {b} (tolerance {tolerance})"
    );
}

fn axis(id: i64, x1: f64, y1: f64, x2: f64, y2: f64) -> (i64, [f64; 4]) {
    (id, [x1, y1, x2, y2])
}

#[test]
fn perfect_tracking_scores_one() {
    let gt = vec![
        Frame::axis_aligned([
            axis(1, 0.0, 0.0, 10.0, 10.0),
            axis(2, 20.0, 20.0, 40.0, 60.0),
        ]),
        Frame::axis_aligned([
            axis(1, 0.0, 0.0, 10.0, 10.0),
            axis(2, 20.0, 20.0, 40.0, 60.0),
        ]),
    ];
    let pred = gt.clone();
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.hota, 1.0);
    assert_eq!(result.deta, 1.0);
    assert_eq!(result.assa, 1.0);
    assert_eq!(result.loca, 1.0);
    assert_eq!(result.mota, 1.0);
    assert_eq!(result.motp, 1.0);
    assert_eq!(result.idf1, 1.0);
    assert_eq!(result.idp, 1.0);
    assert_eq!(result.idr, 1.0);
    assert_eq!(result.idsw, 0);
    assert_eq!(result.fp, 0);
    assert_eq!(result.fn_, 0);
    assert_eq!(result.tp, 4);
    assert_eq!(result.frag, 0);
    assert_eq!(result.mt, 2);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 0);
    assert_eq!(result.gt_dets, 4);
    assert_eq!(result.pred_dets, 4);
    assert_eq!(result.gt_ids, 2);
    assert_eq!(result.pred_ids, 2);
    assert_eq!(result.idtp, 4);
    assert_eq!(result.idfp, 0);
    assert_eq!(result.idfn, 0);
}

#[test]
fn one_id_switch_mid_sequence() {
    let gt: Vec<Frame> = (0..4)
        .map(|_| Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]))
        .collect();
    let pred = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(2, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(2, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.idsw, 1);
    assert_eq!(result.tp, 4);
    assert_eq!(result.fp, 0);
    assert_eq!(result.fn_, 0);
    close(result.mota, 0.75);
    close(result.motp, 1.0);
    close(result.hota, 0.5_f64.sqrt());
    close(result.deta, 1.0);
    close(result.assa, 0.5);
    close(result.loca, 1.0);
    close(result.idf1, 0.5);
    close(result.idp, 0.5);
    close(result.idr, 0.5);
    assert_eq!(result.idtp, 2);
    assert_eq!(result.idfp, 2);
    assert_eq!(result.idfn, 2);
    assert_eq!(result.mt, 1);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 0);
    assert_eq!(result.frag, 0);
    assert_eq!(result.pred_ids, 2);
}

#[test]
fn false_positives_false_negatives_and_an_empty_frame() {
    let gt = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([
            axis(1, 0.0, 0.0, 10.0, 10.0),
            axis(2, 50.0, 50.0, 60.0, 60.0),
        ]),
        Frame::new(),
    ];
    let pred = vec![
        Frame::axis_aligned([
            axis(1, 0.0, 0.0, 10.0, 10.0),
            axis(2, 100.0, 100.0, 110.0, 110.0),
        ]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::new(),
    ];
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.tp, 2);
    assert_eq!(result.fp, 1);
    assert_eq!(result.fn_, 1);
    assert_eq!(result.idsw, 0);
    close(result.mota, 1.0 / 3.0);
    close(result.motp, 1.0);
    close(result.hota, 0.5_f64.sqrt());
    close(result.deta, 0.5);
    close(result.assa, 1.0);
    close(result.loca, 1.0);
    close(result.idf1, 2.0 / 3.0);
    close(result.idp, 2.0 / 3.0);
    close(result.idr, 2.0 / 3.0);
    assert_eq!(result.mt, 1);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 1);
    assert_eq!(result.frag, 0);
    assert_eq!(result.gt_dets, 3);
    assert_eq!(result.pred_dets, 3);
    assert_eq!(result.gt_ids, 2);
    assert_eq!(result.pred_ids, 2);
}

#[test]
fn empty_sequence_has_no_counts() {
    let result = evaluate(&[], &[], config()).unwrap();
    assert_eq!(result.hota, 0.0);
    assert_eq!(result.deta, 0.0);
    assert_eq!(result.assa, 0.0);
    assert_eq!(result.loca, 1.0);
    assert_eq!(result.mota, 0.0);
    assert_eq!(result.motp, 0.0);
    assert_eq!(result.idf1, 0.0);
    assert_eq!(result.idp, 0.0);
    assert_eq!(result.idr, 0.0);
    assert_eq!(result.tp, 0);
    assert_eq!(result.fp, 0);
    assert_eq!(result.fn_, 0);
    assert_eq!(result.idsw, 0);
    assert_eq!(result.frag, 0);
    assert_eq!(result.mt, 0);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 0);
    assert_eq!(result.gt_dets, 0);
    assert_eq!(result.pred_dets, 0);
    assert_eq!(result.gt_ids, 0);
    assert_eq!(result.pred_ids, 0);
}

#[test]
fn empty_prediction_has_only_false_negatives() {
    let gt = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let pred = vec![Frame::new(), Frame::new()];
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.hota, 0.0);
    assert_eq!(result.deta, 0.0);
    assert_eq!(result.assa, 0.0);
    assert_eq!(result.loca, 1.0);
    assert_eq!(result.mota, 0.0);
    assert_eq!(result.motp, 0.0);
    assert_eq!(result.idf1, 0.0);
    assert_eq!(result.tp, 0);
    assert_eq!(result.fp, 0);
    assert_eq!(result.fn_, 2);
    assert_eq!(result.mt, 0);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 1);
    assert_eq!(result.gt_dets, 2);
    assert_eq!(result.pred_dets, 0);
    assert_eq!(result.gt_ids, 1);
    assert_eq!(result.pred_ids, 0);
}

#[test]
fn empty_ground_truth_has_only_false_positives() {
    let gt = vec![Frame::new(), Frame::new()];
    let pred = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.hota, 0.0);
    assert_eq!(result.deta, 0.0);
    assert_eq!(result.assa, 0.0);
    assert_eq!(result.loca, 1.0);
    // TrackEval's per-sequence CLEAR early return leaves MOTA at 0 when there is no gt.
    assert_eq!(result.mota, 0.0);
    assert_eq!(result.motp, 0.0);
    assert_eq!(result.idf1, 0.0);
    assert_eq!(result.tp, 0);
    assert_eq!(result.fp, 2);
    assert_eq!(result.fn_, 0);
    assert_eq!(result.mt, 0);
    assert_eq!(result.pt, 0);
    assert_eq!(result.ml, 0);
    assert_eq!(result.gt_dets, 0);
    assert_eq!(result.pred_dets, 2);
    assert_eq!(result.gt_ids, 0);
    assert_eq!(result.pred_ids, 1);
    // The combined summary uses the summed counts, as TrackEval's combine_sequences does.
    let combined = evaluate_sequences(&[(&gt, &pred)], config()).unwrap();
    assert_eq!(combined.mota, -2.0);
}

#[test]
fn empty_frames_do_not_change_metrics() {
    let gt = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let pred = gt.clone();
    let with_gap_gt = vec![gt[0].clone(), Frame::new(), gt[1].clone()];
    let with_gap_pred = vec![pred[0].clone(), Frame::new(), pred[1].clone()];
    assert_eq!(
        evaluate(&gt, &pred, config()).unwrap(),
        evaluate(&with_gap_gt, &with_gap_pred, config()).unwrap()
    );
}

#[test]
fn fragmented_track_counts_one_fragmentation() {
    let gt: Vec<Frame> = (0..4)
        .map(|_| Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]))
        .collect();
    let pred = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        // Non-empty, but the only prediction is far away, so id 1 is unmatched and
        // the previous-frame match is broken.
        Frame::axis_aligned([axis(2, 100.0, 100.0, 110.0, 110.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.tp, 3);
    assert_eq!(result.fp, 1);
    assert_eq!(result.fn_, 1);
    assert_eq!(result.idsw, 0);
    assert_eq!(result.frag, 1);
    assert_eq!(result.mt, 0);
    assert_eq!(result.pt, 1);
    assert_eq!(result.ml, 0);
    close(result.mota, 0.5);
}

#[test]
fn track_quality_counts_mt_pt_ml() {
    let mut gt = Vec::new();
    let mut pred = Vec::new();
    for frame in 0..5 {
        gt.push(Frame::axis_aligned([
            axis(1, 0.0, 0.0, 10.0, 10.0),
            axis(2, 20.0, 20.0, 30.0, 30.0),
            axis(3, 40.0, 40.0, 50.0, 50.0),
        ]));
        let mut boxes = vec![axis(1, 0.0, 0.0, 10.0, 10.0)];
        if frame == 0 || frame == 3 {
            boxes.push(axis(2, 20.0, 20.0, 30.0, 30.0));
        }
        pred.push(Frame::axis_aligned(boxes));
    }
    let result = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(result.mt, 1);
    assert_eq!(result.pt, 1);
    assert_eq!(result.ml, 1);
    assert_eq!(result.tp, 7);
    assert_eq!(result.fn_, 8);
    assert_eq!(result.fp, 0);
    assert_eq!(result.frag, 1);
    assert_eq!(result.gt_ids, 3);
    assert_eq!(result.pred_ids, 2);
}

#[test]
fn threshold_changes_clear_and_idf1() {
    // IoU of [0,0,10,10] with [0,0,10,5] is 50 / 100 = 0.5.
    let gt = vec![Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)])];
    let pred = vec![Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 5.0)])];
    let at_half = evaluate(&gt, &pred, config()).unwrap();
    assert_eq!(at_half.tp, 1);
    close(at_half.motp, 0.5);
    let above = evaluate(
        &gt,
        &pred,
        EvalConfig::default().with_iou_threshold(0.500_001),
    )
    .unwrap();
    assert_eq!(above.tp, 0);
    assert_eq!(above.fn_, 1);
    assert_eq!(above.fp, 1);
    assert_eq!(above.idf1, 0.0);
}

#[test]
fn oriented_boxes_score_perfect_tracking() {
    let frame = Frame::oriented([
        (1, [100.0, 80.0, 40.0, 20.0, 0.3]),
        (2, [200.0, 150.0, 30.0, 60.0, -0.7]),
    ]);
    let gt = vec![frame.clone(), frame.clone()];
    let pred = gt.clone();
    let cfg = EvalConfig::default().with_geometry(Geometry::Oriented);
    let result = evaluate(&gt, &pred, cfg).unwrap();
    assert_eq!(result.hota, 1.0);
    assert_eq!(result.mota, 1.0);
    assert_eq!(result.motp, 1.0);
    assert_eq!(result.idf1, 1.0);
    assert_eq!(result.tp, 4);
    assert_eq!(result.idsw, 0);
}

#[test]
fn oriented_boxes_are_invariant_to_quarter_and_half_turns() {
    let frame = Frame::oriented([
        (1, [100.0, 80.0, 40.0, 20.0, 0.3]),
        (2, [200.0, 150.0, 30.0, 60.0, -0.7]),
    ]);
    let gt = vec![frame.clone(), frame.clone()];
    let pred = gt.clone();
    let cfg = EvalConfig::default().with_geometry(Geometry::Oriented);
    let base = evaluate(&gt, &pred, cfg).unwrap();

    let turn_half = |frame: &Frame| -> Frame {
        Frame::oriented(
            frame.ids.iter().copied().zip(
                frame
                    .boxes
                    .iter()
                    .map(|b| [b[0], b[1], b[2], b[3], b[4] + std::f64::consts::PI]),
            ),
        )
    };
    let turn_quarter = |frame: &Frame| -> Frame {
        Frame::oriented(
            frame.ids.iter().copied().zip(
                frame
                    .boxes
                    .iter()
                    .map(|b| [b[0], b[1], b[3], b[2], b[4] + std::f64::consts::FRAC_PI_2]),
            ),
        )
    };
    let rotated_half_gt: Vec<Frame> = gt.iter().map(turn_half).collect();
    let rotated_half_pred: Vec<Frame> = pred.iter().map(turn_half).collect();
    let half = evaluate(&rotated_half_gt, &rotated_half_pred, cfg).unwrap();
    approx(half.hota, base.hota, 1e-6);
    approx(half.mota, base.mota, 1e-6);
    approx(half.idf1, base.idf1, 1e-6);

    let rotated_quarter_gt: Vec<Frame> = gt.iter().map(turn_quarter).collect();
    let rotated_quarter_pred: Vec<Frame> = pred.iter().map(turn_quarter).collect();
    let quarter = evaluate(&rotated_quarter_gt, &rotated_quarter_pred, cfg).unwrap();
    approx(quarter.hota, base.hota, 1e-6);
    approx(quarter.mota, base.mota, 1e-6);
    approx(quarter.idf1, base.idf1, 1e-6);
}

#[test]
fn oriented_boxes_at_angle_zero_match_axis_aligned() {
    let axis_gt = vec![Frame::axis_aligned([axis(1, 80.0, 70.0, 120.0, 90.0)])];
    let axis_pred = vec![Frame::axis_aligned([axis(1, 80.0, 70.0, 120.0, 90.0)])];
    let oriented_gt = vec![Frame::oriented([(1, [100.0, 80.0, 40.0, 20.0, 0.0])])];
    let oriented_pred = oriented_gt.clone();
    let axis = evaluate(&axis_gt, &axis_pred, config()).unwrap();
    let oriented = evaluate(
        &oriented_gt,
        &oriented_pred,
        EvalConfig::default().with_geometry(Geometry::Oriented),
    )
    .unwrap();
    approx(oriented.hota, axis.hota, 1e-6);
    approx(oriented.mota, axis.mota, 1e-6);
    approx(oriented.idf1, axis.idf1, 1e-6);
}

#[test]
fn multiple_sequences_combine_counts_and_weight_hota() {
    // Sequence 1: perfect, 2 frames of one track.
    let gt1 = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let pred1 = gt1.clone();
    // Sequence 2: 4 frames, one track switching from id 1 to id 2.
    let gt2: Vec<Frame> = (0..4)
        .map(|_| Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]))
        .collect();
    let pred2 = vec![
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(2, 0.0, 0.0, 10.0, 10.0)]),
        Frame::axis_aligned([axis(2, 0.0, 0.0, 10.0, 10.0)]),
    ];
    let combined = evaluate_sequences(&[(&gt1, &pred1), (&gt2, &pred2)], config()).unwrap();
    assert_eq!(combined.gt_dets, 6);
    assert_eq!(combined.pred_dets, 6);
    assert_eq!(combined.gt_ids, 2);
    assert_eq!(combined.pred_ids, 3);
    assert_eq!(combined.tp, 6);
    assert_eq!(combined.fp, 0);
    assert_eq!(combined.fn_, 0);
    assert_eq!(combined.idsw, 1);
    assert_eq!(combined.mt, 2);
    close(combined.mota, 5.0 / 6.0);
    close(combined.motp, 1.0);
    close(combined.deta, 1.0);
    close(combined.assa, 4.0 / 6.0);
    close(combined.hota, (2.0_f64 / 3.0).sqrt());
    close(combined.loca, 1.0);
    close(combined.idf1, 4.0 / 6.0);
    close(combined.idp, 4.0 / 6.0);
    close(combined.idr, 4.0 / 6.0);
}

fn temp_files(name: &str, gt: &str, pred: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("tracky-eval-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let gt_path = dir.join("gt.txt");
    let pred_path = dir.join("pred.txt");
    fs::write(&gt_path, gt).unwrap();
    fs::write(&pred_path, pred).unwrap();
    (dir, gt_path, pred_path)
}

#[test]
fn mot_csv_parser_reads_rows() {
    let text = "\n1, 7, 10.5, 20, 30, 40, 0.9, -1, -1\n2,3,0,0,10,10\n\n";
    let rows = parse_mot_text(text).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].frame, 1);
    assert_eq!(rows[0].id, 7);
    assert_eq!(rows[0].x, 10.5);
    assert_eq!(rows[0].y, 20.0);
    assert_eq!(rows[0].width, 30.0);
    assert_eq!(rows[0].height, 40.0);
    assert_eq!(rows[0].score, 0.9);
    assert_eq!(rows[0].class_id, Some(-1));
    assert_eq!(rows[0].columns, 9);
    assert_eq!(rows[1].frame, 2);
    assert_eq!(rows[1].id, 3);
    assert_eq!(rows[1].score, 1.0);
    assert_eq!(rows[1].class_id, None);
    assert_eq!(rows[1].columns, 6);
}

#[test]
fn mot_csv_parser_rejects_bad_rows() {
    assert!(matches!(
        parse_mot_text("1,1,0,0,10,10\n2,2,0\n"),
        Err(Error::Invalid(message)) if message.contains("line 2")
    ));
    assert!(matches!(
        parse_mot_text("1,1,0,0,10,10\nx,2,0,0,10,10\n"),
        Err(Error::Invalid(message)) if message.contains("frame")
    ));
    assert!(matches!(
        parse_mot_text("1,1,0,0,10,10\n1,2.5,0,0,10,10\n"),
        Err(Error::Invalid(message)) if message.contains("id")
    ));
    assert!(matches!(
        parse_mot_text("1,1,0,0,-10,10\n"),
        Err(Error::Invalid(message)) if message.contains("non-negative")
    ));
    assert!(matches!(
        parse_mot_text("0,1,0,0,10,10\n"),
        Err(Error::Invalid(message)) if message.contains("frame")
    ));
}

#[test]
fn mot_parser_keeps_large_integer_ids_and_accepts_decimal_forms() {
    let rows = parse_mot_text(
        "1,9007199254740992,0,0,10,10\n1,9007199254740993,20,0,10,10\n1,3.0,30,0,10,10\n1,1e3,40,0,10,10\n",
    )
    .unwrap();
    assert_eq!(rows[0].id, 9_007_199_254_740_992);
    assert_eq!(rows[1].id, 9_007_199_254_740_993);
    assert_eq!(rows[2].id, 3);
    assert_eq!(rows[3].id, 1000);
    let rows =
        parse_mot_text("1,9223372036854775807,0,0,10,10\n1,-9223372036854775808,0,0,10,10\n")
            .unwrap();
    assert_eq!(rows[0].id, i64::MAX);
    assert_eq!(rows[1].id, i64::MIN);
    assert!(matches!(
        parse_mot_text("1,9007199254740993.0,0,0,10,10\n"),
        Err(Error::Invalid(message)) if message.contains("plain 64-bit integer")
    ));
    assert!(matches!(
        parse_mot_text("1,9223372036854775808,0,0,10,10\n"),
        Err(Error::Invalid(message)) if message.contains("plain 64-bit integer")
    ));
    assert!(parse_mot_text("1,-9223372036854775809,0,0,10,10\n").is_err());
}

#[test]
fn evaluate_mot_reads_files_and_matches_in_memory() {
    let gt = "1,1,10,10,20,20,1,-1,-1\n2,1,12,10,20,20,1,-1,-1\n";
    let pred = "1,1,10,10,20,20,0.9,-1,-1\n2,1,12,10,20,20,0.9,-1,-1\n";
    let (dir, gt_path, pred_path) = temp_files("simple", gt, pred);
    let from_file = evaluate_mot(&gt_path, &pred_path, 0.5).unwrap();
    let gt_frames = vec![
        Frame::axis_aligned([axis(1, 10.0, 10.0, 30.0, 30.0)]),
        Frame::axis_aligned([axis(1, 12.0, 10.0, 32.0, 30.0)]),
    ];
    let pred_frames = gt_frames.clone();
    let from_memory = evaluate(&gt_frames, &pred_frames, config()).unwrap();
    assert_eq!(from_file, from_memory);
    assert_eq!(from_file.hota, 1.0);
    assert_eq!(from_file.gt_dets, 2);
    assert_eq!(from_file.pred_dets, 2);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn evaluate_mot_missing_file_is_io_error() {
    let missing = std::env::temp_dir().join("tracky-eval-does-not-exist.txt");
    match evaluate_mot(&missing, &missing, 0.5) {
        Err(Error::Io(error)) => assert_eq!(error.kind(), std::io::ErrorKind::NotFound),
        other => panic!("expected a not-found error, got {other:?}"),
    }
}

#[test]
fn evaluate_mot_filters_mot_ground_truth_columns() {
    // Frame 1: gt id 1 is a pedestrian, gt id 2 is a distractor of class 2,
    // gt id 3 is zero-marked. The tracker matches all three: id 2 is removed with
    // the distractor, id 3 stays as a false positive.
    let gt = "\
1,1,0,0,10,10,1,1,1
1,2,50,50,10,10,1,2,1
1,3,100,100,10,10,0,1,1
";
    let pred = "\
1,1,0,0,10,10,0.9,-1,-1
1,2,50,50,10,10,0.9,-1,-1
1,3,100,100,10,10,0.9,-1,-1
";
    let (dir, gt_path, pred_path) = temp_files("filter", gt, pred);
    let result = evaluate_mot(&gt_path, &pred_path, 0.5).unwrap();
    assert_eq!(result.gt_dets, 1);
    assert_eq!(result.pred_dets, 2);
    assert_eq!(result.tp, 1);
    assert_eq!(result.fp, 1);
    assert_eq!(result.fn_, 0);
    assert_eq!(result.gt_ids, 1);
    assert_eq!(result.pred_ids, 2);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn many_distinct_single_frame_ids() {
    let truth: Vec<_> = (0..1500)
        .map(|id| Frame::axis_aligned([(id, [0., 0., 10., 10.])]))
        .collect();
    let result = evaluate(&truth, &truth.clone(), config()).unwrap();
    assert_eq!(result.hota, 1.0);
    assert_eq!(result.idf1, 1.0);
    assert_eq!(result.mota, 1.0);
    assert_eq!(result.gt_ids, 1500);
    assert_eq!(result.pred_ids, 1500);
}

#[test]
fn rejects_boxes_with_non_finite_geometry() {
    let huge = Frame::axis_aligned([axis(1, 0.0, 0.0, 1e200, 1e200)]);
    assert!(matches!(
        evaluate(
            std::slice::from_ref(&huge),
            std::slice::from_ref(&huge),
            config()
        ),
        Err(Error::Invalid(message)) if message.contains("frame 0")
    ));
    let wide = Frame::axis_aligned([axis(1, -1e308, 0.0, 1e308, 10.0)]);
    assert!(matches!(
        evaluate(&[wide], &[Frame::new()], config()),
        Err(Error::Invalid(message)) if message.contains("frame 0")
    ));
    let tall_oriented = Frame::oriented([(1, [0.0, 0.0, 1e200, 1e200, 0.0])]);
    assert!(matches!(
        evaluate(
            &[tall_oriented],
            &[Frame::oriented([(1, [0.0, 0.0, 1.0, 1.0, 0.0])])],
            EvalConfig::default().with_geometry(Geometry::Oriented)
        ),
        Err(Error::Invalid(message)) if message.contains("frame 0")
    ));
}

#[test]
fn rejects_bad_inputs() {
    let frame = Frame::axis_aligned([axis(1, 0.0, 0.0, 10.0, 10.0)]);
    // Different frame counts.
    assert!(matches!(
        evaluate(std::slice::from_ref(&frame), &[], config()),
        Err(Error::Invalid(message)) if message.contains("same number of frames")
    ));
    // Duplicate id.
    let duplicate = Frame::axis_aligned([
        axis(1, 0.0, 0.0, 10.0, 10.0),
        axis(1, 20.0, 0.0, 30.0, 10.0),
    ]);
    assert!(matches!(
        evaluate(&[duplicate], std::slice::from_ref(&frame), config()),
        Err(Error::Invalid(message)) if message.contains("duplicate id")
    ));
    // Reversed axis-aligned box.
    let reversed = Frame::axis_aligned([axis(1, 10.0, 0.0, 0.0, 10.0)]);
    assert!(matches!(
        evaluate(&[reversed], std::slice::from_ref(&frame), config()),
        Err(Error::Invalid(message)) if message.contains("x2 < x1")
    ));
    // Negative oriented size.
    let negative = Frame::oriented([(1, [0.0, 0.0, -1.0, 10.0, 0.0])]);
    assert!(matches!(
        evaluate(
            &[negative],
            &[Frame::oriented([(1, [0.0, 0.0, 1.0, 10.0, 0.0])])],
            EvalConfig::default().with_geometry(Geometry::Oriented)
        ),
        Err(Error::Invalid(message)) if message.contains("negative width or height")
    ));
    // Non-finite box.
    let nan = Frame::axis_aligned([axis(1, f64::NAN, 0.0, 10.0, 10.0)]);
    assert!(matches!(
        evaluate(&[nan], std::slice::from_ref(&frame), config()),
        Err(Error::Invalid(message)) if message.contains("finite")
    ));
    // Mismatched ids and boxes.
    let mismatched = Frame {
        ids: vec![1, 2],
        boxes: vec![[0.0, 0.0, 10.0, 10.0, 0.0]],
    };
    assert!(matches!(
        evaluate(&[mismatched], std::slice::from_ref(&frame), config()),
        Err(Error::Invalid(message)) if message.contains("ids and 1 boxes")
    ));
    // Threshold out of range.
    assert!(matches!(
        evaluate(
            std::slice::from_ref(&frame),
            std::slice::from_ref(&frame),
            EvalConfig::default().with_iou_threshold(1.5)
        ),
        Err(Error::Invalid(message)) if message.contains("iou_threshold")
    ));
    // Geometry parsing.
    assert!(matches!(
        Geometry::parse("rotated"),
        Err(Error::Invalid(message)) if message.contains("geometry")
    ));
    // Assignment shape.
    let _ = linear_sum_assignment(&[] as &[f64; 0], 0, 0);
}
