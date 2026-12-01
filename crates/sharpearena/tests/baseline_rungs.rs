//! Baseline rungs for a candidate (`sharpearena::place_candidate`): nop, reference and
//! informed rows measured on the same scenarios as the candidate, with the informed row
//! kept out of every anchor.

use sharpearena::{
    place_candidate, run_ladder, BaselineRole, BaselineRungsReport, CandidatePlacement, LadderSpec,
    Rung, BASELINE_ANCHORS, BASELINE_RUNGS_PROTOCOL, CI_SET_STARTS,
};

/// The v1 ladder on fewer scenarios per set, so each test stays quick.
fn small_spec() -> LadderSpec {
    LadderSpec {
        set_size: 8,
        ..LadderSpec::regime_shift_v1()
    }
}

const STARTS: [u64; 2] = [CI_SET_STARTS[0], CI_SET_STARTS[1]];

fn row(report: &BaselineRungsReport, role: BaselineRole) -> Vec<f64> {
    report
        .rows
        .iter()
        .find(|row| row.role == role)
        .unwrap_or_else(|| panic!("no {role:?} row"))
        .per_set_mean_reward
        .clone()
}

fn measured(report: &BaselineRungsReport) -> (&[f64], &[f64], &[Option<f64>]) {
    match &report.placement {
        CandidatePlacement::Measured {
            per_set_gap_to_nop,
            per_set_gap_to_reference,
            per_set_reference_share,
        } => (
            per_set_gap_to_nop,
            per_set_gap_to_reference,
            per_set_reference_share,
        ),
        CandidatePlacement::Refused { reason } => panic!("refused: {reason}"),
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn the_baseline_rows_are_the_ladder_rungs_on_the_same_scenarios() {
    let spec = small_spec();
    let report = place_candidate(&spec, &STARTS, &|_| 1.0);
    let ladder = run_ladder(&spec, &STARTS);
    let rung = |r: Rung| {
        ladder
            .rungs
            .iter()
            .find(|row| row.rung == r)
            .expect("rung row")
            .per_set_mean_reward
            .clone()
    };
    assert_eq!(
        bits(&row(&report, BaselineRole::Nop)),
        bits(&rung(Rung::Flat))
    );
    assert_eq!(
        bits(&row(&report, BaselineRole::Reference)),
        bits(&rung(Rung::Reference))
    );
    assert_eq!(
        bits(&row(&report, BaselineRole::Informed)),
        bits(&rung(Rung::RegimeOracle))
    );
    // Buy and hold placed as a candidate is the buy-and-hold rung, bit for bit.
    assert_eq!(
        bits(&row(&report, BaselineRole::Candidate)),
        bits(&rung(Rung::BuyAndHold))
    );
    assert_eq!(report.headroom, ladder.headroom);
    assert_eq!(report.sets, ladder.sets);
}

#[test]
fn the_informed_row_is_headroom_and_never_an_anchor() {
    let report = place_candidate(&small_spec(), &STARTS, &|_| 1.0);
    assert_eq!(report.protocol, BASELINE_RUNGS_PROTOCOL);
    assert_eq!(report.anchors, BASELINE_ANCHORS);
    assert!(!report.anchors.contains(&BaselineRole::Informed));
    let roles: Vec<BaselineRole> = report.rows.iter().map(|row| row.role).collect();
    assert_eq!(
        roles,
        [
            BaselineRole::Nop,
            BaselineRole::Reference,
            BaselineRole::Candidate,
            BaselineRole::Informed
        ]
    );
    for row in &report.rows {
        let expected = match row.role {
            BaselineRole::Nop | BaselineRole::Reference => "score_anchor",
            BaselineRole::Candidate => "measured",
            BaselineRole::Informed => "not_a_score_anchor",
        };
        assert_eq!(row.anchor, expected, "{:?}", row.role);
    }
    assert_eq!(report.headroom.anchor, "not_a_score_anchor");
    let json = serde_json::to_string(&report).expect("serializes");
    assert!(json.contains("\"status\":\"measured\""));
}

#[test]
fn doing_nothing_places_at_zero_and_the_scale_is_paired() {
    let report = place_candidate(&small_spec(), &STARTS, &|_| 0.0);
    let (to_nop, to_reference, share) = measured(&report);
    assert!(to_nop.iter().all(|gap| *gap == 0.0), "{to_nop:?}");
    let nop = row(&report, BaselineRole::Nop);
    let reference = row(&report, BaselineRole::Reference);
    for k in 0..STARTS.len() {
        let expected = nop[k] - reference[k];
        assert!((to_reference[k] - expected).abs() < 1e-12);
        if reference[k] > nop[k] {
            assert_eq!(share[k], Some(0.0));
        } else {
            assert_eq!(share[k], None);
        }
    }
}

#[test]
fn a_candidate_that_sizes_out_of_range_or_not_finite_is_refused() {
    for bad in [2.0, -1.5, f64::NAN, f64::INFINITY] {
        let report = place_candidate(&small_spec(), &STARTS, &move |_| bad);
        match &report.placement {
            CandidatePlacement::Refused { reason } => {
                assert!(reason.contains("outside [-1, 1]"), "{reason}");
            }
            other => panic!("{bad} was placed: {other:?}"),
        }
        assert!(report
            .rows
            .iter()
            .all(|row| row.role != BaselineRole::Candidate));
        // The baselines are still reported beside the refusal.
        assert_eq!(report.rows.len(), 3);
    }
}

#[test]
fn nothing_to_measure_is_refused() {
    let report = place_candidate(&small_spec(), &[], &|_| 0.0);
    assert!(matches!(
        report.placement,
        CandidatePlacement::Refused { .. }
    ));
    assert_eq!(report.headroom.mean_gap, None);
    let empty = LadderSpec {
        set_size: 0,
        ..LadderSpec::regime_shift_v1()
    };
    let report = place_candidate(&empty, &STARTS, &|_| 0.0);
    assert!(matches!(
        report.placement,
        CandidatePlacement::Refused { .. }
    ));
}
