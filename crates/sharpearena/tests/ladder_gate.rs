//! The strategy-ladder release gate (`sharpearena::ladder`).
//!
//! `the_regime_shift_ladder_holds_on_every_ci_set` is the gate: it runs the shipped
//! generator and clearing engine on the four public CI sets and fails when any declared
//! order rule does not pass on its weakest set. The other tests show the gate catching the
//! cases it exists for: a generator that no longer carries the regime structure, and a
//! generator the oracle's port no longer reproduces.

use sharpearena::ladder::{run_ladder_with, RuleResult};
use sharpearena::{
    generate_scenario, run_ladder, Dataset, DistributionMode, LadderSpec, Rung, ScenarioSpec,
    Verdict, CI_SET_STARTS,
};

fn describe(rules: &[RuleResult]) -> String {
    rules
        .iter()
        .map(|r| {
            format!(
                "{:?} < {:?}: {:?} weakest {:.4} gaps {:?} {}",
                r.lower,
                r.upper,
                r.verdict,
                r.weakest_odds,
                r.per_set_mean_gap,
                r.reason.clone().unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_regime_shift_ladder_holds_on_every_ci_set() {
    let report = run_ladder(&LadderSpec::regime_shift_v1(), &CI_SET_STARTS);
    assert!(
        report.sets.iter().all(|s| s.port_reproduces_generator),
        "the regime port drifted from the generator"
    );
    assert!(
        report.passed,
        "ladder reordered:\n{}",
        describe(&report.rules)
    );
    // The headroom row is reported, labelled, and positive: being told the regime is worth
    // something on this tier.
    assert_eq!(report.headroom.anchor, "not_a_score_anchor");
    let headroom = report.headroom.mean_gap.expect("oracle told on every set");
    assert!(headroom > 0.0, "headroom {headroom}");
    let json = serde_json::to_string(&report).unwrap();
    assert!(json.contains("\"regime_information_headroom\""));
}

/// A generator change that removes the regime structure must fail the gate. `martingale_v1`
/// carries no drift, so buy and hold no longer beats flat, and the port cannot tell the
/// oracle anything, so its rules read `open`.
#[test]
fn a_generator_without_the_regime_structure_fails_the_gate() {
    let swapped = |spec: &ScenarioSpec, seed: u64| -> Dataset {
        let changed = ScenarioSpec {
            distribution_mode: DistributionMode::MartingaleV1,
            ..spec.clone()
        };
        generate_scenario(&changed, seed)
    };
    let mut spec = LadderSpec::regime_shift_v1();
    spec.set_size = 16;
    let report = run_ladder_with(&spec, &CI_SET_STARTS[..2], &swapped);
    assert!(!report.passed);
    let flat_vs_hold = &report.rules[0];
    assert_eq!(
        (flat_vs_hold.lower, flat_vs_hold.upper),
        (Rung::Flat, Rung::BuyAndHold)
    );
    assert_eq!(
        flat_vs_hold.verdict,
        Verdict::Fail,
        "{}",
        describe(&report.rules)
    );
    for rule in &report.rules {
        if rule.upper == Rung::RegimeOracle {
            assert_eq!(rule.verdict, Verdict::Open);
        }
    }
    assert_eq!(report.headroom.mean_gap, None);
}

/// A one-ulp change to a single close leaves every rung's ranking intact but means the
/// port no longer reproduces the generator. The oracle's rules must read `open`, never
/// `pass`, and the gate must fail.
#[test]
fn a_port_that_drifted_from_the_generator_voids_the_oracle() {
    let nudged = |spec: &ScenarioSpec, seed: u64| -> Dataset {
        let mut data = generate_scenario(spec, seed);
        if let Some(series) = data.closes.values_mut().next() {
            let last = series.len() - 1;
            series[last] = f64::from_bits(series[last].to_bits() + 1);
        }
        data
    };
    let mut spec = LadderSpec::regime_shift_v1();
    spec.set_size = 8;
    let report = run_ladder_with(&spec, &CI_SET_STARTS[..1], &nudged);
    assert!(!report.passed);
    assert!(report.sets.iter().all(|s| !s.port_reproduces_generator));
    let oracle_rules: Vec<_> = report
        .rules
        .iter()
        .filter(|r| r.upper == Rung::RegimeOracle)
        .collect();
    assert!(!oracle_rules.is_empty());
    assert!(oracle_rules.iter().all(|r| r.verdict == Verdict::Open));
}

/// A rule between two rungs that never differ has no power and does not pass, even with a
/// margin every draw clears.
#[test]
fn a_rule_that_compares_nothing_reads_no_power() {
    let mut spec = LadderSpec::regime_shift_v1();
    spec.set_size = 4;
    spec.rules = vec![sharpearena::OrderRule {
        lower: Rung::Flat,
        upper: Rung::Flat,
        min_margin: -1.0,
    }];
    let report = run_ladder(&spec, &CI_SET_STARTS[..1]);
    assert_eq!(report.rules[0].verdict, Verdict::NoPower);
    assert!(!report.passed);
}

/// Reversing a declared rule must fail: the gate reads order, not just separation.
#[test]
fn a_reversed_rule_fails() {
    let mut spec = LadderSpec::regime_shift_v1();
    spec.set_size = 16;
    spec.rules = vec![sharpearena::OrderRule {
        lower: Rung::BuyAndHold,
        upper: Rung::Flat,
        min_margin: 0.0,
    }];
    let report = run_ladder(&spec, &CI_SET_STARTS[..2]);
    assert_eq!(report.rules[0].verdict, Verdict::Fail);
    assert!(!report.passed);
}
