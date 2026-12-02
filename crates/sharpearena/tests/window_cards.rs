//! The measured-versus-used window cards (`contract/window-cards.v1.json`).
//!
//! Each generator tier, the simulator and the opt-in scenario knobs carry a card with one
//! row per parameter: the value used, the measured source value or `"unmeasured"`, and why
//! the used value departs. This test reads the parameters out of the source itself, so a
//! parameter added without a row, a row left behind after a parameter is removed, or a
//! row whose used value disagrees with the code fails here. A new tier stops the test from
//! compiling until it has a card.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use sharpearena::{DistributionMode, MarketParams, ScenarioSpec};

const CARDS: &str = include_str!("../contract/window-cards.v1.json");
const SCENARIO_GEN: &str = include_str!("../src/scenario_gen.rs");
const MARKET: &str = include_str!("../src/market.rs");
const MANIFEST: &str = include_str!("../Cargo.toml");

/// Literals that are arithmetic identities rather than parameters. A row may still carry
/// one when it is a parameter (the pairs spread shock is `1.0`), but none is required.
const IDENTITIES: [f64; 2] = [0.0, 1.0];

/// Source constants that are numerical guards on the arithmetic, not market settings.
const NOT_PARAMETERS: [&str; 1] = ["EPS"];

fn cards() -> Value {
    serde_json::from_str(CARDS).expect("window cards parse")
}

/// Every tier under its wire label. Wildcard-free, so a new tier stops this compiling.
fn tiers() -> Vec<String> {
    [
        DistributionMode::Calm,
        DistributionMode::Hard,
        DistributionMode::Extreme,
        DistributionMode::CointegratedPairs,
        DistributionMode::RegimeShift,
        DistributionMode::MartingaleV1,
    ]
    .into_iter()
    .map(|mode| match mode {
        carried @ (DistributionMode::Calm
        | DistributionMode::Hard
        | DistributionMode::Extreme
        | DistributionMode::CointegratedPairs
        | DistributionMode::RegimeShift
        | DistributionMode::MartingaleV1) => serde_json::to_value(carried)
            .unwrap()
            .as_str()
            .unwrap()
            .to_string(),
    })
    .collect()
}

/// `parameter -> used` for one card, after checking every row is complete.
fn rows(card: &Value, name: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for row in card["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: rows"))
    {
        let parameter = row["parameter"].as_str().expect("parameter name");
        let used = row["used"]
            .as_f64()
            .unwrap_or_else(|| panic!("{name}.{parameter}: used must be a number"));
        match &row["measured"] {
            Value::Number(_) => assert!(
                row["measured_source"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "{name}.{parameter}: a measured value needs its source"
            ),
            Value::String(s) => assert_eq!(s, "unmeasured", "{name}.{parameter}: measured"),
            other => panic!("{name}.{parameter}: measured is {other}"),
        }
        assert!(
            row["departure"].as_str().is_some_and(|s| s.len() > 10),
            "{name}.{parameter}: every row says why it departs"
        );
        assert!(
            out.insert(parameter.to_string(), used).is_none(),
            "{name}: duplicate row {parameter}"
        );
    }
    out
}

/// The body of `fn name(` up to its closing brace at column zero, comments stripped.
fn function_body(source: &str, name: &str) -> String {
    let start = source
        .find(&format!("\nfn {name}("))
        .unwrap_or_else(|| panic!("fn {name} not found"));
    let rest = &source[start + 1..];
    let end = rest.find("\n}\n").expect("function end");
    rest[..end]
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every float literal in `text`, with a unary minus kept when it is one.
fn float_literals(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let starts = bytes[i].is_ascii_digit()
            && (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.'));
        if !starts {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
            j += 1;
        }
        if j + 1 < bytes.len() && bytes[j] == b'.' && bytes[j + 1].is_ascii_digit() {
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let literal: String = text[i..j].chars().filter(|c| *c != '_').collect();
            let mut value: f64 = literal.parse().unwrap();
            // A minus directly before the literal is unary when what precedes it is not an
            // operand: an opening bracket, an operator, a comma or the start of a line.
            if i > 0 && bytes[i - 1] == b'-' {
                let before = text[..i - 1].trim_end();
                if before.is_empty() || before.ends_with(['(', '{', ',', '=', '\n', '*', '+']) {
                    value = -value;
                }
            }
            out.push(value);
        }
        i = j.max(i + 1);
    }
    out
}

/// `NAME -> value` for every column-zero `const NAME: f64 | usize = value;`.
fn constants(source: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in source.lines() {
        let Some(rest) = line.strip_prefix("const ") else {
            continue;
        };
        let Some((name, rest)) = rest.split_once(':') else {
            continue;
        };
        let Some((ty, value)) = rest.split_once('=') else {
            continue;
        };
        let ty = ty.trim();
        if ty != "f64" && ty != "usize" {
            continue;
        }
        let value = value.trim().trim_end_matches(';').replace('_', "");
        out.insert(
            name.trim().to_string(),
            value.parse().expect("numeric constant"),
        );
    }
    out
}

/// `field -> value` of the `AmplifyParams { .. }` literal in the `generate_scenario` arm
/// for `arm`.
fn amplify_params(arm: &str) -> BTreeMap<String, f64> {
    let start = SCENARIO_GEN
        .find(&format!("DistributionMode::{arm} => amplify("))
        .unwrap_or_else(|| panic!("{arm} arm"));
    let block = &SCENARIO_GEN[start..];
    let block = &block[..block.find("),").expect("arm end")];
    let mut out = BTreeMap::new();
    for field in ["vol_mult", "jump_prob", "jump_size"] {
        let at = block.find(&format!("{field}:")).expect("field present");
        let value = block[at + field.len() + 1..]
            .split(',')
            .next()
            .unwrap()
            .trim();
        out.insert(field.to_string(), value.parse().unwrap());
    }
    // Every field the literal carries other than the stream salt must be in that list.
    let fields: BTreeSet<&str> = block
        .lines()
        .filter_map(|l| l.trim().split_once(':').map(|(k, _)| k.trim()))
        .filter(|k| k.chars().all(|c| c.is_ascii_lowercase() || c == '_') && !k.is_empty())
        .collect();
    let expected: BTreeSet<&str> = ["mode_salt", "vol_mult", "jump_prob", "jump_size"].into();
    assert_eq!(fields, expected, "AmplifyParams gained or lost a field");
    out
}

fn assert_rows_equal(name: &str, got: &BTreeMap<String, f64>, want: &BTreeMap<String, f64>) {
    let missing: Vec<_> = want.keys().filter(|k| !got.contains_key(*k)).collect();
    let stale: Vec<_> = got.keys().filter(|k| !want.contains_key(*k)).collect();
    assert!(
        missing.is_empty(),
        "{name}: parameters without a row: {missing:?}"
    );
    assert!(stale.is_empty(), "{name}: rows for no parameter: {stale:?}");
    for (k, v) in want {
        assert_eq!(
            got[k], *v,
            "{name}.{k}: card says {} but the source uses {v}",
            got[k]
        );
    }
}

/// Inline-literal tiers: every literal in the function needs a row carrying its value, and
/// every row's value must occur in the function.
fn assert_literals_covered(name: &str, function: &str, got: &BTreeMap<String, f64>) {
    let literals = float_literals(&function_body(SCENARIO_GEN, function));
    assert!(!literals.is_empty(), "{function}: no literals found");
    let used: Vec<f64> = got.values().copied().collect();
    for value in &literals {
        if IDENTITIES.contains(value) {
            continue;
        }
        assert!(
            used.contains(value),
            "{name}: literal {value} in {function} has no row"
        );
    }
    for (parameter, value) in got {
        assert!(
            literals.contains(value),
            "{name}.{parameter}: {value} does not occur in {function}"
        );
    }
}

#[test]
fn every_tier_has_exactly_one_card() {
    let doc = cards();
    assert_eq!(doc["schema"], "sharpearena.window-cards.v1");
    let carded: BTreeSet<String> = doc["tiers"].as_object().unwrap().keys().cloned().collect();
    let shipped: BTreeSet<String> = tiers().into_iter().collect();
    assert_eq!(carded, shipped);
}

#[test]
fn the_simulator_card_matches_the_engine() {
    let doc = cards();
    let got = rows(&doc["simulator"], "simulator");
    let mut want = BTreeMap::new();
    let params = serde_json::to_value(MarketParams::default()).unwrap();
    for (k, v) in params.as_object().unwrap() {
        want.insert(k.clone(), v.as_f64().unwrap());
    }
    for (k, v) in constants(MARKET) {
        if !NOT_PARAMETERS.contains(&k.as_str()) {
            want.insert(k, v);
        }
    }
    assert_rows_equal("simulator", &got, &want);
}

#[test]
fn the_scenario_knob_card_matches_the_spec_and_shared_constants() {
    let doc = cards();
    let got = rows(&doc["scenario_knobs"], "scenario_knobs");
    let mut want = BTreeMap::new();
    let spec = serde_json::to_value(ScenarioSpec::default()).unwrap();
    for (k, v) in spec.as_object().unwrap() {
        if v.is_f64() {
            want.insert(k.clone(), v.as_f64().unwrap());
        }
    }
    for (k, v) in constants(SCENARIO_GEN) {
        if !k.starts_with("MARTINGALE_V1_") {
            want.insert(k, v);
        }
    }
    assert_rows_equal("scenario_knobs", &got, &want);
}

#[test]
fn the_martingale_card_matches_its_frozen_constants() {
    let doc = cards();
    let got = rows(&doc["tiers"]["martingale_v1"], "martingale_v1");
    let want: BTreeMap<String, f64> = constants(SCENARIO_GEN)
        .into_iter()
        .filter(|(k, _)| k.starts_with("MARTINGALE_V1_"))
        .collect();
    assert_rows_equal("martingale_v1", &got, &want);
}

#[test]
fn the_amplified_tier_cards_match_their_arms() {
    let doc = cards();
    for (tier, arm) in [("hard", "Hard"), ("extreme", "Extreme")] {
        let got = rows(&doc["tiers"][tier], tier);
        assert_rows_equal(tier, &got, &amplify_params(arm));
    }
}

#[test]
fn the_inline_literal_tier_cards_cover_every_literal() {
    let doc = cards();
    for (tier, function) in [
        ("regime_shift", "regime_shift"),
        ("cointegrated_pairs", "cointegrated_pairs"),
    ] {
        let got = rows(&doc["tiers"][tier], tier);
        assert_literals_covered(tier, function, &got);
    }
}

/// Calm's parameters live in the pinned SharpeBench simulator. The card is tied to that
/// pin, so a pin bump that could change them forces the card to be revisited.
#[test]
fn the_calm_card_names_the_pinned_simulator() {
    let doc = cards();
    let source = doc["tiers"]["calm"]["generator_source"].as_str().unwrap();
    let pin = MANIFEST
        .lines()
        .find_map(|l| l.strip_prefix("sharpebench-sim = \""))
        .expect("sharpebench-sim pin")
        .trim_end_matches('"');
    assert!(
        source.starts_with(&format!("sharpebench-sim {pin} ")),
        "calm card names {source}, Cargo.toml pins {pin}"
    );
    let got = rows(&doc["tiers"]["calm"], "calm");
    assert!(!got.is_empty());
    for tier in tiers() {
        rows(&doc["tiers"][tier.as_str()], &tier);
    }
}

#[test]
fn the_literal_reader_keeps_signs_and_skips_identifiers() {
    let text = "let r = -0.6 * prev_r + x.max(-0.95) - 0.5 + v2.0;\nlet a = 0.8 + 0.4 * b;";
    assert_eq!(float_literals(text), vec![-0.6, -0.95, 0.5, 0.8, 0.4]);
}
