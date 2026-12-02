//! A sealed evaluation slot's index must say nothing about the scenario behind it.
//!
//! If the regime or the mandate of a hidden window could be read off its ordinal position,
//! an entrant could condition on the index instead of the market. This test draws sealed
//! seeds for every slot of many salts, labels each scenario by the regime its tape realizes
//! (`tag_regime` over the whole window) and by the mandate style `sample_mandate` assigns,
//! and runs a permutation test of independence between slot index and label.
//!
//! The statistic is Pearson's chi-square on the full slot-by-label table, so every index is
//! used, not just the first against the last. The null permutes labels among the slots of
//! one salt, which keeps each salt's own label mix. A planted defect, the same labels sorted
//! by slot within each salt, must be detected, so the test is shown able to fail.

use sharpearena::{
    generate_scenario, sample_mandate, sealed_seed, tag_regime, DistributionMode, MandateStyle,
    Regime, ScenarioSpec, SealedSalt, Window,
};

const SALTS: u64 = 40;
const SLOTS: usize = 32;
const PERMUTATIONS: usize = 499;
const ALPHA: f64 = 0.01;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Fixed, public test salts. Their values do not matter; their independence from the
/// slot index is what is under test.
fn salt(m: u64) -> SealedSalt {
    let mut rng = SplitMix64(0x1D_E7E5_7000 + m);
    let bytes: Vec<u8> = (0..4).flat_map(|_| rng.next().to_le_bytes()).collect();
    SealedSalt::new(&bytes).expect("32 bytes")
}

fn regime_index(regime: Regime) -> usize {
    match regime {
        Regime::Bull => 0,
        Regime::Bear => 1,
        Regime::Chop => 2,
    }
}

fn mandate_index(style: MandateStyle) -> usize {
    MandateStyle::SAMPLED
        .iter()
        .position(|s| *s == style)
        .expect("a sampled style")
}

/// `labels[salt][slot]` under `label`.
fn label_table(label: &dyn Fn(u64) -> usize) -> Vec<Vec<usize>> {
    (0..SALTS)
        .map(|m| {
            let salt = salt(m);
            (0..SLOTS as u64)
                .map(|k| label(sealed_seed(&salt, k)))
                .collect()
        })
        .collect()
}

fn chi_square(labels: &[Vec<usize>], n_labels: usize) -> f64 {
    let mut table = vec![vec![0.0f64; n_labels]; SLOTS];
    for row in labels {
        for (slot, label) in row.iter().enumerate() {
            table[slot][*label] += 1.0;
        }
    }
    let total: f64 = table.iter().flatten().sum();
    let col: Vec<f64> = (0..n_labels)
        .map(|j| table.iter().map(|r| r[j]).sum())
        .collect();
    let mut stat = 0.0;
    for row in &table {
        let row_total: f64 = row.iter().sum();
        for (j, observed) in row.iter().enumerate() {
            let expected = row_total * col[j] / total;
            if expected > 0.0 {
                stat += (observed - expected).powi(2) / expected;
            }
        }
    }
    stat
}

/// One-sided permutation p-value of the slot-by-label chi-square.
fn permutation_p(labels: &[Vec<usize>], n_labels: usize, stream: u64) -> f64 {
    let observed = chi_square(labels, n_labels);
    let mut rng = SplitMix64(stream);
    let mut at_least = 0usize;
    let mut shuffled = labels.to_vec();
    for _ in 0..PERMUTATIONS {
        for row in shuffled.iter_mut() {
            for i in (1..row.len()).rev() {
                let j = rng.below(i + 1);
                row.swap(i, j);
            }
        }
        if chi_square(&shuffled, n_labels) >= observed {
            at_least += 1;
        }
    }
    (1 + at_least) as f64 / (1 + PERMUTATIONS) as f64
}

fn regimes() -> Vec<Vec<usize>> {
    let spec = ScenarioSpec {
        distribution_mode: DistributionMode::MartingaleV1,
        ..ScenarioSpec::default()
    };
    label_table(&|seed| {
        let data = generate_scenario(&spec, seed);
        let window = Window {
            start: 0,
            end: data.len(),
        };
        regime_index(tag_regime(&data, window))
    })
}

fn mandates() -> Vec<Vec<usize>> {
    label_table(&|seed| mandate_index(sample_mandate(seed, 4, true).style))
}

fn assert_varied(labels: &[Vec<usize>], n_labels: usize, name: &str) {
    let mut seen = vec![0usize; n_labels];
    for label in labels.iter().flatten() {
        seen[*label] += 1;
    }
    assert!(
        seen.iter().filter(|c| **c > 0).count() >= 2,
        "{name}: every scenario got one label, so the test has no power: {seen:?}"
    );
}

#[test]
fn the_realized_regime_is_independent_of_the_sealed_slot_index() {
    let labels = regimes();
    assert_varied(&labels, 3, "regime");
    let p = permutation_p(&labels, 3, 0xA11);
    assert!(p >= ALPHA, "slot index predicts the regime: p = {p}");
}

#[test]
fn the_mandate_style_is_independent_of_the_sealed_slot_index() {
    let labels = mandates();
    assert_varied(&labels, MandateStyle::SAMPLED.len(), "mandate");
    let p = permutation_p(&labels, MandateStyle::SAMPLED.len(), 0xB22);
    assert!(p >= ALPHA, "slot index predicts the mandate: p = {p}");
}

/// The same labels, sorted by slot inside each salt: what a stratified set that was never
/// shuffled looks like. The test must reject it.
#[test]
fn a_set_ordered_by_regime_is_detected() {
    let mut labels = regimes();
    for row in labels.iter_mut() {
        row.sort_unstable();
    }
    let p = permutation_p(&labels, 3, 0xC33);
    assert!(p < ALPHA, "an ordered set went undetected: p = {p}");
}
