//! Print the strategy-ladder report as JSON, including the regime headroom row.
//!
//! ```text
//! cargo run --release -p sharpearena --example ladder-report
//! cargo run --release -p sharpearena --example ladder-report -- 700000 701000
//! ```
//!
//! With no arguments the report runs on the public CI sets (`CI_SET_STARTS`); otherwise
//! each argument is a set's first seed. The process exits non-zero when the ladder fails.

use sharpearena::{run_ladder, LadderSpec, CI_SET_STARTS};

fn main() -> Result<(), String> {
    let starts: Vec<u64> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().map_err(|_| format!("invalid set start {arg}")))
        .collect::<Result<_, _>>()?;
    let starts = if starts.is_empty() {
        CI_SET_STARTS.to_vec()
    } else {
        starts
    };
    let report = run_ladder(&LadderSpec::regime_shift_v1(), &starts);
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    if report.passed {
        Ok(())
    } else {
        Err("the ladder did not pass".into())
    }
}
