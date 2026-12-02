//! The sealed-set canary is SharpeBench's canary, matched byte for byte.
//!
//! `sharpearena.sealed_material` derives canaries in Python. This test calls the
//! published `sharpebench_attest` crate on the shared fixture, so a change to the
//! token, the id or the marker line on either side fails here before release.

use serde_json::Value;

#[test]
fn sealed_canary_fixture_matches_the_published_canary_primitive() {
    let fixture: Value = serde_json::from_str(include_str!("../contract/attestation/canary.json"))
        .expect("shared canary fixture parses");
    let cases = fixture["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "the fixture pins at least one canary");
    for case in cases {
        let seed_hex = case["seed_material_hex"].as_str().expect("seed hex");
        let seed: Vec<u8> = (0..seed_hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&seed_hex[i..i + 2], 16).expect("hex byte"))
            .collect();
        let canary = sharpebench_attest::make_canary(&seed);
        assert_eq!(canary.id, case["id"].as_str().expect("id"));
        assert_eq!(canary.token, case["token"].as_str().expect("token"));
        let embedded = sharpebench_attest::embed_canary("artifact", &canary);
        let marker = embedded.lines().next().expect("marker line");
        assert_eq!(marker, case["marker"].as_str().expect("marker"));
        assert!(sharpebench_attest::verify_canary(&embedded, &canary));
    }
}
