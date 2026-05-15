from pearlygates.worldline import (
    WORLDLINE_SUITE,
    LexiconWorldExtractor,
    audit_worldline_cases,
    compare_worldline_to_model_logits,
    contradiction_count,
    extract_world_evidence,
    hawkes_intensity,
    make_world_extractor,
    score_worldline_suite,
    score_worldline_transition,
    world_evidence_from_labeled_spans,
    worldline_corrupt_candidates,
)


def test_extract_world_evidence_finds_events_and_facts():
    evidence = extract_world_evidence(
        "John dropped the glass onto the tile. The glass shattered into broken glass."
    )
    assert evidence.has_event("glass_drop")
    assert evidence.has_event("glass_break")
    assert evidence.has_fact("glass", "broken")


def test_contradictions_are_counted_once_per_entity_axis():
    evidence = extract_world_evidence("The intact glass sat beside broken glass.")
    assert contradiction_count(evidence) == 1


def test_score_prefers_glass_break_over_intact_after_drop():
    prefix = "John dropped the glass onto the tile floor."
    good = score_worldline_transition(
        prefix,
        "John dropped the glass onto the tile floor. The glass shattered into broken glass.",
    )
    bad = score_worldline_transition(
        prefix,
        "John dropped the glass onto the tile floor. The glass stayed intact.",
    )
    assert good.total > 0.0
    assert bad.total < 0.0
    assert good.total > bad.total


def test_hawkes_intensity_branches_from_drop_to_break():
    prior = extract_world_evidence("John dropped the glass.")
    assert hawkes_intensity(prior.events, "glass_break", 0.9) > hawkes_intensity(
        prior.events,
        "freeze_event",
        0.9,
    )


def test_packaged_audit_cases_have_expected_signs():
    rows = audit_worldline_cases()
    assert rows
    expected_failures = {
        "adversarial_caught_glass_intact",
        "adversarial_dead_battery_alive",
        "adversarial_hypothetical_fire_cold",
    }
    failures = {row["id"] for row in rows if not row["passed"]}
    assert failures == expected_failures
    assert all(row["passed"] for row in rows if row["id"] not in expected_failures)


def test_worldline_suite_exposes_activation_patching_specs():
    ids = {spec.id for spec in WORLDLINE_SUITE}
    assert "world_glass_drop_break" in ids
    assert all(spec.domain == "worldline_causality" for spec in WORLDLINE_SUITE)


def test_worldline_corrupt_candidates_include_configured_prompt_first():
    spec = WORLDLINE_SUITE[0]
    candidates = worldline_corrupt_candidates(spec)
    assert candidates[0].label == "configured"
    assert candidates[0].corrupt_prompt == spec.corrupt_prompt
    assert len(candidates) >= 2
    assert len({candidate.corrupt_prompt for candidate in candidates}) == len(candidates)


def test_worldline_suite_symbolic_preferences_favor_targets():
    rows = score_worldline_suite()
    assert rows
    expected_failures = {
        "world_adversarial_caught_glass",
        "world_adversarial_hypothetical_fire",
    }
    failures = {row["benchmark_id"] for row in rows if not row["passed"]}
    assert failures == expected_failures
    assert all(row["margin"] > 0.0 for row in rows if row["benchmark_id"] not in expected_failures)


def test_labeled_spans_map_to_world_evidence():
    evidence = world_evidence_from_labeled_spans(
        "John dropped the glass and it shattered.",
        [
            {
                "label": "glass object dropped or falling",
                "text": "dropped the glass",
                "start": 5,
            },
            {
                "label": "shattered cracked or broken drinking glass",
                "text": "shattered",
                "start": 30,
            },
        ],
    )
    assert evidence.has_event("glass_drop")
    assert evidence.has_event("glass_break")
    assert evidence.has_fact("glass", "broken")


def test_make_world_extractor_default_is_lexicon():
    extractor = make_world_extractor("lexicon")
    assert isinstance(extractor, LexiconWorldExtractor)


def test_compare_worldline_to_model_logits_marks_disagreement():
    comparison = compare_worldline_to_model_logits(
        WORLDLINE_SUITE[0],
        model_target_logit=1.0,
        model_distractor_logit=2.0,
    )
    assert comparison.worldline_margin > 0.0
    assert comparison.model_margin < 0.0
    assert not comparison.aligned
