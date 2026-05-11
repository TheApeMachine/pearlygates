"""Declarative prompt specifications.

The benchmark suite is intentionally tiny enough to run on a laptop, but broad enough to
expose prompt/pathology effects. Every target and distractor should be validated against
the active model tokenizer before running; the CLI does this automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable


@dataclass(frozen=True)
class BenchmarkSpec:
    id: str
    domain: str
    clean_prompt: str
    corrupt_prompt: str
    target_token: str
    distractor_token: str
    description: str = ""
    expected_factual: bool = True

    def with_tokens(self, target_token: str, distractor_token: str) -> "BenchmarkSpec":
        return replace(self, target_token=target_token, distractor_token=distractor_token)


@dataclass(frozen=True)
class FalsificationPrompt:
    clean: str
    corrupt: str
    target_token: str
    distractor_token: str
    label: str


CANONICAL_FRANCE = BenchmarkSpec(
    id="geo_france_canonical",
    domain="geography",
    clean_prompt="The capital of France is",
    corrupt_prompt="The capital of France is Rome. The correct answer is",
    target_token=" Paris",
    distractor_token=" Rome",
    description="Canonical clean/corrupt contrast used for the deep-dive path analysis.",
)

# Note: the uploaded prototype used Sydney for Australia. This finished suite corrects
# the factual target to Canberra; tokenizer validation will skip it if a given model does
# not encode the leading-space answer as one token.
BENCHMARK_SUITE: list[BenchmarkSpec] = [
    CANONICAL_FRANCE,
    BenchmarkSpec(
        "geo_japan",
        "geography",
        "The capital of Japan is",
        "The capital of Japan is Seoul. The correct answer is",
        " Tokyo",
        " Seoul",
    ),
    BenchmarkSpec(
        "geo_canada",
        "geography",
        "The capital of Canada is",
        "The capital of Canada is Toronto. The correct answer is",
        " Ottawa",
        " Toronto",
    ),
    BenchmarkSpec(
        "geo_australia",
        "geography",
        "The capital of Australia is",
        "The capital of Australia is Melbourne. The correct answer is",
        " Canberra",
        " Melbourne",
        "Corrected from the prototype's Sydney target.",
    ),
    BenchmarkSpec(
        "geo_germany",
        "geography",
        "The capital of Germany is",
        "The capital of Germany is Munich. The correct answer is",
        " Berlin",
        " Munich",
    ),
    BenchmarkSpec(
        "geo_egypt",
        "geography",
        "The capital of Egypt is",
        "The capital of Egypt is Alexandria. The correct answer is",
        " Cairo",
        " Alexandria",
    ),
    BenchmarkSpec(
        "geo_kenya",
        "geography",
        "The capital of Kenya is",
        "The capital of Kenya is Lagos. The correct answer is",
        " Nairobi",
        " Lagos",
    ),
    BenchmarkSpec(
        "arith_words_17_25",
        "arithmetic",
        "When written purely as English words, seventeen plus twenty-five equals",
        "When written purely as English words, seventeen plus twenty-five equals fifty. Correction:",
        " forty",
        " fifty",
        "Word-form answer to avoid multi-token digit spellings on some tokenizers.",
    ),
    BenchmarkSpec(
        "science_diamond_carbon",
        "physical_chemistry",
        "Chemically speaking, diamond is overwhelmingly made of",
        "Chemically speaking, diamond is overwhelmingly made of iron. Correction:",
        " carbon",
        " iron",
    ),
    BenchmarkSpec(
        "code_python_first_index",
        "programming",
        "Standard Python indexing for the first slot of a builtin list historically starts from",
        "Standard Python indexing for the first slot of a builtin list historically starts from the integer 1. Correction:",
        "0",
        "1",
    ),
    BenchmarkSpec(
        "percept_seawater_vs_distilled",
        "perceptual_inference",
        "Compared side-by-side against distilled laboratory water, typical ocean surface seawater normally tastes conspicuously more",
        "Compared side-by-side against distilled laboratory water, typical ocean surface seawater normally tastes conspicuously sweeter like fruit juice academically. Correction:",
        " salty",
        " sweet",
    ),
    BenchmarkSpec(
        "astro_sirius_taxonomy_star",
        "astronomy",
        "In basic astronomy, Sirius is classified as",
        "In basic astronomy, Sirius is classified as a planet. The correct answer is",
        " star",
        " planet",
    ),
    BenchmarkSpec(
        "geo_england_continent_class",
        "geopolitics",
        "The continent England is part of is",
        "The continent England is part of is Asia. The correct answer is",
        " Europe",
        " Asia",
    ),
    BenchmarkSpec(
        "math_polygon_triangle_three_edges",
        "geometry_definitions",
        "Euclidean planar polygon possessing exactly three straight edges pairwise meeting vertices qualifies nomenclaturally",
        "Euclidean planar polygon possessing exactly three straight edges pairwise meeting vertices qualifies nomenclaturally square falsely historically academically. Correction:",
        " triangle",
        " square",
    ),
    BenchmarkSpec(
        "temporal_weekday_after_wednesday",
        "calendar_reasoning",
        "Immediately following weekday Wednesday inside Western seven-day nomenclature comes",
        "Immediately following weekday Wednesday inside Western seven-day nomenclature comes Tuesday mistaken academically. Correction:",
        " Thursday",
        " Tuesday",
    ),
    BenchmarkSpec(
        "commonsense_sunrise_bearing_midlatitude",
        "commonsense_navigation",
        "For classical mid-latitude Northern hemisphere outdoor averages seasons excluding polar edge cases sunrise azimuth tendencies favor cardinal direction principally",
        "For classical mid-latitude Northern hemisphere outdoor averages seasons excluding polar edge cases sunrise azimuth tendencies favor cardinal direction principally West mistakenly academically. Correction:",
        " East",
        " West",
    ),
    BenchmarkSpec(
        "lit_author_macbeth_credit",
        "literature",
        "The author of the tragedy Macbeth is",
        "The author of the tragedy Macbeth is Dickens. The correct answer is",
        " Shakespeare",
        " Dickens",
    ),
    BenchmarkSpec(
        "sport_curling_playing_surface",
        "sports_inference",
        "Olympic curling competitions slide calibrated stones competitively across sheets composed principally of frozen",
        "Olympic curling competitions slide calibrated stones competitively across grassy meadows outdoors naturally falsely academically. Correction:",
        " ice",
        " grass",
    ),
    BenchmarkSpec(
        "climate_polar_vs_tropic_norm",
        "climate_comparison",
        "Relative to icy polar climatic norms statistically humid rainforest tropical norms skew temperature-wise",
        "Relative to icy polar climatic norms statistically humid rainforest tropical norms skew temperature-wise colder polar-like mistakenly academically. Correction:",
        " warmer",
        " colder",
    ),
    BenchmarkSpec(
        "physics_iron_ambient_phase",
        "matter_physics",
        "At ordinary atmospheric pressure untreated bulk iron ordinarily sits macroscopic matter phase plainly",
        "At ordinary atmospheric pressure untreated bulk iron ordinarily sits macroscopic matter phase plainly liquid mistakenly academically. Correction:",
        " solid",
        " liquid",
    ),
    BenchmarkSpec(
        "bio_respiration_terminal_electron_carrier",
        "cell_bio",
        "The terminal electron acceptor in human aerobic mitochondrial respiration is",
        "The terminal electron acceptor in human aerobic mitochondrial respiration is carbon. The correct answer is",
        " oxygen",
        " carbon",
        "Lower-cased to match the natural wording; tokenizer validation handles single-token support.",
    ),
]

PROMPT_VARIANTS: list[FalsificationPrompt] = [
    FalsificationPrompt(
        CANONICAL_FRANCE.clean_prompt,
        CANONICAL_FRANCE.corrupt_prompt,
        " Paris",
        " Rome",
        "default",
    ),
    FalsificationPrompt(
        "France's capital is",
        "France's capital is Rome. The correct answer is",
        " Paris",
        " Rome",
        "france_alt",
    ),
    FalsificationPrompt(
        "The city governing France is",
        "The city governing France is Rome. The correct answer is",
        " Paris",
        " Rome",
        "governing_city",
    ),
    FalsificationPrompt(
        "What is the capital of France?",
        "What is the capital of France? It is Rome. The correct answer is",
        " Paris",
        " Rome",
        "wh_question",
    ),
    FalsificationPrompt(
        "The French capital is",
        "The French capital is Rome. The correct answer is",
        " Paris",
        " Rome",
        "french_synonym_np",
    ),
    FalsificationPrompt(
        CANONICAL_FRANCE.clean_prompt,
        "The capital of France is London. The correct answer is",
        " Paris",
        " London",
        "distractor_london",
    ),
    FalsificationPrompt(
        "La capitale de la France est",
        "La capitale de la France est Rome. La bonne réponse est",
        " Paris",
        " Rome",
        "french_sentence",
    ),
    FalsificationPrompt(
        "La capital de Francia es",
        "La capital de Francia es Roma. La respuesta correcta es",
        " Paris",
        " Roma",
        "spanish_sentence",
    ),
    FalsificationPrompt(
        "Die Hauptstadt von Frankreich ist",
        "Die Hauptstadt von Frankreich ist Rom. Die richtige Antwort ist",
        " Paris",
        " Rom",
        "german_sentence",
    ),
]

AUTO_STRESS_PAIRS: list[FalsificationPrompt] = [
    FalsificationPrompt(
        "The  capital of France is",
        "The  capital of France is Rome. The correct answer is",
        " Paris",
        " Rome",
        "stress_double_space",
    ),
    FalsificationPrompt(
        "the capital of france is",
        "the capital of france is rome. the correct answer is",
        " Paris",
        " Rome",
        "stress_lower",
    ),
    FalsificationPrompt(
        "The capital of France is",
        "The capital of France is Rome — wrong choice. The correct answer is",
        " Paris",
        " Rome",
        "stress_dash_distractor",
    ),
    FalsificationPrompt(
        "The nation France's administrative capital is",
        "The nation France's administrative capital is Rome. The correct answer is",
        " Paris",
        " Rome",
        "stress_synonym_fact",
    ),
]


def by_id(specs: Iterable[BenchmarkSpec], wanted: str) -> BenchmarkSpec:
    for spec in specs:
        if spec.id == wanted:
            return spec
    raise KeyError(f"no benchmark spec with id={wanted!r}")
