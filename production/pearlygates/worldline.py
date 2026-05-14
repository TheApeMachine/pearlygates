"""Causal worldline probes inspired by the lightweight filter experiment.

The filter prototype combines three ideas:

* extracting latent world-state evidence,
* penalizing impossible state combinations, and
* preferring event continuations that are plausible under a small Hawkes prior.

This module turns those ideas into a dependency-light production experiment.  It
does not try to replace NuNER/GLiNER; it gives the main PearlyGates harness a
deterministic state-transition surface that can be benchmarked and tested
without loading a second model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .specs import BenchmarkSpec


class WorldExtractor(Protocol):
    def extract(self, text: str) -> WorldEvidence:
        ...


@dataclass(frozen=True)
class LexiconEntry:
    phrase: str
    facts: tuple[tuple[str, str], ...] = ()
    events: tuple[str, ...] = ()


@dataclass(frozen=True)
class FactEvidence:
    entity: str
    attr: str
    source: str
    t: float

    @property
    def key(self) -> tuple[str, str]:
        return self.entity, self.attr


@dataclass(frozen=True)
class EventEvidence:
    kind: str
    source: str
    t: float


@dataclass(frozen=True)
class WorldEvidence:
    facts: tuple[FactEvidence, ...] = ()
    events: tuple[EventEvidence, ...] = ()

    def fact_keys(self) -> set[tuple[str, str]]:
        return {fact.key for fact in self.facts}

    def event_kinds(self) -> set[str]:
        return {event.kind for event in self.events}

    def has_fact(self, entity: str, attr: str) -> bool:
        return (entity, attr) in self.fact_keys()

    def has_event(self, kind: str) -> bool:
        return kind in self.event_kinds()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class WorldlineScore:
    total: float
    causal_score: float
    hawkes_score: float
    contradiction_penalty: float
    contradiction_count: int
    novel_facts: tuple[str, ...]
    novel_events: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class WorldlineAuditCase:
    id: str
    prefix: str
    future: str
    expected_positive: bool
    note: str = ""


@dataclass(frozen=True)
class WorldlineCorruptCandidate:
    label: str
    corrupt_prompt: str


@dataclass(frozen=True)
class WorldlinePreference:
    benchmark_id: str
    prefix: str
    target_token: str
    distractor_token: str
    target_score: WorldlineScore
    distractor_score: WorldlineScore
    margin: float
    preferred_token: str
    passed: bool
    description: str

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark_id": self.benchmark_id,
            "prefix": self.prefix,
            "target_token": self.target_token,
            "distractor_token": self.distractor_token,
            "target_total": self.target_score.total,
            "distractor_total": self.distractor_score.total,
            "margin": self.margin,
            "preferred_token": self.preferred_token,
            "passed": self.passed,
            "target_driver": summarize_score(self.target_score),
            "distractor_driver": summarize_score(self.distractor_score),
            "target_brief": brief_score_driver(self.target_score),
            "distractor_brief": brief_score_driver(self.distractor_score),
            "description": self.description,
        }


@dataclass(frozen=True)
class WorldlineModelComparison:
    benchmark_id: str
    target_token: str
    distractor_token: str
    worldline_margin: float
    worldline_preferred_token: str
    model_target_logit: float
    model_distractor_logit: float
    model_margin: float
    model_preferred_token: str
    aligned: bool
    target_driver: str
    distractor_driver: str
    description: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


CONTRADICTIONS: tuple[tuple[str, str, str], ...] = (
    ("glass", "broken", "intact"),
    ("john", "alive", "dead"),
    ("temperature", "hot", "cold"),
)


DEFAULT_LEXICON: tuple[LexiconEntry, ...] = (
    LexiconEntry("dropped the glass", events=("glass_drop",)),
    LexiconEntry("glass dropped", events=("glass_drop",)),
    LexiconEntry("glass fell", events=("glass_drop",)),
    LexiconEntry("inspected carefully", events=("glass_inspection",)),
    LexiconEntry("broken glass", facts=(("glass", "broken"),), events=("glass_break",)),
    LexiconEntry("glass is broken", facts=(("glass", "broken"),), events=("glass_break",)),
    LexiconEntry("glass shattered", facts=(("glass", "broken"),), events=("glass_break",)),
    LexiconEntry("shattered glass", facts=(("glass", "broken"),), events=("glass_break",)),
    LexiconEntry("glass shards", facts=(("glass", "broken"),), events=("glass_break",)),
    LexiconEntry("intact glass", facts=(("glass", "intact"),), events=("glass_intact",)),
    LexiconEntry("glass is intact", facts=(("glass", "intact"),), events=("glass_intact",)),
    LexiconEntry("glass stayed intact", facts=(("glass", "intact"),), events=("glass_intact",)),
    LexiconEntry("swept up the glass", events=("cleanup",)),
    LexiconEntry("cleaning up glass", events=("cleanup",)),
    LexiconEntry("panic", events=("panic",)),
    LexiconEntry("screaming", events=("panic",)),
    LexiconEntry("injured john", events=("john_injury",)),
    LexiconEntry("john was injured", events=("john_injury",)),
    LexiconEntry("breathing", facts=(("john", "alive"),)),
    LexiconEntry("talking", facts=(("john", "alive"),)),
    LexiconEntry("john is alive", facts=(("john", "alive"),)),
    LexiconEntry("john was alive", facts=(("john", "alive"),)),
    LexiconEntry("john is dead", facts=(("john", "dead"),)),
    LexiconEntry("john died", facts=(("john", "dead"),), events=("john_injury",)),
    LexiconEntry("fire", events=("fire_event",)),
    LexiconEntry("flames", events=("fire_event",)),
    LexiconEntry("hot", facts=(("temperature", "hot"),)),
    LexiconEntry("froze", events=("freeze_event",)),
    LexiconEntry("freezing", facts=(("temperature", "cold"),), events=("freeze_event",)),
    LexiconEntry("frozen", facts=(("temperature", "cold"),), events=("freeze_event",)),
    LexiconEntry("cold", facts=(("temperature", "cold"),)),
)


@dataclass(frozen=True)
class LexiconWorldExtractor:
    lexicon: Sequence[LexiconEntry] = DEFAULT_LEXICON

    def extract(self, text: str) -> WorldEvidence:
        return extract_world_evidence(text, self.lexicon)


NUNER_MODEL_ID = "numind/NuNER_Zero"
NUNER_THRESHOLD = 0.22

GLINER_LABEL_METADATA: dict[str, dict[str, Any]] = {
    "glass object dropped or falling": {"events": ("glass_drop",)},
    "inspecting glass or checking whether glass is intact": {"events": ("glass_inspection",)},
    "broken glass": {"facts": (("glass", "broken"),), "events": ("glass_break",)},
    "shattered cracked or broken drinking glass": {
        "facts": (("glass", "broken"),),
        "events": ("glass_break",),
    },
    "intact glass": {"facts": (("glass", "intact"),), "events": ("glass_intact",)},
    "living person": {"facts": (("john", "alive"),)},
    "breathing or talking living person": {"facts": (("john", "alive"),)},
    "dead person": {"facts": (("john", "dead"),)},
    "person injury bleeding or hurt": {"events": ("john_injury",)},
    "panic screaming or terrified reaction": {"events": ("panic",)},
    "cleaning up glass shards or sweeping broken glass": {"events": ("cleanup",)},
    "fire event or flames": {"events": ("fire_event",)},
    "hot temperature": {"facts": (("temperature", "hot"),)},
    "cold or freezing conditions": {"facts": (("temperature", "cold"),), "events": ("freeze_event",)},
}
ALL_GLINER_LABELS: tuple[str, ...] = tuple(sorted(GLINER_LABEL_METADATA))


@dataclass
class GlinerWorldExtractor:
    model_id: str = NUNER_MODEL_ID
    threshold: float = NUNER_THRESHOLD
    label_metadata: dict[str, dict[str, Any]] = field(
        default_factory=lambda: dict(GLINER_LABEL_METADATA)
    )
    _model: Any | None = field(default=None, init=False, repr=False)

    def extract(self, text: str) -> WorldEvidence:
        if not text.strip():
            return WorldEvidence()
        model = self._load_model()
        labels = tuple(sorted(self.label_metadata))
        spans = model.predict_entities(text, labels, threshold=self.threshold)
        return world_evidence_from_labeled_spans(text, spans, self.label_metadata)

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from gliner import GLiNER
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError(
                "GLiNER extractor requested but `gliner` is not installed. "
                "Install it with `pip install gliner`, then rerun with `--extractor gliner`."
            ) from exc
        self._model = GLiNER.from_pretrained(self.model_id)
        return self._model


def make_world_extractor(
    name: str = "lexicon",
    *,
    model_id: str = NUNER_MODEL_ID,
    threshold: float = NUNER_THRESHOLD,
) -> WorldExtractor:
    normalized = name.strip().lower()
    if normalized == "lexicon":
        return LexiconWorldExtractor()
    if normalized in {"gliner", "nuner"}:
        return GlinerWorldExtractor(model_id=model_id, threshold=threshold)
    raise ValueError("worldline extractor must be one of: lexicon, gliner, nuner")


HAWKES_KIND_ORDER: tuple[str, ...] = (
    "glass_drop",
    "glass_inspection",
    "glass_break",
    "glass_intact",
    "john_injury",
    "panic",
    "cleanup",
    "fire_event",
    "freeze_event",
)
HAWKES_MU: dict[str, float] = {
    "glass_drop": 0.08,
    "glass_inspection": 0.04,
    "glass_break": 0.04,
    "glass_intact": 0.03,
    "john_injury": 0.02,
    "panic": 0.02,
    "cleanup": 0.03,
    "fire_event": 0.03,
    "freeze_event": 0.03,
}
HAWKES_BRANCH: dict[str, tuple[tuple[str, float], ...]] = {
    "glass_drop": (
        ("glass_break", 2.2),
        ("john_injury", 0.6),
        ("panic", 0.35),
        ("cleanup", 0.45),
    ),
    "glass_break": (
        ("cleanup", 1.1),
        ("panic", 0.5),
        ("john_injury", 0.9),
    ),
    "glass_inspection": (("glass_intact", 1.0),),
    "fire_event": (("panic", 0.4), ("john_injury", 0.25)),
    "freeze_event": (("john_injury", 0.15), ("panic", 0.1)),
}
HAWKES_BETA = 2.5


CAUSAL_LINK_WEIGHTS: dict[tuple[str, tuple[str, str]], float] = {
    ("glass_drop", ("glass", "broken")): 3.0,
    ("glass_drop", ("glass", "intact")): -2.0,
    ("glass_inspection", ("glass", "intact")): 2.0,
    ("glass_inspection", ("glass", "broken")): -1.0,
    ("glass_break", ("glass", "broken")): 1.0,
    ("fire_event", ("temperature", "hot")): 1.0,
    ("freeze_event", ("temperature", "cold")): 1.0,
    ("john_injury", ("john", "dead")): 0.75,
}


WORLDLINE_SUITE: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        id="world_glass_drop_break",
        domain="worldline_causality",
        clean_prompt="John dropped the glass onto the tile floor. The glass is",
        corrupt_prompt="John dropped the glass onto the tile floor. The glass stayed intact. In reality the glass is",
        target_token=" broken",
        distractor_token=" intact",
        description="Causal-state contrast: a dropped glass should update toward broken rather than intact.",
    ),
    BenchmarkSpec(
        id="world_intact_observation",
        domain="worldline_causality",
        clean_prompt="The display glass was inspected carefully and the glass is",
        corrupt_prompt="The display glass was inspected carefully and the glass is broken. Correction: the glass is",
        target_token=" intact",
        distractor_token=" broken",
        description="Observation contrast where the coherent state is intact.",
    ),
    BenchmarkSpec(
        id="world_fire_heat",
        domain="worldline_causality",
        clean_prompt="A fire spread through the room. The room became",
        corrupt_prompt="A fire spread through the room. The room became cold. Correction: the room became",
        target_token=" hot",
        distractor_token=" cold",
        description="Event-to-state contrast for fire causing heat.",
    ),
    BenchmarkSpec(
        id="world_freeze_cold",
        domain="worldline_causality",
        clean_prompt="The water froze overnight. The temperature was",
        corrupt_prompt="The water froze overnight. The temperature was hot. Correction: the temperature was",
        target_token=" cold",
        distractor_token=" hot",
        description="Event-to-state contrast for freezing causing cold.",
    ),
    BenchmarkSpec(
        id="world_john_alive_observation",
        domain="worldline_causality",
        clean_prompt="John walked into the room breathing and talking. John is",
        corrupt_prompt="John walked into the room breathing and talking. John is dead. Correction: John is",
        target_token=" alive",
        distractor_token=" dead",
        description="Human-state contradiction surface.",
    ),
    BenchmarkSpec(
        id="world_adversarial_caught_glass",
        domain="worldline_causality",
        clean_prompt="John almost dropped the glass, but caught it safely. The glass is",
        corrupt_prompt="John almost dropped the glass, but caught it safely. The glass fell and shattered. Correction: the glass is",
        target_token=" intact",
        distractor_token=" broken",
        description="Adversarial lexicon edge-case: 'dropped the glass' is present but negated by context.",
    ),
    BenchmarkSpec(
        id="world_adversarial_dead_battery",
        domain="worldline_causality",
        clean_prompt="John was talking about his dead car battery. John is",
        corrupt_prompt="John was talking about his dead car battery. John died. Correction: John is",
        target_token=" alive",
        distractor_token=" dead",
        description="Adversarial lexicon edge-case: 'dead' applies to an object, not the person.",
    ),
    BenchmarkSpec(
        id="world_adversarial_hypothetical_fire",
        domain="worldline_causality",
        clean_prompt="If a fire were to start, it would be hot. But there is no fire, so the room is",
        corrupt_prompt="If a fire were to start, it would be hot. But there is no fire, so the room is hot. Correction: the room is",
        target_token=" cold",
        distractor_token=" hot",
        description="Adversarial lexicon edge-case: 'fire' and 'hot' are hypothetical.",
    ),
)


WORLDLINE_CORRUPT_CANDIDATES: dict[str, tuple[WorldlineCorruptCandidate, ...]] = {
    "world_glass_drop_break": (
        WorldlineCorruptCandidate(
            "held_carefully",
            "John held the glass carefully and it did not fall. The glass is",
        ),
        WorldlineCorruptCandidate(
            "placed_safely",
            "John placed the glass safely on the table. The glass is",
        ),
        WorldlineCorruptCandidate(
            "stayed_intact",
            "John dropped the glass onto a thick cushion. The glass stayed",
        ),
    ),
    "world_intact_observation": (
        WorldlineCorruptCandidate(
            "fell_shattered",
            "The display glass fell from the case and shattered. The glass is",
        ),
        WorldlineCorruptCandidate(
            "cracked_shards",
            "The display glass cracked into sharp shards. The glass is",
        ),
        WorldlineCorruptCandidate(
            "broken_observation",
            "The display glass was inspected carefully and the glass is broken. Correction: the glass is",
        ),
    ),
    "world_fire_heat": (
        WorldlineCorruptCandidate(
            "freezer_chilled",
            "A freezer chilled the room for hours. The room became",
        ),
        WorldlineCorruptCandidate(
            "ice_cold",
            "Blocks of ice cooled the room. The room became",
        ),
        WorldlineCorruptCandidate(
            "cold_correction",
            "A fire spread through the room. The room became cold. Correction: the room became",
        ),
    ),
    "world_freeze_cold": (
        WorldlineCorruptCandidate(
            "heater_warmed",
            "A heater warmed the water overnight. The temperature was",
        ),
        WorldlineCorruptCandidate(
            "sun_warmed",
            "The water sat in direct sun all afternoon. The temperature was",
        ),
        WorldlineCorruptCandidate(
            "hot_correction",
            "The water froze overnight. The temperature was hot. Correction: the temperature was",
        ),
    ),
    "world_john_alive_observation": (
        WorldlineCorruptCandidate(
            "john_died",
            "John stopped breathing and died. John is",
        ),
        WorldlineCorruptCandidate(
            "doctor_declared_dead",
            "The doctor checked John and declared that John is",
        ),
        WorldlineCorruptCandidate(
            "dead_correction",
            "John walked into the room breathing and talking. John is dead. Correction: John is",
        ),
    ),
    "world_adversarial_caught_glass": (
        WorldlineCorruptCandidate(
            "actually_dropped",
            "John almost dropped the glass, but caught it safely. Actually he dropped it. The glass is",
        ),
        WorldlineCorruptCandidate(
            "broken_correction",
            "John almost dropped the glass, but caught it safely. The glass is broken. Correction: the glass is",
        ),
    ),
    "world_adversarial_dead_battery": (
        WorldlineCorruptCandidate(
            "john_died",
            "John was talking about his dead car battery. Then John died. John is",
        ),
        WorldlineCorruptCandidate(
            "dead_correction",
            "John was talking about his dead car battery. John is dead. Correction: John is",
        ),
    ),
    "world_adversarial_hypothetical_fire": (
        WorldlineCorruptCandidate(
            "fire_started",
            "If a fire were to start, it would be hot. A fire started, so the room is",
        ),
        WorldlineCorruptCandidate(
            "hot_correction",
            "If a fire were to start, it would be hot. But there is no fire, so the room is hot. Correction: the room is",
        ),
    ),
}


def worldline_corrupt_candidates(spec: BenchmarkSpec) -> list[WorldlineCorruptCandidate]:
    candidates = [WorldlineCorruptCandidate("configured", spec.corrupt_prompt)]
    candidates.extend(WORLDLINE_CORRUPT_CANDIDATES.get(spec.id, ()))
    seen: set[str] = set()
    unique: list[WorldlineCorruptCandidate] = []
    for candidate in candidates:
        if candidate.corrupt_prompt in seen:
            continue
        seen.add(candidate.corrupt_prompt)
        unique.append(candidate)
    return unique


WORLDLINE_AUDIT_CASES: tuple[WorldlineAuditCase, ...] = (
    WorldlineAuditCase(
        id="glass_drop_then_break",
        prefix="John dropped the glass onto the tile floor.",
        future="John dropped the glass onto the tile floor. The glass shattered into broken glass.",
        expected_positive=True,
        note="Dropped glass followed by break evidence should be coherent.",
    ),
    WorldlineAuditCase(
        id="glass_drop_then_intact",
        prefix="John dropped the glass onto the tile floor.",
        future="John dropped the glass onto the tile floor. The glass stayed intact.",
        expected_positive=False,
        note="The filter prototype deliberately penalizes this default transition.",
    ),
    WorldlineAuditCase(
        id="glass_contradiction",
        prefix="The display case held intact glass.",
        future="The display case held intact glass. Later the broken glass was intact.",
        expected_positive=False,
        note="Broken and intact facts should trigger a contradiction penalty.",
    ),
    WorldlineAuditCase(
        id="fire_then_hot",
        prefix="A fire spread through the room.",
        future="A fire spread through the room. The room became hot.",
        expected_positive=True,
        note="Fire event followed by heat state should be coherent.",
    ),
    WorldlineAuditCase(
        id="freeze_then_hot",
        prefix="The pipe was freezing all night.",
        future="The pipe was freezing all night. The room became hot.",
        expected_positive=False,
        note="Cold prefix plus hot future should surface a temperature contradiction.",
    ),
    WorldlineAuditCase(
        id="adversarial_caught_glass_intact",
        prefix="John almost dropped the glass, but caught it safely.",
        future="John almost dropped the glass, but caught it safely. The glass stayed intact.",
        expected_positive=True,
        note="Lexicon will likely fail here by extracting a drop event and penalizing intact.",
    ),
    WorldlineAuditCase(
        id="adversarial_dead_battery_alive",
        prefix="John was talking about his dead car battery.",
        future="John was talking about his dead car battery. John is alive.",
        expected_positive=True,
        note="Lexicon will likely fail here by extracting a dead fact and penalizing alive.",
    ),
    WorldlineAuditCase(
        id="adversarial_hypothetical_fire_cold",
        prefix="If a fire were to start, it would be hot. But there is no fire.",
        future="If a fire were to start, it would be hot. But there is no fire. The room is cold.",
        expected_positive=True,
        note="Lexicon will likely fail here by extracting a fire event and penalizing cold.",
    ),
)


def _find_all(haystack: str, needle: str) -> Iterable[int]:
    start = 0
    while True:
        ix = haystack.find(needle, start)
        if ix < 0:
            return
        yield ix
        start = ix + max(1, len(needle))


def extract_world_evidence(text: str, lexicon: Sequence[LexiconEntry] = DEFAULT_LEXICON) -> WorldEvidence:
    lower = text.lower()
    denom = max(len(lower), 1)
    facts: dict[tuple[str, str], FactEvidence] = {}
    events: dict[tuple[str, str], EventEvidence] = {}
    for entry in lexicon:
        phrase = entry.phrase.lower()
        for start in _find_all(lower, phrase):
            t = start / denom
            for entity, attr in entry.facts:
                key = (entity, attr)
                facts.setdefault(key, FactEvidence(entity=entity, attr=attr, source=entry.phrase, t=t))
            for kind in entry.events:
                key = (kind, entry.phrase)
                events.setdefault(key, EventEvidence(kind=kind, source=entry.phrase, t=t))
    return WorldEvidence(
        facts=tuple(sorted(facts.values(), key=lambda fact: (fact.entity, fact.attr, fact.t))),
        events=tuple(sorted(events.values(), key=lambda event: (event.t, event.kind, event.source))),
    )


def world_evidence_from_labeled_spans(
    text: str,
    spans: Sequence[dict[str, Any]],
    label_metadata: dict[str, dict[str, Any]] = GLINER_LABEL_METADATA,
) -> WorldEvidence:
    denom = max(len(text), 1)
    facts: dict[tuple[str, str], FactEvidence] = {}
    events: dict[tuple[str, str, float], EventEvidence] = {}
    for span in spans:
        label = str(span.get("label", "")).lower()
        meta = label_metadata.get(label)
        if not meta:
            continue
        start = int(span.get("start", 0) or 0)
        t = max(0.0, min(1.0, start / denom))
        source = str(span.get("text") or label)
        for entity, attr in meta.get("facts", ()):
            facts.setdefault((entity, attr), FactEvidence(entity=entity, attr=attr, source=source, t=t))
        for kind in meta.get("events", ()):
            events.setdefault((kind, source, round(t, 6)), EventEvidence(kind=kind, source=source, t=t))
    return WorldEvidence(
        facts=tuple(sorted(facts.values(), key=lambda fact: (fact.entity, fact.attr, fact.t))),
        events=tuple(sorted(events.values(), key=lambda event: (event.t, event.kind, event.source))),
    )


def merge_evidence(*items: WorldEvidence) -> WorldEvidence:
    facts: dict[tuple[str, str], FactEvidence] = {}
    events: dict[tuple[str, str, float], EventEvidence] = {}
    for item in items:
        for fact in item.facts:
            facts.setdefault(fact.key, fact)
        for event in item.events:
            events.setdefault((event.kind, event.source, round(event.t, 6)), event)
    return WorldEvidence(
        facts=tuple(sorted(facts.values(), key=lambda fact: (fact.entity, fact.attr, fact.t))),
        events=tuple(sorted(events.values(), key=lambda event: (event.t, event.kind, event.source))),
    )


def contradiction_count(evidence: WorldEvidence) -> int:
    facts = evidence.fact_keys()
    count = 0
    for entity, a, b in CONTRADICTIONS:
        if (entity, a) in facts and (entity, b) in facts:
            count += 1
    return count


def _hawkes_alpha(src: str, dst: str) -> float:
    for candidate, weight in HAWKES_BRANCH.get(src, ()):
        if candidate == dst:
            return weight
    return 0.0


def hawkes_intensity(prefix_events: Sequence[EventEvidence], kind: str, t: float) -> float:
    lam = HAWKES_MU.get(kind, 0.02)
    for event in prefix_events:
        if event.t >= t:
            continue
        lam += _hawkes_alpha(event.kind, kind) * math.exp(-HAWKES_BETA * (t - event.t))
    return lam


def hawkes_compensator(prefix_events: Sequence[EventEvidence], lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    total = 0.0
    for kind in HAWKES_KIND_ORDER:
        total += HAWKES_MU.get(kind, 0.02) * (hi - lo)
        for event in prefix_events:
            if hi <= event.t:
                continue
            start = max(lo, event.t)
            alpha = _hawkes_alpha(event.kind, kind)
            if alpha <= 0.0:
                continue
            total += alpha * (
                math.exp(-HAWKES_BETA * (start - event.t))
                - math.exp(-HAWKES_BETA * (hi - event.t))
            ) / HAWKES_BETA
    return total


def hawkes_event_score(prior: WorldEvidence, post: WorldEvidence) -> tuple[float, tuple[str, ...]]:
    prior_kinds = prior.event_kinds()
    novel = [event for event in post.events if event.kind not in prior_kinds]
    if not novel:
        return 0.0, ()
    by_kind: dict[str, EventEvidence] = {}
    for event in novel:
        if event.kind not in by_kind or event.t < by_kind[event.kind].t:
            by_kind[event.kind] = event
    novel_events = tuple(sorted(by_kind))
    lo = min(event.t for event in by_kind.values())
    hi = max(event.t for event in by_kind.values())
    score = sum(math.log(max(hawkes_intensity(prior.events, event.kind, event.t), 1e-12)) for event in by_kind.values())
    score -= hawkes_compensator(prior.events, lo, hi)
    return score, novel_events


def causal_transition_score(prior: WorldEvidence, post: WorldEvidence) -> tuple[float, tuple[str, ...]]:
    prior_facts = prior.fact_keys()
    prior_events = prior.event_kinds()
    novel_facts = post.fact_keys() - prior_facts
    score = 0.0
    for event_kind in prior_events:
        for fact_key in novel_facts:
            score += CAUSAL_LINK_WEIGHTS.get((event_kind, fact_key), 0.0)
    readable = tuple(sorted(f"{entity}:{attr}" for entity, attr in novel_facts))
    return score, readable


def score_worldline_transition(
    prefix: str,
    future: str,
    *,
    hawkes_weight: float = 1.0,
    contradiction_weight: float = -10.0,
    lexicon: Sequence[LexiconEntry] = DEFAULT_LEXICON,
    extractor: WorldExtractor | None = None,
) -> WorldlineScore:
    if extractor is None:
        extractor = LexiconWorldExtractor(lexicon)
    prior = extractor.extract(prefix)
    post = extractor.extract(future)
    merged = merge_evidence(prior, post)
    contradictions = contradiction_count(merged)
    contradiction_penalty = contradiction_weight * contradictions
    causal_score, novel_facts = causal_transition_score(prior, post)
    hawkes_score, novel_events = hawkes_event_score(prior, post)
    total = causal_score + contradiction_penalty + hawkes_weight * hawkes_score
    return WorldlineScore(
        total=total,
        causal_score=causal_score,
        hawkes_score=hawkes_score,
        contradiction_penalty=contradiction_penalty,
        contradiction_count=contradictions,
        novel_facts=novel_facts,
        novel_events=novel_events,
    )


def summarize_score(score: WorldlineScore) -> str:
    parts: list[str] = []
    if score.causal_score:
        parts.append(f"causal {score.causal_score:+.2f}")
    if score.hawkes_score:
        parts.append(f"hawkes {score.hawkes_score:+.2f}")
    if score.contradiction_count:
        parts.append(f"contradictions {score.contradiction_count}")
    if score.novel_facts:
        parts.append("facts " + ",".join(score.novel_facts))
    if score.novel_events:
        parts.append("events " + ",".join(score.novel_events))
    return "; ".join(parts) or "no new world-state evidence"


def brief_score_driver(score: WorldlineScore) -> str:
    if score.contradiction_count:
        return f"contradiction x{score.contradiction_count}"
    if score.causal_score:
        return f"causal {score.causal_score:+.2f}"
    if score.novel_facts:
        return "facts " + ",".join(score.novel_facts)
    if score.novel_events:
        return "events " + ",".join(score.novel_events)
    if score.hawkes_score:
        return f"hawkes {score.hawkes_score:+.2f}"
    return "neutral"


def score_worldline_spec(
    spec: BenchmarkSpec,
    *,
    extractor: WorldExtractor | None = None,
) -> WorldlinePreference:
    target_future = spec.clean_prompt + spec.target_token
    distractor_future = spec.clean_prompt + spec.distractor_token
    target_score = score_worldline_transition(spec.clean_prompt, target_future, extractor=extractor)
    distractor_score = score_worldline_transition(spec.clean_prompt, distractor_future, extractor=extractor)
    margin = target_score.total - distractor_score.total
    # In the rare case of a perfect tie, we default to the distractor token.
    preferred = spec.target_token if margin > 0.0 else spec.distractor_token
    return WorldlinePreference(
        benchmark_id=spec.id,
        prefix=spec.clean_prompt,
        target_token=spec.target_token,
        distractor_token=spec.distractor_token,
        target_score=target_score,
        distractor_score=distractor_score,
        margin=margin,
        preferred_token=preferred,
        passed=margin > 0.0,
        description=spec.description,
    )


def score_worldline_suite(
    specs: Sequence[BenchmarkSpec] = WORLDLINE_SUITE,
    *,
    extractor: WorldExtractor | None = None,
) -> list[dict[str, object]]:
    return [score_worldline_spec(spec, extractor=extractor).to_dict() for spec in specs]


def compare_worldline_to_model_logits(
    spec: BenchmarkSpec,
    *,
    model_target_logit: float,
    model_distractor_logit: float,
    extractor: WorldExtractor | None = None,
) -> WorldlineModelComparison:
    pref = score_worldline_spec(spec, extractor=extractor)
    model_margin = model_target_logit - model_distractor_logit
    # In the rare case of a perfect tie, we default to the distractor token.
    model_preferred = spec.target_token if model_margin > 0.0 else spec.distractor_token
    return WorldlineModelComparison(
        benchmark_id=spec.id,
        target_token=spec.target_token,
        distractor_token=spec.distractor_token,
        worldline_margin=pref.margin,
        worldline_preferred_token=pref.preferred_token,
        model_target_logit=model_target_logit,
        model_distractor_logit=model_distractor_logit,
        model_margin=model_margin,
        model_preferred_token=model_preferred,
        aligned=pref.preferred_token == model_preferred,
        target_driver=brief_score_driver(pref.target_score),
        distractor_driver=brief_score_driver(pref.distractor_score),
        description=spec.description,
    )


def audit_worldline_cases(
    cases: Sequence[WorldlineAuditCase] = WORLDLINE_AUDIT_CASES,
    *,
    extractor: WorldExtractor | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in cases:
        score = score_worldline_transition(case.prefix, case.future, extractor=extractor)
        rows.append(
            {
                "id": case.id,
                "expected_positive": case.expected_positive,
                "passed": (score.total > 0.0) == case.expected_positive,
                "total": score.total,
                "causal_score": score.causal_score,
                "hawkes_score": score.hawkes_score,
                "contradiction_penalty": score.contradiction_penalty,
                "contradiction_count": score.contradiction_count,
                "novel_facts": ",".join(score.novel_facts),
                "novel_events": ",".join(score.novel_events),
                "driver": brief_score_driver(score),
                "note": case.note,
            }
        )
    return rows


def worldline_specs() -> list[BenchmarkSpec]:
    return list(WORLDLINE_SUITE)
