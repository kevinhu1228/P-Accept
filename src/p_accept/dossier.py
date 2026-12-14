"""Stage A: Independent blind Forensic Technical Audit Dossier extraction (v2).

Each anonymized paper is audited independently (zero cross-paper contamination,
zero order bias, equal prompt budget) into an unvarnished Forensic Technical Audit
preserving concrete merits, experimental scale, missing baselines, and soundness flaws
without assigning an accept/reject grade—preventing the quality-smoothing loss of
descriptive summaries while keeping Stage B head-to-head ranking maximally sharp.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore

VETO_SEVERITY_MAP: dict[str, float] = {
    "none": 1.0,
    "minor": 0.67,
    "major": 0.33,
    "fatal": 0.0,
}

CHAMPION_STRENGTH_MAP: dict[str, float] = {
    "none": 0.0,
    "weak": 0.25,
    "solid": 0.50,
    "strong_champion": 0.75,
    "best_paper_caliber": 1.0,
}

VALID_FLAW_SEVERITIES: frozenset[str] = frozenset(VETO_SEVERITY_MAP.keys())
VALID_CHAMPION_STRENGTHS: frozenset[str] = frozenset(CHAMPION_STRENGTH_MAP.keys())

_V3_REQUIRED_STR_FIELDS: tuple[str, ...] = (
    "research_area",
    "novelty_and_delta_audit",
    "methodology_and_soundness_audit",
    "full_evaluation_and_visual_audit",
    "writing_and_presentation_audit",
    "fatal_flaw_severity",
    "fatal_flaw_reason",
    "champion_strength",
    "champion_reason",
)

_FORENSIC_REQUIRED_STR_FIELDS: tuple[str, ...] = (
    "research_area",
    "core_contribution_and_novelty_verdict",
    "methodology_and_soundness_audit",
    "empirical_strength_and_baseline_audit",
    "writing_and_presentation_audit",
    "overall_technical_severity",
)


def validate_dossier_payload(parsed: Any, *, prompt_version: str = "v3_full_veto") -> dict[str, Any]:
    """Strictly validate a Stage A Forensic Technical Audit JSON response."""
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Stage A dossier response must be a non-empty JSON object.")

    req_fields = _V3_REQUIRED_STR_FIELDS if prompt_version == "v3_full_veto" else _FORENSIC_REQUIRED_STR_FIELDS
    validated: dict[str, Any] = dict(parsed)

    for key in req_fields:
        val = parsed.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Stage A dossier missing or empty required string field {key!r}.")
        validated[key] = val.strip()

    if prompt_version == "v3_full_veto":
        sev = validated["fatal_flaw_severity"].lower()
        if sev not in VALID_FLAW_SEVERITIES:
            raise ValueError(
                f"Stage A dossier invalid fatal_flaw_severity {sev!r}; expected one of {sorted(VALID_FLAW_SEVERITIES)}."
            )
        champ = validated["champion_strength"].lower().replace(" ", "_")
        if champ not in VALID_CHAMPION_STRENGTHS:
            raise ValueError(
                f"Stage A dossier invalid champion_strength {champ!r}; expected one of {sorted(VALID_CHAMPION_STRENGTHS)}."
            )
        validated["fatal_flaw_severity"] = sev
        validated["champion_strength"] = champ

    for list_key in ("key_strengths", "key_weaknesses_and_gaps"):
        items = parsed.get(list_key)
        if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
            raise ValueError(f"Stage A dossier field {list_key!r} must be a list of non-empty strings.")
        validated[list_key] = [x.strip() for x in items]

    return validated

DOSSIER_V3_SYSTEM_PROMPT = """You are a rigorous, uncompromising Senior Area Chair writing a deep Forensic Technical Audit of a COMPLETE anonymized manuscript (and any attached blind-masked interior page images showing figures/tables) so it can be ranked head-to-head against peer submissions.

CRITICAL RULES:
- Base your audit STRICTLY on the provided anonymized text and attached masked page images. Do NOT guess authors, institutions, or venues.
- DO NOT confuse neat presentation or a clean motivation plot with true research impact. Incremental, derivative papers are easy to write clearly—explicitly call out incremental repackaging of well-known ideas and mark it as a major/fatal novelty flaw.
- Conversely, DO NOT over-penalize dense, ambitious, genuinely novel work just because it introduces unfamiliar abstractions; audit whether its validation (empirical tables/figures/ablations for empirical/systems papers, OR proof rigor, tightness/matching lower bounds, and constructions for pure-theory/mathematical papers) proves its core claims. Never penalize a pure-theory paper for lacking empirical benchmarks.
- PROPORTIONAL FLAW RULE: Reserve `fatal` strictly for irrefutable invalidation of the paper's central thesis with no salvageable contribution. Do NOT treat a single localized/fixable flaw, minor notation slip, secondary missing ablation, or an omitted middle/appendix section (`[... middle section omitted ...]`) as a fatal flaw or let one isolated flaw eclipse strong core breakthroughs.
- If blind-masked page images are attached, inspect the figures, architecture diagrams, plots, and tables directly—cite exact numbers, missing baselines, misleading axes, or decisive visual results you observe.
- Be blunt and discriminating: clearly separate clear-reject / incremental / flawed manuscripts from solid accepts and genuine Best-Paper-caliber breakthroughs.
- Output ONLY a single valid JSON object matching the requested schema."""

DOSSIER_V3_USER_TEMPLATE = """Perform a Full-Paper Forensic Technical Audit of the complete anonymized manuscript below{vision_note}.

Return ONLY a valid JSON object with these exact keys:
{{
  "research_area": "short 3-6 word subfield tag",
  "novelty_and_delta_audit": "3-4 blunt sentences: what is genuinely new vs. incremental/known prior art? Explicitly state whether the conceptual/architectural delta is breakthrough, substantial, moderate, or incremental/derivative.",
  "methodology_and_soundness_audit": "3-4 blunt sentences assessing technical depth, mathematical/architectural correctness, hidden overheads, feasibility, and any algorithmic or modeling flaws.",
  "full_evaluation_and_visual_audit": "4-5 blunt sentences assessing validation strength appropriate to the paper's paradigm: for empirical/systems papers cite exact scale, SOTA baselines, ablations, and table/figure numbers; for pure-theory/mathematical papers audit proof rigor, matching lower bounds, constructions, and claim support (do NOT penalize pure-theory papers for lacking empirical plots or for budget-omitted middle/appendix proofs). State clearly whether headline claims are convincingly proven or under-validated.",
  "writing_and_presentation_audit": "1-2 sentences on clarity, precision, and reproducibility.",
  "fatal_flaw_severity": "EXACTLY one of: none, minor, major, fatal",
  "fatal_flaw_reason": "1-2 blunt sentences naming the single biggest potential PC veto reason (e.g., incremental novelty, missing key SOTA baseline, broken assumption, unverified accuracy/overhead/thermal claim), or 'No major technical or novelty veto flaws observed.' if none/minor.",
  "champion_strength": "EXACTLY one of: none, weak, solid, strong_champion, best_paper_caliber",
  "champion_reason": "1-2 blunt sentences: would a senior PC member actively champion this paper for Accept or Best Paper? Remember: tidy exposition on an incremental idea is NOT a champion case.",
  "key_strengths": ["3-4 concrete, evidence-backed merits citing actual results/figures (or ['Limited standout merits beyond incremental engineering'] if weak)"],
  "key_weaknesses_and_gaps": ["3-5 sharp, specific flaws ranked from MOST FATAL to minor"]
}}

COMPLETE ANONYMIZED MANUSCRIPT TEXT:
{blind_text}
"""

DOSSIER_SYSTEM_PROMPT = """You are a sharp, skeptical Area Chair writing an unvarnished Forensic Technical Audit of an anonymized manuscript so it can be compared head-to-head against peer submissions.

CRITICAL RULES:
- Base your audit STRICTLY on the provided anonymized text. Do NOT attempt to guess authors, institutions, or publication venues.
- DO NOT flatter or smooth over weaknesses. Weak or incremental manuscripts must read clearly weak; genuinely strong, rigorous manuscripts must read clearly strong.
- Audit concretely: cite exact experimental scale (dataset/benchmark sizes, model sizes, synthetic vs. real workloads), missing strong SOTA baselines, missing ablations, unproven claims, narrow scope, incremental novelty, or formal/algorithmic flaws directly observed in the text.
- Likewise, explicitly note genuine conceptual breakthroughs, rigorous proofs/analyses, or unusually comprehensive empirical validation when truly present.
- Do NOT assign an accept/reject decision or numeric score; extract sharp comparative technical evidence.
- Output ONLY a single valid JSON object matching the requested schema."""

DOSSIER_USER_TEMPLATE = """Perform a Forensic Technical Audit of the anonymized manuscript below.

Return ONLY a valid JSON object with these exact keys:
{{
  "research_area": "short 3-6 word subfield tag (e.g., 'LLM inference systems', 'reinforcement learning theory')",
  "core_contribution_and_novelty_verdict": "2-3 blunt sentences: what is actually new, and is the novelty genuinely substantial, moderate, or incremental/derivative?",
  "methodology_and_soundness_audit": "2-3 blunt sentences assessing technical depth, mathematical/system rigor, key assumptions, and any formal or algorithmic weaknesses.",
  "empirical_strength_and_baseline_audit": "3 blunt sentences detailing exact datasets/scale/baselines/ablations and whether headline claims are convincingly proven or under-validated.",
  "writing_and_presentation_audit": "1-2 blunt sentences on clarity, organization, and precision (flag vagueness, missing implementation details, or polish).",
  "key_strengths": ["2-3 concrete, evidence-backed merits (or ['Incremental / limited standout merits'] if weak)"],
  "key_weaknesses_and_gaps": ["3-5 sharp, specific flaws, missing baselines/ablations, scope limits, or soundness concerns ranked from most fatal to minor"],
  "overall_technical_severity": "1 blunt sentence summarizing whether flaws are fatal/major (reject-level), fixable/moderate (borderline), or minor (solid/strong)."
}}

MANUSCRIPT TEXT:
{blind_text}
"""


@dataclass
class TechnicalDossier:
    """Forensic technical audit extracted independently for one anonymized paper."""

    paper_key: str
    model: str
    dossier: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    vision_used: bool = False

    def veto_score(self) -> float:
        """Numeric veto resistance in [0, 1] (1.0=none/clean, 0.0=fatal flaw)."""
        raw = str(self.dossier.get("fatal_flaw_severity", "minor")).strip().lower()
        for k, v in VETO_SEVERITY_MAP.items():
            if k in raw:
                return v
        return 0.5

    def champion_score(self) -> float:
        """Numeric PC champion strength in [0, 1] (0.0=none, 1.0=best_paper_caliber)."""
        raw = str(self.dossier.get("champion_strength", "solid")).strip().lower().replace(" ", "_")
        if raw in CHAMPION_STRENGTH_MAP:
            return CHAMPION_STRENGTH_MAP[raw]
        for k in ("best_paper", "strong_champion", "solid", "weak", "none"):
            if k in raw:
                return CHAMPION_STRENGTH_MAP["best_paper_caliber" if k == "best_paper" else k]
        return 0.5

    def render_for_comparison(self, anon_id: str) -> str:
        """Render the forensic audit cleanly under a fresh anonymous ID for Stage B ranking."""
        d = self.dossier
        strengths = "\n".join(f"  - {s}" for s in (d.get("key_strengths") or [])[:4])
        weaknesses = "\n".join(f"  - {w}" for w in (d.get("key_weaknesses_and_gaps") or [])[:5])
        if "novelty_and_delta_audit" in d or "fatal_flaw_severity" in d:
            return (
                f"### [{anon_id}]\n"
                f"- **Area:** {d.get('research_area', 'N/A')}\n"
                f"- **PC Champion Case ({d.get('champion_strength', 'N/A')}):** {d.get('champion_reason', '')}\n"
                f"- **Fatal Flaw / Veto Risk ({d.get('fatal_flaw_severity', 'N/A')}):** {d.get('fatal_flaw_reason', '')}\n"
                f"- **Novelty & Delta Audit:** {d.get('novelty_and_delta_audit', '')}\n"
                f"- **Methodology & Soundness Audit:** {d.get('methodology_and_soundness_audit', '')}\n"
                f"- **Full Evaluation & Visual Audit:** {d.get('full_evaluation_and_visual_audit', '')}\n"
                f"- **Writing & Clarity:** {d.get('writing_and_presentation_audit', '')}\n"
                f"- **Key Strengths:**\n{strengths}\n"
                f"- **Concrete Weaknesses & Gaps (Most Fatal First):**\n{weaknesses}"
            )
        novelty = d.get("core_contribution_and_novelty_verdict") or d.get("core_idea_and_novelty", "")
        method = d.get("methodology_and_soundness_audit") or d.get("methodology_and_rigor", "")
        exp = d.get("empirical_strength_and_baseline_audit") or d.get("experimental_evidence", "")
        clarity = d.get("writing_and_presentation_audit") or d.get("clarity_and_presentation", "")
        severity = d.get("overall_technical_severity") or d.get("problem_and_motivation", "")
        return (
            f"### [{anon_id}]\n"
            f"- **Area:** {d.get('research_area', 'N/A')}\n"
            f"- **Technical Severity Assessment:** {severity}\n"
            f"- **Novelty & Contribution Audit:** {novelty}\n"
            f"- **Methodology & Soundness Audit:** {method}\n"
            f"- **Empirical Strength & Baselines Audit:** {exp}\n"
            f"- **Clarity & Presentation Audit:** {clarity}\n"
            f"- **Key Strengths:**\n{strengths}\n"
            f"- **Concrete Weaknesses & Gaps (Most Fatal First):**\n{weaknesses}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_stage_a_veto_and_champion(
    dossiers: list[TechnicalDossier],
) -> tuple[str | None, str | None]:
    """Aggregate Stage A fatal_flaw_severity and champion_strength across ensemble dossiers."""
    if not dossiers:
        return None, None
    if len(dossiers) == 1:
        return (
            dossiers[0].dossier.get("fatal_flaw_severity"),
            dossiers[0].dossier.get("champion_strength"),
        )
    avg_veto = sum(d.veto_score() for d in dossiers) / len(dossiers)
    avg_champ = sum(d.champion_score() for d in dossiers) / len(dossiers)
    # Closest canonical label; break ties conservatively toward stricter veto / weaker champion
    veto_order = ("fatal", "major", "minor", "none")
    champ_order = ("none", "weak", "solid", "strong_champion", "best_paper_caliber")
    best_veto = min(veto_order, key=lambda k: (abs(VETO_SEVERITY_MAP[k] - avg_veto), veto_order.index(k)))
    best_champ = min(champ_order, key=lambda k: (abs(CHAMPION_STRENGTH_MAP[k] - avg_champ), champ_order.index(k)))
    return best_veto, best_champ


def extract_dossier(
    paper_key: str,
    blind_text: str,
    evaluator: BaseOfflineEvaluator,
    *,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v3_full_veto",
    image_paths: list[str | Path] | None = None,
    strict: bool = True,
) -> TechnicalDossier:
    """Extract (or load from checkpoint) a Stage A Forensic Technical Dossier for one blind paper."""
    neutral_text = blind_text
    if neutral_text.startswith("# ["):
        first_nl = neutral_text.find("\n")
        if first_nl != -1:
            neutral_text = "# [Manuscript]" + neutral_text[first_nl:]
    if neutral_text.startswith("# [Candidate") or neutral_text.startswith("# [Ref_"):
        raise ValueError("Blinding violation: role-revealing header reached Stage A dossier extraction.")
    if image_paths:
        for ip in image_paths:
            parts_l = [pt.lower() for pt in Path(ip).parts[-2:]]
            if any("cand" in pt or "ref_" in pt for pt in parts_l):
                raise ValueError(f"Blinding violation: role-revealing image path reached Stage A: {ip}")

    eval_supports_vision = bool(getattr(evaluator, "supports_vision", True))
    eff_images: list[str | Path] | None = (
        [p for p in image_paths if Path(p).exists()]
        if (image_paths and eval_supports_vision)
        else None
    )
    use_vision = bool(eff_images)
    # Blind slots and temporary paths change between runs. Hash the ordered masked
    # images themselves so figure-only revisions cannot hit legacy "visN" entries.
    image_hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (eff_images or [])]
    text_sha = hashlib.sha256(neutral_text.encode("utf-8")).hexdigest()[:16]
    cache_key = CheckpointStore.make_key(
        "dossier_v2",
        prompt_version,
        image_hashes or "txt",
        evaluator.provider,
        evaluator.model,
        text_sha,
    )
    if checkpoint is not None:
        cached = checkpoint.get(cache_key)
        if cached is not None and isinstance(cached.get("dossier"), dict):
            return TechnicalDossier(
                paper_key=paper_key,
                model=cached.get("model", evaluator.model),
                dossier=cached["dossier"],
                prompt_tokens=int(cached.get("prompt_tokens", 0)),
                completion_tokens=int(cached.get("completion_tokens", 0)),
                latency_s=float(cached.get("latency_s", 0.0)),
                vision_used=bool(cached.get("vision_used", use_vision)),
            )

    if prompt_version == "v3_full_veto":
        vision_note = (
            " AND the attached blind-masked interior page images (figures, plots, architecture diagrams, and tables)"
            if use_vision
            else ""
        )
        sys_p = DOSSIER_V3_SYSTEM_PROMPT
        usr_p = DOSSIER_V3_USER_TEMPLATE.format(vision_note=vision_note, blind_text=neutral_text)
        max_tok = 2200
    else:
        sys_p = DOSSIER_SYSTEM_PROMPT
        usr_p = DOSSIER_USER_TEMPLATE.format(blind_text=neutral_text)
        max_tok = 1600

    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=cache_key,
            stage="stage_a",
            result_field="dossier",
            system_prompt=sys_p,
            user_prompt=usr_p,
            image_paths=eff_images,
            max_tokens=max_tok,
            record_template={
                "model": f"{evaluator.provider}:{evaluator.model}",
                "vision_used": use_vision,
            },
        )
        return TechnicalDossier(
            paper_key=paper_key,
            model=f"{evaluator.provider}:{evaluator.model}",
            dossier={},
            vision_used=use_vision,
        )

    resp = evaluator.complete_json(
        sys_p,
        usr_p,
        temperature=0.0,
        max_tokens=max_tok,
        image_paths=eff_images,
    )
    actual_vision = bool(use_vision and resp.metadata.get("vision_used", True))
    if use_vision and not actual_vision:
        cache_key = CheckpointStore.make_key(
            "dossier_v2",
            prompt_version,
            "txt",
            evaluator.provider,
            evaluator.model,
            text_sha,
        )
    raw_parsed = resp.parsed or {}
    if strict:
        parsed = validate_dossier_payload(raw_parsed, prompt_version=prompt_version)
    else:
        parsed = dict(raw_parsed)
        req_fields = _V3_REQUIRED_STR_FIELDS if prompt_version == "v3_full_veto" else _FORENSIC_REQUIRED_STR_FIELDS
        for k in req_fields:
            parsed.setdefault(k, "")
        for k in ("key_strengths", "key_weaknesses_and_gaps"):
            if not isinstance(parsed.get(k), list):
                parsed[k] = []

    td = TechnicalDossier(
        paper_key=paper_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        dossier=parsed,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        latency_s=resp.latency_s,
        vision_used=actual_vision,
    )
    if checkpoint is not None:
        checkpoint.put(cache_key, td.to_dict())
    return td
