"""Bundled skill references must stay byte-identical with their configs/ counterparts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / ".agents" / "skills" / "p-accept" / "references"
CONFIGS = ROOT / "configs"


def test_skill_references_match_configs() -> None:
    paired = sorted(path.name for path in REFERENCES.iterdir() if (CONFIGS / path.name).is_file())
    assert {"calibration_weights.json", "venues.yaml"} <= set(paired)

    stale = [name for name in paired if (REFERENCES / name).read_bytes() != (CONFIGS / name).read_bytes()]
    assert stale == []
