"""The printed P(Accept) and printed tier cutoffs agree with the tier label near each boundary."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept.calibration import POSITIONING_TIERS, classify_positioning
from p_accept.report import format_report_markdown

PAYLOAD = json.loads(Path("examples/example_report_ICLR2025_Oral.json").read_text(encoding="utf-8"))
PI = PAYLOAD["calibration"]["venue_accept_rate"]
CUTOFFS = classify_positioning(0.5, PI)["venue_cutoffs"]


@pytest.mark.parametrize("offset", [-0.0015, 0.0015])
@pytest.mark.parametrize("boundary", ["borderline_reject", "borderline_accept", "accept", "strong_accept"])
def test_printed_cutoffs_match_label(boundary, offset) -> None:
    p = CUTOFFS[boundary] + offset
    cal = dict(PAYLOAD["calibration"], p_accept=p, positioning=classify_positioning(p, PI))
    md = format_report_markdown("Draft", PAYLOAD["venue"], SimpleNamespace(**PAYLOAD["ranking"]), cal, PAYLOAD["dossier"])

    printed_p = float(re.search(r"\(Calibrated Observable\)\*\* \| \*\*([\d.]+)%", md).group(1))
    row = next(line for line in md.splitlines() if line.startswith("| **Positioning Tier**"))
    label = re.search(r"\| \*\*Positioning Tier\*\* \| \*\*(.+?)\*\*", row).group(1)
    printed_cuts = [float(c) for c in re.findall(r"`[<≥]([\d.]+)%`", row)]
    assert len(printed_cuts) == 5

    tier_from_printed = sum(printed_p >= c for c in printed_cuts[:4])
    assert POSITIONING_TIERS[tier_from_printed]["label"] == label, (printed_p, row)
