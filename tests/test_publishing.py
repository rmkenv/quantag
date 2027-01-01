"""Nothing may be published that was not measured."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "quantagri")]

import generate_signals as gs
from quantagri_commodity_config import COMMODITY_SEASONS
import newsletter

LIVE = {"commodity": "corn", "region_id": "iowa_us", "season_year": 2026, "as_of_date": "2026-09-10", "current_ndvi": .7,
        "current_ndvi_se": .01, "current_ndvi_velocity": -.004, "coverage": .9, "provisional": False, "method_version": 4}
SCORE = {"commodity": "corn", "region_id": "iowa_us", "status": "published", "signal": "SHORT", "prob_above": .8, "reason": None,
         "predicted_yield": 215.0, "benchmark": "trend", "benchmark_yield": 205.0}
MONTH = {"commodity": "corn", "region_id": "iowa_us", "season_year": 2026, "month": 8, "ndvi_zscore": 1.4, "newest": True}


def snapshot(live=LIVE, score=SCORE, today="2026-09-10"):
    return gs.build(pd.DataFrame([live]), pd.DataFrame([score]), pd.DataFrame([MONTH]), today)


def iowa(s):
    return next(r for r in s["signals"] if r["label"] == "Corn, Iowa")


def test_no_code_can_invent_imagery():
    for path in [*(ROOT / "scripts").glob("*.py"), *(ROOT / "quantagri").glob("*.py")]:
        text = path.read_text()
        assert not re.search(r"simulate|synthetic|agronomic_fallback", text), path


def test_signal_gives_price_direction():
    r = iowa(snapshot())
    assert (r["action"], r["sentiment"], r["confidence"], r["anomalyZ"]) == ("SHORT", "Bearish", .8, 1.4)


def test_old_or_out_of_season_measurements_never_carry_a_signal():
    for s in (snapshot(today="2026-12-20"), snapshot(live={**LIVE, "method_version": 1})):
        r = iowa(s)
        assert r["action"] is None and r["ndvi"] is None and r["withheldBecause"]
        assert s["measuredCount"] == s["signalCount"] == 0
        json.dumps(s, allow_nan=False)


def test_files_from_the_first_method_are_ignored():
    live = {k: v for k, v in LIVE.items() if k != "method_version"}
    month = {k: v for k, v in MONTH.items() if k != "newest"}
    s = gs.build(pd.DataFrame([live]), pd.DataFrame([SCORE]), pd.DataFrame([month]), "2026-09-10")
    assert s["measuredCount"] == s["signalCount"] == 0


def test_empty_pipeline_publishes_nothing(tmp_path, monkeypatch):
    s = gs.build(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "2027-01-01")
    assert s["measuredCount"] == 0
    (tmp_path / "latest.json").write_text(json.dumps(s))
    monkeypatch.setattr(newsletter, "SIG_DIR", tmp_path)
    monkeypatch.setattr(newsletter, "NEWS_DIR", tmp_path)
    monkeypatch.setattr(newsletter, "chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not write")))
    newsletter.run()
    assert not list(tmp_path.glob("*.md"))


def test_newsletter_prompt_states_only_measured_facts():
    text = newsletter.summarise_signals(snapshot())
    assert "SIGNAL SHORT: predicted yield 215.0 against 205.0 (trend)" in text
    assert "Winter wheat, Kansas" in text.split("NOT MEASURED")[1]
    assert "May" not in newsletter.build_newsletter_prompt("x", text, {"etfs": {}, "futures": {}}).split("== SATELLITE")[0]


def test_dashboard_lists_the_same_regions():
    text = (ROOT / "web/lib/regions.ts").read_text()
    web = re.findall(r'commodity: "(\w+)", region: "(\w+)".*start: (\d+), end: (\d+), active: (\w+)', text)
    assert web == [(s.commodity, s.region_id, str(s.start_month), str(s.end_month), str(s.active).lower()) for s in COMMODITY_SEASONS]
