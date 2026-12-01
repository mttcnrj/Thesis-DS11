"""System demo (demo/): every step reflects what the frozen system did, not a re-implementation."""
import json

import numpy as np
import pandas as pd
import pytest

from pasig.config import load, root

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def system():
    from demo.core import DemoSystem
    return DemoSystem(live_models=False, verbose=False)


def test_live_recomputation_equals_recorded_outputs(system):
    assert all("live = recorded" in v or v == "rebuilt = recorded" for v in system.check.values()), system.check


def test_presets_cover_every_flood_risk_event_and_carina(system):
    labels = [p[0] for p in system.presets()]
    assert sum(lab.startswith("Flood-risk event") for lab in labels) == len(system.events)
    assert any("Carina" in lab for lab in labels)


def test_forecast_step_shows_the_frozen_test_seed_output(system):
    t, _ = system.parse_time("2024-07-24 04:00")
    tab = system.step7_forecast(t)["table"].set_index("model")
    rec = pd.read_parquet(root() / "reports/tables/preds_test.parquet")
    seed = json.loads((root() / "reports/tables/test_results.json").read_text())["test_seeds"]["hybrid"]
    r = rec[rec.model.eq("hybrid") & rec.seed.eq(seed) & rec.t.eq(t)].sort_values("lead")["y_pred"].to_numpy()
    assert np.allclose(tab.loc["Hybrid LSTM-GRU", [f"t+{h}" for h in range(1, 7)]].astype(float), r, atol=1e-3)
    assert tab.loc["Observed"].notna().any()


def test_alert_thresholds_are_the_frozen_levels_minus_offsets(system):
    t, _ = system.parse_time("2024-07-24 04:00")
    tab = system.step8_alerts(t)["table"]
    off = load("thresholds")["trigger_offsets"]["hybrid"]
    lv = load("alert_levels")
    want = {round(lv["high_water_m"] - off["high_water"]["offset_m"], 2),
            round(lv["flood_risk_m"] - off["flood_risk"]["offset_m"], 2)}
    assert set(tab["alert threshold (m)"]) == want
    hit = tab["alert"].eq("ALERT")
    assert (tab.loc[hit, "hybrid forecast (m)"] >= tab.loc[hit, "alert threshold (m)"] - 1e-9).all()


def test_every_step_runs_for_every_preset(system):
    for _, ts in system.presets():
        t, _ = system.parse_time(ts)
        for step in (system.step1_raw, system.step2_parse, system.step3_qc, system.step4_rain, system.step5_tide,
                     system.step6_inputs, system.step7_forecast, system.step8_alerts):
            out = step(t)
            assert out["md"]
        assert "True" in system.step2_parse(t)["md"]                       # live parse = stored interim
        assert system.step1_raw(t)["files"]["hash matches manifest"].all()


def test_season_verdicts_match_the_recorded_results(system):
    res = json.loads((root() / "reports/tables/test_results.json").read_text())
    md = system.step9_season()["md"]
    assert f"H3 – level accuracy: {res['H3']['verdict']}" in md
    assert f"H4 – alerts vs classifiers: {res['H4']['verdict']}" in md


def test_hours_outside_the_test_season_are_refused(system):
    with pytest.raises(ValueError):
        system.parse_time("2023-07-01 10:00")


def test_app_builds(system):
    pytest.importorskip("gradio")
    from demo.app import build
    assert build(system) is not None
