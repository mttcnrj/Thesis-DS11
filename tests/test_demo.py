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


def _fake_frozen(tmp_path, monkeypatch, system, content: bytes | None = None):
    """A temporary project root whose frozen manifest matches a checkpoint file at the test-seed path."""
    import shutil

    import demo.core as core
    (tmp_path / "configs").mkdir()
    (tmp_path / "artifacts" / "frozen").mkdir(parents=True)
    shutil.copy(root() / "configs" / "frozen_manifest.json", tmp_path / "configs" / "frozen_manifest.json")
    rel = f"artifacts/frozen/hybrid_seed{system.test_seed['hybrid']}.keras"
    p = tmp_path / rel
    p.write_bytes(content or b"not a real model")
    man = json.loads((tmp_path / "configs" / "frozen_manifest.json").read_text())
    monkeypatch.setattr(core, "root", lambda: tmp_path)
    monkeypatch.setattr(core, "_sha256", lambda q: man["files"][rel] if q == p else "x")
    return p


def test_verified_checkpoints_without_tensorflow_fall_back_to_recorded(system, tmp_path, monkeypatch):
    """The laptop case: checkpoints present and verified, TensorFlow not in the demo venv -> no crash."""
    import importlib.util
    _fake_frozen(tmp_path, monkeypatch, system)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n in ("keras", "tensorflow") else real(n, *a))
    assert system._load_checkpoints() == {}
    assert "TensorFlow is not installed" in system.live_note


def test_unloadable_checkpoint_falls_back_to_recorded(system, tmp_path, monkeypatch):
    pytest.importorskip("keras")
    _fake_frozen(tmp_path, monkeypatch, system, b"corrupt")
    assert system._load_checkpoints() == {}
    assert "could not be loaded" in system.live_note


def test_verified_checkpoint_runs_live(system, tmp_path, monkeypatch):
    """Mechanism only: a hybrid built with the frozen hyperparameters (untrained) is loaded and run live."""
    pytest.importorskip("tensorflow")
    from pasig.models.hybrid import HybridConfig, build_hybrid
    cfg = HybridConfig(**system.state["hybrid_final"])
    m = build_hybrid(cfg, system.te["X"]["seq"].shape[1:], system.te["X"]["tab"].shape[1], add_back=system.inp.add_back)
    src = tmp_path / "model.keras"
    m.save(src)
    _fake_frozen(tmp_path, monkeypatch, system, src.read_bytes())
    live = system._load_checkpoints()
    assert set(live) == {"hybrid"} and "run live" in system.live_note
    monkeypatch.setattr(system, "neural_live", live)
    t, _ = system.parse_time("2024-07-24 04:00")
    fc = system.forecasts(t)
    assert fc["hybrid"]["source"].startswith("run live from the frozen checkpoint")
    assert fc["hybrid"]["pred"].shape == (6,)
    al = system.step8_alerts(t)
    assert "🟢 run live from the frozen checkpoint" in al["md"]
    assert np.allclose(al["table"]["hybrid forecast (m)"].to_numpy()[:6], fc["hybrid"]["pred"], atol=1e-3)


def test_alert_step_says_where_its_numbers_come_from(system):
    t, _ = system.parse_time("2024-07-24 04:00")
    md = system.step8_alerts(t)["md"]
    assert "hybrid forecast and its alerts — 🔵 recorded output of the frozen model" in md   # live_models=False
    assert "classifier baselines — 🔵 recorded" in md
