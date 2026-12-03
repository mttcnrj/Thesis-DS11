"""System demonstration engine: the forecasting system, step by step, for one issue hour of the 2024 test season.

Every step calls the pipeline's own code on the repository's own files; nothing here is a re-implementation or a
mock-up. What is recomputed live and what is shown as recorded is stated on every step:

* recomputed live from data/raw with `pasig` code: parsing, QC flags, rain availability, tide, the model input
  window (`phase6.build_frozen_windows` with the frozen tide, medians and scalers), and the baselines whose
  fitted parameters are committed (persistence, tide-only, tide + persisted residual, KNN refitted from its
  frozen k/weights exactly as Notebook 06 does). Startup checks that these equal the recorded 2024 outputs.
* recorded: the hybrid LSTM-GRU, the standalone LSTM and ridge forecasts are the outputs the frozen models
  produced in Notebook 06 (`reports/tables/preds_test.parquet`). Their checkpoints (`artifacts/frozen/`) stay on
  the chosen laptop and are only hashed in `configs/frozen_manifest.json`. If the checkpoints are present (on the
  laptop) and their SHA-256 match the manifest, the demo also runs them live and shows the difference.

The 2024 test season was opened once by Notebook 06 (gate G18, `gates/TEST_UNSEALED.json`); this demo only reads
it afterwards and changes no frozen setting or result.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from functools import cached_property
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
import pandas as pd  # noqa: E402

from pasig.config import load, path, root  # noqa: E402

LEADS = 6
MODEL_LABEL = {"hybrid": "Hybrid LSTM-GRU", "lstm": "Standalone LSTM", "ridge": "Ridge", "knn": "KNN regressor",
               "tide_resid": "Tide + persisted residual", "tide_only": "Tide only", "persistence": "Persistence"}
CLF_LABEL = {"logistic_b_window": "Logistic regression (24 h window)", "knn_b_window": "KNN classifier (24 h window)"}
LIVE_BASELINES = ("persistence", "tide_only", "tide_resid", "knn")
RECORDED = ("hybrid", "lstm", "ridge")
PHASES = [
    ("1", "Load + QC", "G1 G2 G3 G5 G6"), ("2", "Link analysis, alert levels", "G4 G20 G7 G8"),
    ("3", "Tide, features, windows", "G9"), ("4", "Granger selection", "G10"),
    ("5", "Training, thresholds, freeze", "G11-G17 G19"), ("6", "Test evaluation (2024, once)", "G18"),
    ("7", "Robustness", "walk-forward, ablations, case study"),
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _round(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].astype("float64").round(n)        # float32 inputs would print 0.052000001
    return out


class DemoSystem:
    """Loads the frozen system once; each `stepN(t)` returns what that step does for issue hour t."""

    def __init__(self, live_models: bool = True, verbose: bool = True):
        from pasig.local import prepare
        self.log = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
        prepare(6)                                      # raw data match the manifest; local inputs rebuilt if missing
        from pasig.gates import require_gates
        require_gates("G17", "G18")                     # settings frozen, test season already opened by NB06
        from pasig.phase6 import build_frozen_windows, rainy_flag
        from pasig.train.data import Inputs, load_split
        self.log("building the 2024 input windows with the frozen builder, tide, medians and scalers ...")
        self.w = build_frozen_windows("test")
        self.inp = Inputs.from_config()
        self.te = load_split("test", self.inp, windows=self.w)
        self.tr = load_split("train", self.inp)
        self.t_index = pd.DatetimeIndex(self.w["t_index"])
        self.pos = {t: i for i, t in enumerate(self.t_index)}
        self.rainy = rainy_flag(self.w)
        T = path("tables")
        self.preds = pd.read_parquet(T / "preds_test.parquet")
        self.probs = pd.read_parquet(T / "probs_test.parquet")
        self.results = json.loads((T / "test_results.json").read_text())
        self.state = json.loads((T / "phase5_state.json").read_text())
        self.levels = {"high_water": float(load("alert_levels")["high_water_m"]),
                       "flood_risk": float(load("alert_levels")["flood_risk_m"])}
        self.thresholds = load("thresholds")
        self.test_seed = {k: int(v) for k, v in self.results["test_seeds"].items()}
        self.master = pd.read_parquet(path("processed") / "hourly_master.parquet")
        self.ev = pd.read_parquet(path("processed") / "eval_hours.parquet")
        self.wl_long = pd.read_parquet(path("interim") / "waterlevel_long.parquet",
                                       filters=[("station", "==", "pandacan")])
        self.wl_qc = pd.read_parquet(path("interim") / "waterlevel_qc.parquet", filters=[("station", "==", "pandacan")])
        self.six = pd.read_parquet(path("interim") / "pagasa_6h.parquet")
        self.manifest = pd.read_csv(path("manifest") / "raw_manifest.csv").set_index("path")
        from pasig.features.tide import load_tide
        self.tide = load_tide("pandacan")
        self.live = self._live_baselines()
        self.recorded = {m: self._recorded(m) for m in RECORDED + LIVE_BASELINES}
        self.check = self._consistency()
        self.live_note = "disabled (--no-live-models); recorded outputs shown"
        self.neural_live = self._load_checkpoints() if live_models else {}
        self.log("demo ready: " + "; ".join(f"{k}: {v}" for k, v in self.check.items()))

    # ------------------------------------------------------------------ loading
    def _recorded(self, model: str) -> dict[int, np.ndarray]:
        g = self.preds[self.preds["model"].eq(model)]
        return {int(s): x.pivot_table(index="t", columns="lead", values="y_pred").reindex(self.t_index).to_numpy()
                for s, x in g.groupby("seed")}

    def _live_baselines(self) -> dict[str, np.ndarray]:
        from sklearn.neighbors import KNeighborsRegressor

        from pasig.models import baselines as B
        te, tr = self.te, self.tr
        to = B.TideOnly(self.tide, load("baselines")["tide_only"]["seasonal_harmonics"])
        to.coef_ = np.asarray(self.state["baselines"]["tide_only_coef"])
        kp = self.state["baselines"]["knn"]
        Ftr, Fte = B.flat(tr["X"]), B.flat(te["X"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            knn = np.column_stack([KNeighborsRegressor(n_neighbors=kp["k"], weights=kp["weights"])
                                   .fit(Ftr[tr["valid"][:, h]], tr["y_raw"][tr["valid"][:, h], h]).predict(Fte)
                                   for h in range(LEADS)])
        return {"persistence": B.persistence(te), "tide_only": to.predict(te), "tide_resid": B.tide_resid(te, self.tide),
                "knn": knn}

    def _consistency(self) -> dict:
        out = {}
        for m in LIVE_BASELINES:
            d = np.nanmax(np.abs(self.live[m] - self.recorded[m][-1]))
            out[m] = f"live = recorded (max diff {d:.1e} m)" if d < 1e-6 else f"DIFFERS by {d:.4f} m"
        y = self.preds[self.preds["model"].eq("persistence")].pivot_table(index="t", columns="lead", values="y_true")
        dy = np.nanmax(np.abs(y.reindex(self.t_index).to_numpy() - self.w["y"]))
        out["targets"] = "rebuilt = recorded" if dy < 1e-6 else f"DIFFER by {dy:.4f} m"
        return out

    def _load_checkpoints(self) -> dict:
        """Frozen checkpoints, only if present (chosen laptop), byte-identical to the frozen manifest, and TensorFlow
        is installed in this venv (optional). Any other case falls back to the recorded outputs and says why."""
        import importlib.util
        man = json.loads((root() / "configs" / "frozen_manifest.json").read_text())["files"]
        verified = []
        for kind in ("hybrid", "lstm"):
            rel = f"artifacts/frozen/{kind}_seed{self.test_seed[kind]}.keras"
            p = root() / rel
            if not p.exists():
                continue
            if _sha256(p) != man.get(rel):
                self.log(f"{rel} present but its SHA-256 does not match the frozen manifest: not used")
                continue
            verified.append((kind, rel, p))
        if not verified:
            self.live_note = "no (checkpoints not in the repository; recorded outputs shown)"
            return {}
        if importlib.util.find_spec("keras") is None or importlib.util.find_spec("tensorflow") is None:
            self.live_note = ("no: the checkpoints are present and match the frozen manifest, but TensorFlow is not "
                              "installed in the demo venv; recorded outputs shown. To run them live: "
                              "`~/.venv-demo/bin/pip install tensorflow==2.21.0 keras==3.15.1`")
            self.log("frozen checkpoints verified, but TensorFlow is not installed in this venv: showing the recorded "
                     "outputs (optional: ~/.venv-demo/bin/pip install tensorflow==2.21.0 keras==3.15.1)")
            return {}
        found = {}
        try:
            import keras

            import pasig.models.hybrid  # noqa: F401  (registers the custom layer and losses)
            for kind, rel, p in verified:
                found[kind] = keras.models.load_model(p, compile=False)
                self.log(f"{rel}: hash matches the frozen manifest; will run live")
        except Exception as e:                      # e.g. a Keras version that cannot read the checkpoint
            self.live_note = f"no: the checkpoints could not be loaded ({type(e).__name__}: {e}); recorded outputs shown"
            self.log("could not load the frozen checkpoints; showing the recorded outputs: " + f"{type(e).__name__}: {e}")
            return {}
        self.live_note = (", ".join(found) + " run live from the frozen checkpoints (SHA-256 verified against "
                          "configs/frozen_manifest.json)")
        return found

    # ------------------------------------------------------------------ issue hours
    @cached_property
    def events(self) -> pd.DataFrame:
        ev = pd.read_csv(path("tables") / "case_study_events.csv", parse_dates=["first", "last", "peak_time"])
        return ev

    def presets(self) -> list[tuple[str, str]]:
        out = []
        for _, e in self.events.iterrows():
            t = self.nearest(e["first"] - pd.Timedelta(hours=3))
            lab = (f"Flood-risk event {int(e['event'])}: {e['first']:%d %b %Y %H:00}, peak {e['peak_m']:.2f} m"
                   + (" (Carina)" if e["carina"] else "") + f" | issue {t:%d %b %H:00}, 3 h ahead")
            out.append((lab, f"{t:%Y-%m-%d %H:00}"))
        calm = self.t_index[(~self.rainy) & (self.w["valid"].all(axis=1))]
        if len(calm):
            out.append(("A dry, ordinary hour", f"{calm[len(calm) // 2]:%Y-%m-%d %H:00}"))
        return out

    def nearest(self, t) -> pd.Timestamp:
        """The scored case at or just before t (a case needs a complete 24 h input window and the SG report)."""
        t = pd.Timestamp(t).floor("h")
        i = self.t_index.searchsorted(t, side="right") - 1
        return self.t_index[max(i, 0)]

    def parse_time(self, s: str) -> tuple[pd.Timestamp, str]:
        try:
            want = pd.Timestamp(str(s).strip())
        except (ValueError, TypeError):
            raise ValueError(f"cannot read '{s}' as a date and hour, e.g. 2024-07-24 12:00") from None
        lo, hi = self.t_index.min(), self.t_index.max()
        if want < lo - pd.Timedelta(hours=1) or want > hi + pd.Timedelta(hours=1):
            raise ValueError(f"choose an hour in the 2024 test season, {lo:%d %b %Y %H:00} to {hi:%d %b %Y %H:00}")
        t = self.nearest(want)
        note = "" if t == want.floor("h") else (f"{want:%d %b %Y %H:00} is not a scored case (incomplete input window or "
                                                f"missing rain report); using the nearest earlier case.")
        return t, note

    # ------------------------------------------------------------------ overview
    def overview(self) -> dict:
        rows = []
        for f in sorted((root() / "gates").glob("G*.json")):
            g = json.loads(f.read_text())
            rows.append({"gate": g["gate"], "name": g["name"], "passed": g["passed"], "decision": g.get("decision"),
                         "commit": g.get("git_sha")})
        gates = pd.DataFrame(rows)
        gates["n"] = gates["gate"].str[1:].astype(int)
        gates = gates.sort_values("n").drop(columns="n")
        man = json.loads((root() / "configs" / "frozen_manifest.json").read_text())["files"]
        fz = []
        for rel, h in man.items():
            p = root() / rel
            fz.append({"frozen file": rel, "in repository": p.exists(),
                       "SHA-256 matches": (_sha256(p) == h) if p.exists() else None})
        frozen = pd.DataFrame(fz)
        mk = json.loads((root() / "gates" / "TEST_UNSEALED.json").read_text())["openings"]
        n_use = int(self.manifest["status"].eq("use").sum())
        md = (f"**Raw data:** {len(self.manifest)} files in `data/raw/` ({n_use} used), every SHA-256 checked against "
              f"`data/manifest/raw_manifest.csv` at startup.  \n"
              f"**Frozen settings:** tag `settings-frozen`; {int(frozen['in repository'].sum())} of {len(frozen)} frozen "
              f"files are in the repository and all of those match their hash. The {int((~frozen['in repository']).sum())} "
              f"model files (`artifacts/frozen/`) stay on the chosen laptop.  \n"
              f"**2024 test season:** opened {len(mk)} time(s) by Notebook 06 ({mk[0]['time']}, commit `{mk[0]['git_sha']}`); "
              f"{len(self.t_index):,} scored issue hours.  \n"
              f"**Startup consistency check (live recomputation vs recorded 2024 outputs):** "
              + "; ".join(f"{MODEL_LABEL.get(k, k)}: {v}" for k, v in self.check.items()) + "  \n"
              "**Neural models run live:** " + self.live_note)
        return {"md": md, "gates": gates, "frozen": frozen}

    # ------------------------------------------------------------------ step 1: raw data
    def window_hours(self, t) -> pd.DatetimeIndex:
        return pd.date_range(t - pd.Timedelta(hours=23), t, freq="h")

    def step1_raw(self, t) -> dict:
        hrs = self.window_hours(t)
        src = self.wl_long[self.wl_long["time_pht"].isin(hrs)]
        files = []
        for f in src["source_file"].unique():
            p = path("raw") / f
            files.append({"raw file": f, "bytes": p.stat().st_size, "SHA-256 (live)": _sha256(p)[:16] + "…",
                          "manifest status": self.manifest.loc[f, "status"],
                          "hash matches manifest": _sha256(p) == self.manifest.loc[f, "sha256"]})
        f0, sheet = src["source_file"].iloc[-1], src["sheet"].iloc[-1]
        days = sorted(src.loc[src["source_file"].eq(f0), "day"].unique())
        lay = load("stations")["efcos_layout"]
        wb = openpyxl.load_workbook(path("raw") / f0, data_only=True, read_only=True)
        rows = list(wb[sheet].iter_rows(values_only=True))
        wb.close()
        head = rows[lay["header_row"]]
        ncol = lay["first_hour_col"] + lay["n_hours"]
        cols = ["Day"] + [h.strftime("%H:%M") if hasattr(h, "strftime") else str(h if h is not None else f"col{i}")
                          for i, h in enumerate(head[1:ncol], start=1)]
        keep = [r for r in rows[lay["header_row"] + 1:] if r and isinstance(r[0], (int, float)) and int(r[0]) in days]
        sheet_df = pd.DataFrame([["" if v is None else v for v in r[:ncol]] for r in keep], columns=cols)
        raw6 = self._raw_pagasa(t)
        md = (f"The 24 input hours **{hrs[0]:%d %b %H:00} → {hrs[-1]:%d %b %Y %H:00}** come from "
              f"{len(files)} EFCOS workbook(s) (MMDA FORM 2-1, one sheet per month, one row per day, 24 hourly columns "
              f"starting at **09:00**). Below: the raw rows of sheet `{sheet}` in `{Path(f0).name}` exactly as stored, "
              f"and the PAGASA Science Garden 6-hourly reports (UTC) around t. Port Area columns are never used (D6).")
        return {"md": md, "files": pd.DataFrame(files), "sheet": sheet_df, "pagasa": raw6}

    def _raw_pagasa(self, t) -> pd.DataFrame:
        p = path("raw") / "PAGASA Dataset" / "6-Hourly Data.csv"
        df = pd.read_csv(p, header=None, skiprows=2, dtype=str, encoding="utf-8-sig")
        df = df.iloc[:, [0, 4, 5, 6]]
        df.columns = ["Date(UTC)", "SG rainfall [mm]", "SG max temp [°C]", "SG min temp [°C]"]
        stamp = pd.to_datetime(df["Date(UTC)"], format="%m/%d/%Y %H:%M", errors="coerce")
        t_utc = t - pd.Timedelta(hours=8)
        sel = (stamp > t_utc - pd.Timedelta(hours=78)) & (stamp <= t_utc + pd.Timedelta(hours=6))
        return df[sel].reset_index(drop=True)

    # ------------------------------------------------------------------ step 2: parsing
    def step2_parse(self, t) -> dict:
        from pasig.io.mmda_waterlevel import parse_file
        hrs = self.window_hours(t)
        src = self.wl_long[self.wl_long["time_pht"].isin(hrs)]
        parts = []
        same = True
        for f in src["source_file"].unique():
            p = path("raw") / f
            res = parse_file(p, Path(f).parts, "pandacan", "Pandacan")
            d = res["data"]
            d = d[d["time_pht"].isin(hrs)]
            stored = src[src["source_file"].eq(f)].set_index("time_pht")["value_m"]
            same &= bool(np.allclose(d.set_index("time_pht")["value_m"].reindex(stored.index), stored, equal_nan=True))
            parts.append(d)
        d = pd.concat(parts).sort_values("time_pht")
        lay = load("stations")["efcos_layout"]
        tab = pd.DataFrame({"sheet row (day)": d["day"].to_numpy(),
                            "hour column": [f"{(lay['first_hour'] + c) % 24:02d}:00" for c in d["col"]],
                            "→ time (PHT)": d["time_pht"].dt.strftime("%Y-%m-%d %H:00").to_numpy(),
                            "raw token": d["raw_token"].fillna("").to_numpy(),
                            "parsed value (m)": d["value_m"].to_numpy()})
        n_missing = int(d["value_m"].isna().sum())
        md = (f"`pasig.io.mmda_waterlevel.parse_file` was run **live** on the raw workbook(s). Rule (Plan 3.2): the row "
              f"for day *d* holds 09:00 of day *d* to 08:00 of day *d + 1*, so its columns after midnight roll over "
              f"to the next date. Missing tokens (`*`, `**`, text) and exact 0.0 m readings become NaN "
              f"({n_missing} of 24 here). Live parse equals the stored `data/interim/waterlevel_long.parquet`: "
              f"**{same}**.")
        return {"md": md, "table": _round(tab)}

    # ------------------------------------------------------------------ step 3: QC and gap fill
    def step3_qc(self, t) -> dict:
        hrs = self.window_hours(t)
        q = self.wl_qc.set_index("time_pht").reindex(hrs)
        m = self.master.reindex(hrs)
        tab = pd.DataFrame({"time": hrs.strftime("%d %b %H:00"), "parsed (m)": q["value_m"].to_numpy(),
                            "QC flag": q["qc_flag"].fillna("").to_numpy(), "after QC (m)": q["value_qc"].to_numpy(),
                            "gap-filled (≤ 3 h)": m["pandacan_filled"].to_numpy(),
                            "model input level (m)": self.w["X_seq"][self.pos[t], :, 0]})
        leads = self.ev.loc[t, [f"lead_{h}" for h in range(1, LEADS + 1)]].to_numpy(dtype=bool)
        targets = pd.DataFrame({"lead": range(1, LEADS + 1),
                                "target time": [(t + pd.Timedelta(hours=h)).strftime("%d %b %H:00") for h in range(1, 7)],
                                "observed, unfilled (m)": self.w["y"][self.pos[t]],
                                "scored at this lead": leads})
        qc = load("qc")
        md = (f"QC rules were set on 2018–2022 only and applied unchanged to 2024 (Plan 7.5): Pandacan valid range "
              f"{qc['valid_range_m']['pandacan']} m, one-hour spikes, and flat runs at exactly "
              f"{qc['flat_run']['pandacan']['stuck_value_m']} m of ≥ {qc['flat_run']['pandacan']['stuck_min_len']} h. Flagged values "
              f"become NaN; gaps of ≤ 3 h are forward-filled for the **inputs** only. A lead is scored only if its target "
              f"hour is observed and not filled, so every model is scored on the same hours.")
        return {"md": md, "table": _round(tab), "targets": _round(targets)}

    # ------------------------------------------------------------------ step 4: rainfall timing
    def step4_rain(self, t) -> dict:
        s = self.six[(self.six["period_end_pht"] > t - pd.Timedelta(hours=78))
                     & (self.six["period_end_pht"] <= t + pd.Timedelta(hours=6))].copy()
        s["usable at t?"] = s["available_from_pht"] <= t
        tab = pd.DataFrame({"report (UTC)": s["stamp_utc"].dt.strftime("%d %b %H:%M"),
                            "covers (PHT)": s["period_start_pht"].dt.strftime("%d %b %H:00") + " → "
                            + s["period_end_pht"].dt.strftime("%d %b %H:00"),
                            "usable from (PHT)": s["available_from_pht"].dt.strftime("%d %b %H:00"),
                            "rain (mm)": s["rain_6h_mm"], "usable at t?": s["usable at t?"]})
        names = self.w["tab_names"]
        x = self.w["X_tab"][self.pos[t]]
        used = pd.DataFrame({"input": ["latest 6 h total (sequence channel, step-held)", "rain, last 24 h",
                                       "rain, last 72 h", "hours since the latest report",
                                       "previous-day pressure (hPa)"],
                             "value at t": [float(self.w["X_seq"][self.pos[t], -1, 2]),
                                            float(x[names.index("sg_rain_24h_in")]),
                                            float(x[names.index("sg_rain_72h_in")]),
                                            float(x[names.index("sg_hours_since_report")]),
                                            float(x[names.index("sg_daily_atm_pressure")])]})
        rainy = bool(self.rainy[self.pos[t]])
        md = (f"G3 found the 6-hourly stamps mark the **end** of each report period, so a total is usable **1 hour "
              f"after** its period ends (D5): no look-ahead. Only reports usable at t = {t:%d %b %H:00} enter the "
              f"inputs. This hour counts as **{'rainy' if rainy else 'dry'}** (≥ 5 mm in the previous 24 h). Daily "
              f"pressure is the previous PAGASA day's value, usable from 09:00.")
        return {"md": md, "reports": _round(tab, 2), "used": _round(used, 2)}

    # ------------------------------------------------------------------ step 5: tide
    def step5_tide(self, t) -> dict:
        span = pd.date_range(t - pd.Timedelta(hours=48), t + pd.Timedelta(hours=LEADS), freq="h")
        obs = self.master["pandacan"].where(~self.master["pandacan_filled"]).reindex(span)
        tide = self.tide.predict(span)
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.plot(span, obs, color="k", lw=1.3, label="observed Pandacan (QC'd)")
        ax.plot(span, tide, color="tab:blue", lw=1, ls="--", label="predicted tide (frozen harmonic fit)")
        ax.axvline(t, color="grey", lw=0.8)
        ax.axvspan(t, span[-1], color="tab:orange", alpha=0.08, label="forecast horizon t+1…t+6")
        ax.set(ylabel="m", title=f"Tide model around t = {t:%d %b %Y %H:00}")
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        plt.close(fig)
        names = self.w["tab_names"]
        x = self.w["X_tab"][self.pos[t]]
        feats = pd.DataFrame({"lead": range(1, LEADS + 1),
                              "predicted tide (m)": [x[names.index(f"tide_t{h}")] for h in range(1, LEADS + 1)],
                              "change from tide at t (m)": [x[names.index(f"tide_change_t{h}")] for h in range(1, LEADS + 1)]})
        tj = json.loads((root() / "artifacts" / "tide_pandacan.json").read_text())
        md = (f"Harmonic tide fitted on all months of {tj['fit_years'][0]}–{tj['fit_years'][-1]} above the floor "
              f"{tj['floor_m']:.2f} m + 0.05 (D7). G9 added **{', '.join(tj['added'])}** to the 7 base constituents "
              f"({len(tj['constituents'])} in total; fit RMSE {tj['rmse_fit_m']:.3f} m). The model gets the predicted tide "
              f"at t+1…t+6 and its change from t (12 tabular inputs; G11 kept this form, not constituent pairs).")
        return {"md": md, "fig": fig, "features": _round(feats, 3)}

    # ------------------------------------------------------------------ step 6: model input
    def step6_inputs(self, t) -> dict:
        i = self.pos[t]
        g = pd.read_csv(path("tables") / "granger_results.csv")
        g = g[["candidate", "group", "lag", "F", "p_value", "selected"]]
        sel = load("selected_features")
        hrs = self.window_hours(t)
        seq_raw, seq_s = self.w["X_seq"][i], self.te["X"]["seq"][i]
        seq = pd.DataFrame({"hour": hrs.strftime("%d %b %H:00")})
        for k, n in enumerate(self.inp.seq):
            seq[f"{n} (raw)"] = seq_raw[:, k]
            seq[f"{n} (scaled)"] = seq_s[:, k]
        names = self.w["tab_names"]
        idx = [names.index(n) for n in self.inp.tab]
        tab = pd.DataFrame({"tabular input": self.inp.tab, "raw value": self.w["X_tab"][i, idx],
                            "scaled (frozen min-max)": self.te["X"]["tab"][i]})
        mi = load("model_inputs")
        md = (f"**Granger selection (G10, H2 {sel['h2']}):** a candidate enters only if its F-test p < "
              f"0.05/{sel['m']} = {sel['bonferroni_threshold']:.4f}; selected: **{', '.join(sel['selected_candidates'])}**. "
              f"No upstream river station passed the coverage rule (G5). The exact input the frozen models receive at "
              f"t: a **24 × {len(self.inp.seq)} sequence** ({', '.join(self.inp.seq)}) and **{len(self.inp.tab)} tabular "
              f"inputs** (calendar at t…t+6, predicted tide, rain, previous-day pressure), scaled with the scalers fitted "
              f"on 2018–2022 training cases only. G11: constituent pairs {'used' if mi['use_constituents'] else 'not used'}; "
              f"G12: output form {'add-back (the network predicts the change from the current level)' if mi['add_back'] else 'direct level'}.")
        return {"md": md, "granger": _round(g, 4), "seq": _round(seq, 4), "tab": _round(tab, 4)}

    # ------------------------------------------------------------------ step 7: forecast
    def forecasts(self, t) -> dict[str, dict]:
        """All model forecasts for t: {model: {'pred': (6,), 'source': str, 'seeds': {seed: (6,)}}}."""
        i = self.pos[t]
        out = {}
        for m in RECORDED:
            seeds = {s: a[i] for s, a in self.recorded[m].items()}
            ts = self.test_seed.get(m)
            out[m] = {"seeds": seeds, "pred": seeds[ts] if ts is not None else seeds[-1],
                      "source": "recorded output of the frozen model (Notebook 06)"}
        for m in LIVE_BASELINES:
            out[m] = {"seeds": {-1: self.live[m][i]}, "pred": self.live[m][i], "source": "recomputed live"}
        for kind, model in self.neural_live.items():
            from pasig.train.loop import predict_levels
            X = {k: v[i:i + 1] for k, v in self.te["X"].items()}
            p = predict_levels(model, X, self.te["y_scaler"], kind)[0]
            d = float(np.max(np.abs(p - out[kind]["pred"])))
            out[kind]["pred"] = p
            out[kind]["source"] = f"run live from the frozen checkpoint (max diff vs recorded {d:.1e} m)"
        return out

    def step7_forecast(self, t) -> dict:
        i = self.pos[t]
        fc = self.forecasts(t)
        y, valid = self.w["y"][i], self.w["valid"][i]
        lvl_t = float(self.te["level_t"][i])
        rows = [{"model": "Observed", **{f"t+{h}": y[h - 1] for h in range(1, 7)}, "mean |error| (m)": np.nan,
                 "source": "observed, unfilled (blank = not scored)"}]
        for m in ("hybrid", "lstm", "ridge", "knn", "tide_resid", "tide_only", "persistence"):
            p = fc[m]["pred"]
            rows.append({"model": MODEL_LABEL[m], **{f"t+{h}": p[h - 1] for h in range(1, 7)},
                         "mean |error| (m)": float(np.nanmean(np.abs(p - y)[valid])) if valid.any() else np.nan,
                         "source": fc[m]["source"]})
        table = pd.DataFrame(rows)
        hs = fc["hybrid"]["seeds"]
        seeds = pd.DataFrame({f"seed {s}" + (" (test seed)" if s == self.test_seed["hybrid"] else ""): v
                              for s, v in sorted(hs.items())}, index=[f"t+{h}" for h in range(1, 7)]).T
        seeds.loc["mean of 5 seeds"] = np.mean(list(hs.values()), axis=0)
        seeds.loc[f"predicted change from L_t (seed {self.test_seed['hybrid']})"] = fc["hybrid"]["pred"] - lvl_t
        seeds = seeds.reset_index().rename(columns={"index": "hybrid"})
        fig = self._forecast_fig(t, fc, y)
        cfg = self.state["hybrid_final"]
        md = (f"Current level L_t = **{lvl_t:.2f} m** at {t:%d %b %Y %H:00}. The hybrid (Figure III-4; selected on 2023 "
              f"by the two-stage grid): {cfg['lstm_layers']} LSTM layer(s) × {cfg['lstm_units']} → GRU {cfg['gru_units']} on "
              f"the sequence, {cfg['dense_layers']} dense layer × {cfg['dense_units']} on the tabular inputs, concatenated "
              f"into a {cfg['head_units']}-unit head that predicts the **change** for t+1…t+6; L_t is added back (D9). "
              f"Five seeds were trained with determinism on; seed {self.test_seed['hybrid']} (median 2023 RMSE) is the "
              f"one used for the statistical tests and is shown as *the* hybrid forecast.")
        return {"md": md, "table": _round(table, 3), "seeds": _round(seeds, 3), "fig": fig}

    def _forecast_fig(self, t, fc, y):
        past = pd.date_range(t - pd.Timedelta(hours=23), t, freq="h")
        fut = pd.date_range(t + pd.Timedelta(hours=1), periods=LEADS, freq="h")
        fig, ax = plt.subplots(figsize=(9, 4.4))
        ax.plot(past, self.w["X_seq"][self.pos[t], :, 0], color="k", lw=1.3, label="input window (24 h)")
        ax.plot(fut, y, "ko", ms=4, label="observed t+1…t+6")
        style = {"hybrid": ("tab:red", 2.2), "lstm": ("tab:purple", 1.2), "ridge": ("tab:green", 1.2),
                 "tide_resid": ("tab:blue", 1.0), "persistence": ("grey", 1.0)}
        for m, (c, lw) in style.items():
            ax.plot(fut, fc[m]["pred"], color=c, lw=lw, marker=".", label=MODEL_LABEL[m])
        for lvl, L in self.levels.items():
            ax.axhline(L, ls="--", lw=0.8, color="red" if lvl == "flood_risk" else "orange")
            ax.text(past[0], L + 0.01, f"{lvl.replace('_', ' ')} {L:.2f} m", fontsize=7,
                    color="red" if lvl == "flood_risk" else "darkorange")
        ax.axvline(t, color="grey", lw=0.8)
        ax.set(ylabel="Pandacan level (m)", title=f"Forecast issued at {t:%d %b %Y %H:00}")
        ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        fig.tight_layout()
        plt.close(fig)
        return fig

    # ------------------------------------------------------------------ step 8: alerts
    def step8_alerts(self, t) -> dict:
        i = self.pos[t]
        fc = self.forecasts(t)
        y, valid = self.w["y"][i], self.w["valid"][i]
        off = self.thresholds["trigger_offsets"]["hybrid"]
        rows = []
        for lvl, L in self.levels.items():
            thr = L - off[lvl]["offset_m"]
            for h in range(1, LEADS + 1):
                f = float(fc["hybrid"]["pred"][h - 1])
                a = f >= thr
                obs = bool(y[h - 1] >= L) if valid[h - 1] else None
                rows.append({"alert level": f"{lvl.replace('_', ' ')} ({L:.2f} m)", "lead": h,
                             "target time": f"{t + pd.Timedelta(hours=h):%d %b %H:00}",
                             "hybrid forecast (m)": round(f, 3), "alert threshold (m)": round(thr, 2),
                             "alert": "ALERT" if a else "-",
                             "seeds alerting": f"{int(sum(v[h - 1] >= thr for v in fc['hybrid']['seeds'].values()))}/5",
                             "observed (m)": f"{float(y[h - 1]):.2f}" if valid[h - 1] else "not observed",
                             "outcome": "not scored" if obs is None else
                             {(True, True): "hit", (True, False): "false alarm", (False, True): "missed",
                              (False, False): "correct no-alert"}[(a, obs)]})
        clf = self.probs[self.probs["t"].eq(t)]
        keys = list(self.results["classifier_input_sets"].values())
        clf = clf[clf["model"].isin(keys)].copy()
        thr_map = self.thresholds["classifiers"]
        clf["threshold"] = [thr_map[m][lv].get(str(ld), thr_map[m][lv].get(int(ld), {})).get("threshold")
                            for m, lv, ld in zip(clf["model"], clf["level"], clf["lead"], strict=True)]
        clf = clf[["level", "model", "lead", "prob", "threshold", "alert", "truth"]].rename(
            columns={"prob": "probability", "truth": "observed exceedance"})
        clf["level"] = pd.Categorical(clf["level"], ["high_water", "flood_risk"])
        clf = clf.sort_values(["level", "model", "lead"])
        md = (f"Alert levels from training data only (G8): **high water {self.levels['high_water']:.2f} m** (P95) and "
              f"**flood risk {self.levels['flood_risk']:.2f} m** (≥ 50% of training hours at or above had ≥ 2 Aviles "
              f"pumps running). One forecast drives both alerts: alert iff forecast ≥ level − trigger offset, with one "
              f"offset per model and level tuned on 2023 and frozen (D11): hybrid "
              f"{off['high_water']['offset_m']:+.2f} m / {off['flood_risk']['offset_m']:+.2f} m. The classifier baselines "
              f"(H4) output a probability against their own frozen threshold.")
        live = "hybrid" in self.neural_live
        md += ("  \n**Where the numbers come from:** hybrid forecast and its alerts — "
               + (f"🟢 {fc['hybrid']['source']} (seed {self.test_seed['hybrid']})" if live
                  else f"🔵 {fc['hybrid']['source']}")
               + "; *seeds alerting* — 🔵 recorded outputs of the five frozen seeds (Notebook 06); classifier "
                 "baselines — 🔵 recorded outputs (`reports/tables/probs_test.parquet`).")
        tt = pd.DataFrame(rows)
        summ = []
        for lv, g in tt.groupby("alert level", sort=False):
            al = g[g["alert"].eq("ALERT")]
            summ.append(f"**{lv}:** " + (f"alert for lead(s) {', '.join(map(str, al['lead']))}" if len(al) else "no alert")
                        + f" ({', '.join(f'{k} {v}' for k, v in g['outcome'].value_counts().items())})")
        md += "  \n" + "  \n".join(summ)
        return {"md": md, "table": tt, "classifiers": _round(clf, 3)}

    # ------------------------------------------------------------------ step 9: season results
    def step9_season(self) -> dict:
        C = root() / "reports" / "chapter4"
        r = self.results
        rmse = pd.read_csv(C / "table_IV-04_test_rmse_all.csv")
        order = list(MODEL_LABEL)
        rmse = rmse.set_index("model").reindex([m for m in order if m in set(rmse["model"])]).reset_index()
        rmse["model"] = rmse["model"].map(MODEL_LABEL).fillna(rmse["model"])
        rmse = rmse.rename(columns={str(h): f"{h} h" for h in range(1, 7)})
        al = pd.concat([pd.read_csv(C / "table_IV-14_test_alerts_high_water.csv"),
                        pd.read_csv(C / "table_IV-15_test_alerts_flood_risk.csv")])
        al = al[al["model"].isin(["hybrid", "ridge", "lstm", "tide_resid", "persistence", "logistic_b_window",
                                  "knn_b_window"]) & al["lead"].isin([1, 3, 6])]
        al = al[["model", "level", "lead", "precision", "recall", "f1", "fp", "fn"]].copy()
        al["model"] = al["model"].map(CLF_LABEL | MODEL_LABEL).fillna(al["model"])
        al = al.rename(columns={"fp": "false alarms (h)", "fn": "missed (h)"})
        cs = pd.read_csv(C / "table_IV-27_case_study_summary.csv")
        cs = cs[cs["model"].isin(["hybrid", "ridge", "lstm", "persistence"])].copy()
        cs["model"] = cs["model"].map(MODEL_LABEL)
        cs = cs.rename(columns={"median_warning_h": "median warning (h)", "mean_error_at_peak": "mean error at peak (m)"})
        dm = pd.read_csv(C / "table_IV-12_test_dm_all.csv")
        dm = dm.pivot_table(index="baseline", columns="lead", values="hybrid_better", aggfunc="first")
        dm.columns = [f"{c} h" for c in dm.columns]
        dm = dm.reset_index().rename(columns={"baseline": "hybrid vs"})
        dm["hybrid vs"] = dm["hybrid vs"].map(MODEL_LABEL).fillna(dm["hybrid vs"])
        dm = dm.replace({True: "better", False: "no sig. difference"})
        h3, h4 = r["H3"], r["H4"]
        dmr = pd.read_csv(C / "table_IV-12_test_dm_all.csv")
        better = dmr.groupby("baseline")["hybrid_better"].agg(["sum", "size"])
        all_leads = [MODEL_LABEL.get(b, b) for b, x in better.iterrows() if x["sum"] == x["size"]]
        never = [MODEL_LABEL.get(b, b) for b, x in better.iterrows() if x["sum"] == 0]
        some = [f"{MODEL_LABEL.get(b, b)} ({int(x['sum'])} of {int(x['size'])} leads)" for b, x in better.iterrows()
                if 0 < x["sum"] < x["size"]]
        wins = h4["wins_by_pair"]
        fam_txt = []
        for fam in h4["families"]:
            won = [int(k.rsplit("lead", 1)[1]) for k, v in wins.items() if k.startswith(fam + "_") and v]
            name = {"knn": "KNN classifier", "logistic": "logistic regression"}.get(fam, fam)
            fam_txt.append(f"{name}: wins at lead(s) {', '.join(map(str, won))}" if won else f"{name}: no significant win")
        t6 = pd.read_csv(root() / "reports" / "tables" / "table_III-6_recomputed.csv").set_index("split")
        hyb = pd.read_csv(C / "table_IV-27_case_study_summary.csv").query("model == 'hybrid'").set_index("lead")
        md = (f"### Verdicts on the 2024 test season (opened once, after the settings were frozen)\n"
              f"* **H3 – level accuracy: {h3['verdict']}.** The hybrid's squared error is significantly lower "
              f"(Diebold–Mariano with HLN correction, Holm-adjusted over the family) in "
              f"{h3['significant_pairs_all_hours']} of {h3['pairs']} baseline × lead pairs and significantly higher in "
              f"{h3['pairs_hybrid_significantly_worse']}. Better at every lead than: {', '.join(all_leads) or 'none'}. "
              + (f"Better at some leads than: {', '.join(some)}. " if some else "")
              + f"**No significant difference from: {', '.join(never) or 'none'}.**\n"
              f"* **H4 – alerts vs classifiers: {h4['verdict']}** ({h4['wins']} of {h4['pairs']} lead × family wins; a win "
              f"needs fewer false alarms at Recall ≥ 0.90 **and** a higher PR-AUC, both with bootstrap CIs excluding 0): "
              f"{'; '.join(fam_txt)}.\n"
              f"* **Limitations shown by the results:** the hybrid under-predicts flood-risk peaks (mean error at the "
              f"observed peak {hyb.loc[1, 'mean_error_at_peak']:+.2f} m at 1 h, {hyb.loc[6, 'mean_error_at_peak']:+.2f} m at "
              f"6 h; detects {int(hyb.loc[1, 'detected'])} of {int(hyb.loc[1, 'events'])} events at 1 h and "
              f"{int(hyb.loc[6, 'detected'])} at 6 h); the 2023 tuning season had only "
              f"{int(t6.loc['val', 'flood_risk_hours_ge_12.0'])} flood-risk hours.")
        figs = [str(C / "fig_walkforward_rmse.png"), str(C / "fig_ablation_rmse_diff.png")]
        return {"md": md, "rmse": _round(rmse, 4), "dm": dm, "alerts": _round(al, 3), "case": _round(cs, 3),
                "figs": [f for f in figs if Path(f).exists()]}

    def case_figure(self, event: int) -> str | None:
        p = root() / "reports" / "figures" / f"case_event_{int(event):02d}.png"
        return str(p) if p.exists() else None
