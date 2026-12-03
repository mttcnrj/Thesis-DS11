"""Gradio demonstration of the Pasig River (EFCOS Pandacan) 1-6 h water-level forecasting system.

    python -m demo.app                 # http://127.0.0.1:7860
    python -m demo.app --share         # temporary public link (Gradio tunnel)
    make demo

Pick an issue hour of the 2024 test season (or a flood-risk event) and walk through what the system does, step by
step, from the raw MMDA/PAGASA files to the two alerts. See demo/core.py for what is recomputed live and what is
shown as the frozen models' recorded output.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no outside calls; everything runs locally
import gradio as gr  # noqa: E402

from demo.core import PHASES, DemoSystem  # noqa: E402

STEPS = [
    ("overview", "0 Overview"), ("raw", "1 Raw data"), ("parse", "2 Parse"), ("qc", "3 QC"),
    ("rain", "4 Rain"), ("tide", "5 Tide"), ("input", "6 Input"), ("forecast", "7 Forecast"),
    ("alerts", "8 Alerts"), ("season", "9 Results"),
]

INTRO = """
# Pasig River 1–6 h water-level forecast — system demonstration
**EFCOS Pandacan gauge, wet season (June–November) · flood-risk indicator for Aviles–Sampaloc**

The system forecasts the hourly river level at the MMDA EFCOS Pandacan gauge 1–6 hours ahead with a hybrid
LSTM–GRU network, and turns that single forecast into two alerts: **high water** and **flood risk**. Choose an
issue hour of the **2024 test season** (or one of its flood-risk events), press **Run the system**, then follow the
steps in order. Each step runs the project's own code (`pasig/`) on the committed data and says where its numbers
come from:
🟢 **recomputed live** from `data/raw/` · 🔵 **recorded output of the frozen models** (Notebook 06).
"""

STEP_TEXT = {
    "overview": "The pipeline ran as seven notebooks, each closed by pre-registered **gates** (rules fixed before the "
                "results). Below: every gate's decision as committed, and the frozen settings the test used.",
    "raw": "🟢 **Step 1 — Raw data.** The system reads only MMDA files and PAGASA **Science Garden** files (no Port "
           "Area, no other data). Every file's SHA-256 is checked against `data/manifest/raw_manifest.csv`.",
    "parse": "🟢 **Step 2 — Parsing** (`pasig/io/mmda_waterlevel.py::parse_file`, gate G2). The monthly FORM 2-1 "
             "sheet becomes an hourly series in Philippine time.",
    "qc": "🟢 **Step 3 — Quality control and gap fill** (`pasig/qc/`, gates G5–G6). Rules set on 2018–2022, applied "
          "unchanged to 2024; ≤ 3 h gaps filled for inputs only; only observed, unfilled hours are scored targets.",
    "rain": "🟢 **Step 4 — Rainfall timing** (`pasig/io/pagasa.py`, gate G3, D5). A 6-hour total becomes usable one "
            "hour after its period ends, so the model never sees rain that was not yet reported.",
    "tide": "🟢 **Step 5 — Tide** (`pasig/features/tide.py`, D7, gate G9). A harmonic tide model fitted on training "
            "years gives the predicted tide for every future hour.",
    "input": "🟢 **Step 6 — Feature selection and the model input** (`pasig/phase4.py` Granger test, gate G10; "
             "`pasig/features/windows.py`; scalers fitted on training only).",
    "forecast": "🔵🟢 **Step 7 — Forecast** for t+1 … t+6. The hybrid and the comparison models, against what the "
                "river actually did.",
    "alerts": "🔵 **Step 8 — Alerts.** One forecast, two alert levels, frozen trigger offsets (D11); the alert "
              "classifiers the hybrid is compared with (H4).",   # 🟢🔵 when the hybrid runs live: see step_text()
    "season": "📊 **Step 9 — How the system did on the whole 2024 test season** (Notebooks 06–07, "
              "`reports/chapter4/`). Results are reported whichever way they fall.",
}


def step_text(system: DemoSystem) -> dict[str, str]:
    """Step banners; step 8 is marked live when the hybrid runs from its frozen checkpoint."""
    text = dict(STEP_TEXT)
    if "hybrid" in system.neural_live:
        text["alerts"] = text["alerts"].replace("🔵", "🟢🔵", 1)
    return text


def build(system: DemoSystem) -> gr.Blocks:
    presets = system.presets()
    labels = [p[0] for p in presets]
    by_label = dict(presets)
    default = next((p for p in presets if "Carina" in p[0]), presets[0])
    ov = system.overview()
    text = step_text(system)
    season = system.step9_season()
    events = [(f"Event {int(e['event'])}: {e['first']:%d %b %Y %H:00}, peak {e['peak_m']:.2f} m"
               + (" (Carina)" if e["carina"] else ""), int(e["event"])) for _, e in system.events.iterrows()]

    with gr.Blocks(title="Pasig River forecast — system demo", theme=gr.themes.Soft()) as app:
        gr.Markdown(INTRO)
        with gr.Row():
            preset = gr.Dropdown(labels, value=default[0], label="Flood-risk event or example hour", scale=3)
            when = gr.Textbox(value=default[1], label="Issue hour t (PHT, 2024 wet season)", scale=1)
            run = gr.Button("▶ Run the system for this hour", variant="primary", scale=1)
        status = gr.Markdown()
        out = {}
        with gr.Tabs(selected="overview") as tabs:
            for k, (key, title) in enumerate(STEPS):
                with gr.Tab(title, id=key):
                    gr.Markdown(text[key])
                    if key == "overview":
                        gr.Markdown(ov["md"])
                        with gr.Row():
                            gr.Markdown("\n".join(["| Notebook | Phase | Gates |", "|---|---|---|"]
                                                  + [f"| {a} | {b} | {c} |" for a, b, c in PHASES]))
                        gr.Dataframe(ov["gates"], label="Gate decisions (gates/*.json)", wrap=True, max_height=900)
                        gr.Dataframe(ov["frozen"], label="Frozen settings (configs/frozen_manifest.json)", wrap=True,
                                     max_height=900)
                    elif key == "raw":
                        out["raw_md"] = gr.Markdown()
                        out["raw_files"] = gr.Dataframe(label="Source workbook and its manifest check", wrap=True)
                        out["raw_sheet"] = gr.Dataframe(label="Raw sheet rows (as stored in the file)", wrap=True)
                        out["raw_pagasa"] = gr.Dataframe(label="Raw PAGASA 6-hourly rows (UTC; Science Garden columns)")
                    elif key == "parse":
                        out["parse_md"] = gr.Markdown()
                        out["parse_tab"] = gr.Dataframe(label="Sheet cell → hourly reading (live parse)", max_height=900)
                    elif key == "qc":
                        out["qc_md"] = gr.Markdown()
                        out["qc_tab"] = gr.Dataframe(label="Input hours t−23 … t", max_height=900)
                        out["qc_targets"] = gr.Dataframe(label="Target hours t+1 … t+6")
                    elif key == "rain":
                        out["rain_md"] = gr.Markdown()
                        out["rain_reports"] = gr.Dataframe(label="Science Garden 6-hourly reports around t")
                        out["rain_used"] = gr.Dataframe(label="Weather inputs at t")
                    elif key == "tide":
                        out["tide_md"] = gr.Markdown()
                        out["tide_fig"] = gr.Plot(label="Observed level and predicted tide")
                        out["tide_feat"] = gr.Dataframe(label="Tide inputs for the forecast hours")
                    elif key == "input":
                        out["in_md"] = gr.Markdown()
                        out["in_granger"] = gr.Dataframe(label="Granger tests on 2018–2022 (G10)")
                        out["in_seq"] = gr.Dataframe(label="Sequence input (24 hours)", max_height=900)
                        out["in_tab"] = gr.Dataframe(label="Tabular input", max_height=900)
                    elif key == "forecast":
                        out["fc_md"] = gr.Markdown()
                        out["fc_fig"] = gr.Plot(label="Forecasts against the observed level")
                        out["fc_tab"] = gr.Dataframe(label="Forecast level (m) by lead", wrap=True, max_height=800)
                        out["fc_seeds"] = gr.Dataframe(label="Hybrid: the five frozen seeds")
                    elif key == "alerts":
                        out["al_md"] = gr.Markdown()
                        out["al_tab"] = gr.Dataframe(label="Hybrid alerts by lead (forecast ≥ level − offset)", wrap=True,
                                                     max_height=700)
                        out["al_clf"] = gr.Dataframe(label="Classifier baselines at t (probability vs frozen threshold)",
                                                      max_height=700)
                    elif key == "season":
                        gr.Markdown(season["md"])
                        gr.Dataframe(season["rmse"], label="Table IV-4. Test RMSE (m), all hours (neural models: mean of 5 seeds)")
                        gr.Dataframe(season["dm"], label="Hybrid significantly better (DM, Holm)? Table IV-12")
                        gr.Dataframe(season["alerts"], label="Hourly alerts, leads 1/3/6 (Tables IV-14, IV-15)")
                        gr.Dataframe(season["case"], label="Flood-risk events: detection and error at the peak (Table IV-27)")
                        with gr.Row():
                            ev = gr.Dropdown(events, value=events[0][1] if events else None,
                                             label="Case study: flood-risk event", scale=1)
                            img = gr.Image(system.case_figure(events[0][1]) if events else None, show_label=False,
                                           scale=3)
                        ev.change(system.case_figure, ev, img)
                        if season["figs"]:
                            with gr.Row():
                                for f in season["figs"]:
                                    gr.Image(f, show_label=False)
                    if k + 1 < len(STEPS):
                        nxt = gr.Button(f"Next step → {STEPS[k + 1][1]}", size="sm")
                        nxt.click(lambda n=STEPS[k + 1][0]: gr.Tabs(selected=n), None, tabs)

        order = list(out)

        def run_all(t_str):
            try:
                t, note = system.parse_time(t_str)
            except ValueError as e:
                raise gr.Error(str(e)) from None
            r = {}
            s1, s2, s3 = system.step1_raw(t), system.step2_parse(t), system.step3_qc(t)
            s4, s5, s6 = system.step4_rain(t), system.step5_tide(t), system.step6_inputs(t)
            s7, s8 = system.step7_forecast(t), system.step8_alerts(t)
            r.update(raw_md=s1["md"], raw_files=s1["files"], raw_sheet=s1["sheet"], raw_pagasa=s1["pagasa"],
                     parse_md=s2["md"], parse_tab=s2["table"], qc_md=s3["md"], qc_tab=s3["table"],
                     qc_targets=s3["targets"], rain_md=s4["md"], rain_reports=s4["reports"], rain_used=s4["used"],
                     tide_md=s5["md"], tide_fig=s5["fig"], tide_feat=s5["features"], in_md=s6["md"],
                     in_granger=s6["granger"], in_seq=s6["seq"], in_tab=s6["tab"], fc_md=s7["md"], fc_fig=s7["fig"],
                     fc_tab=s7["table"], fc_seeds=s7["seeds"], al_md=s8["md"], al_tab=s8["table"],
                     al_clf=s8["classifiers"])
            msg = (f"**Issue hour t = {t:%A %d %B %Y, %H:00} PHT** — forecasting t+1 … t+6. "
                   + ("Rainy hour (≥ 5 mm in the previous 24 h)." if system.rainy[system.pos[t]] else "Dry hour.")
                   + (f" _{note}_" if note else "") + " Results are in the step tabs below.")
            return [msg, f"{t:%Y-%m-%d %H:00}"] + [r[k] for k in order]

        outputs = [status, when] + [out[k] for k in order]
        preset.change(lambda lab: by_label[lab], preset, when).then(run_all, when, outputs)
        run.click(run_all, when, outputs)
        when.submit(run_all, when, outputs)
        app.load(run_all, when, outputs)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    ap.add_argument("--no-live-models", action="store_true", help="never run the frozen checkpoints, even if present")
    a = ap.parse_args()
    system = DemoSystem(live_models=not a.no_live_models)
    build(system).launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
