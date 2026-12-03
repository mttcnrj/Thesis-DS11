# System demonstration (Gradio)

A step-by-step demonstration of what the forecasting system does, for any issue hour of the **2024 test season**:
from the raw MMDA and PAGASA files to the two alerts, followed by the season-wide results.

```bash
git switch demo/gradio-system-demo
make demo-setup        # once: separate venv ~/.venv-demo (Python of ~/.venv) with the project + Gradio, ~1 min
make demo              # -> http://127.0.0.1:7860 (open it in the Windows browser; WSL2 forwards localhost)
```

**Use a separate venv (that is what `make demo-setup` does).** Gradio 5.50 requires pandas < 3 and Pillow < 12;
the frozen thesis venv (`~/.venv`) has pandas 3.1.1 and Pillow 13.0.0, so installing Gradio there would downgrade
them. The demo was checked under the demo venv's pandas 2.3.3: the live recomputation still equals the recorded
2024 outputs (0.0 m) and `tests/test_demo.py` passes.

Startup takes about 10 seconds (first run in a fresh clone: 1–2 minutes more, to rebuild the Phase 1/3 inputs).
Options: `make demo DEMO_ARGS="--port 7861"`, `DEMO_ARGS="--share"` (temporary public link),
`DEMO_ARGS="--no-live-models"`. To let the demo run the frozen hybrid and LSTM checkpoints live on the laptop
(they must be in `artifacts/frozen/` with their manifest SHA-256), add TensorFlow to the demo venv once:
`~/.venv-demo/bin/pip install tensorflow==2.21.0 keras==3.15.1` (the versions that saved them; CPU is enough).
Pick a flood-risk event from the list (Carina, 24 Jul 2024, is preselected) or type an hour, press **Run the
system for this hour**, then follow the tabs **0 → 9** with the *Next step* buttons.

| Step | What it shows | Source |
|---|---|---|
| 0 Overview | every gate decision, frozen-file hashes, the one opening of the 2024 test, startup consistency check | `gates/`, `configs/frozen_manifest.json` |
| 1 Raw data | the raw FORM 2-1 sheet rows and PAGASA 6-hourly rows behind the 24 input hours; SHA-256 vs the manifest | 🟢 live |
| 2 Parse | each sheet cell → hourly reading (09:00 rollover, missing tokens → NaN) by `parse_file`, compared with the stored interim table | 🟢 live |
| 3 QC | QC flags, gap fill, which target hours are scored | 🟢 live |
| 4 Rain | which Science Garden reports are usable at t (period end + 1 h, D5), rain and pressure inputs | 🟢 live |
| 5 Tide | frozen harmonic tide vs observed level; tide inputs for t+1…t+6 | 🟢 live |
| 6 Input | Granger selection (G10) and the exact 24 × 3 sequence and 44 tabular inputs, raw and scaled | 🟢 live |
| 7 Forecast | hybrid (5 seeds), standalone LSTM, ridge, KNN, tide + residual, tide only, persistence vs observed | 🔵 recorded / 🟢 live |
| 8 Alerts | high-water and flood-risk alerts by lead with the frozen offsets; hit / miss / false alarm; classifier baselines | 🔵 recorded |
| 9 Results | H3/H4 verdicts and Chapter IV tables, case-study figures, walk-forward and ablation figures | `reports/` |

## What is live and what is recorded (so the demo shows what the system really did)

* 🟢 **Recomputed live** with the project's own code (`pasig/`): parsing, QC, rain timing, tide, the model input
  window (`phase6.build_frozen_windows` with the frozen tide, medians and scalers), and the baselines with
  committed parameters (persistence, tide only, tide + persisted residual, and KNN refitted from its frozen k and
  weighting exactly as Notebook 06 does). At startup the demo checks these against the recorded 2024 outputs: they
  are equal (difference 0.0 m), and so are the targets.
* 🔵 **Recorded:** the hybrid LSTM-GRU, the standalone LSTM and ridge are shown as the outputs their frozen models
  produced in Notebook 06 (`reports/tables/preds_test.parquet`); the classifiers as `probs_test.parquet`. The
  checkpoints (`artifacts/frozen/`) stay on the chosen laptop by design and are only hashed in
  `configs/frozen_manifest.json`. **On the laptop**, if the test-seed checkpoints are present and their SHA-256
  match the manifest, the demo runs them live and shows the difference from the recorded output; a file whose
  hash does not match is refused. Ridge is not refitted: a refit on another machine differs by up to 1.5 mm.
* Nothing in the demo changes a frozen setting or a result. The 2024 season was opened once by Notebook 06
  (G18); the demo only reads it afterwards (it requires G17 and G18).

Tests: `tests/test_demo.py` (live = recorded, the displayed hybrid is the frozen test seed, alert thresholds are
the frozen levels minus offsets, every step runs for every preset, verdict text = `test_results.json`).

Files: `demo/core.py` (one function per step), `demo/app.py` (the Gradio interface).

## Screenshots (Carina, issued 24 Jul 2024 04:00)

![Step 7 — forecast](screenshots/step7_forecast.png)
![Step 8 — alerts](screenshots/step8_alerts.png)
