# ShiftProof

**Causal predictive maintenance that keeps working when operating conditions change.**

Machine-learning models for predictive maintenance are usually trained and tested
under the same operating conditions. In a real plant or fleet, conditions change:
a new product, a new duty cycle, a new flight profile. This project asks:

> When the operating conditions change, do remaining-useful-life predictions and
> maintenance decisions still hold up, and can a causal view of the sensor data
> make them more robust?

The core idea is simple. A sensor reading is caused by **two** things: the
**operating condition** (load, altitude, speed) and the **health** of the machine.
Only the second one tells us about remaining life. So we estimate the
condition → sensor effect separately, using the *healthy* start of each machine's
life, remove it, and learn remaining life only from what is left.

![Raw vs residual sensor](results/figures/eda_raw_vs_residual.png)
*NASA C-MAPSS FD002, sensor 11 for three engines. Left: raw readings jump between
six flight conditions and hide the degradation (correlation with RUL: −0.06).
Right: after removing the condition effect the degradation trend is clear
(correlation: −0.77).*

---

## Key results

All numbers below are produced by the scripts in `experiments/` and saved in `results/`.

| # | Question | Result |
|---|---|---|
| 1 | Does a model learn a shortcut that breaks when the operating **policy** changes? (simulator with known causes) | Standard model with history: error rises **+91%** (10.5 → 19.9 cycles). Causal model: **+26%** (11.0 → 13.8), close to a model that knows the true hidden health (11.8). |
| 2 | Is the pipeline competitive on the standard benchmark? (NASA C-MAPSS) | RMSE **12.7 / 13.4 / 14.0 / 15.1** on FD001–FD004 with gradient boosting, vs 17.3 / 17.3 / 21.1 / 19.8 for the same model on raw sensors. |
| 3 | What happens in a flight condition **never seen in training**? (real data, leave-one-condition-out) | Raw model: RMSE **36.7** (FD002) / **40.4** (FD004). Causal + label-free calibration: **19.1 / 18.0**, the same as a model that *had* seen the condition (19.2 / 18.0). About **10 early cycles** of unlabelled data are enough. |
| 4 | Do better predictions give better **maintenance decisions**? | Average cost per engine **12.5** vs **25.0** for fixed-age maintenance (perfect knowledge = 10). In the unseen regime: **18.2** vs 25.8 (fixed-age) vs **45.3** with the raw model (32% unplanned failures). |

---

## The causal picture

```
   operating condition O ──────►  sensors S  ◄────── health H ──────► remaining life
          ▲                                             │
          └──────── operating policy (can change) ◄─────┘
```

* **O → S** is physics: the same healthy engine reads differently at a different
  altitude. It does not change when the fleet is used differently.
* **H → S** is the signal we want.
* **H → O** (operators going easy on worn machines) is a *policy*. It can change
  at any time. A model that uses O as evidence about H learns a shortcut that
  breaks when the policy changes (experiment 1).
* A model trained on raw S only knows the combinations of O and H it has seen.
  A new O is outside its data (experiment 3).

**Method (`src/shiftproof/conditions.py`, `src/shiftproof/features.py`):**
1. Estimate E[S | O, healthy] per operating condition from the first 30 cycles of
   each training engine (new engines are approximately healthy).
2. Residual = (S − E[S | O, healthy]) / healthy std. This removes the O → S path.
3. Summarise each engine's residual history with time-aware exponential moving
   averages (half-lives 3 and 20 cycles, chosen on validation data, see
   `experiments/exp0_feature_design.py`) plus the current value.
4. Do not give the model O at all, so it cannot learn the H → O shortcut.
5. For a **new** condition: estimate its healthy baseline from the first cycles of
   engines running in it. **No RUL labels are needed**, only the assumption that
   new engines start healthy.

---

## Experiments in detail

### Experiment 1: policy-change shortcut (simulator)
`experiments/exp1_simulator_shortcut.py`. 150 training machines, 60 test machines
per fleet, 5 seeds per γ. γ controls how strongly operators reduce load on worn machines in
the training fleet. In the deployment fleet the load distribution is the same, but
it no longer depends on health.

![Simulator](results/figures/exp1_shift_gap.png)

| γ = 1.0 | same fleet | after policy change |
|---|---|---|
| raw (sensors + load) | 14.8 | 18.4 |
| raw + history | **10.5** | 19.9 |
| causal (residual history, no load) | 11.0 | **13.8** |
| oracle: true hidden health | 2.4 | 11.8 |

The raw model with history is the best model *in-distribution* and the worst after
the change: it learned "low load ⇒ worn machine". The causal model gives up
0.5 cycles in-distribution and is 6 cycles better after the change. At γ = 0 (no
shortcut) causal and raw+history are equal (13.0 vs 13.2), so the causal
features cost nothing when there is no shift. Even the oracle gets worse after the
change, because the *future* is different: worn machines now keep running at high
load and fail sooner. Part of the shift cannot be fixed by any model.

### Experiment 2: standard benchmark (NASA C-MAPSS)
`experiments/exp2_cmapss_benchmark.py`. Official train/test split, score at the last
cycle of each test engine, true RUL capped at 125.

| RMSE (NASA score) | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| gbm-raw | 17.3 (1052) | 17.3 (2328) | 21.1 (3241) | 19.8 (3676) |
| **gbm-causal** | **12.7** (242) | **13.4** (946) | **14.0** (525) | **15.1** (1076) |
| cnn-causal (PyTorch, 3 seeds) | 14.8 ± 0.8 (387) | 15.3 ± 0.6 (994) | 15.6 ± 0.3 (998) | 17.2 ± 0.4 (1614) |

For context, Table 4 of arXiv:2104.05049 lists published deep-learning results such
as DA-CNN (11.8 / 17.0 / 11.6 / 18.2) and HDNN (13.0 / 15.2 / 12.2 / 18.2).
Pre-processing and evaluation choices differ between papers and newer methods
exist, so this is context, not a like-for-like ranking and not a state-of-the-art claim.
The pattern is consistent with the method: the biggest gains are on the
multi-condition sets. The small CNN did *not* beat gradient boosting here; a
stronger sequence model is listed under future work. Gradient boosting is
deterministic here, so its seeds give identical results.

### Experiment 3: a new operating regime (real data)
`experiments/exp3_new_operating_regime.py`. For each of the 6 flight conditions
c of FD002 and FD004, and 3 engine splits: training engines never see c; test
engines are observed **only** in c.

![New regime](results/figures/exp3_new_regime.png)

| RMSE, unseen condition | FD002 | FD004 |
|---|---|---|
| raw | 36.7 ± 8.9 | 40.4 ± 18.6 |
| causal, nearest seen baseline | 51.1 ± 19.7 | 53.9 ± 28.2 |
| causal, linear extrapolation of O → S | 66.0 ± 16.0 | 66.7 ± 22.8 |
| **causal, label-free calibration** | **19.1 ± 1.0** | **18.0 ± 1.5** |
| reference: raw, condition seen | 19.5 ± 1.3 | 17.9 ± 0.9 |
| reference: causal, condition seen | 19.2 ± 1.1 | 18.0 ± 1.2 |

Two negative results matter as much as the positive one:
* **Borrowing a nearby condition's baseline is worse than doing nothing.** The
  sensor offsets between conditions are much larger than the degradation signal.
* **Extrapolating the O → S mechanism with a linear model fails.** With only 5
  training conditions and a non-linear physical system, the predicted baselines
  are off by several times the size of the degradation signal. The causal
  structure is right, but this estimate of the mechanism is not good enough.

What works is identifying the mechanism for the new condition directly, using
the one thing we know about new engines: they are healthy. Calibration budget
(`results/exp3_calibration_budget.csv`): 10 early cycles per engine, about 85
unlabelled readings across the fleet, already gives RMSE 19.2 (FD002) / 18.5 (FD004).

### Experiment 4: maintenance decisions
`experiments/exp4_maintenance_decisions.py`. FD002, engines split 60/20/20 into
fit / calibration / test, 3 seeds. Maintenance needs 10 cycles lead time. Costs:
planned stop 10, wasted life 0.2 per cycle, unplanned failure 100. Thresholds are
tuned on calibration engines only.

| avg cost per engine (failure rate) | in-distribution | new regime |
|---|---|---|
| fixed-age schedule | 25.0 (1.9%) | 25.8 (2.0%) |
| model: point prediction | **12.5** (1.3%) | **18.2** (3.1%) |
| model: conformal lower bound | 14.3 (3.2%) | 18.4 (3.2%) |
| model on raw sensors | – | 45.3 (31.6%) |
| oracle (perfect knowledge) | 10.0 (0%) | 11.0 (0%) |

The ranking is the same for failure costs 50 and 200 (`results/exp4_summary.csv`).

**Uncertainty.** The one-sided conformal lower bound (target 90% coverage) covers
**90.6%** in-distribution. In the new regime the average is **89.7%**, but it drops
to **72.8%** for the worst condition. The guarantee assumes calibration and test data are
exchangeable, and a new regime breaks that. Also, once thresholds are tuned on
costs, the lower bound does not reduce cost compared with the point prediction.
Its value is a calibrated risk statement, not a cheaper policy.

---

## Limitations

* **C-MAPSS is simulated.** Real sensor data has drift, missing values and
  maintenance events. The next step is a real industrial dataset.
* **Additive assumption.** Residualisation assumes the condition effect and the
  degradation effect add up. If degradation changes *how* a sensor responds to the
  condition, a single baseline per condition is not enough.
* **"New engines are healthy."** Calibration needs engines that start their life
  in the new condition. A machine that is already worn when it enters a new regime
  would bias the baseline.
* **Fault modes are not modelled.** FD003/FD004 contain two fault modes; the model
  predicts remaining life without identifying which fault is developing.
* **Rows from the same engine are correlated.** All splits are by engine, never by
  row, but conformal guarantees are only approximate.

## Future work
* Estimate the O → S mechanism with a physics-informed or monotone model and
  check whether extrapolation can work.
* Stronger sequence models (LSTM / temporal CNN / transformer) on residual inputs.
* Detect a new regime automatically and trigger calibration.
* Apply the method to a real industrial dataset with changing operating conditions.

---

## Reproduce

```bash
git clone <this repo> && cd shiftproof
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py      # NASA C-MAPSS, checked against SHA-256 hashes
./run_all.sh                         # tests + all experiments (~1.5 h on a 2-core CPU)
```

Each experiment can also be run on its own, e.g. `python experiments/exp3_new_operating_regime.py`.
Set `OMP_NUM_THREADS=1` on small machines (`run_all.sh` does this); without it,
gradient boosting can be ~10× slower because of thread oversubscription.

## Repository structure

```
src/shiftproof/
  data.py          load C-MAPSS, RUL labels, engine-level splits
  conditions.py    operating conditions + healthy baseline (the O -> S model)
  features.py      raw features, residual features, time-aware moving averages
  simulate.py      fleet simulator with a known causal structure
  models.py        gradient boosting + PyTorch 1D-CNN
  evaluate.py      RMSE, NASA score
  uncertainty.py   one-sided split conformal lower bound
  decision.py      maintenance policies and cost model
experiments/       exp0–exp4, one script per question
notebooks/01_eda.py  exploratory analysis
tests/             unit tests (pytest)
results/           CSV outputs + figures (committed so results are visible)
```

## References
* A. Saxena, K. Goebel, D. Simon, N. Eklund. *Damage propagation modeling for aircraft engine run-to-failure simulation.* PHM 2008. (C-MAPSS dataset)
* J. Peters, D. Janzing, B. Schölkopf. *Elements of Causal Inference.* MIT Press, 2017.
* J. Peters, P. Bühlmann, N. Meinshausen. *Causal inference using invariant prediction.* JRSS-B, 2016.
* A. N. Angelopoulos, S. Bates. *A gentle introduction to conformal prediction and distribution-free uncertainty quantification.* arXiv:2107.07511.
* X. Li, Q. Ding, J.-Q. Sun. *Remaining useful life estimation in prognostics using deep convolution neural networks.* Reliability Engineering & System Safety, 2018.
* Comparison table of published C-MAPSS results: arXiv:2104.05049, Table 4.

## Author
**Aditya Siwach**, BSc Computer Science, Constructor University Bremen. 
Gmail- adityasiwach07@gmail.com
