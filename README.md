# Optimized Synthesis of Gold Nanoparticles: Prediction + a Deterministic Rule Engine

Predict the properties of a gold-nanoparticle (AuNP) synthesis from the parameters a chemist
sets before the reaction, then suggest adjustments with a **deterministic rule engine**. The
engine is the part that gives advice, and it is a lookup table, not a model and not a
language model: the same input always produces the same output, and a combination it does not
cover is reported as such instead of being answered with a guess.

The repository holds three things:

1. **The framework** — predictive models, the rule engine, and a Streamlit interface
   ([`recommender.py`](recommender.py), [`Home.py`](Home.py), [`Pages/Model.py`](Pages/Model.py)).
2. **A simulated dataset and the models trained on it**
   ([`generate_dataset_v2.py`](generate_dataset_v2.py)), which the interface serves.
3. **Published-data experiments** ([`experiments/`](experiments/)) that test how far any of
   this transfers to real syntheses reported in the literature.

> **Status: research prototype.** The deployed model is trained on simulated data, and the
> experiments in `experiments/` show its predictions do not transfer to published syntheses.
> The rule table was written from the synthesis literature and has **not** been reviewed or
> signed off by a synthesis chemist. Use this to explore the workflow, not to plan a synthesis.

## Why a rule engine and not a language model

An earlier version sent the predictions to a hosted language model and asked it for
optimization advice. That was removed. A generative model can produce fluent advice that
belongs to a different synthesis route, can give two different answers to the same question,
and leaves nothing a reviewer can check. The lookup table is:

* **traceable** — every cell carries a one-line mechanism that can be checked against the literature;
* **reproducible** — no service, no key, no latency, no sampling temperature;
* **structurally consistent** — a Turkevich deviation can only return Turkevich chemistry.

The cost, accepted deliberately, is coverage: on a combination the table does not hold, it
reports *"no rule; flagged for chemist review"* rather than inventing one. Nothing in the
advice path calls a language model. Language models are used in this project in exactly one
place, and it is not here: extracting synthesis values from published papers
([`experiments/llm_extraction/`](experiments/llm_extraction/)), where every extracted value is
backed by a verbatim quotation from its source and checked against it.

## How the engine works

```
(Synthesis Method, Property, Direction of deviation) → recommendation + mechanism
```

1. **Deviation score (Δₖ)** — each predicted property is compared with its target window; the
   distance outside the window, divided by the window's width, ranks the deviations.
2. **Method inference** — the synthesis route is derived from the reducer and stabilizer
   (citrate → Turkevich, ascorbic acid → Seed-Mediated, NaBH₄ → Brust-Schiffrin,
   ethylene glycol or plant extract → Polyol/Green), on plain or one-hot-encoded inputs.
3. **Lookup** — 36 fixed cells, of which 26 can currently fire; the other ten are keyed on
   aspect ratio, dispersity and zeta potential, which are model inputs rather than predictions.
4. **Synergy / conflict note** — set logic over the reagents each recommendation adjusts: two
   fixes that call for more citrate reinforce; two that pull the same reagent in opposite
   directions conflict.
5. **Reconciliation** — the report is checked against the model's binary success verdict, so
   the advice can never silently contradict it. Enumerating the four cases and running all
   20,000 records through the report found zero contradictions.

Representative rows from the table in [`recommender.py`](recommender.py):

| Method | Property off | Direction | Recommendation | Mechanism |
| --- | --- | --- | --- | --- |
| Turkevich | Particle size | Too large | Increase citrate-to-gold ratio | More citrate → more nucleation sites → smaller particles |
| Turkevich | Zeta potential | Not negative enough | Increase citrate or raise pH | More adsorbed citrate anions strengthen the negative charge |
| Seed-Mediated | Aspect ratio | Too low | Increase AgNO₃ relative to seed | Silver underpotential deposition directs anisotropic growth |
| Seed-Mediated | Zeta potential | Too positive (CTAB) | CTAB → PEG-thiol ligand exchange | Removes the cationic CTAB bilayer |
| Brust-Schiffrin | Particle size | Too large (>5 nm) | Increase thiol-to-gold ratio | More capping ligand terminates growth earlier |
| Brust-Schiffrin | Cytotoxicity | Too high | Reduce free thiol; add a wash step | Unbound thiol byproducts are a known toxicity source |
| Polyol/Green | PDI | Too high | Standardize/filter extract; raise extract ratio | Reduces variability inherent to natural extracts |

`python recommender.py` prints worked examples, including the reconciliation cases, without
launching the interface.

**Do published syntheses agree with these rules?** Eight statements in the table say how a
measurable quantity changes particle size. Tested against 688 verified syntheses from 457
papers ([`experiments/llm_extraction/suggestions.py`](experiments/llm_extraction/suggestions.py)),
two are supported (citrate-to-gold ratio for Turkevich, seed size for seed-mediated growth),
one is contradicted (the Turkevich temperature rule: 92% of the collected Turkevich syntheses
run at ≥95 °C, so there is little room left for the effect), and the rest have too few data to
call. That test is the reason the engine is worth publishing and also the reason it is not
finished.

## Target windows (cancer treatment)

For the interface's **"Cancer Treatment (General)"** use case, the windows are fitted to the
data rather than taken from general literature values, by
[`derive_criteria.py`](derive_criteria.py): the 5th–95th percentile of each property over the
successful records of the **training split only**.

| Property | Prior (literature) | Data-derived |
| --- | --- | --- |
| Particle size (nm) | (10, 150) | (2.0, 30.6) |
| Particle width (nm) | (5, 40) | (2.0, 30.4) |
| Drug-loading efficiency (%) | (30, 60) | (42.3, 53.5) |
| Targeting efficiency (%) | (40, 60) | (38.9, 59.0) |
| Cytotoxicity (%) | (10, 30) | (7.1, 19.3) |

On the held-out split the literature windows reach 77.6% precision at 49.4% recall against the
success label; the fitted ones 73.7% at 69.8%. The fitted windows capture 20 points more of the
true successes for under four points of precision, and the fitted-split and held-out numbers
agree to 0.3 points, so the gain is not an artifact of fitting. This is measured **inside the
simulator**: it says the windows match that dataset's success label, not that they are right
for a patient. The other two use cases (targeted delivery, bio-imaging) have no success label
here and keep literature targets, flagged as unvalidated in the interface.

## Running it

```bash
python -m venv venv && venv\Scripts\activate        # Windows
pip install pandas numpy scikit-learn tensorflow keras joblib matplotlib seaborn optuna xgboost streamlit
python train_deployment_model.py                    # writes deployment_model/
streamlit run Home.py
```

`train_deployment_model.py` trains the model the interface serves — the five controllable
inputs (reducer, stabilizer, temperature, time, pH) on `aunp_synthesis_realistic_v2.csv` — and
saves the network, its preprocessing, the fitted windows and the conformal constants together,
so the served model and its calibration cannot drift apart. Predictions are shown with a
calibrated interval from Monte Carlo dropout, and an in-window verdict is marked uncertain when
the interval straddles a boundary.

No API key and no `.env` file are needed: nothing in the application calls an external service.

Other entry points:

| Script | What it does |
| --- | --- |
| [`generate_dataset_v2.py`](generate_dataset_v2.py) | Writes the simulated dataset the models train on |
| [`derive_criteria.py`](derive_criteria.py) | Fits the suitability windows and prints held-out diagnostics |
| [`recommender.py`](recommender.py) | Worked examples of the rule engine |
| [`regenerate_figures.py`](regenerate_figures.py) | Rebuilds the figures in `figures/` |
| [`LLM.py`](LLM.py) | Legacy single-sample CLI, kept for reference. Its historical dataset is not in the repository |
| [`Keras_Classification.py`](Keras_Classification.py), [`DCN.py`](DCN.py), [`MLP_gpu.py`](MLP_gpu.py) | The model families compared in the paper |

## Published-data experiments

[`experiments/README.md`](experiments/README.md) documents each script. The short version:

* **Extraction.** 890 open-access papers were read by a language model under instructions that
  require a verbatim quotation for every value; a separate pass checks each number against its
  quotation and drops what it cannot confirm. The result is 688 synthesis records from 457
  papers (`experiments/llm_extraction/syntheses_verified.csv`), plus a second, noisier tier.
* **What the models can do on them.** Grouped 5×5 cross-validation by paper on log size: the
  route median alone reaches R² 0.29; the best model 0.35. Reported sizes for one standard
  protocol scatter by a factor of about two across laboratories, which bounds what any model
  fitted to literature values can reach.
* **Biomedical outcomes.** Public meta-analysis datasets (`experiments/external_data/`,
  see [`SOURCES.md`](experiments/external_data/SOURCES.md)) show how much a random split
  flatters these models: cytotoxicity reaches AUC 0.93 on a random split and 0.59 when whole
  studies are held out.

Downloaded full texts and the verbatim excerpts fed to the extractor are git-ignored and not
redistributed; the fetch scripts recreate them.

## Authors & Contributors
[Chirayu Chaudhari](https://github.com/Champion2049)
[Janya Billa](https://github.com/janya26)
[Manasvini Kandikonda](https://github.com/vini-ai2)

## License

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of
the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
the [GNU General Public License v3.0](LICENSE) for more details.
