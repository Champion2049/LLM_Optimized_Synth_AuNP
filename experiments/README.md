# Experiments

Each script here regenerates one block of numbers in the manuscript. All of them read the v2 dataset,
`aunp_synthesis_realistic_v2.csv`, written by `generate_dataset_v2.py` at the repository root. They run from any
working directory and write their JSON output to the repository root. Fixed seed of 42
throughout, and the same 80/20 stratified split on `Successful_Treatment` that the training
scripts use.

| Script | Produces |
|---|---|
| `leakage_experiment.py` | Held-out R2 (overall and within-route) with and without the outcome-derived inputs, for all four model families plus a route lookup and a linear baseline |
| `cross_validation.py` | Five-fold stratified CV of the Keras hybrid, both input sets (Section 5.3, Table 8) |
| `ablation_and_threshold.py` | Component ablation and the decision-threshold sweep (Sections 5.5 and 5.6) |
| `reconciliation_audit.py` | Exhaustive check that the recommender never contradicts the classifier (Section 5.9) |
| `rule_coverage.py` | Rule-table coverage over the whole dataset (Section 5.10) |
| `uncertainty_mc_dropout.py` | Monte Carlo dropout intervals with split-conformal calibration, and their effect on in-window decisions |
| `real_data_validation.py` | Extracts route-mappable gold syntheses from the text-mined corpus and tests size predictions on them; writes `real_records_extracted.csv` |

Two more live at the repository root because they are part of the pipeline rather than
one-off measurements: `derive_criteria.py` fits the suitability windows on the training
split and reports held-out diagnostics, and `regenerate_figures.py` rebuilds every figure.

The neural runs take tens of minutes each on CPU. On this machine TensorFlow has to be
imported before numpy and sklearn or its native runtime fails to load, which is why each
script does so at the top.

## Learning from published data (paper Section 6)

These scripts write their results to `exp_*.json` at the repository root. Downloaded full texts
(`fulltext/`, `fulltext_pdf/`, `fulltext_drug/`) are git-ignored and not redistributed; the
fetch scripts recreate them.

| Script | Produces |
|---|---|
| `build_real_dataset.py` | One row per published synthesis from the text-mined corpus, with reagent-to-gold ratios (`real_aunp_dataset.csv`) and an audit sample |
| `real_data_model.py` | Size models trained on 893 published syntheses: repeated CV and a time split (Section 6.1) |
| `calibrated_generator.py` | Generator v3, fitted to published data inside each fold, and the synthetic / real / fine-tune comparison (Section 6.2) |
| `biomedical_real_models.py` | Tumour-delivery and cytotoxicity models on the public datasets in `external_data/`, grouped by study versus random split (Section 6.5) |
| `fetch_open_access.py`, `fetch_openalex_pdfs.py` | Open-access full texts of corpus papers from Europe PMC and OpenAlex |
| `fetch_drug_loading_corpus.py` | Open-access gold drug-carrier papers from Europe PMC (Section 6.6) |
| `fetch_synthesis_corpus.py` | Open-access gold-synthesis papers from Europe PMC, for the extended curated set (Section 6.4) |

In `llm_extraction/`:

| File | Role |
|---|---|
| `EXTRACTION_PROMPT.md`, `DRUG_LOADING_PROMPT.md`, `MASS_RATIO_PROMPT.md` | Fixed extraction instructions and schemas |
| `prepare_inputs.py`, `prepare_drug_inputs.py`, `prepare_synth_inputs.py` | Verbatim excerpts given to the extractor (`inputs/`, `drug_inputs/`, `synth_inputs/`) |
| `outputs/`, `synth_outputs/`, `drug_outputs/`, `drug_outputs_mass/` | Extracted records, one JSON per paper |
| `verify_extractions.py`, `verify_drug_loading.py` | Keep a value only if its quotation is verbatim in the source and contains the number; compute ratios; write the datasets and hand-validation samples |
| `curated_models.py` | Size models on curated recipes, grouped by paper, and the label-noise comparison (Section 6.4) |
| `drug_loading_analysis.py` | Drug-loading summaries per paper, attachment comparison and grouped-versus-random models (Section 6.6) |

## Serving the model (paper Section 7.2)

`train_deployment_model.py` at the repository root trains the configuration the paper
recommends (the Keras hybrid on the five controllable inputs, over the v2 dataset) and writes
`deployment_model/`: the network, its preprocessing, the suitability windows fitted on the
training split, and the conformal constants that turn Monte Carlo dropout spread into
calibrated intervals. The Streamlit page in `Pages/Model.py` serves exactly these artifacts, so
retraining and restarting the app is enough to update what the interface shows.
