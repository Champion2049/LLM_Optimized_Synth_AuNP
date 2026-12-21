# Second-tier runs on Colab

The second tier of the curated dataset was produced with these two notebooks on a Colab A100,
serving `Qwen/Qwen3-32B-AWQ` with vLLM.

- `aunp_extraction_colab.ipynb` runs `run_local_extraction.py` over the pending high-priority inputs
  (priority 5 or more in `synth_queue.txt`). It writes one JSON per paper, which goes in `qwen_outputs/`.
- `aunp_value_check_colab.ipynb` runs `run_local_judge.py` over `judge_candidates.jsonl`, which comes from
  `build_judge_candidates.py`. It writes `size_judgments_v2_qwen32b.jsonl`.

Both notebooks read a zip uploaded to Google Drive that holds the scripts and the inputs. The inputs are
verbatim excerpts of published papers, so these zips are not in the repository. To rebuild them, run
`prepare_synth_inputs.py` for the extraction run, or `build_judge_candidates.py` for the check, and zip the
scripts together with `synth_inputs/` or `judge_candidates.jsonl`.
