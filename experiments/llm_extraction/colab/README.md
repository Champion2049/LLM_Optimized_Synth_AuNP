# Second-tier runs on Colab

The second tier of the curated dataset was produced with these notebooks on a Colab A100,
serving `Qwen/Qwen3-32B-AWQ` with vLLM.

- `aunp_extraction_colab.ipynb` runs `run_local_extraction.py` over the pending high-priority inputs
  (priority 5 or more in `synth_queue.txt`). It writes one JSON per paper, which goes in `qwen_outputs/`.
- `aunp_value_check_colab.ipynb` runs `run_local_judge.py` over `judge_candidates.jsonl`, which comes from
  `build_judge_candidates.py`. It writes `size_judgments_v2_qwen32b.jsonl`.
- `aunp_details_colab.ipynb` runs `run_local_details.py` over `details_candidates.jsonl`, which comes from
  `build_details_inputs.py`. It asks for procedural details the first run did not record (`DETAILS_PROMPT.md`)
  and writes one JSON per paper. These go in `details_outputs/`, and `verify_details.py` checks them.

Each notebook reads a zip uploaded to Google Drive that holds the scripts and the inputs. The inputs are
verbatim excerpts of published papers, so these zips are not in the repository. To rebuild them, run
`prepare_synth_inputs.py` for the extraction run, `build_judge_candidates.py` for the check or
`build_details_inputs.py` for the details run, and zip the
scripts together with their inputs.
