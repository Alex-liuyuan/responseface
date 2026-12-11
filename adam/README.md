# Risk-Guided Verification in a Dialogue Game for Multi-Agent Consensus

This directory contains the dialogue-game controller, its fitted adapter and the original question-level records for the paper. Both role models answered the same 640 base questions, 160 from each of four datasets. Circular answer permutations on MMBench bring the total to 1,081 inputs per model. A question is correct when every variant receives a correct formal submission.

| Role model | Fixed debate | Risk-guided controller | Paired difference |
| --- | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 360/640 | 451/640 | +14.22 percentage points |
| Qwen3.6-35B-A3B | 372/640 | 444/640 | +11.25 percentage points |

## Reproduce the published results offline

From this directory, run the following with Python 3.12. These commands need only the standard library. They re-score all 12,900 original trajectories, reconstruct each base-question outcome, check the archived analysis rows, report draft transitions and write six LaTeX tables.

~~~sh
python verify_traces.py
python verify_results.py
python audit_shared_drafts.py
python render_results.py
~~~

The three supplementary tables match the manuscript supplement byte for byte. Render Figures 3–5 from the same data as follows. The PDFs and PNGs appear in Figures/.

~~~sh
uv run --no-project --with-requirements requirements-figures.txt python scripts/gen_fig3_effectiveness.py
uv run --no-project --with-requirements requirements-figures.txt python scripts/gen_fig4_ablation.py
uv run --no-project --with-requirements requirements-figures.txt python scripts/gen_fig5_efficiency.py
~~~

## Original data

| Location | Contents |
| --- | --- |
| raw/frozen/ | Ordered question identifiers, text, contexts, options, image hashes, input fingerprints and separate scoring keys. A question index and variant number identify each input. |
| raw/35/ and raw/36/ | Per-model protocols, shared initial responses, model states, complete dialogue trajectories and original question outcomes. Each compressed trajectory record identifies its question, variant and experimental condition. |
| results/35/ and results/36/ | Analysis inputs, paired contrasts, challenge subsets and factorial ablations. |
| raw/training/ | The frozen 949-question training split, 119 calibration questions, 36 diagnostic questions, original proposals and 427 cases with teacher-evaluated attempts. |
| implementation/ | Risk-guided routing, challenge generation, tool use, scoring, budget accounting, evaluation and two-phase training. |
| results/controller_adapter.pt | Trained Qwen3.5-4B adapter with SHA-256 90d817ecb7db13f72661d178a5fb3a1254dbde662c97fdb0d2f9c84d015f7a97. |

Experiment 1 compares the single model, fixed debate and full controller on 640 questions. Experiment 2 changes the first challenge on eligible subsets of 330 and 319 questions respectively. Experiment 3 adds two crossed conditions. Join these records to Experiment 1 by index and base identifier to recover the four factorial cells. The reported accuracy describes the selected panel and its submission rule.

## Restore the original inputs

The archived responses, question text and scoring keys suffice for offline analysis. Obtain the following upstream files for a fresh inference run with the original image pixels. Place them in adam/data/ or set the environment variable shown to an absolute path. The loader checks each file against results/PANEL.json and validates every restored input fingerprint.

| Source | File and environment variable | Provenance |
| --- | --- | --- |
| CaseHOLD (LawQA) | test.jsonl, ADMA_LAWQA | Test split, configuration all. The original exporter is scripts/export_casehold.py. [CaseHOLD](https://huggingface.co/datasets/casehold/casehold) |
| FinQA | train.json, ADMA_FINQA | The confirmation questions come from the public training split. [FinQA files](https://github.com/czyssrs/FinQA/tree/main/dataset) |
| MMBench | MMBench_DEV_EN_V11.tsv, ADMA_MMBENCH | English development split, version 1.1. [Official TSV](https://opencompass.openxlab.space/utils/benchmarks/MMBench/MMBench_DEV_EN_V11.tsv) |
| MMStar | mmstar.parquet, ADMA_MMSTAR | Validation file from the original source revision. [Pinned MMStar file](https://huggingface.co/datasets/Lin-Chen/MMStar/blob/bc98d668301da7b14f648724866e57302778ab27/mmstar.parquet) |

For training, also place the FinQA dev.json and test.json in the data directory or set ADMA_FINQA_DEV and ADMA_FINQA_TEST. The file hashes are in raw/training/finance_sources.json. Keep the FinQA test.json and CaseHOLD test.jsonl filenames distinct.

## Run the models

Use a dedicated Linux conda environment with Python 3.12. The frozen controller identity includes the PyTorch and Transformers versions and base-model file hashes. Download the full Qwen3.5-4B weights and tokenizer, and set ADMA_CONTROLLER_MODEL to their absolute directory. [Controller base model](https://huggingface.co/Qwen/Qwen3.5-4B)

~~~sh
conda create -n dialogue-game python=3.12 pip
conda activate dialogue-game
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-model.txt
python implementation/frozen_panel.py
python prepare_drafts.py 35 work/drafts35
python prepare_drafts.py 36 work/drafts36
~~~

In adam/.env, supply BASE_URL and API_KEY for a compatible chat-completions service offering the two role-model identifiers below. Use a separate output directory per model. Both frozen protocols recorded 12 workers. The archived launch scripts requested 16. These commands use the recorded value. The trajectory step limit is 12 and the total token budget is 48,000 per base question, shared across permutations.

~~~sh
cd implementation
python -m scripts.eval_qwen4b_paper_v19 \
  --out ../work/eval35 --checkpoint ../results/controller_adapter.pt --env ../.env \
  --panel-from-run ../raw/frozen --first-from-run ../work/drafts35 \
  --independent-confirmation --role-model qwen3.5-35b-a3b \
  --deep-suspicion-tau -0.55 --mmbench-circular-offset 0.55 --workers 12 --device cuda:0

python -m scripts.eval_qwen4b_paper_v19_qwen36 \
  --out ../work/eval36 --checkpoint ../results/controller_adapter.pt --env ../.env \
  --panel-from-run ../raw/frozen --first-from-run ../work/drafts36 \
  --independent-confirmation --role-model qwen3.6-35b-a3b \
  --deep-suspicion-tau -0.55 --mmbench-circular-offset 0.55 --workers 12 --device cuda:0
~~~

Each run starts from the corresponding model's recorded drafts. Subsequent responses and elapsed times depend on the provider. Release validation re-scored every archived outcome, verified the 2,162 initial states and replayed cached first-turn calls from all four datasets on each model. A fresh full inference run was outside this release check.

## Retrain the adapter

Starting in adam/ with the model environment active, restore the training views and launch optimization.

~~~sh
python implementation/training_inputs.py
cd implementation
python -m scripts.train_qwen4b_lora_v10 --device cuda:0 --out ../work/retrained
~~~

The archived fit used 234 supervised examples and 230 preference pairs. The portable loader uses the original fixed split and checks separation from the released confirmation panel and held-out records. The historical split also records exclusion of a 456-question development pool whose membership list is unavailable in the split file. Release validation reconstructed all 1,104 training, calibration and diagnostic inputs and checked the published adapter hash. Fresh training and byte-identical retrained weights remain unverified.
