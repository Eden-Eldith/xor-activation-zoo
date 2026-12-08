# The XOR Activation Zoo — Complete Code Repository

Code, fused CUDA benchmark engine, interactive GUI runners, and original exploratory experiments for **The XOR Activation Zoo: From Logic Gates to Ranking** by **P.C. O'Brien** ([ORCID 0009-0007-3961-1182](https://orcid.org/0009-0007-3961-1182)).

## Paper & Dataset
- **Paper (Zenodo):** [https://doi.org/10.5281/zenodo.24735275](https://doi.org/10.5281/zenodo.24735275)
- **Dataset (Hugging Face):** [https://huggingface.co/datasets/edeneldith/xor-activation-zoo](https://huggingface.co/datasets/edeneldith/xor-activation-zoo) — full results table (96k rows) and 162.0M per-seed raw outcomes (Parquet)

## Related Works in This Programme
- **WiggleGPT:** [https://doi.org/10.5281/zenodo.17859012](https://doi.org/10.5281/zenodo.17859012) · [https://github.com/Eden-Eldith/WiggleGPT](https://github.com/Eden-Eldith/WiggleGPT)
- **COLM:** [https://doi.org/10.5281/zenodo.20118033](https://doi.org/10.5281/zenodo.20118033)

---

## Which Script Is Which (Directory Guide)

### 1. Controlled Four-Round Paper Benchmark (Repository Root — **Use These to Reproduce the Paper**)
All models here are strictly **single-layer scalar-output units (zero hidden MLPs)** with exact trainable parameter accounting and restored native standalone initialisers:

| File | What it does | How to run |
| --- | --- | --- |
| `run_controlled_sweep.py` | Main resumable 4-round orchestrator (`four-point`, `dense-xor`, `checkerboard`, `rrf-ltr`) across FP32/FP64 and `unit`/`positive-wide`/`signed`. | `python -B run_controlled_sweep.py plan`<br>`python -B run_controlled_sweep.py run --precision float32`<br>`python -B run_controlled_sweep.py run --precision float64 --seeds 300` |
| `fused_pair_cuda.py` | Register-resident CuPy NVRTC CUDA kernel engine for all 58 primitives (3,364 pairs), single-pass held-out dense & ranking evaluation, and standalone Jacobi `sn` (`~80x` faster than unfused PyTorch in FP32). | Imported automatically by `activation_zoo_single_neuron.py` |
| `activation_zoo_single_neuron.py` | Complete 58-primitive catalogue, standalone CUDA Graph runner (native initialisers), and PyTorch reference pair fitter (`use_fused=False`). | Imported by `run_controlled_sweep.py` |
| `bio_single_units.py` | Strictly single-unit scalar Bio mechanisms (`SimpleStandardNeuron`, `BioOscillatingNeuron`, `BioDendriticNeuron`, `BioSparseEventNeuron`, `BioHybridNeuron`, `Full BioMLP (Scalar, 45p)`, `Full BioMLP (4-Channel, 129p)`). | Imported by `activation_zoo_single_neuron.py` |
| `analyze_controlled_sweep.py` | Builds `data/controlled-sweep/analysis_summary.json`, paired FP32/FP64 parity table, full-page 58×58 heatmaps, parity-block/SVD figure, and 4-round comparison figures. | `python -B analyze_controlled_sweep.py` |
| `refresh_native_standalones.py` | Re-runs standalone units under native family initialisers while archiving profile-forced CSVs. | `python -B refresh_native_standalones.py` |
| `make_figure.py` | Regenerates the four-panel geometry figure (`figures/projection-comparison.pdf`), including the optimal single-projection rule on the 4×4 checkerboard. | `python -B make_figure.py` |
| `verify_single_projection_ceilings.py` | Reproduces the single-projection ceilings (5/6 dense XOR; 163/210 checkerboard), the exact angle sweep, the optimal rules' scores on the controlled draws, the best single-sinusoid rule (CuPy), and seed-matched re-fits of the top pairs with their population accuracy (GPU when available). Writes `data/single_projection_ceilings.json`; the re-fit comparison needs the per-seed archives in `data/controlled-sweep/`. | `python -B verify_single_projection_ceilings.py --seeds 12` |
| `verify_envelope_ablation.py` | Round 3 envelope test: re-fits Laplace × Sin, Sech × Sin and Cauchy × Wiggle (12 seeds) in one batched GPU fit, replaces the learned Part 1 by the constant 1, and flattens the envelope at updates 0/200/400/800/1,600 and keeps training, to measure how the learned envelope shapes the final decisions and the training trajectory. Writes one record per pair, envelope setting and seed (216 runs) to `data/envelope_ablation.json`. | `python -B verify_envelope_ablation.py` |
| `verify_multiwave_ranking_init.py` | Round 4 complementary QR-orthogonal multi-wave initialisation comparison across all 8 independent multi-wave banks (3,000 seeds FP32 + 300 seeds FP64, ~4.9 s per 3,000-seed FP32 model / 80.6 s total) against native XOR init, holding budget, LR and minibatch schedule identical. Writes `data/multiwave_ranking_init.json`. | `python -B verify_multiwave_ranking_init.py` |
| `make_link_checklist.py` | Extracts clickable external URLs from `main.pdf` into `verify-links.html`. | `python -B make_link_checklist.py paper/main.pdf` |
| `prepare_data.py` / `prepare_zoo.py` | Prepares historical archive CSVs and frozen fixtures from the author's original record archives, which are not included here (see [Data files](#data-files)). | `python -B prepare_data.py` |

---

### 2. Exploratory, Interactive GUI & Historical Scripts (`exploratory_and_legacy/`)
These are the original research scripts written during the progression from WiggleGPT to the Zoo, Dzhanibekov, Three-Phase, and Ranking studies. **Some exploratory scripts include multilayer MLPs or earlier 53-primitive catalogues** — they are preserved transparently so every step of the discovery trail is inspectable and runnable:

| Folder & Script | Purpose & Differences from Controlled Runner | How to run |
| --- | --- | --- |
| `exploratory_and_legacy/ranking_gui/wiggle_activation_zoo_with_ranking.py` | **Full interactive Tkinter GUI + headless CLI** supporting all 58×58 pairs, standalone families, and `rrf-ltr` on a JSONL corpus (note: includes legacy exploratory 2-layer Bio MLPs alongside single-layer units). | GUI: `python wiggle_activation_zoo_with_ranking.py`<br>CLI: `python wiggle_activation_zoo_with_ranking.py --headless --task dense-xor --device cuda --seeds 300` |
| `exploratory_and_legacy/xor_zoo/wiggle_activation_zoo.py` & `zoo_trials_extract.py` | Original 53×53 four-point XOR Zoo GUI/CLI runner (23 Nov 2026) + trial table extractor. | `python wiggle_activation_zoo.py` |
| `exploratory_and_legacy/bio_inspired/bio_inspired_neurons.py`, `bio_inspired_neurons2.py`, `test_xor_simple.py` | Original bio-inspired oscillating, dendritic, sparse-event, and hybrid neuron prototypes (also published in `Eden-Eldith/WiggleGPT`). | `python bio_inspired_neurons2.py` |
| `exploratory_and_legacy/dzhanibekov/dzhanibekov_xor.py` & `dzhanibekov_xor_decoupled.py` | Original single-wave (`--period-mode physical|normalised`) and decoupled 3-wave Dzhanibekov Jacobi `sn` experiments + exact 4×4 checkerboard witness. | `python dzhanibekov_xor.py --seeds 1000 --steps 7000 --lr 0.015 --fp64`<br>`python dzhanibekov_xor_decoupled.py --task both --seeds 5 --steps 900` |
| `exploratory_and_legacy/three_phase/three_phase_xor_experiment.py` & `three_phase_ablation.py` | Original $120^\circ$ three-phase cancellation experiments & 2-wave/zero-offset ablations, plus `power_grid_three_phase.bib`. | `python three_phase_xor_experiment.py`<br>`python three_phase_ablation.py` |
| `exploratory_and_legacy/activation_experiment_runner/activation_experiment_runner.py` | Early standalone activation benchmark prototype. | `python activation_experiment_runner.py` |
| `exploratory_and_legacy/superseded_mixed_depth/run_four_task_sweep.py` | **Superseded** mixed-depth launcher archived for auditability (left 2-layer MLPs inside the comparison; replaced by `run_controlled_sweep.py`). | Archived for reference only |

---

### 3. Paper Source (`paper/`)
Contains `main.tex`, `references.bib`, and `figures/`.

## Setup

```bash
pip install -r requirements.txt
```

Create a `figures` folder next to the scripts (`mkdir figures`) before running `analyze_controlled_sweep.py` or `make_figure.py`, which save their figures there.

### Data files

| Path | Where it comes from | Used by |
| --- | --- | --- |
| `data/ranking_inputs.npz` (79 KB) | Included in this repository: the frozen four-channel ranking features (TF-IDF cosine, character-3-gram fuzzy match, BM25, Jaccard), labels, query slices and source-document IDs. It contains no corpus text. | The `rrf-ltr` round in `run_controlled_sweep.py` |
| `data/controlled-sweep/` (about 838 MB for the full sweep) | Generated locally by the `run_controlled_sweep.py run` commands in section 1, as one `.csv` and one per-seed `.npz` per cell. It is not a download. | `analyze_controlled_sweep.py`, `refresh_native_standalones.py` and the re-fit comparison in `verify_single_projection_ceilings.py` |
| `data/single_projection_ceilings.json`, `data/envelope_ablation.json` | Written by `verify_single_projection_ceilings.py` and `verify_envelope_ablation.py`. | Reference output; no script reads them |
| `data/source_records.zip`, `data/zoo_source.zip` | The author's archives of the original experiment scripts, logs and run records. They are not included in this repository. | `prepare_data.py` and `prepare_zoo.py` |

### Published results

The Hugging Face dataset holds the results, not the script inputs:

- **`xor_activation_zoo_results.csv` / `.jsonl`:** one table for the whole study (96,089 rows). Filter on its `table` column: `controlled_sweep`, `historical_experiments` (the Dzhanibekov and three-phase runs), `single_projection_ceilings`, `envelope_ablation`, `hardware_probe_and_packing`, or `multiwave_ranking_init`.
- **`controlled_sweep_per_seed.parquet`:** every per-seed outcome of the controlled sweep.

You can read the published results directly from these files without running any script. The analysis scripts use the per-cell layout in `data/controlled-sweep/`, so they need a locally generated sweep.
