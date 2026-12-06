![tests](https://github.com/IgorPtak/cascml/actions/workflows/tests.yml/badge.svg)

# cascml

Training Ξ/Ω classifiers for `cascademlselection` in O2Physics. Input: the `O2camlcandidates` table from `cascadeMLSelectionTreeCreator` (MC AO2D).

## Setup

```bash
uv sync
```

## Data

AO2D files are not in the repository. By default the config looks for them in `../data/` (next to the repository); pass another location with `--input`.

## Building samples

```bash
uv run cascml prepare -c configs/cascade_analysis.yml [--input FILE.root ...] [--data-input FILE.root ...] [--output DIR]
```

Output goes to `output/<case>/<species>/`: a `manifest.json` and one Parquet file per pT bin (12 features with O2 names and order, configured `meta_columns` such as invariant masses and centrality for physics checks, `pt`, `charge`, `label`, `is_test`, `fold`, `cand_id`, `source`).

`fold` is -1 for the test set and 0…K-1 for stratified folds of the training part. `bkg_fraction` downsamples only the background of the training part; the test background is kept whole, so test metrics see the true signal-to-background ratio. Use the folds (e.g. `fold == 0`) for validation, tuning and choosing thresholds; use the test set only for the final measurement.

`cand_id` identifies a candidate (its entry number over all input trees); join model scores to the sample on `cand_id`, never on row order.

### Background from real-data sidebands

With `classes: [{name: bkg, source: data_sidebands}, {name: signal, source: mc}]` (e.g. `configs/xi_pbpb_databkg.yml`) the signal comes from the MC files (`input.files`) and the background from real-data files (`input.data_files`, override with `--data-input`): every candidate of the species mass window with `dm_min < |mass - pdg_mass| < dm_max`, as set by `species.<species>.sidebands` (`mass_column` is a meta column). MC background is not used. `source` is 0 for MC and 1 for real data; real-data candidates get `cand_id = 2**48 + entry number` (`DATA_ID_OFFSET`), so they never share a `cand_id` with MC. Their test membership is the same `cand_id` hash as for MC background. The manifest records `bkg_source` and `data_input_files`; `sample_hash` covers both input lists.

```python
from cascml.data import read_manifest, read_sample

m = read_manifest("output/xi_test_hyperloop/xi")
for entry in m["bins"]:
    df, meta = read_sample(entry["file"], m["sample_hash"])
    train, val, test = df[df.fold > 0], df[df.fold == 0], df[df.fold == -1]
```

## Training

```bash
uv run cascml train -c configs/cascade_analysis.yml --model MODEL [-p configs/model_params.yml] [--output DIR]
```

Trains one XGBoost classifier per pT bin on `float32` feature matrices (`fold > 0` for training, `fold == 0` for early stopping, `scale_pos_weight: auto` resolved per bin). Writes trimmed `model.ubj` per bin, `scores.parquet`, and `train_meta.json` under `output/<case>/<species>/models/<model>/`.

Hyperparameters come from, in this order: the `-p` file; the file named by the optional `model_params` key of the analysis config (relative to the config, e.g. `model_params: model_params_xi_pbpb.yml`); `model_params.yml` next to the config. In that file, `default` is overridden by `per_species.<species>`. The `model_params` key is not part of `sample_hash`, so changing it does not require `cascml prepare` again. The file used is recorded as `params_file` in `train_meta.json`.

## Validation

```bash
uv run cascml validate -c configs/cascade_analysis.yml --model MODEL [--output DIR]
```

Model-independent evaluation from `scores.parquet` joined on `cand_id`: ROC AUC (DeLong CI by default, or bootstrap via `validation.auc_ci`), PR-AUC, working-point efficiencies and background rejection (thresholds from `fold == 0`, evaluated on `fold == -1`, overall and by charge), KS train vs test, and sentinel counts. Writes `metrics.json` and `plots/`.

## Exporting to ONNX

```bash
uv run cascml export -c configs/cascade_analysis.yml --model MODEL [--opset 15] [--output DIR]
```

Exports each pT bin to ONNX for `cascademlselection`, checks the tensor contract (`input` float `[None, 12]` → last output float `[None, 2]`), and verifies parity against `scores.parquet` (`max |diff| <= 1e-5` on test candidates and all sentinel candidates). Writes `<species>_pt_<lo>_<hi>.onnx` and `export_meta.json` under `models/<model>/<onnx_dir_name>/`.

## Applying a model to other data

```bash
uv run cascml apply -c configs/xi_pbpb.yml --model MODEL --input DATA.root [...] [--name NAME] [--output DIR]
```

Scores candidates of other `O2camlcandidates` files, e.g. real data from the tree creator with `processRealData`, with the exported ONNX files (the same files O2 would run; run `cascml export` first). Candidates of the species mass window inside the model pT bins get features computed as in `prepare`, then `score`. MC flag columns are not needed. Writes `output/<case>/<species>/models/<model>/applied/<NAME>.parquet` (features, meta columns, `pt`, `charge`, `pt_bin`, `cand_id`, `score`; default name: first input file name). `cand_id` is `2**48 +` the entry number over these input files, the rule `prepare` uses for real data.

If the input files are exactly the `data_input_files` of the sample (background from their sidebands), two more columns are written and the metadata has `training_overlap: true`: `in_training` (the candidate is in the training part of the sample, folds >= 0) and `test_part` (the `cand_id` hash puts it in the test part; computed for every candidate, at every mass). For a mass fit or significance on these files use only `test_part` candidates and scale counts by `1 / test_size`: dropping only `in_training` candidates would empty the sidebands but not the peak. Input files that share only some files with the training data are rejected; files not used in training need no marking.

## Significance on real data

```bash
uv run cascml significance -c configs/xi_pbpb_databkg.yml --model MODEL --name NAME [--output DIR]
```

Expected significance S/√(S+B) as a function of the score threshold, as `do_significance` in MachineLearningHEP, on real data scored by `cascml apply --name NAME`. Needs `species.<species>.sidebands` in the config. Per pT bin:

- peak window: `pdg_mass` ± 3σ, σ from a Gaussian fit to the MC signal mass (test set);
- B(t): a pol1 in mass fitted (binned Poisson likelihood, 1 MeV bins) to the real-data sidebands passing t, integrated over the window;
- S(t) = N_ref × ε(t) / ε(t_ref): ε from the MC test signal; N_ref = data in the window − B at the reference cut t_ref keeping 99% of the MC signal (MLHEP takes the yield from FONLL instead);
- thresholds scanned at MC signal efficiencies 0.50–0.995; the best is the maximum of the expected significance (`at_grid_edge` flags a maximum at the end of the scan). The measured significance, (window − B)/√window, is shown as a check.

If the applied file is also the source of the training background (`training_overlap`), only its `test_part` candidates are used and counts are scaled by 1 / `test_size`. Writes `models/<model>/applied/<NAME>_significance.json` (`best`, `curve`, `settings`), `<NAME>_significance.png` and `<NAME>_mass.png` (data mass at the reference and the best cut with the sideband fit). The JSON also records `onnx_sha256` of the ONNX files that produced the scores.

## Thresholds for the analysis

```bash
uv run cascml thresholds -c configs/xi_pbpb_databkg.yml --model MODEL --name NAME [--output DIR]
```

`cascademlselection` only computes the scores, so the analysis needs the score cuts from a separate file. Writes `models/<model>/<onnx_dir_name>/thresholds.json` next to the ONNX files: per pT bin the threshold at the maximum expected significance of `cascml significance --name NAME`, with the ONNX file name and SHA-256, the MC signal efficiency, expected S, B and S/√(S+B), `at_grid_edge`; plus flat `pt_bins` and `thresholds` lists. Rule: keep a candidate of bin `[pt_lo, pt_hi)` if `score >= threshold`. Each threshold is a score of an MC candidate, so it is an exact `float32` value. Refused when the ONNX files changed after `cascml export` or when the significance was computed from scores of other ONNX files (run `apply` and `significance` again).

## Tests

```bash
uv run pytest
```

Tests that need the Hyperloop file are skipped when it is missing; set its path with `CASCML_TEST_FILE`.
