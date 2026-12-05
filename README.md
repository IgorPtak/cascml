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
uv run cascml prepare -c configs/cascade_analysis.yml [--input FILE.root ...] [--output DIR]
```

Output goes to `output/<case>/<species>/`: a `manifest.json` and one Parquet file per pT bin (12 features with O2 names and order, configured `meta_columns` such as invariant masses and centrality for physics checks, `pt`, `charge`, `label`, `is_test`, `fold`, `cand_id`).

`fold` is -1 for the test set and 0…K-1 for stratified folds of the training part. `bkg_fraction` downsamples only the background of the training part; the test background is kept whole, so test metrics see the true signal-to-background ratio. Use the folds (e.g. `fold == 0`) for validation, tuning and choosing thresholds; use the test set only for the final measurement.

`cand_id` identifies a candidate (its entry number over all input trees); join model scores to the sample on `cand_id`, never on row order.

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

Scores candidates of other `O2camlcandidates` files, e.g. real data from the tree creator with `processRealData`, with the exported ONNX files (the same files O2 would run; run `cascml export` first). Candidates of the species mass window inside the model pT bins get features computed as in `prepare`, then `score`. MC flag columns are not needed. Writes `output/<case>/<species>/models/<model>/applied/<NAME>.parquet` (features, meta columns, `pt`, `charge`, `pt_bin`, `cand_id`, `score`; default name: first input file name). `cand_id` numbers the candidates of these input files and is unrelated to the sample `cand_id`.

## Tests

```bash
uv run pytest
```

Tests that need the Hyperloop file are skipped when it is missing; set its path with `CASCML_TEST_FILE`.
