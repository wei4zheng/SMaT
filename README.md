# SMaT: state and matching trees for graph fraud detection

Code for the paper "Two-View Boosted Trees with Neighbour-Matching Features
for Graph Fraud Detection". The code calls the method T2. In the paper, T2 with
label use B (below) is SMaT and T2 with label use A is SMaT-T. The paper's
Protocol A is the custom split and its Protocol B is the GADBench split. These
two protocols are unrelated to the label uses A and B.

T2 combines two LightGBM classifiers. Both see the node's own attributes.
The state view (p3) adds log degree and one-, two- and three-hop means per relation.
The matching view (xEN) compares individual neighbors per attribute and relation.
It uses the minimum absolute standardized distance, the fraction at distance
at most 1e-6 and the fraction at distance at most 0.1. The optional xAEN
view adds mean absolute distance. Neural networks enter the comparisons only.

Each view uses five repetitions of five folds. A training receiver takes its
neighbor statistics from the first-stage model that excluded its fold.
The statistics are mean, standard deviation and maximum clipped logit, and
mean probability with retained labels substituted as signed logits of magnitude
eight where allowed. At inference the code averages predictions over fold-specific
evidence. A fits on training labels and uses validation for stopping and mixing.
B pools both sets, uses an internal validation split for first-stage fits and
uses out-of-fold second-stage predictions for mixing. The second-stage held-out
fold also controls early stopping. Both protocols search simplex weights in
steps of 0.1 using average precision. Ties follow enumeration order.

## Environment and storage

Run the commands from the checkout root with Python 3.14.6 and the versions
in `requirements.txt`. The recorded PyTorch build uses CUDA 12.8. Neural
comparisons require a CUDA GPU. DPF-GFD uses CPU PyTorch. The tree-only path
does not import PyTorch. Keep Python assertions enabled. No package installation
of this checkout is necessary.

Set `GRAPH_DATA` to an external dataset directory and `GRAPH_OUTPUT` to a
separate writable directory. Optional `REVIEW_DATA` overrides the root for
Amazon and YelpChi. Defaults are `data`, `outputs` and the graph data root.
Use a fresh output directory for each code or data revision. Runs skip existing
prediction files. Neither raw data nor generated artifacts are distributed.

## Source files

Obtain and unpack the files from the authors. For each dataset and benchmark,
see the original authors' instructions for licensing and redistribution.
Paths below are relative to the appropriate data root.

| Source | Files to provide |
| --- | --- |
| [CARE-GNN data](https://github.com/YingtongDou/CARE-GNN/tree/master/data) | `amazon/Amazon.mat`, `yelpchi/YelpChi.mat` |
| [Heterophilous graphs](https://github.com/yandex-research/heterophilous-graphs/tree/main/data) | `tolokers/tolokers.npz`, `questions/questions.npz` |
| [T-Finance and T-Social](https://github.com/squareRoot3/Rethinking-Anomaly-Detection#how-to-run) | `tfinance/raw/tfinance`, `tsocial/raw/tsocial` |
| [Elliptic Bitcoin](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | Under `elliptic/raw/elliptic_bitcoin_dataset/` place the three CSV files with prefix `elliptic_txs_` and suffixes `features.csv`, `classes.csv`, `edgelist.csv`. |
| [GADBench](https://github.com/squareRoot3/GADBench) | Under `gadbench/raw/datasets/` place the original binaries named `amazon`, `yelp`, `tolokers`, `questions`, `tfinance`, `tsocial`, and for Table 7 also `reddit` and `weibo`. |

```sh
python scripts/prepare_data.py amazon yelpchi tolokers questions tfinance tsocial elliptic
python scripts/gadbench_masks.py amazon yelp tolokers questions tfinance tsocial elliptic
python -m unittest discover -s tests -v
python scripts/run.py check
```

Preparation validates MAT and NPZ inputs and converts the two T graphs and
the Bitcoin CSVs in their own data folders. Binary readers require the original
serialized layouts. Do not reserialize the files. Mask extraction checks label
alignment, sampled attributes, disjointness and coverage. It writes local
archives under the output directory. The Elliptic benchmark uses time windows
through 25, 26–34 and from 35 and all 166 attributes. The custom protocol uses
windows through 29, 30–34 and from 35 and attributes 2–22 and 95–130.
The benchmark label for T-Finance node 27028 differs from the source graph.
The explicit flag below selects the benchmark label for official runs only.

## Reproducing the tables

`run` saves logits, row indices and elapsed seconds. Only `report` evaluates
held-out predictions. It prints JSON and requires all applicable components
for the selected rows. For an individual component use `--part t2`, `gpu`,
`rivals`, `old` or `ablate`. Use the same selection for fitting and reporting.
For example, to reproduce just the custom Tolokers tree logits, run

```sh
python scripts/run.py run --only tolokers --rates 0.1 --seeds 40 --part t2 --jobs 3
```

### Full and limited label tables, comparisons and ablations

```sh
python scripts/run.py run --only yelpchi amazon elliptic tfinance tolokers questions tsocial --part all --jobs 4
python scripts/run.py report --only yelpchi amazon elliptic tfinance tolokers questions tsocial > custom.json
```

Keep `--jobs` fixed when checking exact numbers. Per-node predictions of
LightGBM, XGBoost and DPF-GFD can change with the thread count, because the
histogram sums are rounded in a different order. LightGBM also chooses between a
column-wise and a row-wise histogram by a short timing test. The recorded `rivals`
and `old` runs on the six smaller graphs used `--jobs 4`.

Second runs with the same seed (40, all labels, `--jobs 8`) gave these test AUPRC
values, recorded run first:

| Model | Graph | Recorded | Second run |
| --- | --- | --- | --- |
| T2 | YelpChi | 0.9685 | 0.9685 |
| T2 | Elliptic | 0.7025 | 0.7027 |
| XGB-Graph | YelpChi | 0.9020 | 0.9001 |
| XGB-Graph | Elliptic | 0.6283 | 0.6295 |
| XGB-Graph | Questions | 0.2547 | 0.2597 |
| XGB-Graph-B | Elliptic | 0.6521 | 0.6523 |
| XGB-Graph-B | Questions | 0.2735 | 0.2765 |
| GraphSAGE | Elliptic | 0.3393 | 0.3401 |
| BWGNN | YelpChi | 0.6763 | 0.6710 |
| BWGNN | Elliptic | 0.3619 | 0.3887 |
| BWGNN | Questions | 0.2232 | 0.2145, 0.2205 |

On Tolokers, Amazon, T-Finance and Questions, the T2 predictions were identical
bit for bit. GPU training is not bit-exact, and BWGNN varies most.

Use seeds 40–44. The custom split is class-stratified 60/20/20 except for
Elliptic. Amazon excludes the first 3305 nodes from splitting. Train and
validation subsets are sampled separately at the same rate. Read each
dataset and rate key in the JSON using the following mapping.

| Table | Selection and fields |
| --- | --- |
| Full labels | Rate 1.0 on all seven graphs. Use `mean` and paired seed `wins`. T2 denotes protocol B. |
| Limited labels | Rate 0.1 except T-Social, also 0.01 for YelpChi, Elliptic and T-Finance, and 0.001 for T-Social. Use the same fields. |
| Comparisons | `lgb`, `xgb`, `Bxgb`, `sage`, `bwgnn`, `dpf`, `pref` denote LightGBM, XGB-Graph A/B, GraphSAGE, BWGNN, DPF-GFD and the PREF-style implementation. M mixes p3-A, GraphSAGE and xEN-A. W drops xEN-A. |
| Ablations | a1/a2 are B single views. a3 removes EF, a4 uses ordinary out-of-fold scores, a5 concatenates views. a6/a7/a8 omit E/N0/N1 respectively. a9 compares against relation means, a10 uses pooled context, a11 removes selected YelpChi attributes from the first relation's matching block. |
| Validation budget, weights and time | For limited labels, compare T2-A with `T2-A_old`, M with `M_old` and xgb with `xgb_old`. The old protocol retains all validation labels. Read `records` for per-seed AP, weights, label counts and seconds per component group. |

T-Social omits BWGNN, DPF-GFD, a3–a11 and full-label XGB-Graph-B.
Its full-label PREF-style run has a two-hour limit and records resource skips.
Use a machine with sufficient memory for large graphs. Missing methods are
excluded from paired means. The remaining graph-specific ablations run at
limited rates, with a11 also run at the full YelpChi rate.

### GADBench full and semi-supervised tables

```sh
python scripts/run.py run --setting full --only amazon yelp tfinance tolokers questions tsocial elliptic --part all --accept-official-tfinance --jobs 4
python scripts/run.py report --setting full --only amazon yelp tfinance tolokers questions tsocial elliptic --accept-official-tfinance > full.json
python scripts/run.py run --setting semi --only amazon yelp tfinance tolokers questions tsocial --part all --accept-official-tfinance --jobs 4
python scripts/run.py report --setting semi --only amazon yelp tfinance tolokers questions tsocial --accept-official-tfinance > semi.json
```

Use trials 0–4 for full and 0–9 for semi (0–4 on T-Social), with seed
50 plus the trial index. Semi uses mask columns starting at 10, with 100
training and 100 validation nodes. Use `--trials 0` to select the first trial.
Read `mean`, population `std`, paired `comparisons` and per-trial `records`.
Use the original GADBench paper for published reference columns. These are
external values. A and B use validation labels differently, and test nodes
can overlap across protocols.

### Comparison with published results (Table 7)

Table 7 uses all ten released full splits of five GADBench graphs and of
Reddit and Weibo. Reddit and Weibo are read directly from the GADBench files.
Clone [FraudGNAM](https://github.com/suanlab/FraudGNAM) and pass its `results`
folder, which holds the released per-run results.

```sh
python scripts/gadbench_masks.py reddit weibo
python scripts/run.py run --setting full --only yelp amazon tfinance tolokers questions reddit weibo --trials 0 1 2 3 4 5 6 7 8 9 --part all --accept-official-tfinance --jobs 4
python scripts/published.py --fraudgnam FraudGNAM/results --accept-official-tfinance > published.json
```

Trials 0–4 of the five GADBench graphs are the runs of the full table above
and are skipped if present. `published.py` pairs trial k with run k of
FraudGNAM, which uses the same split, and applies a two-sided Wilcoxon
signed-rank test to AUPRC, AUROC and Recall@K. On YelpChi and Amazon the ten
released full splits are identical, so the test there reflects only the seeds.
The other published networks in Table 7 are taken from Tables 3 and 10 of the
FraudGNAM paper.
