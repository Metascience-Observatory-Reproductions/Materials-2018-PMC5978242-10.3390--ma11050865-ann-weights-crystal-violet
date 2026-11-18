# Reproducing data in "Removal of Crystal Violet by Using Reduced-Graphene-Oxide-Supported Bimetallic Fe/Ni Nanoparticles (rGO/Fe/Ni): Application of Artificial Intelligence Modeling for the Optimization Process" with a random number generator

**Summary**
- All 10 values in the `wj` (hidden-to-output weight) column of **Table 6** are reproduced to the printed 4 significant digits by `-1 + 2*rand` from MATLAB's default generator (Mersenne Twister, seed 5489), draws 3129-3138.
- The paper presents Table 6 as "The weights and biases of BP-ANN" and uses it to compute the variable importances in Table 7. It does not say the values are random or initial.
- The other columns have the structure of an untrained Nguyen-Widrow initialisation (`bi` is a scaled `linspace(-1, 1, 10)` and every row of `wi` has the same length), which is what a network has before training.
- Table 7 cannot be computed from Table 6 with the Garson equation the paper cites (differences up to 20.6 percentage points), and the text says 3 hidden neurons while Table 6 lists 10.

## Paper

Ruan W., Hu J., Qi J., Hou Y., Cao R., Wei X. "Removal of Crystal Violet by Using Reduced-Graphene-Oxide-Supported Bimetallic Fe/Ni Nanoparticles (rGO/Fe/Ni): Application of Artificial Intelligence Modeling for the Optimization Process." *Materials* 2018; 11(5): 865.
[doi:10.3390/ma11050865](https://doi.org/10.3390/ma11050865) · [Europe PMC](https://europepmc.org/article/PMC/PMC5978242).

## Table

**Table 6** has 10 rows (neurons) and the columns `wi` (four input variables), `bi`, `wj` and `bj`; `table6.csv` is the full transcription. The caption reads: "The weights and biases of BP-ANN in input–hidden layers (wi and bi) and hidden–output layer (wj and bj)."

The Methods (section 2.6.2) describe "a three-layer feed-forward perceptron ANNs with a back-propagation (BP) algorithm". Section 3.4 says: "The influence for each input variable on the output variable was calculated by the Garson equation using the weight and bias (Table 6)." Table 7 then gives each input variable's "Relative Significance (%)". The article has no data availability statement and no passage saying the weights are random or initial values. The only random-start statements (section 2.6.3) concern the GA and PSO populations: "The optimization of GA begins with random solutions called population strings or chromosomes."

## Finding

```matlab
rng('default');            % Mersenne Twister, seed 5489
rand(3129, 1);             % draws consumed earlier by an unknown program
wj = -1 + 2*rand(1, 10);   % same as rands(1, 10); Table 6, column wj, neurons 1-10
```

- `wj` is uniform on [-1, 1). All 10 cells equal the generated value rounded to 4 significant digits (for example neuron 8: generated 0.032865, printed 0.03286).
- Draws 0-3128 are not reproduced by anything here. The draws just before and after the block are listed in `checks.py`.
- `bj` (0.2743, printed once) is not a draw from the neighbouring positions (see *Not explained*).
- The paper does not say the weights were simulated or randomly initialised.

`python replay.py` prints:

    10 of 10 wj values reproduced (seed 5489, -1 + 2*rand, draws 3129-3138).

`octave --no-gui --quiet replay.m` prints `10 of 10 wj values reproduced in MATLAB/Octave.`

## Published vs generated values

<table>
<tr><th>Neuron</th><th>wj published</th><th>wj generated (4 significant digits)</th><th>generated, exact</th></tr>
<tr><td>1</td><td>-0.9964</td><td>-0.9964</td><td>-0.996401</td></tr>
<tr><td>2</td><td>0.4235</td><td>0.4235</td><td>0.423528</td></tr>
<tr><td>3</td><td>0.7355</td><td>0.7355</td><td>0.735454</td></tr>
<tr><td>4</td><td>-0.7634</td><td>-0.7634</td><td>-0.763384</td></tr>
<tr><td>5</td><td>-0.9220</td><td>-0.922</td><td>-0.921954</td></tr>
<tr><td>6</td><td>0.1964</td><td>0.1964</td><td>0.196389</td></tr>
<tr><td>7</td><td>0.2086</td><td>0.2086</td><td>0.208627</td></tr>
<tr><td>8</td><td>0.03286</td><td>0.03286</td><td>0.032865</td></tr>
<tr><td>9</td><td>-0.9850</td><td>-0.985</td><td>-0.984985</td></tr>
<tr><td>10</td><td>0.3779</td><td>0.3779</td><td>0.377867</td></tr>
</table>

`compare.csv` has the exact generated values and the differences.

## Supporting observations (`python checks.py`)

1. **Table 6 has the structure of a Nguyen-Widrow initial layer.**
   - Every row of `wi` has Euclidean length 2.4896 (computed 2.48956-2.48963), which equals 2 × 0.7 × 10^(1/4) = 2.48959, the scale of that initialisation for 10 neurons and 4 inputs.
   - `|bi|` equals that scale times |linspace(-1, 1, 10)| in order (1, 7/9, 5/9, 3/9, 1/9, 1/9, ...), to within the printed precision (largest difference 4.9e-05).
   - The sign of `bi` agrees with the sign of the "Initial pH" weight in 9 of 10 rows (neuron 10 differs).
   - These are properties of a freshly initialised layer. Weights changed by back-propagation would not be expected to keep them. The check does not show that the network was never trained.
2. **Table 7 is not the Garson result of Table 6.**
   - Garson on all 10 neurons gives 27.11% (initial dye concentration), 24.00% (initial pH), 28.10% (contact time), 20.78% (temperature). Table 7 prints 20.23, 35.95, 7.54, 36.27; the largest difference is 20.56 points.
   - Over all 1,023 subsets of neurons the closest match still differs by 9.99 points. The first 3 neurons give 16.20, 12.11, 42.78, 28.92.
3. **Text, Table 6 and Table 7 disagree.** Section 3.4 says "the ANN architecture with 3 neurons in the hidden layer appeared to be the optimal topology for training", but Table 6 has 10 neurons. The same section lists the importances as "36.27% followed by 20.23% of initial concentration, 35.95% of initial pH, and 7.54% of contact time", which is not in descending order. Table 7's "Order" column ranks pH second and concentration third. The four percentages sum to 99.99.

## Not explained

- **Draws 0-3128.** Nothing in the paper accounts for them.
- **`wi` values.** No window of 40 consecutive uniform draws in the first 300,000 draws of the seed-5489 stream gives the `wi` rows when normalised (best component deviation 0.91, a match needs below 1e-3). `rngdetect screen` on the five `wi` and `bi` columns (`screen/`, ordered, sorted and trend matching) found no match. `wi` may have come from a different random call (for example normal draws or another seed), or from the initialisation routine's own draws.
- **`bj`.** The value 0.2743 is not found at the stream positions around the `wj` block. Among the first 300,000 draws, 19 fall within 5e-5 of it, about the 15 expected by chance.
- **Why a trained-network table contains initial-looking values.** Possible explanations include an untrained network exported by mistake, a retained initial state, or a different network than the one in the text.

## Open checks

- Earlier versions by the same authors (dissertations, preprints) have not been searched for the same table.
- Figures 16-18 (regression plot, MSE against the number of neurons) have not been compared with Table 5 or Table 6.
- The paper does not name the software or training function used for the BP-ANN (MATLAB 2015a is named only for GA), so which initialisation routine produced the table is inferred from the numbers, not stated.
- Table 5's predictions (R² = 0.9998 in section 3.4) were not recomputed from Table 6.

## Technical notes

- MATLAB's default stream is NumPy's `RandomState(5489)`; `rand` doubles are bit-identical to `random_sample()`. Positions are 0-based draws of that stream (two 32-bit words each).
- `replay.py` draws 3139 values and uses `stream[3129:3139]`. No `rngdetect` code is used.
- The check against the printed cell is `float(f"{g:.4g}") == published`, since the paper prints 4 significant digits (0.03286 has 5 decimals).

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 6, column 'wj' | `np.random.seed(5489)`, then `-1 + 2 * np.random.random_sample(3139)` | `rng('default')`, then `-1 + 2 * rand(3139, 1)` | 3129–3138 | 10 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `table6.csv` | Table 6 as published, transcribed with the paper's column names |
| `replay.py` | regenerates `wj` with NumPy only, writes `compare.csv`, exits non-zero on any mismatch |
| `replay.m`, `mt19937_seed5489_state.txt` | the same in MATLAB or GNU Octave |
| `checks.py` | structure of Table 6, Garson recomputation, stream searches |
| `compare.csv` | published, generated and difference for every `wj` value |
| `screen/` | input and output of `rngdetect screen` on the `wi` and `bi` columns |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research was funded by the National Natural Science Foundation of China under Grants No. 21667012 and 21367009, and the National 111 Project of China under Grant No. D17016."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
