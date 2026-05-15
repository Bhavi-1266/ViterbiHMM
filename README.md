# ViterbiHMM

This repository contains the Hidden Markov Model (HMM) and Viterbi algorithm assignment for splice-site style state decoding.

## Problem setup

The model uses 5 hidden states:

- `s` : start
- `E` : exon
- `5` : 5' splice site
- `I` : intron
- `e` : end

Observed sequence used in this assignment:

- `CTTCATGTGAAAGCAGACGTAAGTCA`

The implementation works in log-probability space to avoid numerical underflow.

## Repository contents

- `hmm_viterbi_assignment.py` : main implementation and execution script.
- `OUTPUT_run.txt` : saved output from a run (manual-path checks, Viterbi matrices, final best path).

## Dependency

This script requires:

- Python 3.9+
- `numpy`

Install dependency:

```bash
pip install numpy
```

## Run

From this repository root:

```bash
python hmm_viterbi_assignment.py
```

## What the script outputs

1. Log-probabilities for manually defined candidate paths (`k1` to `k6`, `only_E`).
2. Full Viterbi value matrix (log values).
3. Viterbi traceback matrix.
4. Best final log-probability (including terminal transition to `e`).
5. Most likely decoded state path.
6. A saved text report: `OUTPUT_run.txt`.

## Expected result pattern

For the provided sequence and parameters, the best decoded path is expected to follow an exon stretch, then one splice-site state, then intron states.

## Submission checklist

- Include source code: `hmm_viterbi_assignment.py`
- Include output file: `OUTPUT_run.txt`
- Include this README with run instructions and interpretation notes.
