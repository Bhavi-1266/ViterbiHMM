"""
HMM + Viterbi assignment (gene splice-site model).
Standalone port of CBB `Assignment_HMM_and_Viterbi.ipynb` — code lives under bhavy/vertibihmm only.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

states = {"s": 0, "E": 1, "5": 2, "I": 3, "e": 4}
id2state = {0: "s", 1: "E", 2: "5", 3: "I", 4: "e"}

state_transition_prob = np.array(
    [
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.9, 0.1],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

emission_nuc_codes = {"A": 0, "C": 1, "G": 2, "T": 3}

emission_probs = np.array(
    [
        [0.00, 0.00, 0.00, 0.00],
        [0.25, 0.25, 0.25, 0.25],
        [0.05, 0.00, 0.95, 0.00],
        [0.40, 0.10, 0.10, 0.40],
        [0.00, 0.00, 0.00, 0.00],
    ]
)

query_sequence = "CTTCATGTGAAAGCAGACGTAAGTCA"


def get_log_prob_for_state_path(state_path: str, seq: str) -> float:
    """Log-probability for a fixed state path (assignment notebook convention)."""
    res = math.log(0.25)
    for i in range(1, len(state_path)):
        tr = state_transition_prob[states[state_path[i - 1]], states[state_path[i]]]
        em = emission_probs[states[state_path[i]], emission_nuc_codes[seq[i]]]
        res += math.log(tr * em)
    return res


def calculate_prob_for_a_node(
    viterbi_value_matrix: np.ndarray,
    viterbi_trace_matrix: np.ndarray,
    row: int,
    col: int,
    query_sequence: str,
    state_transition_prob: np.ndarray,
    emission_probs: np.ndarray,
    emission_nuc_codes: dict[str, int],
    n_states: int,
) -> tuple[float, int]:
    """Return (best_log_prob, best_previous_state_index) for cell (row, col)."""
    nuc_idx = emission_nuc_codes[query_sequence[col]]
    e = emission_probs[row, nuc_idx]
    log_em = math.log(e) if e > 0 else float("-inf")

    if col == 0:
        t = state_transition_prob[0, row]
        log_t = math.log(t) if t > 0 else float("-inf")
        val = log_t + log_em
        return val, 0

    best = float("-inf")
    best_prev = 0
    for prev in range(n_states):
        t = state_transition_prob[prev, row]
        if t <= 0:
            continue
        prev_v = viterbi_value_matrix[prev, col - 1]
        if prev_v == float("-inf"):
            continue
        cand = prev_v + math.log(t) + log_em
        if cand > best:
            best = cand
            best_prev = prev
    return best, best_prev


def run_viterbi_fill(
    query_sequence: str,
) -> tuple[np.ndarray, np.ndarray]:
    n_states = len(states)
    L = len(query_sequence)
    viterbi_value_matrix = np.full((n_states, L), float("-inf"))
    viterbi_trace_matrix = np.zeros((n_states, L), dtype=int)

    for col in range(L):
        for row in range(n_states):
            val, tr = calculate_prob_for_a_node(
                viterbi_value_matrix,
                viterbi_trace_matrix,
                row,
                col,
                query_sequence,
                state_transition_prob,
                emission_probs,
                emission_nuc_codes,
                n_states,
            )
            viterbi_value_matrix[row, col] = val
            viterbi_trace_matrix[row, col] = tr
    return viterbi_value_matrix, viterbi_trace_matrix


def trace_viterbi_path(
    viterbi_value_matrix: np.ndarray,
    viterbi_trace_matrix: np.ndarray,
    state_transition_prob: np.ndarray,
) -> tuple[list[int], float]:
    """Most likely state indices (one per position); score includes final transition into `e`."""
    n_states, L = viterbi_value_matrix.shape
    last_col = L - 1
    end_scores = np.full(n_states, float("-inf"))
    for k in range(n_states):
        te = state_transition_prob[k, states["e"]]
        if te > 0 and viterbi_value_matrix[k, last_col] > float("-inf"):
            end_scores[k] = viterbi_value_matrix[k, last_col] + math.log(te)
    best_last = int(np.argmax(end_scores))

    path_indices = [0] * L
    j = best_last
    for t in range(L - 1, -1, -1):
        path_indices[t] = j
        if t > 0:
            j = int(viterbi_trace_matrix[j, t])
    return path_indices, float(end_scores[best_last])


def main() -> None:
    out_lines: list[str] = []
    seq = query_sequence

    def log(msg: str = "") -> None:
        print(msg)
        out_lines.append(msg)

    log("Query sequence:")
    log(seq)
    log(f"Length: {len(seq)}")
    log()

    manual_paths = [
        ("k1", "EEEEEE5IIIIIIIIIIIIIIIIIII"),
        ("k2", "EEEEEEEE5IIIIIIIIIIIIIIIII"),
        ("k3", "EEEEEEEEEEEE5IIIIIIIIIIIII"),
        ("k4", "EEEEEEEEEEEEEEE5IIIIIIIIII"),
        ("k5", "EEEEEEEEEEEEEEEEEE5IIIIIII"),
        ("k6", "EEEEEEEEEEEEEEEEEEEEEE5III"),
        ("only_E", "EEEEEEEEEEEEEEEEEEEEEEEEEE"),
    ]
    log("Manual path log-probs (+ log(0.1) splice penalty where used in notebook):")
    for name, path in manual_paths:
        lp = get_log_prob_for_state_path(path, seq) + math.log(0.1)
        log(f"  {name}: {lp}")
    log()

    vm, tm = run_viterbi_fill(seq)
    log("viterbi_value_matrix (log, rounded):")
    log(str(np.round(vm, 3)))
    log()
    log("viterbi_trace_matrix:")
    log(str(tm))
    log()

    best_path_idx, best_log_prob = trace_viterbi_path(vm, tm, state_transition_prob)
    best_path_symbols = "".join(id2state[i] for i in best_path_idx)
    log("Best log-probability (with terminal transition to e):")
    log(str(best_log_prob))
    log("Viterbi state path:")
    log(best_path_symbols)

    HERE = Path(__file__).resolve().parent
    (HERE / "OUTPUT_run.txt").write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\nWrote: {HERE / 'OUTPUT_run.txt'}")


if __name__ == "__main__":
    main()


"""
OutPut
Query sequence:
CTTCATGTGAAAGCAGACGTAAGTCA
Length: 26

Manual path log-probs (+ log(0.1) splice penalty where used in notebook):
  k1: -43.89740030179307
  k2: -43.45111319916465
  k3: -43.944833355027704
  k4: -42.58225552052512
  k5: -41.21967768602254
  k6: -41.713397841885595
  only_E: -40.98025137355685

viterbi_value_matrix (log, rounded):
[[   -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf
     -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf
     -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf]
 [ -1.386  -2.878  -4.37   -5.861  -7.353  -8.845 -10.336 -11.828 -13.32
  -14.811 -16.303 -17.794 -19.286 -20.778 -22.269 -23.761 -25.253 -26.744
  -28.236 -29.728 -31.219 -32.711 -34.203 -35.694 -37.186 -38.678]
 [   -inf    -inf    -inf    -inf -11.16     -inf -11.198    -inf -14.182
  -18.618 -20.11  -21.601 -20.148    -inf -26.076 -24.623 -29.059    -inf
  -29.098    -inf -35.026 -36.518 -35.065    -inf    -inf -42.484]
 [   -inf    -inf    -inf    -inf    -inf -12.076 -14.484 -12.115 -14.523
  -15.098 -16.12  -17.141 -19.549 -21.957 -22.979 -25.387 -25.54  -27.948
  -30.356 -30.015 -31.036 -32.058 -34.466 -35.487 -37.895 -38.917]
 [   -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf
     -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf
     -inf    -inf    -inf    -inf    -inf    -inf    -inf    -inf]]

viterbi_trace_matrix:
[[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
 [0 0 0 0 1 0 1 0 1 1 1 1 1 0 1 1 1 0 1 0 1 1 1 0 0 1]
 [0 0 0 0 0 2 3 2 3 2 3 3 3 3 3 3 2 3 3 2 3 3 3 3 3 3]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]]

Best log-probability (with terminal transition to e):
-41.21967768602254
Viterbi state path:
EEEEEEEEEEEEEEEEEE5IIIIIII

Wrote: /Users/mahakkhushiramani/Documents/beeAssigment/bhavy/vertibihmm/OUTPUT_run.txt
(base) mahakkhushiramani@Mahaks-MacBook-Pro bhavy % """