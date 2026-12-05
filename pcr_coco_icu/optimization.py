from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def adaptive_K(occupancy: float, acuity: str) -> int:
    """Adaptive candidate K by load regime.

    Bounds: Kmin=8, Kmax=18, Kred=24. Increase under heavy/crisis or critical acuity.
    """

    Kmin, Kmax, Kred = 8, 18, 24
    if occupancy < 0.6:
        base = Kmin
    elif occupancy < 0.8:
        base = int(0.5 * (Kmin + Kmax))
    elif occupancy < 0.95:
        base = Kmax
    else:
        base = Kred
    if acuity == "critical":
        base = min(Kred, base + 4)
    return int(base)


def prune_candidates(
    patients: Sequence[str],
    resources: Sequence[str],
    eta_scores: Dict[Tuple[str, str], float],
    resilience: Dict[str, float],
    K_eta: int,
    K_res: int,
) -> List[Tuple[str, str]]:
    """Prune candidates to TopK by ETA proxy and TopK by resource resilience.

    Returns a list of unique (patient, resource) pairs.
    """

    # Top by ETA (lower is better)
    all_pairs = list(eta_scores.items())
    top_eta = sorted(all_pairs, key=lambda kv: kv[1])[: max(0, K_eta)]
    # Top by resource resilience (higher is more scarce)
    by_res = sorted(resources, key=lambda rid: resilience.get(rid, 1.0), reverse=True)[
        : max(0, K_res)
    ]
    extra_pairs: List[Tuple[str, str]] = []
    for rid in by_res:
        for pid in patients:
            extra_pairs.append((pid, rid))
    # Combine and deduplicate
    out = set([pair for pair, _ in top_eta] + extra_pairs)
    return list(out)


def assign_microbatch(cost_matrix: np.ndarray) -> Tuple[List[int], float]:
    """Assign using Hungarian algorithm with greedy fallback.

    Args:
        cost_matrix: 2D array (n_patients x n_resources).

    Returns:
        assignment: list of resource index per patient (-1 if unassigned when rectangular).
        total_cost: sum of assigned costs.
    """

    n, m = cost_matrix.shape
    assignment = [-1] * n
    total_cost = 0.0

    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            assignment[i] = int(j)
            total_cost += float(cost_matrix[i, j])
        return assignment, float(total_cost)
    except Exception:
        # Greedy fallback: iteratively pick minimum cost pair
        used_rows = set()
        used_cols = set()
        entries = [
            (float(cost_matrix[i, j]), i, j) for i in range(n) for j in range(m)
        ]
        for cost, i, j in sorted(entries, key=lambda t: t[0]):
            if i in used_rows or j in used_cols:
                continue
            assignment[i] = j
            total_cost += cost
            used_rows.add(i)
            used_cols.add(j)
            if len(used_rows) == min(n, m):
                break
        return assignment, float(total_cost)

