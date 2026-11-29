"""within_pairs: enumerate all within-block pairs in sorted (i<j) order."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def within_pairs(block: NDArray) -> NDArray:
    """Return index pairs (i, j) with i < j within each block.

    Parameters
    ----------
    block:
        1-D array of block identifiers (integer or any sortable type).

    Returns
    -------
    pairs : ndarray of shape (npairs, 2)
        Each row is ``[i, j]`` with ``i < j`` and ``block[i] == block[j]``.
        Pairs are ordered by block (ascending unique block value), then by
        the upper-triangle order (combn order) within each block — the same
        order as the reference implementation.
    """
    block = np.asarray(block)
    out: list[NDArray] = []
    for b in np.unique(block):
        ix = np.flatnonzero(block == b)
        if len(ix) > 1:
            a, c = np.triu_indices(len(ix), 1)
            out.append(np.column_stack([ix[a], ix[c]]))
    if not out:
        return np.empty((0, 2), dtype=int)
    return np.vstack(out)
