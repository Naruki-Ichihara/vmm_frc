"""Shared low-level kernels for structure-tensor orientation analysis.

This module holds the single Numba-accelerated eigendecomposition routine used
by both :mod:`vmm.analysis` and :mod:`vmm.fiber_trajectory`, so the
"build 3x3 symmetric tensor -> eig -> minimum-eigenvalue eigenvector" logic
lives in exactly one place.

Array / component convention (matches the rest of the package):
    Structure tensor components order: [A_aa, A_a1, A_a0, A_11, A_10, A_00]
    where axis 0 = axial (fiber direction), 1 = d1 (row), 2 = d0 (column).
"""

import numpy as np
import numba


@numba.njit(cache=True)
def min_eigenvector(c_aa, c_a1, c_a0, c_11, c_10, c_00):
    """Solve the local structure tensor for the fiber-direction eigenvector.

    Builds the symmetric 3x3 tensor from its six upper-triangular components,
    computes the eigenvector belonging to the smallest eigenvalue (the
    direction of minimal intensity variation = fiber direction) and normalizes
    its sign so the axial component is non-negative.

    Args:
        c_aa, c_a1, c_a0, c_11, c_10, c_00: The six structure tensor
            components in the order [A_aa, A_a1, A_a0, A_11, A_10, A_00].

    Returns:
        Tuple ``(v_axial, v_d1, v_d0, lambda_min, lambda_max)`` where the first
        three are the (sign-normalized) eigenvector components in array-axis
        order and the last two are the smallest/largest eigenvalues.
    """
    tensor = np.empty((3, 3), dtype=np.float32)
    tensor[0, 0] = c_aa
    tensor[0, 1] = c_a1
    tensor[0, 2] = c_a0
    tensor[1, 0] = c_a1
    tensor[1, 1] = c_11
    tensor[1, 2] = c_10
    tensor[2, 0] = c_a0
    tensor[2, 1] = c_10
    tensor[2, 2] = c_00

    w, v = np.linalg.eig(tensor)
    min_idx = np.argmin(w)
    max_idx = np.argmax(w)

    eigenvec = v[:, min_idx]
    v_axial = eigenvec[0]
    v_d1 = eigenvec[1]
    v_d0 = eigenvec[2]

    # Normalize sign: make axial component positive for consistent orientation
    if v_axial < 0:
        v_axial = -v_axial
        v_d1 = -v_d1
        v_d0 = -v_d0

    return v_axial, v_d1, v_d0, w[min_idx], w[max_idx]
