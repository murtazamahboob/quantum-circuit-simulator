"""Single-qubit quantum gates as 2x2 complex matrices, from scratch.

Every gate here is a textbook definition written out explicitly — no
quantum SDK is involved. All gates are unitary (G^dagger G = I), which
the test suite checks for every gate including the rotation family.
"""

from __future__ import annotations

import numpy as np

# Identity — does nothing, useful as a placeholder / oracle building block.
I = np.eye(2, dtype=complex)

# Hadamard — maps |0> to (|0> + |1>)/sqrt(2): creates superposition.
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

# Pauli gates.
X = np.array([[0, 1], [1, 0]], dtype=complex)          # bit flip (NOT)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)       # bit + phase flip
Z = np.array([[1, 0], [0, -1]], dtype=complex)         # phase flip

# Phase gates.
S = np.array([[1, 0], [0, 1j]], dtype=complex)                 # sqrt(Z)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)  # sqrt(S)


def Rx(theta: float) -> np.ndarray:
    """Rotation about the X axis by angle ``theta`` (radians)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def Ry(theta: float) -> np.ndarray:
    """Rotation about the Y axis by angle ``theta`` (radians)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def Rz(theta: float) -> np.ndarray:
    """Rotation about the Z axis by angle ``theta`` (radians)."""
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
        dtype=complex,
    )


#: Named fixed gates (rotations are parameterised, so they live above).
GATES: dict[str, np.ndarray] = {
    "I": I,
    "H": H,
    "X": X,
    "Y": Y,
    "Z": Z,
    "S": S,
    "T": T,
}

#: Parameterised rotation gates by name.
ROTATIONS = {"Rx": Rx, "Ry": Ry, "Rz": Rz}


def is_unitary(u: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True iff ``u`` is unitary: u^dagger u == I within ``tol``."""
    u = np.asarray(u, dtype=complex)
    if u.ndim != 2 or u.shape[0] != u.shape[1]:
        return False
    return bool(np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=tol))
