"""State-vector simulator core.

The full quantum state of ``n`` qubits is a complex vector of ``2**n``
amplitudes. Qubit ``q`` corresponds to bit ``q`` of the basis index
(qubit 0 is the least significant bit; bitstrings are printed with the
most significant qubit leftmost, e.g. ``|q2 q1 q0>``).

Single-qubit gates are applied by reshaping the state to a rank-n
tensor and contracting along the target axis — the standard trick that
avoids building a full 2^n x 2^n unitary. Two-qubit gates (CNOT, CZ)
are applied by permuting / phasing amplitudes by index bit patterns.
"""

from __future__ import annotations

import numpy as np

#: Hard cap: 2**12 = 4096 amplitudes is still instant; beyond this the
#: exponential wall makes a state-vector simulator the wrong tool.
MAX_QUBITS = 12


def zero_state(n_qubits: int) -> np.ndarray:
    """Return the |0...0> state vector for ``n_qubits`` qubits."""
    if not 1 <= n_qubits <= MAX_QUBITS:
        raise ValueError(f"n_qubits must be in [1, {MAX_QUBITS}], got {n_qubits}")
    state = np.zeros(2**n_qubits, dtype=complex)
    state[0] = 1.0
    return state


def _check_qubit(qubit: int, n_qubits: int) -> None:
    if not 0 <= qubit < n_qubits:
        raise ValueError(f"qubit {qubit} out of range for {n_qubits} qubits")


def apply_single(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Apply a 2x2 ``gate`` to ``qubit`` of ``state``; returns a new state."""
    _check_qubit(qubit, n_qubits)
    gate = np.asarray(gate, dtype=complex)
    if gate.shape != (2, 2):
        raise ValueError(f"single-qubit gate must be 2x2, got {gate.shape}")
    tensor = state.reshape([2] * n_qubits)
    # C-order reshape: axis 0 is the most significant bit = qubit n-1.
    axis = n_qubits - 1 - qubit
    contracted = np.tensordot(gate, tensor, axes=([1], [axis]))
    # tensordot puts the gate's output axis first; move it back.
    contracted = np.moveaxis(contracted, 0, axis)
    return contracted.reshape(-1)


def apply_cnot(state: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    """Controlled-NOT: flip ``target`` wherever ``control`` is 1."""
    _check_qubit(control, n_qubits)
    _check_qubit(target, n_qubits)
    if control == target:
        raise ValueError("CNOT control and target must differ")
    out = state.copy()
    idx = np.arange(2**n_qubits)
    # Indices with control=1, target=0 swap with their target=1 partner.
    src = idx[(((idx >> control) & 1) == 1) & (((idx >> target) & 1) == 0)]
    dst = src ^ (1 << target)
    out[dst] = state[src]
    out[src] = state[dst]
    return out


def apply_cz(state: np.ndarray, control: int, target: int, n_qubits: int) -> np.ndarray:
    """Controlled-Z: phase -1 wherever both qubits are 1 (symmetric)."""
    _check_qubit(control, n_qubits)
    _check_qubit(target, n_qubits)
    if control == target:
        raise ValueError("CZ control and target must differ")
    out = state.copy()
    idx = np.arange(2**n_qubits)
    mask = (((idx >> control) & 1) == 1) & (((idx >> target) & 1) == 1)
    out[mask] = -state[mask]
    return out


def apply_phase_flip(state: np.ndarray, index: int) -> np.ndarray:
    """Multiply the amplitude of basis state ``index`` by -1 (oracle step)."""
    if not 0 <= index < len(state):
        raise ValueError(f"basis index {index} out of range")
    out = state.copy()
    out[index] = -out[index]
    return out


def apply_diffusion(state: np.ndarray) -> np.ndarray:
    """Grover diffusion operator: reflect about the mean amplitude."""
    return 2.0 * np.mean(state) - state


def probabilities(state: np.ndarray) -> np.ndarray:
    """Born-rule probabilities |amplitude|^2 for every basis state."""
    return np.abs(state) ** 2


def bitstring(index: int, n_qubits: int) -> str:
    """Basis index as a bitstring, most significant qubit leftmost."""
    return format(index, f"0{n_qubits}b")


def measure(state: np.ndarray, n_qubits: int, shots: int, seed: int = 42) -> dict[str, int]:
    """Sample ``shots`` measurement outcomes with a seeded RNG.

    Returns a dict mapping bitstring -> count, sorted by bitstring so
    output is deterministic for a given seed.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    probs = probabilities(state)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(state), size=shots, p=probs)
    counts: dict[str, int] = {}
    for d in draws:
        key = bitstring(int(d), n_qubits)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def norm(state: np.ndarray) -> float:
    """Euclidean norm of the state (must stay 1.0 under unitary gates)."""
    return float(np.linalg.norm(state))
