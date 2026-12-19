"""A small circuit builder on top of the state-vector simulator.

A ``Circuit`` records an ordered list of operations, then ``run()``
executes them against |0...0>. Recording ops (instead of mutating a
state directly) is what lets the same circuit be drawn as an SVG
diagram, re-run deterministically, and inspected by tests.
"""

from __future__ import annotations

import numpy as np

from . import gates as G
from . import simulator as sim


class Circuit:
    """An ordered list of gates over ``n_qubits`` qubits."""

    def __init__(self, n_qubits: int) -> None:
        if not 1 <= n_qubits <= sim.MAX_QUBITS:
            raise ValueError(f"n_qubits must be in [1, {sim.MAX_QUBITS}], got {n_qubits}")
        self.n_qubits = n_qubits
        # Each op is a tuple: ("gate", name, qubit, matrix) /
        # ("cnot", control, target) / ("cz", control, target) /
        # ("phase_flip", index) / ("diffusion",)
        self.ops: list[tuple] = []

    # -- single-qubit gates -------------------------------------------------
    def _add(self, name: str, qubit: int, matrix: np.ndarray) -> "Circuit":
        sim._check_qubit(qubit, self.n_qubits)
        self.ops.append(("gate", name, qubit, np.asarray(matrix, dtype=complex)))
        return self

    def h(self, qubit: int) -> "Circuit":
        return self._add("H", qubit, G.H)

    def x(self, qubit: int) -> "Circuit":
        return self._add("X", qubit, G.X)

    def y(self, qubit: int) -> "Circuit":
        return self._add("Y", qubit, G.Y)

    def z(self, qubit: int) -> "Circuit":
        return self._add("Z", qubit, G.Z)

    def s(self, qubit: int) -> "Circuit":
        return self._add("S", qubit, G.S)

    def t(self, qubit: int) -> "Circuit":
        return self._add("T", qubit, G.T)

    def rx(self, theta: float, qubit: int) -> "Circuit":
        return self._add("Rx", qubit, G.Rx(theta))

    def ry(self, theta: float, qubit: int) -> "Circuit":
        return self._add("Ry", qubit, G.Ry(theta))

    def rz(self, theta: float, qubit: int) -> "Circuit":
        return self._add("Rz", qubit, G.Rz(theta))

    # -- two-qubit gates ----------------------------------------------------
    def cnot(self, control: int, target: int) -> "Circuit":
        sim._check_qubit(control, self.n_qubits)
        sim._check_qubit(target, self.n_qubits)
        if control == target:
            raise ValueError("CNOT control and target must differ")
        self.ops.append(("cnot", control, target))
        return self

    def cz(self, control: int, target: int) -> "Circuit":
        sim._check_qubit(control, self.n_qubits)
        sim._check_qubit(target, self.n_qubits)
        if control == target:
            raise ValueError("CZ control and target must differ")
        self.ops.append(("cz", control, target))
        return self

    # -- algorithm-level ops (documented, still exact state-vector steps) ---
    def phase_flip(self, index: int) -> "Circuit":
        """Oracle step: negate the amplitude of basis state ``index``."""
        if not 0 <= index < 2**self.n_qubits:
            raise ValueError(f"basis index {index} out of range")
        self.ops.append(("phase_flip", index))
        return self

    def diffusion(self) -> "Circuit":
        """Grover diffusion: reflect all amplitudes about their mean."""
        self.ops.append(("diffusion",))
        return self

    # -- execution ----------------------------------------------------------
    def run(self) -> np.ndarray:
        """Execute every op on |0...0> and return the final state vector."""
        state = sim.zero_state(self.n_qubits)
        for op in self.ops:
            kind = op[0]
            if kind == "gate":
                state = sim.apply_single(state, op[3], op[2], self.n_qubits)
            elif kind == "cnot":
                state = sim.apply_cnot(state, op[1], op[2], self.n_qubits)
            elif kind == "cz":
                state = sim.apply_cz(state, op[1], op[2], self.n_qubits)
            elif kind == "phase_flip":
                state = sim.apply_phase_flip(state, op[1])
            elif kind == "diffusion":
                state = sim.apply_diffusion(state)
            else:  # pragma: no cover - ops only created above
                raise AssertionError(f"unknown op {op!r}")
        return state

    def probabilities(self) -> dict[str, float]:
        """Exact Born-rule probabilities keyed by bitstring (nonzero only)."""
        probs = sim.probabilities(self.run())
        return {
            sim.bitstring(i, self.n_qubits): float(p)
            for i, p in enumerate(probs)
            if p > 1e-12
        }

    def measure(self, shots: int = 1024, seed: int = 42) -> dict[str, int]:
        """Seeded measurement counts keyed by bitstring."""
        return sim.measure(self.run(), self.n_qubits, shots, seed=seed)

    def __len__(self) -> int:
        return len(self.ops)
