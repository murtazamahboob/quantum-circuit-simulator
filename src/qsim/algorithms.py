"""Bundled circuits with known, checkable outcomes.

Each builder returns a ``Circuit`` whose exact output probabilities are
known from theory, so the test suite can verify the simulator against
mathematics rather than against itself:

- Bell state: (|00> + |11>)/sqrt(2) — perfectly correlated outcomes.
- GHZ state: (|0...0> + |1...1>)/sqrt(2) — the n-qubit generalisation.
- Deutsch-Jozsa: decides constant vs balanced oracle in ONE query.
- Grover search: finds a marked item in ~sqrt(N) oracle calls; the
  success probability is reported exactly, next to uniform guessing.
"""

from __future__ import annotations

import math

from .circuit import Circuit


def bell_state() -> Circuit:
    """Bell pair: H on qubit 0, then CNOT 0 -> 1."""
    return Circuit(2).h(0).cnot(0, 1)


def ghz_state(n_qubits: int = 3) -> Circuit:
    """GHZ state over ``n_qubits``: H on qubit 0, CNOT chain outward."""
    if n_qubits < 2:
        raise ValueError("GHZ state needs at least 2 qubits")
    c = Circuit(n_qubits).h(0)
    for q in range(n_qubits - 1):
        c.cnot(q, q + 1)
    return c


def deutsch_jozsa(oracle: str = "balanced", n_inputs: int = 3) -> dict:
    """Deutsch-Jozsa with a constant or balanced oracle.

    Uses ``n_inputs`` input qubits plus one ancilla (the top qubit).
    Constant oracles: f(x) = 0 (identity) — also covers f(x) = 1 up to
    an unobservable global phase. Balanced oracle: f(x) = x0 XOR x2
    (CNOTs from input qubits 0 and 2 into the ancilla).

    Returns the exact probability of measuring all-zero on the input
    register (~1 for constant, ~0 for balanced) and the verdict.
    """
    if oracle not in ("constant", "balanced"):
        raise ValueError(f"oracle must be 'constant' or 'balanced', got {oracle!r}")
    if n_inputs < 2:
        raise ValueError("Deutsch-Jozsa demo needs at least 2 input qubits")
    ancilla = n_inputs
    c = Circuit(n_inputs + 1)
    c.x(ancilla)  # ancilla -> |1>, then H makes it |-> for phase kickback
    for q in range(n_inputs + 1):
        c.h(q)
    if oracle == "balanced":
        c.cnot(0, ancilla)
        c.cnot(n_inputs - 1, ancilla)
    # constant oracle f(x)=0 is the identity: nothing to apply.
    for q in range(n_inputs):
        c.h(q)

    probs = c.probabilities()
    # Marginal probability that every input qubit reads 0.
    p_zero = sum(
        p for bits, p in probs.items() if bits[1:] == "0" * n_inputs
    )
    verdict = "constant" if p_zero > 0.5 else "balanced"
    return {
        "oracle": oracle,
        "n_inputs": n_inputs,
        "p_all_zero_inputs": p_zero,
        "verdict": verdict,
        "queries": 1,
        "probabilities": probs,
        "circuit": c,
    }


def grover_iterations(n_qubits: int) -> int:
    """Near-optimal Grover iteration count: round(pi/4 * sqrt(N))."""
    return max(1, round(math.pi / 4 * math.sqrt(2**n_qubits)))


def grover(marked: int = 5, n_qubits: int = 3, iterations: int | None = None) -> dict:
    """Grover search for basis state ``marked`` among ``2**n_qubits`` items.

    Returns the exact success probability after the chosen number of
    iterations, alongside the uniform-guessing baseline (1/N), so the
    speedup is stated honestly rather than implied.
    """
    n_items = 2**n_qubits
    if not 0 <= marked < n_items:
        raise ValueError(f"marked must be in [0, {n_items}), got {marked}")
    if iterations is None:
        iterations = grover_iterations(n_qubits)
    if iterations < 0:
        raise ValueError("iterations must be >= 0")

    c = Circuit(n_qubits)
    for q in range(n_qubits):
        c.h(q)  # uniform superposition
    for _ in range(iterations):
        c.phase_flip(marked)  # oracle: mark the target with a phase
        c.diffusion()         # amplify the marked amplitude

    probs = c.probabilities()
    marked_bits = format(marked, f"0{n_qubits}b")
    return {
        "marked": marked,
        "marked_bits": marked_bits,
        "n_qubits": n_qubits,
        "n_items": n_items,
        "iterations": iterations,
        "success_probability": probs.get(marked_bits, 0.0),
        "uniform_probability": 1.0 / n_items,
        "probabilities": probs,
        "circuit": c,
    }
