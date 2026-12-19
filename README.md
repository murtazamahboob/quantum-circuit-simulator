# Quantum Circuit Simulator — Quantum Computing From Scratch in Pure NumPy

**A state-vector quantum circuit simulator built from first principles: gates, entanglement, Deutsch-Jozsa and Grover search — pure NumPy, offline, deterministic, no quantum SDK, no API key.** Every gate is written out as an explicit matrix, every algorithm is checked against its known theoretical outcome by the test suite, and the demo prints exact probabilities (not samples) so the numbers below can be reproduced bit-for-bit.

## Results (measured, not claimed)

Demo: Bell state, 3-qubit GHZ state, Deutsch-Jozsa on both oracle types, and Grover search for |101> among 8 items. Run it yourself with `qsim demo` or `python examples/demo.py`.

| Metric | Measured |
|---|---|
| Test suite | **62/62 tests pass**, verified twice — including in a fresh venv installed from `requirements.txt` only |
| Bell state | P(00) = P(11) = 0.5000 exactly; seeded counts (1024 shots, seed 42): 00 → 515, 11 → 509, never 01/10 |
| GHZ state (3 qubits) | P(000) = P(111) = 0.5000 exactly, all other outcomes 0 |
| Deutsch-Jozsa | constant oracle → P(zero inputs) = 1.0000; balanced oracle → 0.0000; correct verdict after **1 query** both times |
| Grover (marked \|101>, 8 items, 2 iterations) | success probability **0.9453** vs uniform guessing 0.1250; every other outcome 0.0078 |

The honest caveat, stated plainly: this is a classical simulation of quantum mechanics, so it hits the exponential wall — every extra qubit doubles the state vector (12 qubits = 4,096 amplitudes here; 40 qubits would need ~8 TB). It proves the *algorithms* correct on small instances; it does not run on quantum hardware and models no noise. `examples/benchmark.py` shows the doubling directly.

## Features

- **Gates from scratch** — H, X, Y, Z, S, T plus Rx/Ry/Rz rotations as explicit 2×2 matrices; CNOT and CZ applied by index-bit permutation/phasing. Every gate is unitarity-tested.
- **State-vector engine** — single-qubit gates applied by tensor contraction along the target axis (no full 2ⁿ×2ⁿ unitary is ever built); norm preservation tested through mixed circuits.
- **Circuit builder** — record ops, then run, draw, or re-run deterministically; invalid qubits and control==target are rejected with clear errors.
- **Textbook algorithms with known answers** — Bell and GHZ states, Deutsch-Jozsa (constant vs balanced in one query), Grover search with the near-optimal iteration count `round(π/4·√N)` and exact success probability next to the uniform baseline.
- **Seeded measurement** — Born-rule sampling with a fixed seed, so counts are reproducible.
- **SVG circuit diagrams** — generated as strings (wires, gate boxes, CNOT control/target, oracle/diffusion bands); probability bar charts as plain text. No plotting library, no binary assets.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

qsim demo                          # Bell + GHZ + Deutsch-Jozsa + Grover
qsim bell                          # Bell probabilities + seeded counts
qsim ghz --qubits 4                # GHZ state on 4 qubits
qsim deutsch-jozsa --oracle balanced
qsim grover --marked 5 --qubits 3  # search for |101> among 8 items

python examples/demo.py            # same demo without installing
python examples/benchmark.py       # state size vs qubit count
```

Or from Python:

```python
from qsim import Circuit, grover

bell = Circuit(2).h(0).cnot(0, 1)
print(bell.probabilities())        # {'00': 0.5, '11': 0.5}
print(bell.measure(shots=1024))    # seeded, reproducible counts

result = grover(marked=5, n_qubits=3)
print(result["success_probability"])  # 0.9453...
```

## How it works

- **Qubit ordering:** qubit *q* is bit *q* of the basis index (qubit 0 = least significant bit); bitstrings print most-significant-first, e.g. `|q2 q1 q0>`.
- **Single-qubit gates:** the state is reshaped to a rank-n tensor and contracted with the 2×2 gate along the target axis — O(2ⁿ) per gate instead of O(4ⁿ).
- **CNOT/CZ:** amplitudes are swapped (CNOT) or phase-flipped (CZ) by bit-pattern masks over the index range.
- **Grover oracle/diffusion:** the oracle negates the marked basis amplitude; diffusion reflects all amplitudes about their mean — both exact state-vector steps, documented as such.
- **Determinism:** exact probabilities come straight from |amplitude|²; sampling uses `numpy.random.default_rng(seed)` with a fixed default seed. No wall-clock or unseeded randomness anywhere.

## Project layout

```
src/qsim/
  gates.py       H/X/Y/Z/S/T + Rx/Ry/Rz matrices, unitarity check
  simulator.py   state vector, gate application, measurement
  circuit.py     circuit builder (record ops -> run / measure / draw)
  algorithms.py  Bell, GHZ, Deutsch-Jozsa, Grover
  diagram.py     SVG circuit diagrams + text probability bars
  cli.py         qsim demo|bell|ghz|deutsch-jozsa|grover
tests/           62 tests: gate algebra, CNOT truth table, algorithm theory, CLI, SVG
examples/        demo.py (deterministic), benchmark.py (exponential wall)
```

## Limitations

- Classical state-vector simulation: memory doubles per qubit (capped at 12 qubits here). No tensor-network or stabiliser shortcuts.
- No noise model, no decoherence, no hardware backend — ideal gates only.
- The Grover oracle marks a basis state by index; building oracles for real predicates (e.g. SAT) is left as an exercise the phase-flip API supports.

## License

MIT — see [LICENSE](LICENSE).
