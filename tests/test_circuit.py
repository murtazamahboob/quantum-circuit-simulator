"""Circuit execution: gate semantics, validation, determinism."""

import numpy as np
import pytest

from qsim import simulator as sim
from qsim.circuit import Circuit


def test_zero_state_probability_is_all_zero_bits():
    assert Circuit(3).probabilities() == {"000": 1.0}


def test_cnot_truth_table():
    # |10> with control=qubit0... build each basis state and check flip.
    # Basis index bits: qubit0 = LSB. Control qubit 0, target qubit 1.
    cases = {0b00: 0b00, 0b01: 0b11, 0b10: 0b10, 0b11: 0b01}
    for start, expected in cases.items():
        state = sim.zero_state(2)
        state[0], state[start] = state[start], state[0] if start else state[0]
        state = np.zeros(4, dtype=complex)
        state[start] = 1.0
        out = sim.apply_cnot(state, 0, 1, 2)
        assert int(np.argmax(sim.probabilities(out))) == expected


def test_cz_phases_only_11():
    state = np.ones(4, dtype=complex) / 2  # uniform superposition
    out = sim.apply_cz(state, 0, 1, 2)
    assert np.allclose(out, [0.5, 0.5, 0.5, -0.5])


def test_norm_preserved_through_mixed_circuit():
    c = (
        Circuit(3)
        .h(0).rx(0.7, 1).cnot(0, 1).ry(-1.2, 2).cz(1, 2)
        .t(0).rz(0.3, 2).cnot(2, 0).s(1)
    )
    assert sim.norm(c.run()) == pytest.approx(1.0, abs=1e-12)
    assert sum(c.probabilities().values()) == pytest.approx(1.0, abs=1e-12)


def test_gate_on_high_qubit_uses_correct_axis():
    # X on qubit 2 of 3 must give |100> (qubit 2 is the leftmost bit).
    assert Circuit(3).x(2).probabilities() == {"100": 1.0}
    assert Circuit(3).x(0).probabilities() == {"001": 1.0}


def test_measure_is_deterministic_for_a_seed():
    c = Circuit(2).h(0).h(1)
    first = c.measure(shots=512, seed=7)
    second = c.measure(shots=512, seed=7)
    assert first == second
    assert sum(first.values()) == 512
    assert set(first) <= {"00", "01", "10", "11"}


def test_measure_rejects_nonpositive_shots():
    with pytest.raises(ValueError):
        Circuit(1).measure(shots=0)


def test_invalid_qubit_rejected():
    with pytest.raises(ValueError):
        Circuit(2).h(2)
    with pytest.raises(ValueError):
        Circuit(2).h(-1)


def test_control_equals_target_rejected():
    with pytest.raises(ValueError):
        Circuit(2).cnot(1, 1)
    with pytest.raises(ValueError):
        Circuit(2).cz(0, 0)


def test_qubit_count_bounds():
    with pytest.raises(ValueError):
        Circuit(0)
    with pytest.raises(ValueError):
        Circuit(sim.MAX_QUBITS + 1)


def test_phase_flip_index_bounds():
    with pytest.raises(ValueError):
        Circuit(2).phase_flip(4)
