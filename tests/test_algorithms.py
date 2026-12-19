"""Bundled algorithms verified against their theoretical outcomes."""

import pytest

from qsim import algorithms as alg


def test_bell_state_is_perfectly_correlated():
    probs = alg.bell_state().probabilities()
    assert set(probs) == {"00", "11"}
    assert probs["00"] == pytest.approx(0.5, abs=1e-12)
    assert probs["11"] == pytest.approx(0.5, abs=1e-12)


def test_bell_measurement_never_disagrees():
    counts = alg.bell_state().measure(shots=2048, seed=3)
    assert set(counts) <= {"00", "11"}


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_ghz_state_only_all_zero_and_all_one(n):
    probs = alg.ghz_state(n).probabilities()
    assert set(probs) == {"0" * n, "1" * n}
    assert probs["0" * n] == pytest.approx(0.5, abs=1e-12)


def test_ghz_needs_two_qubits():
    with pytest.raises(ValueError):
        alg.ghz_state(1)


def test_deutsch_jozsa_constant_oracle():
    r = alg.deutsch_jozsa("constant")
    assert r["verdict"] == "constant"
    assert r["p_all_zero_inputs"] == pytest.approx(1.0, abs=1e-12)
    assert r["queries"] == 1


def test_deutsch_jozsa_balanced_oracle():
    r = alg.deutsch_jozsa("balanced")
    assert r["verdict"] == "balanced"
    assert r["p_all_zero_inputs"] == pytest.approx(0.0, abs=1e-12)


def test_deutsch_jozsa_rejects_unknown_oracle():
    with pytest.raises(ValueError):
        alg.deutsch_jozsa("random")


def test_grover_beats_uniform_by_a_wide_margin():
    r = alg.grover(marked=5, n_qubits=3)
    assert r["iterations"] == 2
    # Theory: sin^2(5 * asin(1/sqrt(8))) ~= 0.945.
    assert r["success_probability"] == pytest.approx(0.9453, abs=1e-3)
    assert r["success_probability"] > 7 * r["uniform_probability"]


def test_grover_zero_iterations_is_uniform():
    r = alg.grover(marked=2, n_qubits=3, iterations=0)
    assert r["success_probability"] == pytest.approx(1 / 8, abs=1e-12)


def test_grover_marked_out_of_range():
    with pytest.raises(ValueError):
        alg.grover(marked=8, n_qubits=3)


def test_grover_iteration_formula():
    assert alg.grover_iterations(3) == 2   # pi/4 * sqrt(8)  ~= 2.22
    assert alg.grover_iterations(4) == 3   # pi/4 * sqrt(16) ~= 3.14
    assert alg.grover_iterations(2) == 2   # pi/4 * sqrt(4)  ~= 1.57 -> 2
