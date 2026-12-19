"""Gate definitions: unitarity and textbook identities."""

import numpy as np
import pytest

from qsim import gates as G
from qsim import simulator as sim


@pytest.mark.parametrize("name", sorted(G.GATES))
def test_fixed_gates_are_unitary(name):
    assert G.is_unitary(G.GATES[name])


@pytest.mark.parametrize("theta", [0.0, 0.3, np.pi / 2, np.pi, 2.7])
@pytest.mark.parametrize("name", ["Rx", "Ry", "Rz"])
def test_rotations_are_unitary(name, theta):
    assert G.is_unitary(G.ROTATIONS[name](theta))


def test_hadamard_is_its_own_inverse():
    assert np.allclose(G.H @ G.H, np.eye(2))


def test_pauli_algebra():
    # XY = iZ, YZ = iX, ZX = iY (cyclic), and each Pauli squares to I.
    assert np.allclose(G.X @ G.Y, 1j * G.Z)
    assert np.allclose(G.Y @ G.Z, 1j * G.X)
    assert np.allclose(G.Z @ G.X, 1j * G.Y)
    for p in (G.X, G.Y, G.Z):
        assert np.allclose(p @ p, np.eye(2))


def test_s_and_t_are_roots_of_z():
    assert np.allclose(G.S @ G.S, G.Z)
    assert np.allclose(G.T @ G.T, G.S)


def test_x_flips_zero_to_one():
    state = sim.apply_single(sim.zero_state(1), G.X, 0, 1)
    assert np.allclose(sim.probabilities(state), [0.0, 1.0])


def test_hadamard_creates_equal_superposition():
    state = sim.apply_single(sim.zero_state(1), G.H, 0, 1)
    assert np.allclose(sim.probabilities(state), [0.5, 0.5])


def test_rx_pi_flips_like_x_up_to_phase():
    state = sim.apply_single(sim.zero_state(1), G.Rx(np.pi), 0, 1)
    assert np.allclose(sim.probabilities(state), [0.0, 1.0])


def test_ry_pi_over_2_gives_equal_superposition():
    state = sim.apply_single(sim.zero_state(1), G.Ry(np.pi / 2), 0, 1)
    assert np.allclose(sim.probabilities(state), [0.5, 0.5])


def test_is_unitary_rejects_non_unitary():
    assert not G.is_unitary(np.array([[1, 1], [0, 1]], dtype=complex))
    assert not G.is_unitary(np.zeros((2, 3), dtype=complex))
