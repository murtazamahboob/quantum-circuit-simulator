"""Quantum Circuit Simulator — state-vector quantum computing from scratch.

Pure NumPy, offline, deterministic. Build circuits from H/X/Y/Z/S/T and
Rx/Ry/Rz rotations plus CNOT/CZ, run them on an exact state vector, and
verify textbook algorithms (Bell, GHZ, Deutsch-Jozsa, Grover) against
their known theoretical outcomes.
"""

from .algorithms import bell_state, deutsch_jozsa, ghz_state, grover, grover_iterations
from .circuit import Circuit
from .diagram import render_svg, text_bar_chart

__all__ = [
    "Circuit",
    "bell_state",
    "ghz_state",
    "deutsch_jozsa",
    "grover",
    "grover_iterations",
    "render_svg",
    "text_bar_chart",
]

__version__ = "1.0.0"
