"""Benchmark: state-vector size and GHZ build time vs qubit count.

Run:  python examples/benchmark.py
Timings vary by machine; amplitude counts and probabilities do not.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsim import algorithms as alg  # noqa: E402


def main() -> None:
    print("qubits  amplitudes  GHZ build+run (ms)  P(all-zero)")
    for n in (2, 4, 6, 8, 10, 12):
        start = time.perf_counter()
        probs = alg.ghz_state(n).probabilities()
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"{n:>6}  {2**n:>10}  {elapsed_ms:>17.3f}  {probs['0' * n]:.4f}")
    print()
    print("Note the exponential wall: every extra qubit doubles the state.")
    print("That is the honest limit of any state-vector simulator.")


if __name__ == "__main__":
    main()
