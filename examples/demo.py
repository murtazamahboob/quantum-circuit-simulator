"""Demo: Bell, GHZ, Deutsch-Jozsa and Grover with exact probabilities.

Run:  python examples/demo.py
Output is deterministic — exact state-vector probabilities plus seeded
measurement counts (seed 42).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsim import algorithms as alg  # noqa: E402
from qsim.diagram import text_bar_chart  # noqa: E402


def main() -> None:
    print("=== Quantum Circuit Simulator — demo ===")
    print()

    bell = alg.bell_state()
    print("Bell state (|00> + |11>)/sqrt(2) — exact probabilities:")
    print(text_bar_chart(bell.probabilities()))
    print("Seeded counts (1024 shots, seed 42):", bell.measure())
    print()

    ghz = alg.ghz_state(3)
    print("GHZ state (3 qubits) — exact probabilities:")
    print(text_bar_chart(ghz.probabilities()))
    print()

    for oracle in ("constant", "balanced"):
        r = alg.deutsch_jozsa(oracle)
        print(
            f"Deutsch-Jozsa [{oracle}]: P(zero inputs)={r['p_all_zero_inputs']:.4f} "
            f"-> verdict {r['verdict']} (1 query)"
        )
    print()

    g = alg.grover(marked=5, n_qubits=3)
    print(
        f"Grover (marked |{g['marked_bits']}>, {g['iterations']} iterations): "
        f"success {g['success_probability']:.4f} vs uniform {g['uniform_probability']:.4f}"
    )
    print(text_bar_chart(g["probabilities"]))


if __name__ == "__main__":
    main()
