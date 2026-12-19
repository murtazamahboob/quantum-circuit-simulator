"""Command-line interface: ``qsim demo|bell|ghz|deutsch-jozsa|grover``.

Everything is offline and deterministic — exact probabilities are
printed from the state vector, and sampled counts use a fixed seed.
"""

from __future__ import annotations

import argparse
import sys

from . import algorithms as alg
from .diagram import text_bar_chart


def _print_probs(title: str, probs: dict[str, float]) -> None:
    print(title)
    print(text_bar_chart(probs))
    print()


def cmd_bell(_args: argparse.Namespace) -> int:
    c = alg.bell_state()
    _print_probs("Bell state (|00> + |11>)/sqrt(2) — exact probabilities:", c.probabilities())
    print("Seeded measurement counts (1024 shots, seed 42):", c.measure())
    return 0


def cmd_ghz(args: argparse.Namespace) -> int:
    c = alg.ghz_state(args.qubits)
    _print_probs(f"GHZ state on {args.qubits} qubits — exact probabilities:", c.probabilities())
    print("Seeded measurement counts (1024 shots, seed 42):", c.measure())
    return 0


def cmd_deutsch_jozsa(args: argparse.Namespace) -> int:
    result = alg.deutsch_jozsa(args.oracle, n_inputs=args.inputs)
    print(f"Deutsch-Jozsa, oracle={result['oracle']}, inputs={result['n_inputs']}")
    print(f"P(all-zero on inputs) = {result['p_all_zero_inputs']:.4f}")
    print(f"Verdict after {result['queries']} query: {result['verdict']}")
    return 0


def cmd_grover(args: argparse.Namespace) -> int:
    result = alg.grover(marked=args.marked, n_qubits=args.qubits)
    print(
        f"Grover search: marked |{result['marked_bits']}> among "
        f"{result['n_items']} items, {result['iterations']} iterations"
    )
    print(f"Success probability: {result['success_probability']:.4f}")
    print(f"Uniform guessing:    {result['uniform_probability']:.4f}")
    _print_probs("Exact probabilities:", result["probabilities"])
    return 0


def cmd_demo(_args: argparse.Namespace) -> int:
    print("=== Quantum Circuit Simulator — demo ===")
    print()
    cmd_bell(_args)
    print()
    ghz = alg.ghz_state(3)
    _print_probs("GHZ state (3 qubits) — exact probabilities:", ghz.probabilities())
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
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsim",
        description="State-vector quantum circuit simulator (offline, from scratch).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run Bell + GHZ + Deutsch-Jozsa + Grover").set_defaults(func=cmd_demo)
    sub.add_parser("bell", help="Bell state probabilities + seeded counts").set_defaults(func=cmd_bell)

    p_ghz = sub.add_parser("ghz", help="GHZ state on N qubits")
    p_ghz.add_argument("--qubits", type=int, default=3)
    p_ghz.set_defaults(func=cmd_ghz)

    p_dj = sub.add_parser("deutsch-jozsa", help="Classify a constant/balanced oracle")
    p_dj.add_argument("--oracle", choices=["constant", "balanced"], default="balanced")
    p_dj.add_argument("--inputs", type=int, default=3)
    p_dj.set_defaults(func=cmd_deutsch_jozsa)

    p_gr = sub.add_parser("grover", help="Grover search for a marked basis state")
    p_gr.add_argument("--marked", type=int, default=5)
    p_gr.add_argument("--qubits", type=int, default=3)
    p_gr.set_defaults(func=cmd_grover)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
