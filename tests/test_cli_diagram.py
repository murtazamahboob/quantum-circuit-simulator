"""CLI smoke tests and SVG/text visualisation checks."""

from qsim import algorithms as alg
from qsim.cli import main
from qsim.diagram import render_svg, text_bar_chart


def test_cli_demo_runs(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Bell state" in out
    assert "Deutsch-Jozsa" in out
    assert "Grover" in out


def test_cli_bell(capsys):
    assert main(["bell"]) == 0
    out = capsys.readouterr().out
    assert "|00>" in out and "|11>" in out


def test_cli_grover(capsys):
    assert main(["grover", "--marked", "5", "--qubits", "3"]) == 0
    out = capsys.readouterr().out
    assert "Success probability: 0.9453" in out


def test_cli_deutsch_jozsa(capsys):
    assert main(["deutsch-jozsa", "--oracle", "constant"]) == 0
    assert "Verdict after 1 query: constant" in capsys.readouterr().out


def test_svg_contains_wires_and_gate_labels():
    svg = render_svg(alg.bell_state())
    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert ">H<" in svg
    assert "q0" in svg and "q1" in svg


def test_svg_grover_has_oracle_and_diffusion_bands():
    svg = render_svg(alg.grover(marked=1, n_qubits=2)["circuit"])
    assert ">Uf<" in svg
    assert ">D<" in svg


def test_text_bar_chart_sorted_and_scaled():
    chart = text_bar_chart({"11": 0.5, "00": 0.5}, width=10)
    lines = chart.splitlines()
    assert lines[0].startswith("|00> 0.5000 #####")
    assert lines[1].startswith("|11> 0.5000 #####")
