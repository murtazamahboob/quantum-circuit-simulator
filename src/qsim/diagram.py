"""Text-friendly visualisations: SVG circuit diagrams + probability bars.

No plotting library is used — the SVG is generated as a string and the
bar chart is plain text, so everything works offline and diffs cleanly.
"""

from __future__ import annotations

from .circuit import Circuit

_WIRE_GAP = 36
_COL_GAP = 44
_MARGIN = 30
_BOX = 26


def render_svg(circuit: Circuit) -> str:
    """Render ``circuit`` as a simple SVG: one wire per qubit, one
    column per operation, gate boxes labelled with the gate name,
    CNOT/CZ drawn as a control dot joined to a target circle."""
    n = circuit.n_qubits
    width = _MARGIN * 2 + max(1, len(circuit.ops)) * _COL_GAP
    height = _MARGIN * 2 + max(1, n - 1) * _WIRE_GAP
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#0d1117"/>',
    ]
    # Wires: qubit 0 at the bottom (physics convention in most texts is
    # top-down; bottom-up keeps qubit numbers ascending visually).
    def y_of(qubit: int) -> float:
        return _MARGIN + (n - 1 - qubit) * _WIRE_GAP

    for q in range(n):
        y = y_of(q)
        parts.append(
            f'<line x1="{_MARGIN}" y1="{y}" x2="{width - _MARGIN}" y2="{y}" '
            f'stroke="#8b949e" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{_MARGIN - 8}" y="{y + 4}" fill="#e6edf3" '
            f'font-family="monospace" font-size="12" text-anchor="end">q{q}</text>'
        )

    for col, op in enumerate(circuit.ops):
        x = _MARGIN + col * _COL_GAP + _COL_GAP / 2
        kind = op[0]
        if kind == "gate":
            _, name, qubit, _matrix = op
            y = y_of(qubit)
            parts.append(
                f'<rect x="{x - _BOX / 2}" y="{y - _BOX / 2}" width="{_BOX}" '
                f'height="{_BOX}" fill="#1f6feb" rx="4"/>'
            )
            parts.append(
                f'<text x="{x}" y="{y + 4}" fill="#ffffff" font-family="monospace" '
                f'font-size="11" text-anchor="middle">{name}</text>'
            )
        elif kind in ("cnot", "cz"):
            _, control, target = op
            yc, yt = y_of(control), y_of(target)
            parts.append(
                f'<line x1="{x}" y1="{yc}" x2="{x}" y2="{yt}" stroke="#e6edf3" stroke-width="1.5"/>'
            )
            parts.append(f'<circle cx="{x}" cy="{yc}" r="4" fill="#e6edf3"/>')
            if kind == "cnot":
                parts.append(
                    f'<circle cx="{x}" cy="{yt}" r="9" fill="none" stroke="#e6edf3" stroke-width="1.5"/>'
                )
                parts.append(
                    f'<line x1="{x - 9}" y1="{yt}" x2="{x + 9}" y2="{yt}" stroke="#e6edf3" stroke-width="1.5"/>'
                )
                parts.append(
                    f'<line x1="{x}" y1="{yt - 9}" x2="{x}" y2="{yt + 9}" stroke="#e6edf3" stroke-width="1.5"/>'
                )
            else:
                parts.append(f'<circle cx="{x}" cy="{yt}" r="4" fill="#e6edf3"/>')
        elif kind == "phase_flip":
            # Oracle step spans all wires: draw a labelled band.
            parts.append(
                f'<rect x="{x - _BOX / 2}" y="{y_of(n - 1) - _BOX / 2}" width="{_BOX}" '
                f'height="{(n - 1) * _WIRE_GAP + _BOX}" fill="#8957e5" rx="4" opacity="0.85"/>'
            )
            parts.append(
                f'<text x="{x}" y="{y_of(0) + 4}" fill="#ffffff" font-family="monospace" '
                f'font-size="10" text-anchor="middle">Uf</text>'
            )
        elif kind == "diffusion":
            parts.append(
                f'<rect x="{x - _BOX / 2}" y="{y_of(n - 1) - _BOX / 2}" width="{_BOX}" '
                f'height="{(n - 1) * _WIRE_GAP + _BOX}" fill="#238636" rx="4" opacity="0.85"/>'
            )
            parts.append(
                f'<text x="{x}" y="{y_of(0) + 4}" fill="#ffffff" font-family="monospace" '
                f'font-size="10" text-anchor="middle">D</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def text_bar_chart(probabilities: dict[str, float], width: int = 40) -> str:
    """Plain-text bar chart of basis-state probabilities, sorted by bits."""
    lines = []
    for bits in sorted(probabilities):
        p = probabilities[bits]
        bar = "#" * int(round(p * width))
        lines.append(f"|{bits}> {p:.4f} {bar}")
    return "\n".join(lines)
