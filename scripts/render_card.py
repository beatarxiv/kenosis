"""Draw the link preview using the same example and scorer as the homepage.

Run from the repository root with Liberation Serif, Liberation Mono and DejaVu Sans installed.

    python3 -m scripts.render_card | rsvg-convert -o scripts/web/share.png

The built PNG ships in Git so regular builds need only Python.
"""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path

from kolmolib.demo import INPUTS, examples


def render() -> str:
    mark = Path(__file__).parent / "web" / "mark.svg"
    logo = b64encode(mark.read_bytes()).decode("ascii")
    variants = examples()
    reference = variants[0].outputs
    largest = max(version.bits for version in variants)
    bars = []
    for i, version in enumerate(variants):
        passed = sum(a == b for a, b in zip(version.outputs, reference, strict=True))
        color = "#d5dfdb" if not i else "#95e6c5" if passed == len(reference) else "#ffa18c"
        width = round(325 * version.bits / largest)
        bars.append(f"""
    <g fill="{color}" transform="translate(0,{67 + i * 75})">
      <text>{version.bits} bits</text><text x="325" text-anchor="end">{passed}/{len(reference)} pass</text>
      <rect y="14" width="{width}" height="12" rx="4"/>
    </g>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
  viewBox="0 0 1200 630" width="1200" height="630">
  <title>Kenosis — How short can a Python library get?</title>
  <rect width="1200" height="630" fill="#101817"/>
  <g fill="#f4f3ea" font-family="Liberation Serif,serif">
    <image x="68" y="60" width="58" height="58" xlink:href="data:image/svg+xml;base64,{logo}"/>
    <text x="143" y="107" font-size="56" font-weight="bold" letter-spacing="-2">Kenosis</text>
    <text x="63" y="292" font-size="93" letter-spacing="-4">How <tspan font-style="italic" fill="#95e6c5">short</tspan> can a</text>
    <text x="63" y="391" font-size="93" letter-spacing="-4">Python library get?</text>
    <text x="1133" y="97" text-anchor="end" font-size="22" letter-spacing="3.5" fill="#95e6c5" font-family="Liberation Mono,monospace">PYTHON BENCHMARK</text>
  </g>
  <g transform="translate(808,186)" font-family="Liberation Mono,monospace" font-size="23">
    <text fill="#adc0b9" y="15" letter-spacing="2.5" font-size="19">clamp(x) · {len(INPUTS)} TESTS</text>
    {"".join(bars)}
  </g>
  <path d="M68 478H1133" stroke="#526760" stroke-width="2"/>
  <text x="68" y="552" font-size="31" font-family="DejaVu Sans,sans-serif" letter-spacing="-.9" fill="#f4f3ea">Shorten the code. Or find an input that breaks it.</text>
  <text x="1133" y="552" text-anchor="end" font-size="29" font-family="Liberation Serif,serif" fill="#95e6c5">BeatArXiv</text>
</svg>"""


if __name__ == "__main__":
    print(render())
