"""Score -> one self-contained HTML file (inline CSS + engine + escaped score JSON, strict CSP)."""
from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

_HERE = Path(__file__).parent
_ENV = Environment(loader=FileSystemLoader(_HERE / "templates"), autoescape=select_autoescape(["html"]))
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'none'; connect-src 'none'; "
       "img-src 'none'; font-src 'none'")


def safe_json(obj) -> str:
    """JSON that cannot break out of a <script> element."""
    return (json.dumps(obj, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_page(score: dict, title: str = "Recreated clip") -> str:
    engine = (_HERE / "engine" / "synth-engine.js").read_text(encoding="utf-8")
    return _ENV.get_template("player.html.j2").render(csp=CSP, title=title, engine_js=engine, score_json=safe_json(score))
