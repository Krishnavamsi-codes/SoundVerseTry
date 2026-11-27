"""Headless Chromium offline render of a generated page (PLAN 8.4). Asserts zero network requests."""
from __future__ import annotations

import base64
from pathlib import Path


def render_page(page_path: str | Path, out_wav: str | Path, loops: int = 1, sample_rate: int = 44100,
                only: str | None = None, tail: float = 0.0) -> dict:
    from playwright.sync_api import sync_playwright
    page_path = Path(page_path).resolve()
    requests: list[str] = []
    blocked: list[str] = []
    with sync_playwright() as p:
        br = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = br.new_page()

        def gate(route):
            u = route.request.url
            if u.startswith(("file:", "data:", "blob:", "about:")):
                route.continue_()
            else:
                blocked.append(u)
                route.abort()
        pg.route("**/*", gate)
        pg.on("request", lambda r: requests.append(r.url))
        errs: list[str] = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(page_path.as_uri())
        opt = {"loops": loops, "sampleRate": sample_rate, "tail": tail}
        if only:
            opt["only"] = only
        res = pg.evaluate("o => BeatAgent.renderOffline(o)", opt)
        br.close()
    if errs:
        raise RuntimeError("Page errors: " + "; ".join(errs))
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    Path(out_wav).write_bytes(base64.b64decode(res["wavBase64"]))
    non_file = [u for u in requests if not u.startswith(("file:", "data:", "blob:", "about:"))]
    assert not non_file and not blocked, f"Network requests made by the page: {non_file + blocked}"
    return {"frames": res["frames"], "sample_rate": res["sampleRate"], "network_requests": len(non_file) + len(blocked),
            "all_requests": len(requests)}
