"""Build a static copy of the Streamlit app for GitHub Pages.

    python tools/build_pages.py [output_dir]      # default: docs

The app runs entirely in the visitor's browser with stlite (Streamlit on Pyodide, Python compiled to
WebAssembly), so the page needs no server and stays available. The output is index.html plus app.py
and the four_d_vertex_generator package, which index.html mounts into the in-browser file
system, and symmetry_domain.html (the H3●I2(10) Symmetry Domain, built by
research/swirlprism_atlas/cell_atlas2.py), which the app's third tab shows, and tetraswirl_oct_domain.html (the
Octahedral Swirl Symmetry Domain, built by research/tetraswirl_atlas/build_page.py), the fourth tab, and
a4_domain.html (the A4 Symmetry Domain, built by research/a4_atlas/build_page.py), the fifth.

GitHub Pages serves the committed docs/ folder ("Deploy from a branch", folder /docs). Rebuild and
commit docs/ after changing the app; tests/test_pages.py fails while docs/ is out of date.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STLITE_VERSION = "1.9.2"  # @stlite/browser on npm; bump deliberately and check the page still loads
REQUIREMENTS = ["numpy", "scipy", "pandas", "plotly"]

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>4D Vertex Generator</title>
  <link rel="icon" type="image/svg+xml" href="assets/favicon.svg">
  <meta name="description"
        content="Generate 4D symmetry orbits and export them as 4OFF, in the browser.">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@__VERSION__/build/stlite.css">
  <style>
    :root { color-scheme: light dark; }
    body { margin: 0; font-family: system-ui, sans-serif; background: Canvas; color: CanvasText; }
    #loading { max-width: 40rem; margin: 18vh auto 0; padding: 0 16px; line-height: 1.5; }
    #loading small { opacity: 0.7; }
    #busy { position: fixed; left: 50%; bottom: 16px; transform: translateX(-50%); z-index: 1000000;
      display: none; align-items: center; gap: 10px; padding: 10px 16px; border-radius: 8px;
      background: #2a78d6; color: #fff; font-size: 14px; box-shadow: 0 2px 10px #0006; }
    #busy.error { background: #c62828; }
    #busy .dot { width: 14px; height: 14px; border: 2px solid #fff6; border-top-color: #fff;
      border-radius: 50%; animation: spin 0.8s linear infinite; }
    #busy.error .dot { display: none; }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <div id="root">
    <div id="loading">
      <h1>4D Vertex Generator</h1>
      <p>Loading Python in your browser. The first visit downloads about 30 MB (Python,
      numpy, scipy, pandas, plotly); later visits use the browser's cache and start much
      faster.</p>
      <p><small>Everything runs on your own computer; nothing is sent to a server. Large
      symmetry groups take longer here than in the locally installed app.</small></p>
      <p><small>Source, command-line tools and install instructions:
      <a href="https://github.com/2lindell/4D-Vertex-Generator">github.com/2lindell/4D-Vertex-Generator</a>.
      </small></p>
      <noscript><p>This page needs JavaScript.</p></noscript>
    </div>
  </div>
  <div id="busy" role="status" aria-live="polite"><span class="dot"></span><span id="busy-text"></span></div>
  <script>
    // Python runs in a worker, so the page stays responsive while a calculation runs; this banner
    // shows that it is still working (Streamlit's own indicator is easy to miss) and for how long.
    (() => {
      const busy = document.getElementById("busy");
      const text = document.getElementById("busy-text");
      let since = null;
      const show = (message, error) => {
        busy.className = error ? "error" : "";
        text.textContent = message;
        busy.style.display = "flex";
      };
      setInterval(() => {
        if (busy.classList.contains("error")) return;
        const running = document.querySelector('[data-testid="stStatusWidget"]');
        if (!running) { since = null; busy.style.display = "none"; return; }
        since = since ?? Date.now();
        const seconds = Math.floor((Date.now() - since) / 1000);
        let message = `Working... ${seconds} s`;
        if (seconds >= 15) message += " (large symmetry groups are slow in the browser; this is not frozen)";
        if (seconds >= 90) message += ". Still too slow? Untick the convex hull or lower Max vertices.";
        show(message, false);
      }, 500);
      const fail = (reason) => show(`Something went wrong (${reason}). Reload the page and try a smaller calculation.`, true);
      window.addEventListener("error", (e) => fail(e.message || "script error"));
      window.addEventListener("unhandledrejection", (e) => fail(String(e.reason?.message ?? e.reason)));
    })();
  </script>
  <script type="module">
    import { mount } from "https://cdn.jsdelivr.net/npm/@stlite/browser@__VERSION__/build/stlite.js";
    // each file's address carries a hash of its contents, so a redeploy is never hidden by a cache
    const files = __FILES__;
    mount(
      {
        entrypoint: "app.py",
        requirements: __REQUIREMENTS__,
        files: Object.fromEntries(
          files.map(([path, hash]) => [path, { url: `./${path}?v=${hash}` }]),
        ),
      },
      document.getElementById("root"),
    );
  </script>
</body>
</html>
"""


ICON_LINK = '<link rel="icon" type="image/svg+xml" href="assets/favicon.svg">'


def add_icon(path: Path) -> None:
    """Give a page the app's tab icon (assets/favicon.svg, beside it in the build), unless it has one."""
    html = path.read_text(encoding="utf-8")
    if 'rel="icon"' in html:
        return
    # (the page's own <head>, not a <header>: a page with no <head> gets it after its charset, in the browser's
    #  implied head)
    m = re.search(r"<head(\s[^>]*)?>", html, re.I) or re.search(r"<meta\s+charset[^>]*>", html, re.I)
    i = m.end() if m else 0
    path.write_text(html[:i] + "\n" + ICON_LINK + html[i:], encoding="utf-8")


def build(out: Path) -> list[str]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = ["app.py", "assets/favicon.svg"]  # the icon is mounted too: app.py's page_icon reads it
    shutil.copy2(ROOT / "app.py", out / "app.py")
    (out / "assets").mkdir()
    shutil.copy2(ROOT / "assets" / "favicon.svg", out / "assets" / "favicon.svg")
    package = ROOT / "src" / "four_d_vertex_generator"
    for source in sorted(package.glob("*.py")):
        rel = f"four_d_vertex_generator/{source.name}"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, out / rel)
        files.append(rel)
    # the H3●I2(10) Symmetry Domain page is served as it is (not mounted): the app's third tab
    shutil.copy2(ROOT / "assets" / "symmetry_domain.html", out / "symmetry_domain.html")
    # (its regions' coloured walls, fetched by the page when a region is selected)
    if (ROOT / "assets" / "symmetry_domain_regions").exists():
        shutil.copytree(ROOT / "assets" / "symmetry_domain_regions", out / "symmetry_domain_regions")
    # (and its shape map, framed in the page's "Shape map" section)
    if (ROOT / "assets" / "symmetry_domain_shape_map.html").exists():
        shutil.copy2(ROOT / "assets" / "symmetry_domain_shape_map.html", out / "symmetry_domain_shape_map.html")
    # ... and the axis view (research/swirlprism_atlas/axis_view_page.py): the shapes round a 2400-symmetry axis
    if (ROOT / "assets" / "symmetry_axis.html").exists():
        shutil.copy2(ROOT / "assets" / "symmetry_axis.html", out / "symmetry_axis.html")
    # ... and the ixitic shape map (research/symmap/shape_map3d.py): every ixitic shape with the shapes round it on S^3
    if (ROOT / "assets" / "ixitic_shape_map.html").exists():
        shutil.copy2(ROOT / "assets" / "ixitic_shape_map.html", out / "ixitic_shape_map.html")
    # ... and the Octahedral Swirl Symmetry Domain (research/tetraswirl_atlas/build_page.py): the fourth tab
    shutil.copy2(ROOT / "assets" / "tetraswirl_oct_domain.html", out / "tetraswirl_oct_domain.html")
    # ... and the A4 Symmetry Domain (research/a4_atlas/build_page.py): the fifth tab
    shutil.copy2(ROOT / "assets" / "a4_domain.html", out / "a4_domain.html")
    # ... and the B4, D4, F4, H4 and polyhedral prism Symmetry Domains (the same viewer: research/a4_atlas/build_page.py
    #     b4 d4 f4 h4 prism)
    for name in ("b4_domain.html", "d4_domain.html", "f4_domain.html", "h4_domain.html", "prism_domain.html",
                 "duo_domain.html"):
        shutil.copy2(ROOT / "assets" / name, out / name)
    # ... and the Pennic and Decaic Isogonals page (research/pages/make_decaic_page.py), served on its own
    shutil.copy2(ROOT / "assets" / "decaic_isogonals.html", out / "decaic_isogonals.html")
    # ... and the Icoic and Contic Isogonals page (research/pages/make_contic_page.py)
    shutil.copy2(ROOT / "assets" / "contic_isogonals.html", out / "contic_isogonals.html")
    # ... and the Tessic and Hyic Isogonals pages (research/pages/make_tessic_page.py, make_hyic_page.py)
    for name in ("tessic_isogonals.html", "hyic_isogonals.html"):
        if (ROOT / "assets" / name).exists():
            shutil.copy2(ROOT / "assets" / name, out / name)
    # every page served beside the app shows the app's icon in its browser tab
    for path in sorted(out.glob("*.html")):
        add_icon(path)
    hashed = [[rel, hashlib.sha256((out / rel).read_bytes()).hexdigest()[:12]] for rel in files]
    page = (
        PAGE.replace("__VERSION__", STLITE_VERSION)
        .replace("__FILES__", json.dumps(hashed))
        .replace("__REQUIREMENTS__", json.dumps(REQUIREMENTS))
    )
    (out / "index.html").write_text(page)
    (out / ".nojekyll").write_text("")  # serve files as they are
    return files


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs"
    mounted = build(target)
    print(f"wrote {target} ({len(mounted)} files mounted: {', '.join(mounted)})")
