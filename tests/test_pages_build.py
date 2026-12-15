"""Assemblage du site statique : chemins préfixés, module api.js chargé en premier, données présentes."""

import json
import re
import subprocess
import sys
from pathlib import Path

from pages.build import ROOT, rewrite


def test_rewrite_prefixes_site_paths_only():
    src = 'import { a } from "/static/x.js"; fetch("/api/runs"); `<a href="/training?run=1">`; <a href="/">; href="/jouer"'
    out = rewrite(src, "/6quiprend/")
    assert '"/6quiprend/static/x.js"' in out
    assert 'fetch("/api/runs")' in out  # api.js intercepte /api/ où qu'il soit
    assert 'href="/6quiprend/training/?run=1"' in out
    assert 'href="/6quiprend/"' in out and 'href="/6quiprend/jouer/"' in out


def test_build_site(tmp_path):
    out = tmp_path / "site"
    subprocess.run([sys.executable, "-m", "pages.build", "--base", "/6quiprend/", "--out", str(out)], cwd=ROOT, check=True)
    for page in ["index.html", "jouer/index.html", "assistant/index.html", "training/index.html", "evaluation/index.html"]:
        html = (out / page).read_text(encoding="utf-8")
        scripts = re.findall(r'<script type="module" src="([^"]+)"', html)
        assert scripts[0] == "/6quiprend/static/local/api.js", page
        assert all(s.startswith("/6quiprend/static/") for s in scripts)
        assert not re.search(r'(href|src)="/(?!6quiprend/)', html), page
    for js in (out / "static").rglob("*.js"):
        assert not re.search(r"""["'`]/static/""", js.read_text(encoding="utf-8")), js
    for name in ["cards-v2", "victoire-v3"]:
        assert (out / "data" / "models" / f"{name}.bin").stat().st_size > 0
    reports = json.loads((out / "data" / "reports.json").read_text(encoding="utf-8"))["reports"]
    assert reports and all((out / "data" / "reports" / f"{r['name']}.json").is_file() for r in reports)
    assert (out / "data" / "ladder.json").is_file()
    runs = json.loads((out / "data" / "runs.json").read_text(encoding="utf-8"))["runs"]
    assert runs and all((out / "data" / "runs" / f"{r['name']}.json").is_file() for r in runs)
