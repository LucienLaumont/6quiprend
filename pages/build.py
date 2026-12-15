"""Assemble le site statique (GitHub Pages) dans _site/ : sans serveur, tout tourne dans le navigateur.

    python -m pages.build                    # pour https://<compte>.github.io/6quiprend/
    python -m pages.build --base /           # pour essayer en local : python -m http.server -d _site

Rien que la bibliothèque standard : l'action GitHub n'installe ni PyTorch ni FastAPI.
- web/ est copié dans static/ ; chaque page HTML devient <page>/index.html ;
- les chemins absolus (/static/..., /jouer, ...) sont préfixés par la base ;
- web/local/api.js, chargé avant les scripts de page, répond aux appels /api/... ;
- data/ réunit les réseaux et le suivi des entraînements (pages/data, produits par python -m pages.export),
  les rapports d'évaluation et le classement (reports/).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
REPORTS = ROOT / "reports"
PAGES = {"home.html": "", "jouer.html": "jouer", "assistant.html": "assistant", "training.html": "training", "evaluation.html": "evaluation"}
ROUTES = "|".join(p for p in PAGES.values() if p)


def rewrite(text: str, base: str) -> str:
    """Préfixe les chemins absolus du site par `base` (qui finit par /)."""
    text = re.sub(r"""(["'`(])/static/""", rf"\1{base}static/", text)
    text = re.sub(rf"""(["'`])/({ROUTES})(?=[?#"'`])""", rf"\1{base}\2/", text)
    return re.sub(r"""(href=["'])/(["'])""", rf"\1{base}\2", text)


# Textes qui ne valent que pour le serveur local.
STATIC_EDITS = {
    "home.html": [
        ("tout tourne en local", "tout tourne dans votre navigateur"),
        ('<span class="cap">Serveur</span> <code class="mono">python -m server</code>',
         '<span class="cap">Code</span> <a href="https://github.com/LucienLaumont/6quiprend"><code class="mono">6quiprend</code></a>'),
    ],
}


def build_pages(out: Path, base: str) -> None:
    static = out / "static"
    shutil.copytree(WEB, static, ignore=shutil.ignore_patterns("*.html"))
    for path in static.rglob("*"):
        if path.suffix in (".js", ".css"):
            path.write_text(rewrite(path.read_text(encoding="utf-8"), base), encoding="utf-8")
    shim = f'<script type="module" src="{base}static/local/api.js"></script>\n'
    for name, route in PAGES.items():
        html = rewrite((WEB / name).read_text(encoding="utf-8"), base)
        for old, new in STATIC_EDITS.get(name, []):
            if old not in html:
                raise SystemExit(f"{name} : texte introuvable, mettre à jour STATIC_EDITS : {old!r}")
            html = html.replace(old, new)
        at = html.index('<script type="module"')
        html = html[:at] + shim + html[at:]
        dest = out / route / "index.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html, encoding="utf-8")
    (out / "404.html").write_text((out / "index.html").read_text(encoding="utf-8"), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")


def build_data(out: Path) -> None:
    data = out / "data"
    shutil.copytree(ROOT / "pages" / "data", data)
    listing = []
    (data / "reports").mkdir(exist_ok=True)
    for path in REPORTS.glob("*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        shutil.copy(path, data / "reports" / path.name)
        listing.append({
            "name": path.stem,
            "candidate": report.get("candidate"),
            "baseline": report.get("baseline"),
            "created": report.get("created"),
            "configs": len(report.get("results", [])),
        })
    listing.sort(key=lambda r: r["created"] or "", reverse=True)  # date du rapport : les dates de fichier changent au clonage
    (data / "reports.json").write_text(json.dumps({"reports": listing}, indent=1), encoding="utf-8")
    ladder = REPORTS / "classement" / "classement.json"
    if ladder.is_file():
        shutil.copy(ladder, data / "ladder.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="/6quiprend/", help="chemin du site sur le serveur (défaut : /6quiprend/)")
    parser.add_argument("--out", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    base = "/" + args.base.strip("/") + "/" if args.base.strip("/") else "/"
    if args.out.exists():
        shutil.rmtree(args.out)
    build_pages(args.out, base)
    build_data(args.out)
    print(f"site assemblé dans {args.out} (base {base})")


if __name__ == "__main__":
    main()
