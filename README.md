# IA pour jeu de cartes à rangées (règles du 6 qui prend)

Moteur de jeu, joueurs de référence, IA entraînée par apprentissage par renforcement (PPO en
self-play), conseiller qui simule avant de jouer, et interface web pour jouer contre l'IA, se faire
conseiller pendant une vraie partie, suivre l'entraînement et consulter les évaluations.

## Structure

```
engine/      règles et état de partie (modes réduit et complet)
agents/      joueurs de référence : random, smallest_gap, counting
arena/       tournois pour comparer les joueurs
rl/          encodage, réseau, collecte self-play, PPO, entraînement, conseiller (search.py),
             simulateur par lots (sim.py : des milliers de parties dans des tenseurs, CPU ou GPU),
             joueurs, collecte et évaluation par lots (sim_agents.py, sim_rollout.py, sim_eval.py)
evaluation/  évaluation sur parties complètes (format duplicate), comparaisons appariées
server/      API FastAPI (parties, conseils, assistant, entraînements, rapports)
web/         pages : accueil (/), jeu (/jouer), assistant (/assistant), entraînement (/training), évaluation (/evaluation)
web/local/   portage JavaScript (moteur, joueurs, réseau, conseiller, sessions) pour le site statique
pages/       site statique : export des réseaux (export.py) et assemblage (build.py)
tests/       tests (pytest)
```

## Site en ligne (GitHub Pages)

Le site tourne entièrement dans le navigateur, sans serveur : `web/local/` reprend en JavaScript le
moteur, les joueurs, le réseau et le Stratège (calculs répartis sur plusieurs threads), et
`web/local/api.js` répond lui-même aux appels `/api/...` des pages. Les parties en cours sont gardées
dans le navigateur ; le suivi des entraînements, les rapports et le classement sont figés à l'assemblage.

```bash
python -m pages.export                 # réseaux et entraînements -> pages/data/ (PyTorch requis ; à relancer pour un nouveau modèle)
python -m pages.build --base /         # assemble _site/ pour un essai local
python -m http.server 8765 -d _site    # puis http://127.0.0.1:8765
node tests/js/site_smoke.mjs http://127.0.0.1:8765   # essai dans Edge/Chrome sans fenêtre
```

Chaque push sur `main` (ou `refonte-interface`) reconstruit et publie le site (`.github/workflows/pages.yml`).

## Modes de jeu

- `reduced` : cartes 1 à 10n+4 (44 cartes à 4 joueurs), toutes sont jouées.
- `full` : les 104 cartes, celles non distribuées ne sont jamais jouées.

## Commandes

```bash
python -m pytest                                   # tests

# Entraîner (objectif par défaut : gagner la partie ; GPU utilisé si disponible)
python -m rl.train --run mon-essai --iterations 200 --init checkpoints/cards-v2/best.pt \
    --value-warmup 10 --lam 0.8 --games 256 --lr 2e-4

python -m server                                   # http://127.0.0.1:8000

python -m arena rl:checkpoints/mon-essai/best.pt counting counting counting --games 500
```

Par défaut (`--engine sim`), l'entraînement joue ses parties par milliers dans le simulateur par lots,
sur la carte graphique : collecte (2 048 parties par itération), mise à jour PPO et évaluation
(200 donnes de validation par mode) y restent. Les adversaires à règles y décident exactement comme
leur version de référence, et l'évaluation rejoue les mêmes donnes avec les mêmes résultats que
`python -m evaluation` (`tests/test_sim_agents.py`, `tests/test_sim_eval.py`). `--engine ref` garde
l'ancien fonctionnement (moteur Python, une partie à la fois, 128 parties par itération).

Chaque entraînement écrit dans `checkpoints/<run>/` : `metrics.jsonl` (une ligne par itération),
`run.json` (paramètres et statut), `last.pt` et `best.pt` (meilleur taux de victoire sur les donnes
de validation contre counting).

## Joueurs

Partout où un joueur est attendu (arène, évaluation, serveur) :

- `random`, `smallest_gap`, `counting` : joueurs de référence à règles fixes ;
- `rl:chemin/best.pt` : le réseau seul ;
- `search:chemin/best.pt?samples=32&top_k=5&horizon=3&margin=1` : le conseiller. Il tire des mains
  adverses plausibles (seulement à partir de ce qui est visible), simule `horizon` tours pour les
  `top_k` meilleures cartes du réseau sur `samples` tirages, et ne s'écarte du choix du réseau que
  si le gain dépasse `margin` erreurs types. Autres options : `device=cuda` (simulations sur GPU),
  `impl=ref` (ancienne simulation, une partie Python par tirage : référence lente), `oracle=1`
  (connaît les vraies mains adverses : sert uniquement à mesurer le plafond, jamais en vraie partie).

## Évaluation (démontrer la solidité)

```bash
python -m evaluation rl:checkpoints/mon-essai/best.pt --opponents counting smallest_gap random --deals 200
python -m evaluation "search:checkpoints/mon-essai/best.pt?margin=1" \
    --baseline rl:checkpoints/mon-essai/best.pt --deals 200
```

Avec `--lockstep`, toutes les parties avancent ensemble dans un seul processus : chaque conseiller
simule toutes ses décisions du tour dans un seul lot. À combiner avec `device=cuda` :

```bash
python -m evaluation "search:checkpoints/cards-v2/best.pt?device=cuda" --lockstep --seed 5000000
```

- **Format duplicate** : chaque donne est rejouée avec le candidat à chaque place, ce qui retire
  une bonne part de la chance de la distribution.
- **Intervalles de confiance à 95 %** calculés au niveau des donnes ; p-valeur contre le hasard (1/n).
- **Comparaison appariée** (`--baseline`) : les deux joueurs jouent les mêmes donnes ; on teste la
  différence donne par donne.
- **Donnes séparées** : l'entraînement choisit ses modèles sur les donnes de validation
  (graine 5 000 000) ; les rapports finaux utilisent les donnes de test (graine 1 000 000), jamais
  utilisées pour choisir quoi que ce soit.

Les rapports sont écrits dans `reports/` et affichés sur `/evaluation`.

## Assistant de partie réelle

Sur `/assistant` : on saisit sa main et le plateau, puis à chaque tour les cartes révélées. Le
conseiller n'utilise que l'information visible (sa main, le plateau, les cartes déjà jouées).

À la fin de chaque manche, et de la partie, un bilan par joueur : têtes prises, rangées ramassées
(6ᵉ carte ou carte trop basse), plus grosse prise, tours sans tête, grille tour par tour, évolution
des scores, distinctions, et les conseils suivis ou non (`GET /api/assist/{id}/stats`).
