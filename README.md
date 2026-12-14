# IA pour jeu de cartes à rangées (règles du 6 qui prend)

Moteur de jeu, joueurs de référence, IA entraînée par apprentissage par renforcement (PPO en
self-play), et interface web pour jouer contre l'IA, obtenir des conseils et suivre l'entraînement.

## Structure

```
engine/   règles et état de partie (modes réduit et complet)
agents/   joueurs de référence : random, smallest_gap, counting
arena/    tournois pour comparer les joueurs
rl/       encodage, réseau, collecte self-play, PPO, entraînement, évaluation
server/   API FastAPI (parties, conseils, suivi des entraînements)
web/      pages : jeu (/) et tableau de bord d'entraînement (/training)
tests/    tests (pytest)
```

## Modes de jeu

- `reduced` : cartes 1 à 10n+4 (44 cartes à 4 joueurs), toutes sont jouées.
- `full` : les 104 cartes, celles non distribuées ne sont jamais jouées.

## Commandes

```bash
python -m pytest                                   # tests

python -m rl.train --run mon-essai --iterations 400  # entraîner (GPU utilisé si disponible)
python -m rl.evaluate checkpoints/mon-essai/best.pt --games 2000

python -m server                                   # interface web : http://127.0.0.1:8000
                                                   # suivi en direct : http://127.0.0.1:8000/training

python -m arena rl:checkpoints/mon-essai/best.pt counting counting counting --games 500
```

Chaque entraînement écrit dans `checkpoints/<run>/` : `metrics.jsonl` (une ligne par itération),
`run.json` (paramètres et statut), `last.pt` et `best.pt` (meilleure évaluation contre counting).
