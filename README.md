# IA pour jeu de cartes à rangées (règles du 6 qui prend)

Moteur de jeu, joueurs de référence et (à venir) IA entraînée par apprentissage par renforcement,
avec une interface pour suggérer la carte à jouer pendant une vraie partie.

## Structure

```
engine/   règles et état de partie (modes réduit et complet)
agents/   joueurs : random, smallest_gap, counting
arena/    tournois pour comparer les joueurs
tests/    tests (pytest)
```

## Modes de jeu

- `reduced` : cartes 1 à 10n+4 (44 cartes à 4 joueurs), toutes sont jouées.
- `full` : les 104 cartes, celles non distribuées ne sont jamais jouées.

## Commandes

```bash
python -m pytest                       # tests
python -m arena counting smallest_gap random random --games 500 --mode reduced
```
