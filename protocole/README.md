# Protocole : obtenir un modèle très solide, et le démontrer

**Objectif** : gagner la partie (score final le plus bas), dans les deux modes (`reduced`, `full`),
en ne voyant que sa main et le plateau. « Solide » veut dire, chiffres à l'appui :

1. il bat nettement les joueurs de référence, sur des donnes jamais vues ;
2. chaque nouvelle version bat la précédente en comparaison appariée (sinon on garde l'ancienne) ;
3. aucun adversaire entraîné spécialement contre lui ne trouve de faille notable (exploitabilité faible) ;
4. il reste bon quel que soit le nombre de joueurs et le style des adversaires.

Chaque étape ci-dessous a un **critère de passage**. Les résultats vont dans [journal.md](journal.md),
y compris les échecs.

---

## Règles de preuve (valables à chaque étape)

| Règle | Pourquoi |
|---|---|
| Trois jeux de donnes séparés : **entraînement** (aléatoire), **validation** (graine 5 000 000), **test** (graine 1 000 000) | Un modèle choisi sur des donnes paraît meilleur sur ces donnes-là. |
| Tout choix (itération, réglage, modèle) se fait sur la **validation**. Le **test** ne sert qu'à mesurer le candidat retenu. | Sinon le test n'est plus une preuve. |
| Format **duplicate** : chaque donne est rejouée avec le candidat à chaque place. | Retire une grande part de la chance de la distribution. |
| **IC à 95 %** calculés par donne ; p-valeur contre le hasard (1/n). | Un pourcentage seul ne dit pas s'il est fiable. |
| Comparer deux versions = **comparaison appariée** (`--baseline`) sur les mêmes donnes. | Bien plus précis que deux mesures séparées. |
| Seuil : p < 0,05, et on **écrit l'hypothèse dans le journal avant** de lancer le test. Plusieurs tests le même jour : correction de Holm. | Évite de trouver « par hasard » ce qu'on cherche. |
| Taille : 200 donnes par configuration au test final et en validation. | ±5 points d'IC environ ; moins, on ne conclut rien. |
| Le meilleur candidat de la validation est **reconfirmé** sur un second jeu de validation (graine 6 000 000) avant le test. | Choisir le maximum de nombreuses mesures bruitées surestime toujours (leçon de `victoire-v3`). |

## Métriques d'entraînement à surveiller (tableau de bord `/training`)

| Métrique | Sain | Alerte → action |
|---|---|---|
| Victoires en validation (par mode) | monte puis plateau | baisse sur 3 évaluations de suite, ou aucun nouveau meilleur pendant 8 évaluations → arrêter, garder `best-<mode>.pt` |
| KL | 0,003 à 0,03 | > 0,03 : baisser `--lr` ; < 0,002 : politique figée |
| Entropie | baisse lentement | < 0,15 : exploration trop faible, monter `--ent-coef` |
| Erreur de la valeur | baisse puis stable | constante dès le début : avantages bruités, baisser `--lam` |
| Variance expliquée | > 0 et en hausse | ≤ 0 : la valeur ne sert à rien |

Leçon de `victoire-v2` : sur une partie entière, `--lam 0.95` rend l'apprentissage aveugle
(erreur de valeur figée à 0,95, victoires en baisse). `--lam 0.8` a corrigé le problème (`victoire-v3`).

---

## Étape 1 : un meilleur modèle par mode

L'entraînement enregistre `best-reduced.pt` et `best-full.pt` en plus de `best.pt` (moyenne).

- **Fait** : sauvegarde par mode dans `rl/train.py`.
- **À faire** : valider aussi contre le meilleur modèle précédent (pas seulement `counting`),
  pour ne pas sur-apprendre un seul style d'adversaire.
- **Passage** : `best-<mode>.pt` ≥ modèle de départ dans son mode (validation).

## Étape 2 : spécialiser un modèle par mode

Partir du meilleur modèle commun, entraîner sur un seul mode.

```bash
python -m rl.train --run special-reduced --modes reduced --init checkpoints/<meilleur>/best-reduced.pt \
    --iterations 150 --value-warmup 5 --lam 0.8 --games 256 --lr 1e-4 --ent-coef 0.005 --eval-deals 100
python -m rl.train --run special-full --modes full --init checkpoints/<meilleur>/best-full.pt ...
```

- **Passage** : comparaison appariée sur la validation, spécialisé vs commun dans ce mode :
  gain de victoires p < 0,05. Sinon on garde le commun pour ce mode.

## Étape 3 : ligue d'adversaires (« lobby »)

Idée reprise de la League d'AlphaStar et des bots Rocket League entraînés en self-play.

1. **Pool classé** : chaque modèle figé reçoit un classement Elo (parties entre membres du pool).
   On choisit plus souvent les adversaires contre lesquels l'apprenant perd (*self-play prioritaire*).
2. **Exploiteurs** : partir du modèle principal, l'entraîner uniquement contre 3 copies figées de
   lui-même. S'il le bat nettement, il rejoint le pool et le modèle principal apprend à le contrer.
3. **Diversité** : garder dans le pool des modèles de styles différents (prudent, agressif, joueurs
   à règles), pour ressembler à de vrais humains.

- **À implémenter** : classement Elo du pool, tirage prioritaire, mode « exploiteur » dans `rl.train`.
- **Métrique clé : l'exploitabilité** = meilleur taux de victoire qu'un exploiteur obtient contre
  3 copies du modèle (hasard = 25 % à 4 joueurs). À afficher sur le tableau de bord.
- **Passage** : exploitabilité en baisse d'une génération à l'autre, et victoires contre `counting`
  au moins conservées (comparaison appariée, pas de baisse significative).

## Étape 4 : nombre de joueurs

Les modèles actuels ne sont entraînés qu'à 4 joueurs.

```bash
python -m rl.train --run joueurs-3a6 --players 3 4 5 6 --init <meilleur> ...
```

- **À implémenter** : validation pour chaque nombre de joueurs (aujourd'hui seul le premier est validé).
- **Passage** : à 3, 5 et 6 joueurs, victoires nettement au-dessus du hasard et au moins égales au
  modèle à 4 joueurs ; à 4 joueurs, pas de baisse significative.

## Étape 5 : le conseiller qui simule

Réglages (`samples`, `top_k`, `horizon`, `margin`) choisis **sur la validation**, puis figés.

```bash
python -m evaluation "search:<modèle>?samples=32&top_k=5&horizon=3&margin=1" \
    --baseline "search:<modèle>?samples=32&top_k=5&horizon=3" --deals 100 --seed 5000000 --name validation-...
```

- **Passage** : le conseiller bat le réseau seul en comparaison appariée (p < 0,05) ; sinon,
  l'assistant conseille avec le réseau seul (plus rapide, aussi bon).

## Étape 6 : évaluation finale (sur les donnes de test, une seule fois par candidat)

```bash
python -m evaluation <final> --opponents counting smallest_gap random --players 3 4 5 6 --deals 200 --name final-...
python -m evaluation <final> --baseline rl:checkpoints/cards-v2/best.pt --deals 200 --name final-vs-cards-v2
python -m evaluation <conseiller final> --baseline <réseau final> --deals 200 --name final-conseiller
```

Le rapport (page `/evaluation`) doit montrer, pour chaque mode et nombre de joueurs :
taux de victoire ± IC, p-valeur contre le hasard, gain apparié sur la version précédente,
et l'exploitabilité de l'étape 3.
