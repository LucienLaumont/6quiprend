# Journal des expériences

Une entrée par expérience : hypothèse (écrite avant), commande, résultat, décision.
Victoires contre 3 × `counting`, 4 joueurs, sauf mention contraire. Hasard = 25 %.

## Avant le protocole

| Modèle | Objectif | Réduit | Complet | Donnes |
|---|---|---|---|---|
| `counting` (règles fixes) vs 3 × `smallest_gap` | — | 36 % ± 5 | — | test |
| `cards-v2` | têtes par manche | 55,6 % ± 6,0 | 31,9 % ± 5,9 | validation |
| `cards-v2` | têtes par manche | 52,8 % ± 5,1 | 40,9 % ± 5,2 | test (100 donnes) |

### Conseiller léger (16/4/2) vs réseau seul, `cards-v2`, 100 donnes de test appariées

| | Réduit | Complet |
|---|---|---|
| Conseiller | 57,0 % ± 4,9 | 39,4 % ± 4,5 |
| Réseau seul | 52,8 % ± 5,1 | 40,9 % ± 5,2 |
| Différence | +4,2 ± 6,8 (p = 0,23) | −1,5 ± 6,7 (p = 0,66) |

Décision : pas de gain démontré. Accélérer la simulation (fait : ×3) et ajouter un garde-fou
statistique (`margin`), à régler sur la validation. Rapport : `reports/conseiller-vs-reseau-v2.json`.

### `victoire-v1` (objectif victoire, lr 1e-3) — arrêté

Victoires en baisse dès le début (55,6 % → 38 % en réduit) : la tête valeur n'était pas adaptée
au nouvel objectif.

### `victoire-v2` (préchauffage de la valeur, lr 3e-4, lam 0,95) — arrêté à l'itération 80

| Itération | 0 | 20 | 30 | 40 | 50 | 70 |
|---|---|---|---|---|---|---|
| Réduit | 53 % | 54 % | 54 % | 47 % | 48 % | 44 % |
| Complet | 31 % | 34 % | 38 % | 41 % | 43 % | 36 % |

Diagnostic : erreur de la valeur constante (~0,95), la valeur n'apprend pas ; les avantages sur
une partie entière sont du bruit. Décision : baisser `lam`.

### `victoire-v3` (lam 0,8, 256 parties/itération, lr 2e-4) — arrêté à l'itération 140

| Itération | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 |
|---|---|---|---|---|---|---|---|---|
| Réduit | 53 % | 50 % | **55 %** | 48 % | 48 % | 51 % | 47 % | 47 % |
| Complet | 31 % | 38 % | **43 %** | 45 % | 38 % | 42 % | 38 % | 36 % |

Erreur de la valeur 0,95 → 0,30 ; variance expliquée 0 → 0,07 : le correctif `lam` fonctionne.
Aucun nouveau meilleur pendant 10 évaluations après l'itération 40 → arrêt (règle ajoutée au protocole).
Candidat retenu sur la validation : `victoire-v3/best.pt` (itération 40). Attention : choisir le
maximum de 14 évaluations bruitées surestime le niveau ; seul le test dira le vrai niveau.

Piste : après le pic, le modèle se dégrade lentement face à `counting` alors que la perte
d'entraînement reste saine ; il sur-apprend probablement le pool (lui-même et ses copies).
→ Étape 1 (validation mixte) et étape 3 (ligue) visent ce problème.

## Test final n° 1 — modèle `victoire-v3` (hypothèses écrites avant le test)

Donnes de test (graine 1 000 000), 200 donnes par configuration, 4 joueurs.

- H1 : `victoire-v3` bat nettement le hasard contre `counting`, `smallest_gap` et `random`, dans les deux modes.
- H2 : en comparaison appariée contre `cards-v2`, `victoire-v3` gagne plus souvent en mode complet (p < 0,05).
- H3 : en mode réduit, pas de différence significative attendue (la validation montrait +2 points).

**Résultats** (`reports/final-1-victoire-v3.json`, 200 donnes de test par ligne) :

| Adversaires | Mode | `victoire-v3` | `cards-v2` | Différence appariée |
|---|---|---|---|---|
| counting ×3 | réduit | 52,4 % ± 3,2 | 53,1 % ± 3,4 | −0,8 ± 4,2 (p = 0,73) |
| counting ×3 | complet | 40,7 % ± 3,2 | 41,6 % ± 3,5 | −0,9 ± 4,5 (p = 0,70) |
| smallest_gap ×3 | réduit | 61,2 % ± 3,4 | 60,1 % ± 3,4 | +1,0 ± 4,4 (p = 0,65) |
| smallest_gap ×3 | complet | 49,1 % ± 3,2 | 47,2 % ± 3,5 | +1,9 ± 4,3 (p = 0,40) |
| random ×3 | réduit | 93,9 % ± 1,5 | 92,9 % ± 1,6 | +0,9 ± 2,2 (p = 0,41) |
| random ×3 | complet | 91,2 % ± 2,0 | 87,6 % ± 2,2 | +3,6 ± 2,8 (p = 0,014 ; 0,084 après Holm) |

- H1 **confirmée** : très loin au-dessus du hasard partout (p < 10⁻²¹).
- H2 **rejetée** : aucun gain en mode complet contre `counting` (−0,9 point).
- H3 confirmée : pas de différence en mode réduit.

**Leçon** : le « +12 points » de la validation était du bruit. Avec 80 donnes (IC ± 6 points), prendre
le maximum de 14 évaluations sélectionne surtout un tirage chanceux. Le réseau plafonne vers
53 % (réduit) et 41 % (complet) contre `counting`, que l'objectif soit la manche ou la partie.

**Décisions** :
1. Validation : 200 donnes par mode minimum, et confirmer le meilleur candidat sur un second jeu
   de validation (graine 6 000 000) avant tout test.
2. Le réseau seul semble avoir atteint son plafond avec cette méthode : le levier le plus
   prometteur est le conseiller qui simule (+5 points en validation, à démontrer sur le test).

## Étape 5 — garde-fou du conseiller (en cours)

Hypothèse : avec `margin=1`, le conseiller (32/5/3) gagne au moins autant qu'avec `margin=0`.
Validation, 100 donnes par mode : `reports/validation-garde-fou.json`.

| Mode | `margin=1` | `margin=0` | Différence appariée |
|---|---|---|---|
| réduit | 62,0 % ± 4,6 | 60,0 % ± 4,8 | +2,0 ± 6,2 (p = 0,53) |
| complet | 37,1 % ± 4,5 | 39,1 % ± 4,6 | −2,0 ± 6,3 (p = 0,53) |

Décision : aucun effet mesurable → réglage le plus simple, `margin=0`. Sur ces mêmes donnes de
validation, le réseau `cards-v2` seul faisait 55,6 % / 31,9 % : le conseiller 32/5/3 semble ajouter
environ +5 points (mesures non appariées).

## Test final n° 2 — conseiller vs réseau seul (hypothèses écrites avant le test)

`search:cards-v2?samples=32&top_k=5&horizon=3` contre `rl:cards-v2`, 3 × `counting`, 4 joueurs,
200 donnes de test par mode, comparaison appariée.

- H4 : le conseiller gagne plus souvent que le réseau seul en mode réduit (p < 0,05).
- H5 : idem en mode complet (p < 0,05).

**Résultats** (`reports/final-2-conseiller.json`) :

| Mode | Conseiller | Réseau seul | Différence appariée |
|---|---|---|---|
| réduit | 61,4 % ± 3,4 | 53,1 % ± 3,4 | **+8,3 ± 4,8 (p = 0,0006)** ; écart de score −3,5 (p = 0,00003) |
| complet | — | — | test annulé à la demande (à refaire) |

- H4 **confirmée**.
- H5 non testée.

Synthèse : [rapport-2026-12-14.md](rapport-2026-12-14.md).
