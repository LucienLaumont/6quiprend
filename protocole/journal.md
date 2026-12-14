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

### `victoire-v3` (lam 0,8, 256 parties/itération, lr 2e-4) — en cours

| Itération | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|---|
| Réduit | 53 % | 53 % | 50 % | 50 % | **55 %** | 50 % | 48 % | 53 % |
| Complet | 31 % | 31 % | 38 % | 39 % | **43 %** | 43 % | 45 % | 43 % |

Erreur de la valeur 0,95 → 0,30 ; variance expliquée 0 → 0,07. Le mode complet gagne nettement
(+12 points, au-delà de l'IC) ; le mode réduit oscille dans l'IC. À confirmer sur le test.

## Étape 5 — garde-fou du conseiller (en cours)

Hypothèse : avec `margin=1`, le conseiller (32/5/3) gagne au moins autant qu'avec `margin=0`.
Validation, 100 donnes par mode : `reports/validation-garde-fou.json`.
