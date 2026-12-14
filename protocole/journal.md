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

## Étape 5 — garde-fou du conseiller (en cours)

Hypothèse : avec `margin=1`, le conseiller (32/5/3) gagne au moins autant qu'avec `margin=0`.
Validation, 100 donnes par mode : `reports/validation-garde-fou.json`.
