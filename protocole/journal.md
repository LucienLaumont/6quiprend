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

---

# Phase 2 (voir [README](README.md#phase-2--vers-un-modèle-très-fort-expert-iteration))

## 15/12 — Ménage

Supprimés de `checkpoints/` (archivés dans `archives/anciens-modeles-2026-12-14.zip`, hors git) :
`smoke`, `tune-lr1e3-mb512` (ancienne architecture, plus chargeable), `cards-v1`, `victoire-v1`,
`victoire-v2`. Restent `cards-v2` (champion) et `victoire-v3` (test final n° 1).

## Étapes A et B — hypothèses (écrites avant les mesures)

Donnes de validation (graine 5 000 000), 4 joueurs, 3 × `counting`, comparaisons appariées.

- H6 (étape A) : le conseiller réécrit sur le moteur par lots (`cards-v2`, 32/5/3) ne diffère pas
  significativement de l'ancien (même algorithme, seuls les tirages aléatoires changent).
- H7 (étape B) : le conseiller oracle gagne plus souvent que le conseiller normal dans les deux modes.
  Prédiction : l'écart est plus grand en mode complet, où 60 cartes non distribuées rendent les
  mains adverses bien plus incertaines.

### Résultat H7 — plafond de l'information cachée (`reports/validation-oracle.json`)

Conseiller `cards-v2` 32/5/3, oracle contre normal, 3 × `counting`, 200 donnes de validation par mode,
arène par lots sur GPU (`--lockstep`, `device=cuda`).

| Mode | Oracle | Conseiller | Différence appariée |
|---|---|---|---|
| réduit | 58,2 % ± 3,4 | 57,4 % ± 3,4 | +0,8 ± 4,7 (p = 0,74) |
| complet | 60,2 % ± 3,6 | 33,9 % ± 3,3 | **+26,3 ± 5,0 (p = 4·10⁻²⁵)** ; écart de score −13,8 ; têtes/manche −2,7 |

- H7 **confirmée en mode complet, rejetée en mode réduit**. La prédiction (écart plus grand en complet)
  est confirmée, bien au-delà de l'attendu.
- Lecture : en mode réduit, les cartes inconnues sont exactement les mains adverses ; seule leur
  répartition est cachée, et elle ne vaut presque rien. En mode complet, 60 des 90 cartes inconnues
  ne sont pas en jeu : savoir lesquelles le sont change tout. Avec cette information, le conseiller
  joue aussi bien en complet qu'en réduit (60 % contre 58 %).
- Attention : c'est un **plafond**. Une vraie partie ne révèle pas les mains ; seule une partie de
  cette information se déduit des cartes que les adversaires choisissent de jouer.

**Décision (règle de l'étape B)** : en mode complet, la déduction des mains adverses devient la
priorité de l'étape C. En mode réduit, elle ne l'est pas : le retard du conseiller vient d'ailleurs
(modèle des adversaires, horizon), à explorer en premier.

### Résultat H6 — nouveau conseiller contre ancien (`reports/validation-moteur-par-lots.json`)

`cards-v2` 32/5/3, simulateur par lots (`impl=sim`) contre l'ancienne simulation (`impl=ref`),
3 × `counting`, 200 donnes de validation par mode, processus CPU.

| Mode | Nouveau | Ancien | Différence appariée |
|---|---|---|---|
| réduit | 57,9 % ± 3,6 | 53,6 % ± 3,5 | +4,3 ± 4,7 (p = 0,07) |
| complet | 33,8 % ± 3,4 | 36,6 % ± 3,3 | −2,8 ± 4,6 (p = 0,24) |

- H6 **confirmée** : aucune différence significative, écarts de signes opposés (bruit). La version GPU
  par lots de H7 donne les mêmes niveaux (57,4 % et 33,9 %).
- Vitesse : 16 ms par décision en arène par lots sur GPU, contre 185 ms pour l'ancienne version
  (×11, sur seulement 80 parties simultanées et CPU chargé). **Étape A validée.**
- Niveau réel du conseiller sur 200 donnes : ≈ 55 à 58 % en réduit, ≈ 34 à 37 % en complet. Les
  mesures précédentes sur 100 donnes (≈ 62 % et 39 %) étaient optimistes.

## Classement Elo — premier pool

`python -m evaluation.ladder` : 6 joueurs, 15 tables × 20 donnes × 4 places par mode.

Mode réduit (1 200 parties) : `conseiller-v2` 1296 [1262 ; 1330], `reseau-victoire-v3` 1202 [1160 ; 1244],
`reseau-v2` 1196 [1173 ; 1219], `counting` 1000 (ancre), `smallest_gap` 965 [932 ; 996], `random` 408 [334 ; 474].

Mode complet (1 200 parties) : `reseau-victoire-v3` 1144 [1120 ; 1173], `reseau-v2` 1117 [1097 ; 1146],
`conseiller-v2` 1112 [1092 ; 1137], `counting` 1000 (ancre), `smallest_gap` 960 [934 ; 986], `random` 411 [346 ; 466].

Lecture : en réduit, le conseiller domine les réseaux seuls (≈ +95 Elo) ; en complet, il ne leur
apporte **rien**. C'est cohérent avec H7 : en complet, il simule des adversaires qui tiennent des cartes
qui ne sont pas en jeu, et sa réflexion perd sa valeur. La déduction des mains en mode complet est
donc la condition pour que le conseiller (et l'expert iteration qui s'appuie sur lui) serve dans ce mode.

## Étape C (mode complet) — hypothèses (écrites avant les mesures)

Constat : en mode complet, le conseiller n'apporte rien au réseau seul (Elo 1112 contre 1117), alors
qu'il domine en réduit. Deux explications possibles, testées séparément :

Remarque : tirer les mains adverses uniformément parmi les cartes inconnues est la bonne loi *a priori*
(chaque carte inconnue a bien 30/90 chances d'être en jeu). Le +26 points de H7 est le prix de
l'information parfaite ; seule la part révélée par les cartes jouées par les adversaires est récupérable.

- H8 (bruit) : en mode complet, les mains possibles sont bien plus variées qu'en réduit ; 32 tirages
  départagent mal les candidates. Le conseiller 128/5/3 gagne plus souvent que le 32/5/3 (p < 0,05).
- H9 (déduction) : pondérer chaque tirage par la vraisemblance des cartes que les adversaires ont déjà
  jouées dans la manche (selon la politique du réseau) fait gagner plus souvent que le tirage uniforme,
  en mode complet (p < 0,05), sans perte en mode réduit.

Validation (graine 5 000 000), 200 donnes, 3 × `counting`, comparaisons appariées, arène par lots sur GPU.

### Diagnostic avant H9 — que révèlent les cartes jouées ? (donnes 9 000 000+, hors validation et test)

40 donnes en mode complet, manche 1, aux tours 2, 4, 6 et 8 ; 2 048 répartitions candidates pondérées
par la vraisemblance selon le réseau `cards-v2`. On compare la probabilité « en jeu » attribuée aux cartes
inconnues réellement en jeu et à celles qui ne le sont pas (sans information : la même, ≈ 0,19).

| Adversaires | Température | P(en jeu) si en jeu | si absente | Gain de log-score par carte |
|---|---|---|---|---|
| `counting` | 1 | 0,209 | 0,191 | −0,21 (trop sûr de lui) |
| `counting` | 8 | 0,204 | 0,192 | +0,004 |
| réseau `cards-v2` | 1 | 0,257 | 0,182 | −0,009 |
| réseau `cards-v2` | 4 | 0,230 | 0,187 | **+0,027** (le meilleur) |

Lecture : les cartes jouées ne renseignent que si l'on sait **comment joue l'adversaire**. Contre des
adversaires qui jouent comme le réseau, on récupère un peu d'information ; contre `counting`, dont le
style diffère, presque rien. Le +26 points de H7 est donc, pour l'essentiel, hors d'atteinte par cette voie.

Décision : H9 telle quelle (vraisemblance selon le réseau, contre `counting`) est suspendue, le
diagnostic prédit un effet nul. Code conservé (`belief=T`, `proposals=k`).

### Résultat H8 — 128 tirages contre 32, mode complet (`reports/validation-tirages-128.json`)

| | 128/5/3 | 32/5/3 | Différence appariée |
|---|---|---|---|
| Victoires | 37,0 % ± 3,2 | 32,7 % ± 3,2 | +4,3 ± 4,2 (p = 0,046 ; 0,09 après Holm sur les tests du jour) |
| Écart de score | −9,8 | −6,6 | **−3,2 ± 1,8 (p = 0,0007)** |
| Têtes par manche | 10,66 | 11,21 | −0,55 ± 0,37 |

H8 **prometteuse mais pas encore établie** : le gain de victoires passe tout juste le seuil seul et pas
après correction de Holm ; l'écart de score, lui, est très net. En mode complet, 32 tirages sont trop
peu : le conseiller choisit en partie au bruit près.

H8 bis (écrite avant) : sur la seconde validation (graine 6 000 000, 200 donnes), le 128/5/3 gagne plus
souvent que le 32/5/3 en mode complet (p < 0,05).

### Résultat H8 bis — reconfirmation (`reports/validation2-tirages-128.json`, graine 6 000 000)

| | 128/5/3 | 32/5/3 | Différence appariée |
|---|---|---|---|
| Victoires | 36,9 % ± 3,4 | 35,6 % ± 3,2 | +1,3 ± 4,3 (p = 0,55) |
| Écart de score | −9,2 | −8,3 | −0,9 ± 1,7 (p = 0,28) |

H8 bis **rejetée** : le gain de la première validation ne se reproduit pas. Sur les deux jeux réunis,
l'effet est au mieux de l'ordre de +2 à +3 points, non démontré. Décision : le Stratège reste à 32
tirages. Plus de tirages ne règle pas le problème du conseiller en mode complet.

## 15/12 — Entraînement sur carte graphique (moteur par lots)

Pas une expérience sur le modèle : un changement d'outil, vérifié avant usage.

- `rl.train --engine sim` (par défaut) : collecte, mise à jour PPO et évaluation sur le simulateur
  par lots, sur GPU. Les décisions de l'apprenant sont gardées en états compacts (~250 octets) et
  réencodées à la mise à jour. Le réseau calcule une seule fois par décision la part commune à
  toutes les cartes (mêmes poids, même résultat ; les modèles existants restent valables).
- Vérifications : `counting` et `smallest_gap` par lots décident comme leur version de référence
  sur toutes les situations testées (3, 4 et 6 joueurs, deux modes, choix de rangée compris) ;
  l'évaluation par lots rejoue les mêmes donnes de validation que `run_benchmark` : avec `cards-v2`
  contre 3 × `counting`, 40 donnes, **160/160 parties identiques dans chaque mode** (56,2 % et
  33,4 % des deux côtés) ; récompenses, statistiques et avantages identiques à l'ancienne collecte.
- Vitesse, mesurée **pendant qu'un jeu occupait la carte à ~90 %** (à refaire carte libre) :

| | Ancien (`victoire-v3`) | Par lots (GPU) |
|---|---|---|
| Parties par itération | 256 | 2 048 |
| Décisions de l'apprenant par itération | 23 500 | 198 000 |
| Durée d'une itération | 27 s | 24 s |
| Évaluation (donnes × 2 modes) | 80 donnes : 85 s | 200 donnes : 10 s |
| Décisions par seconde, évaluations comprises | ~1 100 | ~7 800 |

Conséquence pour les choix de modèles : la validation pendant l'entraînement passe de 60–80 à
200 donnes par mode (IC ≈ ±3 points au lieu de ±5), ce que demandent les règles de preuve.


## Piste 1 — entraîner plus longtemps (hypothèses écrites avant le lancement)

Question : la recette actuelle a-t-elle encore de la marge ? `cards-v2` n'a vu que 2,4 M décisions
(27 min), `victoire-v3` 3,3 M. Avec le moteur par lots, on peut lui en donner dix fois plus.

Entraînement `long-v1` :

```bash
python -m rl.train --run long-v1 --init checkpoints/cards-v2/best.pt --iterations 150 \
    --value-warmup 10 --lam 0.8 --lr 3e-4 --ent-coef 0.005
```

Moteur par lots (GPU), 2 048 parties par itération (≈ 30 M décisions au total), objectif victoire
(récompense relative + bonus de victoire), deux modes, 4 joueurs. Adversaires : `counting` ×2,
`smallest_gap`, `random` et les 5 dernières versions figées. Validation toutes les 10 itérations sur
200 donnes par mode (graine 5 000 000), `best-<mode>.pt` gardé pour chaque mode. `--lr 3e-4` au lieu
de 2e-4 : à 2e-4, l'essai du moteur par lots donnait un KL de 0,001 à 0,002, sous la zone saine.
Arrêt : règle du protocole (aucun nouveau meilleur pendant 8 évaluations).

- **H10** : `long-v1/best-reduced.pt` (réseau seul) gagne plus souvent que `cards-v2` (réseau seul)
  en mode réduit.
- **H11** : `long-v1/best-full.pt` gagne plus souvent que `cards-v2` en mode complet.

Mesure : comparaison appariée, 200 donnes, 3 × `counting`, sur la **seconde validation (graine
6 000 000)** : la graine 5 000 000 sert à choisir l'itération, donc surestime le candidat retenu.
Seuil : p < 0,05 après correction de Holm sur H10 et H11. Les donnes de test ne sont pas touchées.

Lecture prévue : si les deux échouent, la recette plafonne ; le gain devra venir d'ailleurs (piste 3,
le conseiller comme professeur ; ou la ligue d'adversaires). Si l'une réussit, la direction est bonne
pour ce mode : entraînement plus long, puis spécialisation par mode (étape 2).

### Résultat H10 et H11 — `long-v1` contre `cards-v2` (`reports/validation2-long-v1-*.json`)

Entraînement : 150 itérations, 29,4 M décisions, 29 min (GPU libre, ~25 000 décisions/s).
Validation pendant l'entraînement (graine 5 000 000) : réduit 52 % → 56 % (record à l'itération 130,
progression lente mais régulière depuis l'itération 80) ; complet 35 % → 44 % (records aux itérations
40 et 140, oscillations entre 37 et 44 % entre les deux). Retenus : `best-reduced` (it. 130),
`best-full` (it. 140).

Seconde validation (graine 6 000 000), 200 donnes, 3 × `counting`, comparaisons appariées :

| Mode | `long-v1` | `cards-v2` | Victoires (apparié) | Écart de score | Têtes/manche |
|---|---|---|---|---|---|
| réduit | 58,9 % ± 3,5 | 49,5 % ± 3,6 | **+9,4 ± 4,7 (p = 0,00011)** | −4,1 ± 1,6 (p = 6·10⁻⁷) | −0,53 ± 0,31 |
| complet | 46,3 % ± 3,5 | 36,4 % ± 3,4 | **+9,9 ± 4,4 (p = 1,1·10⁻⁵)** | −4,2 ± 1,8 (p = 8·10⁻⁶) | −0,52 ± 0,38 |

Holm sur H10 et H11 : p corrigées 0,00011 et 2·10⁻⁵. **H10 et H11 confirmées.**

- Premier gain démontré du réseau seul depuis `cards-v2`, dans les deux modes. Ma prédiction (pas de
  gain en réduit) était fausse : le gain réduit, petit en validation 1, est net en validation 2.
- La recette ne plafonnait pas : il lui manquait du volume (10× plus de décisions) et une validation
  plus précise (200 donnes au lieu de 60–80). En fin d'entraînement, le réduit montait encore et le
  KL (0,0009) disait une politique presque figée, faute de taux d'apprentissage (décroissance linéaire).
- Les têtes ramassées pendant l'entraînement ont augmenté (9,9 → 10,9) alors que le niveau contre
  `counting` montait : les versions figées du pool progressent, c'était un signe de pool plus fort.
- Pas encore mesuré : les donnes de test, le conseiller construit sur `long-v1`, le classement Elo.

## Piste 1, suite — `long-v2` (hypothèses écrites avant le lancement)

`long-v1` montait encore en fin d'entraînement (réduit) et son KL final (0,0009) disait une politique
figée par la décroissance du taux d'apprentissage, pas un plateau. On repart de `long-v1/best.pt`
(itération 140, meilleure moyenne des deux modes) avec un taux d'apprentissage remis à 3e-4 et deux
fois plus d'itérations.

```bash
python -m rl.train --run long-v2 --init checkpoints/long-v1/best.pt --iterations 300 \
    --lam 0.8 --lr 3e-4 --ent-coef 0.005
```

Même recette que `long-v1` (moteur par lots, 2 048 parties par itération, ≈ 59 M décisions), sans
préchauffage de la valeur (même objectif que le modèle de départ). Arrêt : règle du protocole.

- **H12** : `long-v2/best-reduced.pt` gagne plus souvent que `long-v1/best-reduced.pt` en mode réduit.
- **H13** : `long-v2/best-full.pt` gagne plus souvent que `long-v1/best-full.pt` en mode complet.

Mesure : comparaisons appariées, 200 donnes, 3 × `counting`, seconde validation (graine 6 000 000).
Seuil : p < 0,05 après Holm sur H12 et H13. Remarque : la graine 6 000 000 a déjà servi à accepter
`long-v1` ; la réutiliser pour la génération suivante reste conforme au protocole, mais à chaque
réemploi elle s'use un peu : le test final (graine 1 000 000) reste la preuve.

Lecture prévue : si les deux échouent, `long-v1` est le plateau de cette recette ; on passe au
conseiller sur `long-v1` puis à la piste 3. Sinon, le nouveau modèle remplace `long-v1`.

### Résultat H12 et H13 — `long-v2` contre `long-v1` (`reports/validation2-long-v2-*.json`)

Entraînement arrêté à l'itération 110 à la demande (cinq évaluations sans record ; la règle du
protocole en demandait huit). Validation 1 (graine 5 000 000) : records à l'itération 60 en réduit
(60,6 %, départ 55 %) et 50 en complet (46,3 %, départ 44 %). Retenus : `best-reduced` (it. 60),
`best-full` (it. 50).

Seconde validation (graine 6 000 000), 200 donnes, 3 × `counting`, comparaisons appariées :

| Mode | `long-v2` | `long-v1` | Victoires (apparié) | Écart de score |
|---|---|---|---|---|
| réduit | 59,1 % ± 3,3 | 58,9 % ± 3,5 | +0,2 ± 4,2 (p = 0,91) | −0,3 ± 1,4 (p = 0,71) |
| complet | 45,9 % ± 3,6 | 46,3 % ± 3,5 | −0,4 ± 3,9 (p = 0,83) | −0,8 ± 1,5 (p = 0,30) |

**H12 et H13 rejetées** : aucune différence. `long-v1` reste le champion.

- Le +6 points de la validation 1 en réduit était du bruit de sélection (maximum de 6 évaluations
  à ±3 points), plus une part de chance de ces donnes-là. Leçon déjà vue avec `victoire-v3`, à garder :
  un record en validation 1, même net, ne vaut rien avant la validation 2.
- Avec cette recette, `long-v1` (≈ 30 M décisions) est un plateau : 20 M décisions de plus, taux
  d'apprentissage relancé, n'ont rien changé. Le gain doit maintenant venir d'ailleurs.

## Conseiller sur `long-v1` (hypothèses écrites avant les mesures)

Le conseiller n'apprend rien : il utilise le réseau. Un réseau plus fort doit donner un conseiller
plus fort, mais l'écart conseiller − réseau peut aussi se réduire. Réglages du Stratège (32/5/3,
`margin=0`), `long-v1/best-reduced.pt` en réduit et `long-v1/best-full.pt` en complet.

- **H14** : en réduit, le conseiller `long-v1` gagne plus souvent que le réseau `long-v1` seul.
- **H15** : idem en complet.
- **H16** : en réduit, le conseiller `long-v1` gagne plus souvent que le conseiller `cards-v2`
  (le Stratège actuel du site).
- **H17** : idem en complet.

Validation (graine 5 000 000 : aucun réglage du conseiller n'y est choisi), 200 donnes, 3 × `counting`,
comparaisons appariées, arène par lots sur GPU. Seuil : p < 0,05 après Holm sur H14 à H17.
Prédiction : H16 et H17 confirmées ; H14 confirmée avec un écart plus petit que +8 points ; H15
incertaine (en complet, le conseiller n'apportait rien à `cards-v2`).

### Résultat H14 à H17 — conseiller `long-v1` (`reports/validation-conseiller-long-v1*.json`)

Validation (graine 5 000 000), 200 donnes, 3 × `counting`, réglages du Stratège (32/5/3), arène par
lots sur GPU (16 min pour les quatre comparaisons).

| Mode | Conseiller `long-v1` | Réseau `long-v1` | Conseiller `cards-v2` |
|---|---|---|---|
| réduit | 58,2 % ± 3,4 | 55,8 % ± 3,2 | 57,4 % ± 3,4 |
| complet | 38,6 % ± 3,4 | 44,0 % ± 3,5 | 33,5 % ± 3,3 |

| Hypothèse | Victoires (apparié) | Écart de score (apparié) |
|---|---|---|
| H14 réduit, conseiller vs réseau | +2,4 ± 4,8 (p = 0,32) | −1,9 ± 1,6 (p = 0,016) |
| H15 complet, conseiller vs réseau | **−5,5 ± 4,8 (p = 0,025)** | +2,5 ± 2,0 (p = 0,017) |
| H16 réduit, conseiller `long-v1` vs `cards-v2` | +0,8 ± 4,8 (p = 0,75) | −0,2 ± 1,6 (p = 0,83) |
| H17 complet, conseiller `long-v1` vs `cards-v2` | +5,0 ± 4,8 (p = 0,038) | −1,7 ± 1,9 (p = 0,081) |

Holm sur H14 à H17 : **aucune confirmée** (H17 : 0,038 × 3 rangs restants > 0,05 ; H15 va dans le
sens contraire de l'hypothèse).

- **Réduit** : le réseau `long-v1` a rejoint le niveau des conseillers en victoires ; le conseiller n'y
  ajoute plus de victoires démontrées (+8,3 points avec `cards-v2`, +2,4 ici), seulement un écart de
  score un peu meilleur (mesure secondaire, non retenue comme preuve). Le taux de victoire contre
  `counting` semble saturer vers 56–58 % sur ces donnes.
- **Complet** : le conseiller fait **moins bien** que le réseau seul (−5,5 points, observation hors
  hypothèse, cohérente avec H7 : il simule des mains qui contiennent des cartes absentes du jeu).
  Le meilleur joueur disponible en complet est le réseau `long-v1` seul.
- Conséquence pour l'assistant (règle de l'étape 5) : en complet, conseiller avec le réseau seul ;
  en réduit, réseau `long-v1` ou conseiller `long-v1`, à égalité en victoires.
- Conséquence pour la piste 3 (le conseiller comme professeur) : en réduit, le professeur n'a presque
  plus d'avance sur l'élève ; en complet, il est moins bon. Telle quelle, elle a peu à apporter. Il
  faudrait d'abord un conseiller plus fort (horizon plus long, déduction des mains).

### Classement Elo avec `long-v1` (`reports/classement/`) — mesure descriptive

Pas une hypothèse : l'échelle de l'étape 6, complétée. Ajout de `reseau-long-v1` et
`conseiller-long-v1` (32/5/3), 15 tables chacun, tables de 4 mélangées, donnes de la graine 7 000 000.
Bradley-Terry sur les duels « qui finit devant l'autre », Compteur fixé à 1000, intervalles par
bootstrap sur les donnes. 3 600 parties par paquet.

| Joueur | Réduit | Complet |
|---|---|---|
| Conseiller `long-v1` | **1386** [1360 ; 1414] | **1182** [1167 ; 1201] |
| Conseiller `cards-v2` | 1330 [1307 ; 1354] | 1143 [1127 ; 1165] |
| Réseau `long-v1` | 1223 [1205 ; 1245] | 1177 [1163 ; 1191] |
| Réseau `victoire-v3` | 1178 [1153 ; 1205] | 1150 [1136 ; 1167] |
| Réseau `cards-v2` | 1172 [1155 ; 1190] | 1130 [1115 ; 1150] |
| Compteur | 1000 | 1000 |
| Écart | 967 | 961 |
| Hasard | 373 | 411 |

Duels directs conseiller `long-v1` contre réseau `long-v1` : 75 % sur 1 200 en réduit, 51 % sur 1 120
en complet.

- **Réduit** : à des tables mélangées, le conseiller garde une nette avance sur le réseau seul
  (+163 points), alors que contre trois Compteurs ils étaient à égalité en victoires (H14). Contre des
  Compteurs, le taux de victoire sature ; face à des adversaires forts, la simulation paie encore.
- **Complet** : égalité entre conseiller et réseau `long-v1` ; le recul du conseiller vu en H15 (contre
  trois Compteurs) ne se retrouve pas ici.
- Conséquence pour le site : le Stratège `long-v1` redevient le conseil par défaut (Jouer et
  Assistant) ; l'Elo, par paquet, remplace les « % contre 3 Compteurs » dans la liste des bots et range
  leurs niveaux ; l'échelle est affichée en tête de la page Évaluations.
