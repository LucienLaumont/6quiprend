"""Comparaison appariée de deux joueurs évalués sur les MÊMES donnes.

Pour chaque donne, on calcule la différence A - B (victoires, écart de score, têtes par
manche), puis la moyenne de ces différences, son intervalle de confiance à 95 % et une
p-valeur bilatérale. Apparier élimine la chance de la distribution, commune aux deux :
c'est bien plus sensible que de comparer deux taux de victoire indépendants.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from statistics import mean

from .benchmark import BenchmarkResult, Metric


@dataclass
class PairedComparison:
    a: str
    b: str
    deals: int
    win_diff: Metric  # > 0 : A gagne plus souvent
    score_gap_diff: Metric  # < 0 : A finit plus loin devant ses adversaires
    heads_diff: Metric  # < 0 : A ramasse moins
    p_value_win: float  # bilatérale, H0 : même taux de victoire
    p_value_score: float

    def summary(self) -> str:
        return (
            f"Comparaison appariée {self.a}  vs  {self.b} ({self.deals} donnes communes)\n"
            f"  victoires      {self.win_diff.mean:+.1%} ± {self.win_diff.ci95:.1%}   (p = {self.p_value_win:.2g})\n"
            f"  écart de score {self.score_gap_diff}   (p = {self.p_value_score:.2g}, négatif = A meilleur)\n"
            f"  têtes/manche   {self.heads_diff}   (négatif = A ramasse moins)"
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _two_sided(m: Metric) -> float:
    se = m.ci95 / 1.96
    if not se or math.isnan(se):
        return float("nan")
    return math.erfc(abs(m.mean) / se / math.sqrt(2))


def compare(a: BenchmarkResult, b: BenchmarkResult) -> PairedComparison:
    if (a.opponent, a.n_players, a.mode, a.target) != (b.opponent, b.n_players, b.mode, b.target):
        raise ValueError("Les deux évaluations doivent porter sur les mêmes conditions")

    def by_deal(res: BenchmarkResult) -> dict[int, list]:
        d = defaultdict(list)
        for r in res.records:
            d[r.deal].append(r)
        return d

    da, db = by_deal(a), by_deal(b)
    deals = sorted(set(da) & set(db))
    if len(deals) < 2:
        raise ValueError("Pas assez de donnes communes")

    def diff(f) -> Metric:
        return Metric.from_deals([mean(f(r) for r in da[d]) - mean(f(r) for r in db[d]) for d in deals])

    win = diff(lambda r: r.win)
    score = diff(lambda r: r.score - r.opp_mean_score)
    return PairedComparison(
        a=a.candidate,
        b=b.candidate,
        deals=len(deals),
        win_diff=win,
        score_gap_diff=score,
        heads_diff=diff(lambda r: r.heads_per_round),
        p_value_win=_two_sided(win),
        p_value_score=_two_sided(score),
    )
