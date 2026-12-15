from .base import Agent
from .heuristic import CountingAgent, RandomAgent, SmallestGapAgent

AGENT_NAMES = ("random", "smallest_gap", "counting")


def make_agent(name: str, seed: int | None = None) -> Agent:
    """Crée un joueur par son nom ; « rl:chemin/vers/modele.pt » charge une IA entraînée."""
    if name.startswith("rl:"):
        from rl.agent import RLAgent  # import tardif : torch n'est requis que pour l'IA

        return RLAgent.from_checkpoint(name[3:], seed=seed)
    if name.startswith("search:"):
        # « search:chemin/best.pt?samples=32&horizon=3&top_k=5&margin=1 » (+ impl=ref, oracle=1, device=cuda, belief=1&proposals=8)
        from urllib.parse import parse_qsl

        from rl.search import SearchAgent

        path, _, query = name[7:].partition("?")
        kinds = {"margin": float, "belief": float, "impl": str, "device": str, "oracle": lambda v: bool(int(v))}
        params = {k: kinds.get(k, int)(v) for k, v in parse_qsl(query)}
        return SearchAgent.from_checkpoint(path, seed=seed, **params)
    if name == "random":
        return RandomAgent(seed)
    if name == "smallest_gap":
        return SmallestGapAgent()
    if name == "counting":
        return CountingAgent()
    raise ValueError(f"Joueur inconnu : {name} (disponibles : {', '.join(AGENT_NAMES)})")


__all__ = ["AGENT_NAMES", "Agent", "CountingAgent", "RandomAgent", "SmallestGapAgent", "make_agent"]
