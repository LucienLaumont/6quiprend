from .base import Agent
from .heuristic import CountingAgent, RandomAgent, SmallestGapAgent

AGENT_NAMES = ("random", "smallest_gap", "counting")


def make_agent(name: str, seed: int | None = None) -> Agent:
    """Crée un joueur par son nom ; « rl:chemin/vers/modele.pt » charge une IA entraînée."""
    if name.startswith("rl:"):
        from rl.agent import RLAgent  # import tardif : torch n'est requis que pour l'IA

        return RLAgent.from_checkpoint(name[3:], seed=seed)
    if name == "random":
        return RandomAgent(seed)
    if name == "smallest_gap":
        return SmallestGapAgent()
    if name == "counting":
        return CountingAgent()
    raise ValueError(f"Joueur inconnu : {name} (disponibles : {', '.join(AGENT_NAMES)})")


__all__ = ["AGENT_NAMES", "Agent", "CountingAgent", "RandomAgent", "SmallestGapAgent", "make_agent"]
