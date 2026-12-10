from dataclasses import dataclass


@dataclass
class Params:
    # network params
    n_nodes: int = 1000
    n_communities: int = 4
    avg_degree: float = 10.0
    power_law_exp: float = 2.5
    frac_internal_edges: float = 0.65
    weight_a: float = 2.0
    weight_b: float = 2.0

    # dissemination params
    base_sharing_prob: float = 0.2
    verification_by_step_prob: float = 0.15
    susceptibility: float = 1.0
    initial_node_frac: float = 0.01

    # opinion
    confidence_threshold: float = 0.5
    converge_intensity: float = 0.3
    misinformation_displacement: float = 0.3

    # moderation
    mod_strategy: str = "none"
    mod_delay: int = 3
    removed_nodes: int = 10
    max_removed_frac: float = 0.10

    # execution
    t: int = 150
    seed: int = 0


LEVELS = {
    "frac_internal_edges": [0.40, 0.65, 0.90],
    "mod_delay": [1, 3, 6, 10],
    "mod_strategy": ["none", "random", "high_degree", "reactive"],
    "base_sharing_prob": [0.1, 0.2],
}