import torch
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List

@dataclass
class PhylosGenome:
    """
    Evolvable recipe defining the architecture, learning rules, routing,
    and developmental schedules of a PhylosBrain. Optimized via CMA-ES/MAP-Elites.
    """
    # Unique genome identifier
    genome_id: str = "ancestor_0"

    # Module capacities and layer dims
    sensory_depth: int = 3                # V1 -> V2 -> IT layers (2 to 6)
    sensory_width_mult: float = 1.0       # Width multiplier (0.5 to 2.0)
    prefrontal_slots: int = 4             # Working memory slot count (2 to 8)
    prefrontal_horizon: int = 3           # Planning rollout depth (1 to 10)
    hippocampus_sparsity_k: int = 15      # Top-k activations in Dentate Gyrus (5 to 50)
    hippocampus_memory_size: int = 1000   # Max stored episodes in CA3 (100 to 10000)
    limbic_drive_count: int = 3           # Number of homeostatic drives (hunger, energy, etc.)
    cerebellum_granule_expansion: int = 8  # Expansion factor for granule cells (4 to 20)
    basal_ganglia_habits: int = 10        # Max habit templates stored (5 to 50)
    
    # Global training constants
    base_learning_rate: float = 1e-3      # Global gradient learning rate (1e-5 to 1e-2)
    hebbian_rate: float = 1e-2            # Local Hebbian learning rate (1e-4 to 1e-1)
    target_sparsity: float = 0.03         # Target activation sparsity (0.01 to 0.10)
    pruning_threshold: float = 0.005       # Saliency threshold for weight pruning (0.001 to 0.10)
    router_temperature: float = 0.2       # Sinkhorn-Knopp attention temperature (0.05 to 1.0)
    
    # Developmental schedules
    growth_rate: float = 0.05             # Rate of module capacity growth (0.01 to 0.5)
    critical_period_decay: float = 0.1    # Decay rate of plasticity multipliers (0.01 to 0.5)
    
    # Innate priors
    edge_detector_strength: float = 1.0   # Fixed V1 Gabor initialization multiplier (0.1 to 3.0)
    object_permanence_bias: float = 0.5   # Memory retention strength in CA3 attractor (0.0 to 1.0)
    social_approach_bias: float = 0.1     # Innate Limbic valence approach weight (-1.0 to 1.0)
    
    # Dynamic routing connectivity prior weights
    # [n_modules x n_modules] connectivity bias
    routing_priors: List[List[float]] = field(
        default_factory=lambda: [[0.0] * 7 for _ in range(7)]
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes genome to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhylosGenome":
        """Loads genome from a dictionary."""
        return cls(**data)

    def serialize(self, filepath: str) -> None:
        """Saves genome configuration as a JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def deserialize(cls, filepath: str) -> "PhylosGenome":
        """Loads genome configuration from a JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def mutate(self, rate: float = 0.1, scale: float = 0.1) -> "PhylosGenome":
        """
        Creates a mutated copy of this genome.
        Continuous values are perturbed with Gaussian noise; discrete parameters
        are randomly incremented/decremented.
        """
        mutated = PhylosGenome(
            genome_id=f"mutant_{self.genome_id.split('_')[-1]}_{torch.randint(0, 100000, (1,)).item()}"
        )
        
        # Helper for continuous parameters
        def mutate_val(val: float, val_min: float, val_max: float) -> float:
            if torch.rand((1,)).item() < rate:
                noise = torch.randn((1,)).item() * scale * (val_max - val_min)
                return max(val_min, min(val_max, val + noise))
            return val

        # Helper for discrete parameters
        def mutate_int(val: int, val_min: int, val_max: int) -> int:
            if torch.rand((1,)).item() < rate:
                change = 1 if torch.rand((1,)).item() > 0.5 else -1
                return max(val_min, min(val_max, val + change))
            return val

        # Apply mutations
        mutated.sensory_depth = mutate_int(self.sensory_depth, 2, 6)
        mutated.sensory_width_mult = mutate_val(self.sensory_width_mult, 0.5, 2.0)
        mutated.prefrontal_slots = mutate_int(self.prefrontal_slots, 2, 8)
        mutated.prefrontal_horizon = mutate_int(self.prefrontal_horizon, 1, 10)
        mutated.hippocampus_sparsity_k = mutate_int(self.hippocampus_sparsity_k, 5, 50)
        mutated.hippocampus_memory_size = mutate_int(self.hippocampus_memory_size, 100, 10000)
        mutated.limbic_drive_count = mutate_int(self.limbic_drive_count, 3, 8)
        mutated.cerebellum_granule_expansion = mutate_int(self.cerebellum_granule_expansion, 4, 20)
        mutated.basal_ganglia_habits = mutate_int(self.basal_ganglia_habits, 5, 50)
        
        mutated.base_learning_rate = mutate_val(self.base_learning_rate, 1e-5, 1e-2)
        mutated.hebbian_rate = mutate_val(self.hebbian_rate, 1e-4, 1e-1)
        mutated.target_sparsity = mutate_val(self.target_sparsity, 0.01, 0.10)
        mutated.pruning_threshold = mutate_val(self.pruning_threshold, 0.001, 0.10)
        mutated.router_temperature = mutate_val(self.router_temperature, 0.05, 1.0)
        
        mutated.growth_rate = mutate_val(self.growth_rate, 0.01, 0.5)
        mutated.critical_period_decay = mutate_val(self.critical_period_decay, 0.01, 0.5)
        
        mutated.edge_detector_strength = mutate_val(self.edge_detector_strength, 0.1, 3.0)
        mutated.object_permanence_bias = mutate_val(self.object_permanence_bias, 0.0, 1.0)
        mutated.social_approach_bias = mutate_val(self.social_approach_bias, -1.0, 1.0)

        # Mutate routing priors
        mutated.routing_priors = [
            [
                mutate_val(self.routing_priors[i][j], -2.0, 2.0)
                for j in range(len(self.routing_priors[0]))
            ]
            for i in range(len(self.routing_priors))
        ]
        
        return mutated
