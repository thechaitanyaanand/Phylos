import torch
import random
from typing import Dict, Any, List
from phylos.core.genome import PhylosGenome

# Bounds and types for self-adaptive parameter clamping
GENOME_BOUNDS = {
    "sensory_depth": (2, 6, int),
    "sensory_width_mult": (0.5, 2.0, float),
    "prefrontal_slots": (2, 8, int),
    "prefrontal_horizon": (1, 10, int),
    "hippocampus_sparsity_k": (5, 50, int),
    "hippocampus_memory_size": (100, 10000, int),
    "limbic_drive_count": (3, 8, int),
    "cerebellum_granule_expansion": (4, 20, int),
    "basal_ganglia_habits": (5, 50, int),
    "base_learning_rate": (1e-5, 1e-2, float),
    "hebbian_rate": (1e-4, 1e-1, float),
    "target_sparsity": (0.01, 0.10, float),
    "pruning_threshold": (0.001, 0.10, float),
    "router_temperature": (0.05, 1.0, float),
    "growth_rate": (0.01, 0.5, float),
    "critical_period_decay": (0.01, 0.5, float),
    "edge_detector_strength": (0.1, 3.0, float),
    "object_permanence_bias": (0.0, 1.0, float),
    "social_approach_bias": (-1.0, 1.0, float),
}

def uniform_crossover(parent1: PhylosGenome, parent2: PhylosGenome, rate: float = 0.5) -> PhylosGenome:
    """
    Performs uniform crossover between two parent genomes.
    
    For each parameter field, with probability `rate` (default 0.5), we select the 
    value from parent2; otherwise, we select the value from parent1.
    For 2D list parameters (specifically routing_priors), crossover is applied element-wise.
    
    Args:
        parent1: The first parent genome.
        parent2: The second parent genome.
        rate: Crossover probability for choosing parent2's gene.
        
    Returns:
        A new PhylosGenome representing the child of parent1 and parent2.
    """
    child_id = f"crossover_{parent1.genome_id.split('_')[-1]}_{parent2.genome_id.split('_')[-1]}_{random.randint(0, 100000)}"
    child = PhylosGenome(genome_id=child_id)
    
    # 1. Crossover scalar fields
    for field in GENOME_BOUNDS.keys():
        val1 = getattr(parent1, field)
        val2 = getattr(parent2, field)
        if random.random() < rate:
            setattr(child, field, val2)
        else:
            setattr(child, field, val1)
            
    # 2. Crossover 2D routing priors list
    rp1 = parent1.routing_priors
    rp2 = parent2.routing_priors
    rows = len(rp1)
    cols = len(rp1[0]) if rows > 0 else 0
    child_rp = []
    for r in range(rows):
        row_list = []
        for c in range(cols):
            if random.random() < rate:
                row_list.append(rp2[r][c])
            else:
                row_list.append(rp1[r][c])
        child_rp.append(row_list)
    child.routing_priors = child_rp
    
    # 3. Propagate and crossover adaptive mutation parameters
    scale1 = getattr(parent1, "mutation_scale", 0.1)
    scale2 = getattr(parent2, "mutation_scale", 0.1)
    rate1 = getattr(parent1, "mutation_rate", 0.1)
    rate2 = getattr(parent2, "mutation_rate", 0.1)
    
    child.mutation_scale = scale2 if random.random() < rate else scale1
    child.mutation_rate = rate2 if random.random() < rate else rate1
    
    return child

def adaptive_gaussian_mutation(
    genome: PhylosGenome,
    scale_step: float = 0.1,
    rate_step: float = 0.02,
    min_scale: float = 0.001,
    max_scale: float = 1.0,
    min_rate: float = 0.01,
    max_rate: float = 0.5
) -> PhylosGenome:
    """
    Performs self-adaptive Gaussian mutation on the genome.
    
    First adapts the genome's internal mutation scale (sigma) and mutation rate (p)
    using meta-mutation (log-normal self-adaptation for scale, additive for rate),
    then uses them to perform mutation on continuous and discrete fields.
    
    Args:
        genome: The parent genome to mutate.
        scale_step: Standard deviation of noise added to log(scale).
        rate_step: Standard deviation of noise added to mutation rate.
        min_scale: Lower bound for the mutation scale.
        max_scale: Upper bound for the mutation scale.
        min_rate: Lower bound for the mutation rate.
        max_rate: Upper bound for the mutation rate.
        
    Returns:
        A new mutated copy of the input genome with updated self-adaptive parameters.
    """
    # 1. Retrieve or initialize adaptive mutation parameters
    mutation_scale = getattr(genome, "mutation_scale", 0.1)
    mutation_rate = getattr(genome, "mutation_rate", 0.1)
    
    # 2. Mutate self-adaptive parameters
    scale_noise = torch.randn(1).item()
    new_scale = mutation_scale * torch.exp(torch.tensor(scale_step * scale_noise)).item()
    new_scale = max(min_scale, min(max_scale, new_scale))
    
    rate_noise = torch.randn(1).item()
    new_rate = mutation_rate + rate_step * rate_noise
    new_rate = max(min_rate, min(max_rate, new_rate))
    
    # 3. Create mutated copy
    mutated = PhylosGenome(
        genome_id=f"mutant_{genome.genome_id.split('_')[-1]}_{torch.randint(0, 100000, (1,)).item()}"
    )
    
    # Helpers for mutation
    def mutate_val(val: float, val_min: float, val_max: float) -> float:
        if torch.rand((1,)).item() < new_rate:
            noise = torch.randn((1,)).item() * new_scale * (val_max - val_min)
            return max(val_min, min(val_max, val + noise))
        return val

    def mutate_int(val: int, val_min: int, val_max: int) -> int:
        if torch.rand((1,)).item() < new_rate:
            change = 1 if torch.rand((1,)).item() > 0.5 else -1
            return max(val_min, min(val_max, val + change))
        return val

    # Apply mutations to the continuous/discrete parameters
    for field, (f_min, f_max, f_type) in GENOME_BOUNDS.items():
        original_val = getattr(genome, field)
        if f_type is int:
            setattr(mutated, field, mutate_int(original_val, f_min, f_max))
        else:
            setattr(mutated, field, mutate_val(original_val, f_min, f_max))

    # Mutate routing priors element-wise
    mutated.routing_priors = [
        [
            mutate_val(genome.routing_priors[i][j], -2.0, 2.0)
            for j in range(len(genome.routing_priors[0]))
        ]
        for i in range(len(genome.routing_priors))
    ]
    
    # 4. Attach the updated self-adaptive mutation parameters
    mutated.mutation_scale = new_scale
    mutated.mutation_rate = new_rate
    
    return mutated
