import math
import random
from typing import List, Dict, Any
from phylos.core.genome import PhylosGenome

def dominates(obj1: List[float], obj2: List[float]) -> bool:
    """
    Returns True if obj1 Pareto-dominates obj2 (assuming all objectives are maximized).
    
    obj1 dominates obj2 if:
    1. For all k, obj1[k] >= obj2[k]
    2. For at least one k, obj1[k] > obj2[k]
    
    Args:
        obj1: First objective vector.
        obj2: Second objective vector.
    """
    better = False
    for o1, o2 in zip(obj1, obj2):
        if o1 < o2:
            return False
        if o1 > o2:
            better = True
    return better

def pareto_non_dominated_sort(objectives_list: List[List[float]]) -> List[List[int]]:
    """
    Performs fast non-dominated sorting on a list of objective vectors.
    
    Args:
        objectives_list: A list of objective vectors (maximizing all values).
        
    Returns:
        A list of frontiers, where each frontier is a list of indices into the 
        original objectives list. Frontier 0 is the best (non-dominated), 
        Frontier 1 is the next, etc.
    """
    n = len(objectives_list)
    n_dominated = [0] * n
    dominates_set = [[] for _ in range(n)]
    
    frontiers = [[]]
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives_list[i], objectives_list[j]):
                dominates_set[i].append(j)
            elif dominates(objectives_list[j], objectives_list[i]):
                n_dominated[i] += 1
                
        if n_dominated[i] == 0:
            frontiers[0].append(i)
            
    curr_frontier = 0
    while len(frontiers[curr_frontier]) > 0:
        next_frontier = []
        for i in frontiers[curr_frontier]:
            for j in dominates_set[i]:
                n_dominated[j] -= 1
                if n_dominated[j] == 0:
                    next_frontier.append(j)
        curr_frontier += 1
        frontiers.append(next_frontier)
        
    # Remove the last empty frontier if it was added
    if len(frontiers[-1]) == 0:
        frontiers.pop()
        
    return frontiers

def get_normalized_hyperparameter_vector(genome: PhylosGenome) -> List[float]:
    """
    Constructs a normalized 1D vector of all continuous and discrete 
    hyperparameters (including routing priors) for distance calculation.
    
    Args:
        genome: The PhylosGenome instance to normalize.
    """
    from phylos.evolution.operators import GENOME_BOUNDS
    vec = []
    # 1. Normalize and append standard fields
    for field, (f_min, f_max, _) in GENOME_BOUNDS.items():
        val = getattr(genome, field)
        norm = (val - f_min) / (f_max - f_min + 1e-8)
        vec.append(norm)
    # 2. Normalize and append routing priors
    for r in range(len(genome.routing_priors)):
        for c in range(len(genome.routing_priors[0])):
            val = genome.routing_priors[r][c]
            norm = (val - (-2.0)) / (2.0 - (-2.0))
            vec.append(norm)
    return vec

def compute_sharing_coefficients(genomes: List[PhylosGenome], sigma_share: float = 2.0) -> List[float]:
    """
    Computes sharing coefficients for a list of genomes based on hyperparameter similarity.
    
    The sharing coefficient for genome i is:
    s_i = sum_j (1 - dist(i, j) / sigma_share) for dist(i, j) < sigma_share
    
    Args:
        genomes: List of PhylosGenome objects.
        sigma_share: Hyperparameter sharing threshold (niche radius).
        
    Returns:
        A list of float sharing coefficients (1.0 or greater).
    """
    n = len(genomes)
    if n == 0:
        return []
    
    # Precompute vectors
    vectors = [get_normalized_hyperparameter_vector(g) for g in genomes]
    
    sharing_coeffs = []
    for i in range(n):
        s_i = 0.0
        v_i = vectors[i]
        for j in range(n):
            v_j = vectors[j]
            # Euclidean distance
            dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(v_i, v_j)))
            if dist < sigma_share:
                s_i += 1.0 - (dist / sigma_share)
        # Ensure sharing coeff is at least 1.0 (self-sharing distance is 0, adding 1.0)
        sharing_coeffs.append(max(1.0, s_i))
    return sharing_coeffs

def tournament_select(
    population: List[PhylosGenome],
    objectives_list: List[List[float]],
    num_selections: int,
    tournament_size: int = 4,
    sigma_share: float = 2.0
) -> List[PhylosGenome]:
    """
    Performs multi-objective tournament selection on a population of genomes.
    
    Uses Pareto non-dominated rank as the primary key, and fitness sharing
    (sharing coefficient based on hyperparameter similarity) as the secondary key.
    Genomes in less crowded hyperparameter niches (smaller sharing coefficient)
    are preferred to maintain phenotypic diversity.
    
    Args:
        population: List of PhylosGenome objects.
        objectives_list: List of objective vectors (one per genome).
        num_selections: Number of genomes to select.
        tournament_size: Number of candidates in each tournament.
        sigma_share: Sharing radius for hyperparameter similarity.
        
    Returns:
        List of selected PhylosGenome objects.
    """
    n = len(population)
    if n == 0 or num_selections == 0:
        return []
    
    # 1. Compute Pareto frontiers
    frontiers = pareto_non_dominated_sort(objectives_list)
    
    # 2. Assign ranks based on frontiers (lower rank is better, rank 0 is best)
    ranks = [0] * n
    for rank_idx, frontier in enumerate(frontiers):
        for idx in frontier:
            ranks[idx] = rank_idx
            
    # 3. Compute sharing coefficients
    sharing_coeffs = compute_sharing_coefficients(population, sigma_share=sigma_share)
    
    selected = []
    for _ in range(num_selections):
        # Sample tournament candidates
        candidates = random.sample(range(n), min(tournament_size, n))
        
        # Select best candidate
        # Primary key: rank (minimize rank)
        # Secondary key: sharing coefficient (minimize sharing coefficient)
        best_candidate = candidates[0]
        for c in candidates[1:]:
            # Compare ranks
            if ranks[c] < ranks[best_candidate]:
                best_candidate = c
            elif ranks[c] == ranks[best_candidate]:
                # Tie-breaker: prefer the candidate with lower sharing coefficient
                if sharing_coeffs[c] < sharing_coeffs[best_candidate]:
                    best_candidate = c
                    
        selected.append(population[best_candidate])
        
    return selected
