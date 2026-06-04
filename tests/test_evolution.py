import os
import tempfile
import pytest
from phylos.core.genome import PhylosGenome
from phylos.evolution.operators import (
    uniform_crossover,
    adaptive_gaussian_mutation,
    GENOME_BOUNDS
)
from phylos.evolution.selection import (
    dominates,
    pareto_non_dominated_sort,
    compute_sharing_coefficients,
    tournament_select
)
from phylos.evolution.population import (
    MAPElitesArchive,
    PopulationCoordinator
)

def test_uniform_crossover():
    """Verify that crossover mixes parents' features and routing priors."""
    parent1 = PhylosGenome(genome_id="parent_A")
    parent2 = PhylosGenome(genome_id="parent_B")
    
    # Set distinct values
    parent1.sensory_depth = 2
    parent2.sensory_depth = 6
    
    parent1.base_learning_rate = 1e-5
    parent2.base_learning_rate = 1e-2
    
    parent1.routing_priors = [[-1.0] * 7 for _ in range(7)]
    parent2.routing_priors = [[1.0] * 7 for _ in range(7)]
    
    # Crossover
    child = uniform_crossover(parent1, parent2, rate=0.5)
    
    assert child.genome_id != parent1.genome_id
    assert child.genome_id != parent2.genome_id
    
    # Check that child values come from one of the parents
    assert child.sensory_depth in (2, 6)
    assert child.base_learning_rate in (1e-5, 1e-2)
    
    # Check that routing priors are populated and contain valid entries
    assert len(child.routing_priors) == 7
    assert len(child.routing_priors[0]) == 7
    for row in child.routing_priors:
        for val in row:
            assert val in (-1.0, 1.0)


def test_mutation_limits():
    """Verify that adaptive mutation respects min/max parameter boundaries."""
    genome = PhylosGenome(genome_id="test_root")
    
    # Run mutation multiple times and assert bounds clamping
    for _ in range(20):
        mutated = adaptive_gaussian_mutation(
            genome,
            scale_step=0.2,
            rate_step=0.05,
            min_scale=0.01,
            max_scale=0.5,
            min_rate=0.05,
            max_rate=0.3
        )
        
        # Check mutated params are within limits
        for field, (f_min, f_max, f_type) in GENOME_BOUNDS.items():
            val = getattr(mutated, field)
            assert val >= f_min, f"Field {field} is under minimum: {val} < {f_min}"
            assert val <= f_max, f"Field {field} is over maximum: {val} > {f_max}"
            if f_type is int:
                assert isinstance(val, int)
            else:
                assert isinstance(val, float)
                
        # Check mutated routing priors are within bounds
        for row in mutated.routing_priors:
            for val in row:
                assert -2.0 <= val <= 2.0
                
        # Check self-adaptive parameters are updated and clamped
        assert hasattr(mutated, "mutation_scale")
        assert hasattr(mutated, "mutation_rate")
        assert 0.01 <= mutated.mutation_scale <= 0.5
        assert 0.05 <= mutated.mutation_rate <= 0.3


def test_pareto_dominance_and_sorting():
    """Verify Pareto dominance logic and non-dominated sorting frontiers."""
    # Test dominates helper
    # obj = [exploration, efficiency] (higher is better)
    assert dominates([1.0, 2.0], [0.5, 1.5]) is True
    assert dominates([1.0, 2.0], [1.0, 2.0]) is False  # Equal is not strictly dominating
    assert dominates([1.0, 1.0], [1.0, 2.0]) is False  # Worse in one objective
    assert dominates([1.0, 3.0], [1.0, 2.0]) is True   # Equal in one, better in another
    
    # Test sorting
    # A: [1, 1] (dominated)
    # B: [3, 3] (non-dominated, dominates all)
    # C: [2, 4] (non-dominated with B, dominates A)
    # D: [4, 2] (non-dominated with B, C, dominates A)
    # E: [0, 0] (dominated by all)
    objs = [
        [1.0, 1.0],  # 0: A
        [3.0, 3.0],  # 1: B
        [2.0, 4.0],  # 2: C
        [4.0, 2.0],  # 3: D
        [0.0, 0.0],  # 4: E
    ]
    
    frontiers = pareto_non_dominated_sort(objs)
    
    # Frontier 0 should contain non-dominated elites: B, C, D (indices 1, 2, 3)
    assert set(frontiers[0]) == {1, 2, 3}
    
    # Frontier 1 should contain A (index 0) because B, C, D dominate it, and it dominates E
    assert set(frontiers[1]) == {0}
    
    # Frontier 2 should contain E (index 4)
    assert set(frontiers[2]) == {4}


def test_fitness_sharing():
    """Verify fitness sharing computation and selection penalization for crowdiness."""
    g1 = PhylosGenome(genome_id="g1")
    g2 = PhylosGenome(genome_id="g2")
    g3 = PhylosGenome(genome_id="g3")
    
    # Set g1 and g2 to have identical parameters
    for field in GENOME_BOUNDS.keys():
        setattr(g1, field, GENOME_BOUNDS[field][0])
        setattr(g2, field, GENOME_BOUNDS[field][0])
        # Set g3 to be far away (maximum value)
        setattr(g3, field, GENOME_BOUNDS[field][1])
        
    g1.routing_priors = [[-2.0] * 7 for _ in range(7)]
    g2.routing_priors = [[-2.0] * 7 for _ in range(7)]
    g3.routing_priors = [[2.0] * 7 for _ in range(7)]
    
    population = [g1, g2, g3]
    
    # Compute sharing coefficients
    sharing = compute_sharing_coefficients(population, sigma_share=4.0)
    
    # g1 and g2 are identical (distance = 0), so they should share a niche.
    # g3 is far away, so it should be in its own niche.
    assert sharing[0] > 1.5
    assert sharing[1] > 1.5
    assert sharing[2] == 1.0  # Niche is completely empty except for g3
    
    # Selection:
    # If they all have the same objectives, g3 (least crowded) should be preferred over g1/g2 when ranks tie.
    objs = [[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]
    # Selecting 100 times using a tournament of all 3
    selections = tournament_select(population, objs, num_selections=100, tournament_size=3, sigma_share=4.0)
    
    g3_count = sum(1 for g in selections if g.genome_id == "g3")
    g1_count = sum(1 for g in selections if g.genome_id == "g1")
    g2_count = sum(1 for g in selections if g.genome_id == "g2")
    
    # Since g3 is less crowded (sharing coeff = 1.0 vs ~1.9), it must ALWAYS win in the tournament.
    assert g3_count == 100
    assert g1_count == 0
    assert g2_count == 0


def test_map_elites_grid_and_insertion():
    """Verify MAP-Elites grid mapping and elite replacement logic."""
    archive = MAPElitesArchive(grid_dims=(10, 10), bd_ranges=((0.0, 1.0), (0.0, 1.0)))
    
    # 1. Check cell mapping coordinates
    assert archive.get_cell_coordinates([0.25, 0.75]) == (2, 7)
    assert archive.get_cell_coordinates([0.0, 0.0]) == (0, 0)
    assert archive.get_cell_coordinates([1.0, 1.0]) == (9, 9)
    assert archive.get_cell_coordinates([1.5, -0.5]) == (9, 0)  # Verify clamping
    
    g_init = PhylosGenome(genome_id="g_init")
    
    # 2. Insert into empty cell
    inserted = archive.update(g_init, objectives=[1.0, 2.0], bds=[0.25, 0.75])
    assert inserted is True
    assert (2, 7) in archive.archive
    assert archive.archive[(2, 7)]["genome"].genome_id == "g_init"
    
    # 3. Try to insert a dominated individual in same cell
    g_worse = PhylosGenome(genome_id="g_worse")
    inserted_worse = archive.update(g_worse, objectives=[0.5, 1.5], bds=[0.25, 0.75])
    assert inserted_worse is False
    assert archive.archive[(2, 7)]["genome"].genome_id == "g_init"  # Retains original
    
    # 4. Insert a dominating individual in same cell
    g_better = PhylosGenome(genome_id="g_better")
    inserted_better = archive.update(g_better, objectives=[2.0, 3.0], bds=[0.25, 0.75])
    assert inserted_better is True
    assert archive.archive[(2, 7)]["genome"].genome_id == "g_better"  # Replaced
    
    # 5. Insert a non-dominating but overall better individual (sum of objectives tie-breaker)
    # Current is [2.0, 3.0] (sum = 5.0)
    # Candidate [1.0, 5.0] (sum = 6.0) - they are non-dominating.
    g_tie = PhylosGenome(genome_id="g_tie")
    inserted_tie = archive.update(g_tie, objectives=[1.0, 5.0], bds=[0.25, 0.75])
    assert inserted_tie is True
    assert archive.archive[(2, 7)]["genome"].genome_id == "g_tie"


def test_serialization_and_checkpointing():
    """Verify saving and loading checkpoints for both Archive and PopulationCoordinator."""
    temp_dir = tempfile.gettempdir()
    archive_path = os.path.join(temp_dir, "archive_checkpoint.json")
    coordinator_path = os.path.join(temp_dir, "coordinator_checkpoint.json")
    
    try:
        # 1. Archive Serialization Test
        archive = MAPElitesArchive(grid_dims=(5, 5), bd_ranges=((0.0, 2.0), (0.0, 2.0)))
        g1 = PhylosGenome(genome_id="genome_archive_1")
        g1.mutation_scale = 0.456
        g1.mutation_rate = 0.123
        archive.update(g1, objectives=[10.0], bds=[0.5, 1.5])
        
        archive.save_checkpoint(archive_path)
        
        loaded_archive = MAPElitesArchive.load_checkpoint(archive_path)
        assert loaded_archive.grid_dims == (5, 5)
        assert loaded_archive.bd_ranges == ((0.0, 2.0), (0.0, 2.0))
        assert (1, 3) in loaded_archive.archive
        assert loaded_archive.archive[(1, 3)]["genome"].genome_id == "genome_archive_1"
        assert loaded_archive.archive[(1, 3)]["genome"].mutation_scale == 0.456
        assert loaded_archive.archive[(1, 3)]["genome"].mutation_rate == 0.123
        assert loaded_archive.archive[(1, 3)]["objectives"] == [10.0]
        assert loaded_archive.archive[(1, 3)]["bds"] == [0.5, 1.5]
        
        # 2. PopulationCoordinator Serialization Test
        ancestor = PhylosGenome(genome_id="ancestor")
        coordinator = PopulationCoordinator(
            ancestor_genome=ancestor,
            population_size=10,
            archive_dims=(5, 5),
            bd_ranges=((0.0, 2.0), (0.0, 2.0))
        )
        
        # Update coordinator's state and archive
        coordinator.generation = 4
        coordinator.archive.update(g1, objectives=[10.0], bds=[0.5, 1.5])
        
        coordinator.save_checkpoint(coordinator_path)
        
        loaded_coordinator = PopulationCoordinator.load_checkpoint(coordinator_path)
        assert loaded_coordinator.generation == 4
        assert loaded_coordinator.population_size == 10
        assert len(loaded_coordinator.population) == 10
        assert (1, 3) in loaded_coordinator.archive.archive
        assert loaded_coordinator.archive.archive[(1, 3)]["genome"].genome_id == "genome_archive_1"
        
    finally:
        # Cleanup
        if os.path.exists(archive_path):
            os.remove(archive_path)
        if os.path.exists(coordinator_path):
            os.remove(coordinator_path)


def test_coordinator_generation_cycles():
    """Verify that a full generation step runs correctly and updates archive/population."""
    ancestor = PhylosGenome(genome_id="ancestor")
    coordinator = PopulationCoordinator(
        ancestor_genome=ancestor,
        population_size=10,
        archive_dims=(5, 5),
        bd_ranges=((0.0, 1.0), (0.0, 1.0))
    )
    
    # Dummy evaluation function returning random 2-objective fitnesses and 2 behavioral descriptors
    def dummy_eval(genomes):
        objectives = [[float(i), float(i * 2)] for i in range(len(genomes))]
        bds = [[0.1, 0.2] for _ in range(len(genomes))]  # Maps to cell (0, 1)
        return objectives, bds
        
    # Initial state
    assert coordinator.generation == 0
    assert len(coordinator.archive.archive) == 0
    
    # Step 1
    stats = coordinator.step_generation(dummy_eval)
    
    assert coordinator.generation == 1
    assert stats["generation"] == 1
    assert len(coordinator.population) == 10
    # Since all genomes mapped to cell (0, 1), only one (the elite) should be saved in the archive
    assert len(coordinator.archive.archive) == 1
    assert (0, 1) in coordinator.archive.archive
