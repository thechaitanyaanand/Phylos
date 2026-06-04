import json
from typing import Dict, Any, List, Tuple
from phylos.core.genome import PhylosGenome

class MAPElitesArchive:
    """
    Multi-dimensional Archive of Phenotypic Elites (MAP-Elites) grid archive.
    
    Tracks individuals in a 2D behavioral space defined by:
    1. Exploration Coverage (behavioral descriptor 1)
    2. Homeostatic Energy Efficiency / Energy Reduction Rate (behavioral descriptor 2)
    
    Maintains a grid cells, storing the best performing (elite) genome per cell.
    Updates use multi-objective Pareto dominance or scalarized tie-breaking.
    """
    def __init__(
        self,
        grid_dims: Tuple[int, int] = (10, 10),
        bd_ranges: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0))
    ):
        """
        Initializes the MAP-Elites archive.
        
        Args:
            grid_dims: A tuple (dim1, dim2) defining the resolution of the grid.
            bd_ranges: A tuple of tuples ((min1, max1), (min2, max2)) defining the bounds
                       for the behavioral descriptors.
        """
        self.grid_dims = grid_dims
        self.bd_ranges = bd_ranges
        # Maps cell coordinates (cell_x, cell_y) -> dict containing:
        # { "genome": PhylosGenome, "objectives": List[float], "bds": List[float] }
        self.archive = {}

    def get_cell_coordinates(self, bds: List[float]) -> Tuple[int, int]:
        """
        Maps real-valued behavioral descriptors to discrete grid coordinates.
        
        Args:
            bds: List of 2 floats: [exploration_coverage, energy_reduction_rate].
            
        Returns:
            Tuple representing cell coordinates (cell_x, cell_y).
        """
        coords = []
        for i, val in enumerate(bds):
            min_val, max_val = self.bd_ranges[i]
            range_val = max_val - min_val
            # Avoid division by zero
            norm = (val - min_val) / range_val if range_val > 0.0 else 0.0
            # Clamp to [0.0, 1.0]
            norm = max(0.0, min(1.0, norm))
            # Map to grid cell coordinate
            cell = int(norm * self.grid_dims[i])
            # Clamp coordinate to grid limits (e.g. if norm is exactly 1.0)
            cell = max(0, min(self.grid_dims[i] - 1, cell))
            coords.append(cell)
        return (coords[0], coords[1])

    def update(self, genome: PhylosGenome, objectives: List[float], bds: List[float]) -> bool:
        """
        Attempts to insert or update an individual in the archive.
        
        The individual is added if the mapped cell is empty, or if the candidate
        Pareto-dominates the current elite in that cell. If they are non-dominating
        (a trade-off or tie), the one with the higher sum of objectives is selected.
        
        Args:
            genome: The candidate PhylosGenome.
            objectives: The candidate's objective values.
            bds: The candidate's behavioral descriptors.
            
        Returns:
            True if the candidate was added/updated as a new cell elite, False otherwise.
        """
        coords = self.get_cell_coordinates(bds)
        
        # Scenario 1: Cell is empty -> insert candidate immediately
        if coords not in self.archive:
            self.archive[coords] = {
                "genome": genome,
                "objectives": list(objectives),
                "bds": list(bds)
            }
            return True
        
        # Scenario 2: Cell is occupied -> check Pareto dominance
        current_entry = self.archive[coords]
        current_objs = current_entry["objectives"]
        
        from phylos.evolution.selection import dominates
        if dominates(objectives, current_objs):
            # Candidate Pareto-dominates current elite -> replace it
            self.archive[coords] = {
                "genome": genome,
                "objectives": list(objectives),
                "bds": list(bds)
            }
            return True
        elif dominates(current_objs, objectives):
            # Current elite Pareto-dominates candidate -> discard candidate
            return False
        else:
            # They are non-dominating (mutual trade-off or tie)
            # Tie break using scalarized fitness (sum of objectives)
            if sum(objectives) > sum(current_objs):
                self.archive[coords] = {
                    "genome": genome,
                    "objectives": list(objectives),
                    "bds": list(bds)
                }
                return True
            return False

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the archive to a dictionary for checkpointing."""
        serialized_archive = {}
        for (cx, cy), entry in self.archive.items():
            genome_dict = entry["genome"].to_dict()
            # Preserve dynamic self-adaptive parameters in the dictionary
            genome_dict["mutation_scale"] = getattr(entry["genome"], "mutation_scale", 0.1)
            genome_dict["mutation_rate"] = getattr(entry["genome"], "mutation_rate", 0.1)
            
            serialized_archive[f"{cx},{cy}"] = {
                "genome": genome_dict,
                "objectives": entry["objectives"],
                "bds": entry["bds"]
            }
        return {
            "grid_dims": list(self.grid_dims),
            "bd_ranges": [list(r) for r in self.bd_ranges],
            "archive": serialized_archive
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MAPElitesArchive":
        """Deserializes the archive from a dictionary."""
        archive = cls(
            grid_dims=tuple(data["grid_dims"]),
            bd_ranges=tuple(tuple(r) for r in data["bd_ranges"])
        )
        for key, entry in data["archive"].items():
            cx, cy = map(int, key.split(","))
            
            # Extract and remove dynamic parameters from genome dict before calling from_dict
            g_dict = dict(entry["genome"])
            mutation_scale = g_dict.pop("mutation_scale", 0.1)
            mutation_rate = g_dict.pop("mutation_rate", 0.1)
            
            genome = PhylosGenome.from_dict(g_dict)
            genome.mutation_scale = mutation_scale
            genome.mutation_rate = mutation_rate
                
            archive.archive[(cx, cy)] = {
                "genome": genome,
                "objectives": entry["objectives"],
                "bds": entry["bds"]
            }
        return archive

    def save_checkpoint(self, filepath: str) -> None:
        """Saves the archive configuration and data as a JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load_checkpoint(cls, filepath: str) -> "MAPElitesArchive":
        """Loads and returns an archive from a JSON checkpoint."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


class PopulationCoordinator:
    """
    Coordinates generation-based evolutionary cycles, breeding, and MAP-Elites tracking.
    """
    def __init__(
        self,
        ancestor_genome: PhylosGenome,
        population_size: int = 50,
        archive_dims: Tuple[int, int] = (10, 10),
        bd_ranges: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
        crossover_rate: float = 0.5,
        mutation_scale_step: float = 0.1,
        mutation_rate_step: float = 0.02,
        tournament_size: int = 4,
        sigma_share: float = 2.0
    ):
        """
        Initializes the coordinator, creating an initial population of mutants from ancestor.
        """
        self.ancestor_genome = ancestor_genome
        self.population_size = population_size
        self.archive = MAPElitesArchive(grid_dims=archive_dims, bd_ranges=bd_ranges)
        self.crossover_rate = crossover_rate
        self.mutation_scale_step = mutation_scale_step
        self.mutation_rate_step = mutation_rate_step
        self.tournament_size = tournament_size
        self.sigma_share = sigma_share
        
        self.generation = 0
        
        # Initialize population with mutants of the ancestor genome
        self.population = [
            ancestor_genome.mutate(rate=0.2, scale=0.1) for _ in range(population_size)
        ]
        # Attach initial self-adaptive parameters
        for genome in self.population:
            genome.mutation_scale = 0.1
            genome.mutation_rate = 0.1

    def step_generation(self, evaluate_fn) -> Dict[str, Any]:
        """
        Executes one complete generation cycle.
        
        1. Evaluates the current population using the provided evaluation function.
        2. Inserts/updates population members inside the MAP-Elites archive.
        3. Pools candidates (archive elites + current population) for selection.
        4. Selects parents using multi-objective tournament selection with fitness sharing.
        5. Breeds the next generation using uniform crossover and adaptive mutation.
        
        Args:
            evaluate_fn: A function taking a list of PhylosGenome objects, returning 
                        a tuple (objectives_list, bds_list) where objectives_list is 
                        a list of objective vectors and bds_list is a list of behavioral descriptors.
                        
        Returns:
            A dictionary containing stats for this generation.
        """
        # 1. Evaluate population
        objectives_list, bds_list = evaluate_fn(self.population)
        
        # 2. Update MAP-Elites archive
        added_count = 0
        for genome, objectives, bds in zip(self.population, objectives_list, bds_list):
            if self.archive.update(genome, objectives, bds):
                added_count += 1
                
        # 3. Pool selection candidates (archive + population) to ensure robust selection pool
        pool = []
        pool_objectives = []
        
        for entry in self.archive.archive.values():
            pool.append(entry["genome"])
            pool_objectives.append(entry["objectives"])
            
        # Fallback to current population if the archive is empty (should not happen after update)
        if not pool:
            pool = list(self.population)
            pool_objectives = list(objectives_list)
            
        # 4. Perform tournament selection
        from phylos.evolution.selection import tournament_select
        parents = tournament_select(
            population=pool,
            objectives_list=pool_objectives,
            num_selections=self.population_size * 2,  # 2 parents per offspring
            tournament_size=self.tournament_size,
            sigma_share=self.sigma_share
        )
        
        # 5. Breed offspring using crossover and mutation
        from phylos.evolution.operators import uniform_crossover, adaptive_gaussian_mutation
        offspring = []
        for i in range(0, len(parents), 2):
            p1 = parents[i]
            p2 = parents[i + 1]
            # Crossover
            child = uniform_crossover(p1, p2, rate=self.crossover_rate)
            # Self-adaptive mutation
            mutated_child = adaptive_gaussian_mutation(
                child,
                scale_step=self.mutation_scale_step,
                rate_step=self.mutation_rate_step
            )
            offspring.append(mutated_child)
            
        # 6. Update state
        self.population = offspring
        self.generation += 1
        
        # Calculate average objectives across population for reporting
        avg_objectives = []
        if objectives_list:
            num_objs = len(objectives_list[0])
            for k in range(num_objs):
                avg_val = sum(objs[k] for objs in objectives_list) / len(objectives_list)
                avg_objectives.append(avg_val)
                
        return {
            "generation": self.generation,
            "archive_size": len(self.archive.archive),
            "added_to_archive": added_count,
            "average_objectives": avg_objectives
        }

    def save_checkpoint(self, filepath: str) -> None:
        """Saves the entire coordinator state (including archive and population) to a JSON file."""
        serialized_population = []
        for g in self.population:
            g_dict = g.to_dict()
            g_dict["mutation_scale"] = getattr(g, "mutation_scale", 0.1)
            g_dict["mutation_rate"] = getattr(g, "mutation_rate", 0.1)
            serialized_population.append(g_dict)
            
        ancestor_dict = self.ancestor_genome.to_dict()
        ancestor_dict["mutation_scale"] = getattr(self.ancestor_genome, "mutation_scale", 0.1)
        ancestor_dict["mutation_rate"] = getattr(self.ancestor_genome, "mutation_rate", 0.1)
        
        data = {
            "generation": self.generation,
            "population_size": self.population_size,
            "crossover_rate": self.crossover_rate,
            "mutation_scale_step": self.mutation_scale_step,
            "mutation_rate_step": self.mutation_rate_step,
            "tournament_size": self.tournament_size,
            "sigma_share": self.sigma_share,
            "ancestor_genome": ancestor_dict,
            "population": serialized_population,
            "archive": self.archive.to_dict()
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)
            
    @classmethod
    def load_checkpoint(cls, filepath: str) -> "PopulationCoordinator":
        """Loads and rebuilds a coordinator from a JSON checkpoint file."""
        with open(filepath, "r") as f:
            data = json.load(f)
            
        # Clean ancestor genome dict
        anc_dict = dict(data["ancestor_genome"])
        mutation_scale = anc_dict.pop("mutation_scale", 0.1)
        mutation_rate = anc_dict.pop("mutation_rate", 0.1)
        ancestor = PhylosGenome.from_dict(anc_dict)
        ancestor.mutation_scale = mutation_scale
        ancestor.mutation_rate = mutation_rate
            
        archive_dims = tuple(data["archive"]["grid_dims"])
        bd_ranges = tuple(tuple(r) for r in data["archive"]["bd_ranges"])
        
        coordinator = cls(
            ancestor_genome=ancestor,
            population_size=data["population_size"],
            archive_dims=archive_dims,
            bd_ranges=bd_ranges,
            crossover_rate=data["crossover_rate"],
            mutation_scale_step=data["mutation_scale_step"],
            mutation_rate_step=data["mutation_rate_step"],
            tournament_size=data["tournament_size"],
            sigma_share=data["sigma_share"]
        )
        
        coordinator.generation = data["generation"]
        
        # Load active population
        population = []
        for g_dict in data["population"]:
            gd = dict(g_dict)
            ms = gd.pop("mutation_scale", 0.1)
            mr = gd.pop("mutation_rate", 0.1)
            g = PhylosGenome.from_dict(gd)
            g.mutation_scale = ms
            g.mutation_rate = mr
            population.append(g)
        coordinator.population = population
        
        # Load archive
        coordinator.archive = MAPElitesArchive.from_dict(data["archive"])
        
        return coordinator
