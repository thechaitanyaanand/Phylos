import numpy as np
from typing import Dict, Any, List, Optional
from phylos.environment.grid_world import GridWorldEnv

class CurriculumGridWorldEnv(GridWorldEnv):
    """
    Subclass of GridWorldEnv that supports restricted foraging radius.
    Restricts the spatial distribution of food relative to the agent's starting position.
    """
    def __init__(self, *args, foraging_radius: float = 32.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.foraging_radius = foraging_radius

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> tuple:
        """
        Resets environment and relocates food items to be within the foraging_radius of the agent's spawn.
        """
        obs, info = super().reset(seed=seed, options=options)
        
        # If foraging radius is smaller than the grid size, restrict food placement
        if self.foraging_radius < self.grid_size:
            agent_r, agent_c = self.agent_pos
            
            # Avoid placing food on walls, water, agent position, or other food items
            avoid_positions = self.wall_positions | self.water_positions | {self.agent_pos}
            
            for food in self.foods:
                relocated = False
                for _ in range(100):
                    # Sample uniform coordinate shifts within foraging radius
                    dr = int(self.np_random.integers(-int(self.foraging_radius), int(self.foraging_radius) + 1))
                    dc = int(self.np_random.integers(-int(self.foraging_radius), int(self.foraging_radius) + 1))
                    
                    # Ensure Manhattan distance constraint
                    if abs(dr) + abs(dc) > self.foraging_radius:
                        continue
                        
                    r = max(0, min(self.grid_size - 1, agent_r + dr))
                    c = max(0, min(self.grid_size - 1, agent_c + dc))
                    pos = (r, c)
                    
                    if pos not in avoid_positions:
                        food.position = pos
                        avoid_positions.add(pos)
                        relocated = True
                        break
                
                # If we cannot find a valid spot, the food stays at its default position
                
            # Recompute the observation patch and status because food locations changed
            obs = self._get_observation()
            
        return obs, info


class CurriculumScheduler:
    """
    Manages online difficulty scaling (Zone of Proximal Development).
    Gradually increases difficulty (more predators, larger foraging radius, fewer food sources)
    when the agent performs well, and scales it back if the agent struggles.
    """
    def __init__(
        self,
        initial_stage: int = 0,
        window_size: int = 10,
        success_threshold: float = 300.0,  # Average survival steps to progress
        failure_threshold: float = 100.0   # Average survival steps to retreat
    ):
        self.stage = initial_stage
        self.window_size = window_size
        self.success_threshold = success_threshold
        self.failure_threshold = failure_threshold
        
        self.history: List[int] = []
        
        # Difficulty stages defining (num_predators, foraging_radius, num_food)
        self.stages = [
            {"num_predators": 0, "foraging_radius": 5.0, "num_food": 20},
            {"num_predators": 1, "foraging_radius": 10.0, "num_food": 18},
            {"num_predators": 2, "foraging_radius": 15.0, "num_food": 15},
            {"num_predators": 3, "foraging_radius": 20.0, "num_food": 12},
            {"num_predators": 4, "foraging_radius": 32.0, "num_food": 10}
        ]

    def register_episode(self, survival_steps: int) -> bool:
        """
        Registers the length/survival steps of an episode.
        Triggers stage upgrade or downgrade if moving average benchmarks are crossed.
        Returns:
            True if the difficulty stage changed, False otherwise.
        """
        self.history.append(survival_steps)
        if len(self.history) > self.window_size:
            self.history.pop(0)
            
        if len(self.history) == self.window_size:
            avg_survival = sum(self.history) / len(self.history)
            
            if avg_survival >= self.success_threshold and self.stage < len(self.stages) - 1:
                self.stage += 1
                self.history.clear()
                return True
            elif avg_survival < self.failure_threshold and self.stage > 0:
                self.stage -= 1
                self.history.clear()
                return True
                
        return False

    def get_current_params(self) -> Dict[str, Any]:
        """Returns parameters for the current difficulty stage."""
        return self.stages[self.stage]

    def apply(self, env: CurriculumGridWorldEnv) -> None:
        """Applies the curriculum parameters to the environment configuration."""
        params = self.get_current_params()
        env.num_predators = params["num_predators"]
        env.foraging_radius = params["foraging_radius"]
        env.num_food = params["num_food"]
