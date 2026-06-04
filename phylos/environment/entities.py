import numpy as np
from typing import Tuple, List, Optional, Set, Dict, Any

class BaseEntity:
    """Base class for all entities in the grid world."""
    def __init__(self, position: Tuple[int, int], entity_type: str):
        self.position = position
        self.entity_type = entity_type

    def get_position(self) -> Tuple[int, int]:
        return self.position

    def set_position(self, position: Tuple[int, int]) -> None:
        self.position = position


class Wall(BaseEntity):
    """Static obstacle that blocks movement."""
    def __init__(self, position: Tuple[int, int]):
        super().__init__(position, "wall")


class Water(BaseEntity):
    """Static resource tile that can be drunk to restore hydration."""
    def __init__(self, position: Tuple[int, int], hydration_value: float = 100.0):
        super().__init__(position, "water")
        self.hydration_value = hydration_value


class Food(BaseEntity):
    """
    Consumable resource that restores energy and reduces hunger.
    Regrows after a schedule when depleted.
    """
    def __init__(
        self,
        position: Tuple[int, int],
        food_type: str = "berry",
        energy_value: float = 20.0,
        hunger_reduction: float = 30.0,
        regrowth_time: int = 30
    ):
        super().__init__(position, f"food_{food_type}")
        self.food_type = food_type
        self.energy_value = energy_value
        self.hunger_reduction = hunger_reduction
        self.regrowth_time = regrowth_time
        self.regrowth_counter = 0
        self.is_depleted = False

    def eat(self) -> Tuple[float, float]:
        """
        Eats the food if it is not depleted.
        Returns:
            Tuple of (energy_value, hunger_reduction).
        """
        if not self.is_depleted:
            self.is_depleted = True
            self.regrowth_counter = self.regrowth_time
            return self.energy_value, self.hunger_reduction
        return 0.0, 0.0

    def update(self) -> None:
        """Decrements the regrowth counter if depleted and regrows when ready."""
        if self.is_depleted:
            self.regrowth_counter -= 1
            if self.regrowth_counter <= 0:
                self.is_depleted = False
                self.regrowth_counter = 0


class Predator(BaseEntity):
    """
    Active predator that patrols or chases the agent.
    Attacks the agent if it is in close range.
    """
    def __init__(
        self,
        position: Tuple[int, int],
        predator_id: str,
        patrol_path: Optional[List[Tuple[int, int]]] = None,
        detection_radius: int = 5,
        attack_damage: float = 20.0,
        speed: int = 1
    ):
        super().__init__(position, "predator")
        self.predator_id = predator_id
        self.patrol_path = patrol_path if patrol_path is not None else []
        self.current_path_index = 0
        self.detection_radius = detection_radius
        self.attack_damage = attack_damage
        self.speed = speed  # Move once every `speed` steps (1 means every step, 2 means every other step)
        self.state = "patrolling"  # "patrolling" or "chasing"

    def update(
        self,
        step_count: int,
        grid_size: int,
        obstacles: Set[Tuple[int, int]],
        agent_position: Tuple[int, int]
    ) -> Tuple[int, int]:
        """
        Updates the predator's position.
        
        Args:
            step_count: Current global env step.
            grid_size: Size of the grid (width/height).
            obstacles: Set of occupied (impassable) positions.
            agent_position: Tuple of (r, c) representing the main agent's position.
            
        Returns:
            The predator's new position.
        """
        # Respect speed setting
        if step_count % self.speed != 0:
            return self.position

        r, c = self.position
        ar, ac = agent_position
        dist = abs(r - ar) + abs(c - ac)  # Manhattan distance

        next_pos = self.position

        # Check if agent is within detection radius
        if dist <= self.detection_radius:
            self.state = "chasing"
            # Move towards the agent (8-directional)
            dr = int(np.sign(ar - r))
            dc = int(np.sign(ac - c))
            
            # Formulate candidates: direct diagonal, then orthogonal components
            candidates = [
                (r + dr, c + dc),
                (r + dr, c),
                (r, c + dc)
            ]
            
            for cand in candidates:
                if (0 <= cand[0] < grid_size and 
                    0 <= cand[1] < grid_size and 
                    cand not in obstacles):
                    next_pos = cand
                    break
        else:
            self.state = "patrolling"
            if self.patrol_path:
                target = self.patrol_path[self.current_path_index]
                if self.position == target:
                    # Advance to next patrol point
                    self.current_path_index = (self.current_path_index + 1) % len(self.patrol_path)
                    target = self.patrol_path[self.current_path_index]
                
                tr, tc = target
                dr = int(np.sign(tr - r))
                dc = int(np.sign(tc - c))
                
                candidates = [
                    (r + dr, c + dc),
                    (r + dr, c),
                    (r, c + dc)
                ]
                for cand in candidates:
                    if (0 <= cand[0] < grid_size and 
                        0 <= cand[1] < grid_size and 
                        cand not in obstacles):
                        next_pos = cand
                        break
            else:
                # Random walk patrol
                moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]
                # Keep original position as fallback, shuffle movement directions
                idx = np.random.choice(len(moves), len(moves), replace=False)
                for i in idx:
                    dr, dc = moves[i]
                    cand = (r + dr, c + dc)
                    if (0 <= cand[0] < grid_size and 
                        0 <= cand[1] < grid_size and 
                        cand not in obstacles):
                        next_pos = cand
                        break

        self.position = next_pos
        return self.position


class OtherAgent(BaseEntity):
    """
    Other agents in the environment (conspecifics or competitors).
    Move around and can be interacted with.
    """
    def __init__(self, position: Tuple[int, int], agent_id: str, behavior: str = "random"):
        super().__init__(position, "other_agent")
        self.agent_id = agent_id
        self.behavior = behavior

    def update(
        self,
        grid_size: int,
        obstacles: Set[Tuple[int, int]],
        agent_position: Tuple[int, int]
    ) -> Tuple[int, int]:
        """Updates position based on behavioral type."""
        r, c = self.position
        next_pos = self.position
        
        if self.behavior == "random":
            moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]
            idx = np.random.choice(len(moves), len(moves), replace=False)
            for i in idx:
                dr, dc = moves[i]
                cand = (r + dr, c + dc)
                if (0 <= cand[0] < grid_size and 
                    0 <= cand[1] < grid_size and 
                    cand not in obstacles):
                    next_pos = cand
                    break
        elif self.behavior == "flee":
            # Flee from agent if too close
            ar, ac = agent_position
            dist = abs(r - ar) + abs(c - ac)
            if dist < 6:
                # Move away from agent
                dr = -int(np.sign(ar - r))
                dc = -int(np.sign(ac - c))
                candidates = [
                    (r + dr, c + dc),
                    (r + dr, c),
                    (r, c + dc)
                ]
                for cand in candidates:
                    if (0 <= cand[0] < grid_size and 
                        0 <= cand[1] < grid_size and 
                        cand not in obstacles):
                        next_pos = cand
                        break
        
        self.position = next_pos
        return self.position
