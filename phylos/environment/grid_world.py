import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, List, Optional, Set

from phylos.environment.entities import Wall, Water, Food, Predator, OtherAgent

class GridWorldEnv(gym.Env):
    """
    PHYLOS Survival Grid World Environment.
    
    A 32x32 grid where the agent must survive by maintaining homeostatic drives:
    - Energy (decaying over time, restored by eating)
    - Hunger (increasing over time, reduced by eating)
    - Hydration (decaying over time, restored by drinking water)
    - Health (decays under extreme starvation, dehydration, or predator strikes)
    
    Action Space:
        11 Discrete Actions:
        - 0: North
        - 1: North-East
        - 2: East
        - 3: South-East
        - 4: South
        - 5: South-West
        - 6: West
        - 7: North-West
        - 8: Eat
        - 9: Interact (drink water or social interaction with other agents)
        - 10: Wait
        
    Observation Space:
        A dictionary containing:
        - "patch": (5, 11, 11) float32 ego-centric field of view (11x11 patch around the agent)
          Channels:
            0: Obstacles/Walls (1.0 if occupied, 0.0 otherwise)
            1: Water (1.0 if water, 0.0 otherwise)
            2: Food (nutritional value normalized by 50.0, 0.0 if none or depleted)
            3: Predators (1.0 if predator present, 0.0 otherwise)
            4: Other Agents (1.0 if other agent present, 0.0 otherwise)
        - "status": (6,) float32 agent state variables
          Index:
            0: health (0.0 to 1.0)
            1: energy (0.0 to 1.0)
            2: hunger (0.0 to 1.0, where 1.0 is extremely hungry)
            3: hydration (0.0 to 1.0)
            4: normalized row position (0.0 to 1.0)
            5: normalized column position (0.0 to 1.0)
    """
    metadata = {
        "render_modes": ["human", "rgb_array", "ansi"],
        "render_fps": 10
    }

    def __init__(
        self,
        grid_size: int = 32,
        num_predators: int = 3,
        num_food: int = 15,
        num_water_tiles: int = 20,
        num_other_agents: int = 3,
        num_walls: int = 40,
        max_steps: int = 1000,
        hunger_decay: float = 0.5,
        energy_decay: float = 0.5,
        hydration_decay: float = 0.5,
        health_decay: float = 2.0,
        predator_attack_damage: float = 25.0,
        render_mode: Optional[str] = None,
        curiosity_hook: Optional[Any] = None
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_predators = num_predators
        self.num_food = num_food
        self.num_water_tiles = num_water_tiles
        self.num_other_agents = num_other_agents
        self.num_walls = num_walls
        self.max_steps = max_steps
        
        # Drive parameters
        self.hunger_decay = hunger_decay
        self.energy_decay = energy_decay
        self.hydration_decay = hydration_decay
        self.health_decay = health_decay
        self.predator_attack_damage = predator_attack_damage
        
        # Reward coefficients
        self.survival_reward_coefficient = 0.1
        self.hunger_penalty_coeff = 0.5
        self.energy_penalty_coeff = 0.5
        self.hydration_penalty_coeff = 0.3
        self.predator_strike_penalty = -25.0
        self.death_penalty = -100.0
        
        self.curiosity_hook = curiosity_hook
        self.render_mode = render_mode
        
        # Spaces
        self.action_space = spaces.Discrete(11)
        self.observation_space = spaces.Dict({
            "patch": spaces.Box(low=0.0, high=1.0, shape=(5, 11, 11), dtype=np.float32),
            "status": spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)
        })
        
        # Movement directions (0-7)
        self.MOVES = [
            (-1, 0),   # 0: North
            (-1, 1),   # 1: North-East
            (0, 1),    # 2: East
            (1, 1),    # 3: South-East
            (1, 0),    # 4: South
            (1, -1),   # 5: South-West
            (0, -1),   # 6: West
            (-1, -1)   # 7: North-West
        ]
        
        # Rendering window references
        self.window_size = 512
        self.window = None
        self.clock = None
        
        # State variables
        self.agent_pos = (0, 0)
        self.health = 100.0
        self.energy = 100.0
        self.hunger = 0.0
        self.hydration = 100.0
        self.step_count = 0
        
        self.wall_positions: Set[Tuple[int, int]] = set()
        self.water_positions: Set[Tuple[int, int]] = set()
        self.foods: List[Food] = []
        self.predators: List[Predator] = []
        self.other_agents: List[OtherAgent] = []

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Resets the environment to an initial state."""
        super().reset(seed=seed)
        
        self.step_count = 0
        self.health = 100.0
        self.energy = 100.0
        self.hunger = 0.0
        self.hydration = 100.0
        
        self.wall_positions.clear()
        self.water_positions.clear()
        self.foods.clear()
        self.predators.clear()
        self.other_agents.clear()
        
        # 1. Generate Walls/Obstacles
        # Let's generate border-like walls or random clusters
        for _ in range(self.num_walls):
            # Find a random position
            r = int(self.np_random.integers(0, self.grid_size))
            c = int(self.np_random.integers(0, self.grid_size))
            self.wall_positions.add((r, c))
            
        # Helper to find free position
        def get_free_pos(avoid: List[Set[Tuple[int, int]]]) -> Tuple[int, int]:
            while True:
                r = int(self.np_random.integers(0, self.grid_size))
                c = int(self.np_random.integers(0, self.grid_size))
                pos = (r, c)
                
                # Check against all avoid sets
                conflict = False
                for avoid_set in avoid:
                    if pos in avoid_set:
                        conflict = True
                        break
                if not conflict:
                    return pos

        # 2. Spawn Water (grow clusters of water tiles)
        num_water_centers = max(1, self.num_water_tiles // 5)
        water_centers = [get_free_pos([self.wall_positions]) for _ in range(num_water_centers)]
        for center in water_centers:
            self.water_positions.add(center)
            # Add neighbors to make a cluster
            for _ in range(5):
                dr = int(self.np_random.integers(-1, 2))
                dc = int(self.np_random.integers(-1, 2))
                r = max(0, min(self.grid_size - 1, center[0] + dr))
                c = max(0, min(self.grid_size - 1, center[1] + dc))
                if (r, c) not in self.wall_positions:
                    self.water_positions.add((r, c))
                    if len(self.water_positions) >= self.num_water_tiles:
                        break
            if len(self.water_positions) >= self.num_water_tiles:
                break
                
        # Ensure we have at least some water tiles
        while len(self.water_positions) < self.num_water_tiles:
            pos = get_free_pos([self.wall_positions])
            self.water_positions.add(pos)
            
        # 3. Spawn Foods
        food_types = [
            ("berry", 20.0, 30.0, 30),
            ("tuber", 40.0, 60.0, 60),
            ("mushroom", 10.0, 15.0, 20)
        ]
        avoid_sets = [self.wall_positions, self.water_positions]
        for _ in range(self.num_food):
            pos = get_free_pos(avoid_sets)
            ftype, evalue, hreduction, rtime = food_types[self.np_random.choice(len(food_types))]
            food_item = Food(
                position=pos,
                food_type=ftype,
                energy_value=evalue,
                hunger_reduction=hreduction,
                regrowth_time=rtime
            )
            self.foods.append(food_item)
            
        # 4. Spawn Agent
        food_positions = {f.position for f in self.foods}
        avoid_agent = avoid_sets + [food_positions]
        self.agent_pos = get_free_pos(avoid_agent)
        
        # 5. Spawn Predators
        for i in range(self.num_predators):
            avoid_predator = avoid_sets + [{self.agent_pos}]
            pos = get_free_pos(avoid_predator)
            
            # Generate patrol path of 3 waypoints near spawn
            patrol_path = [pos]
            for _ in range(2):
                pr = max(0, min(self.grid_size - 1, pos[0] + int(self.np_random.integers(-4, 5))))
                pc = max(0, min(self.grid_size - 1, pos[1] + int(self.np_random.integers(-4, 5))))
                if (pr, pc) not in self.wall_positions:
                    patrol_path.append((pr, pc))
                    
            predator = Predator(
                position=pos,
                predator_id=f"predator_{i}",
                patrol_path=patrol_path,
                detection_radius=6,
                attack_damage=self.predator_attack_damage,
                speed=1
            )
            self.predators.append(predator)
            
        # 6. Spawn Other Agents
        for i in range(self.num_other_agents):
            avoid_other = avoid_sets + [{self.agent_pos}]
            pos = get_free_pos(avoid_other)
            behavior = self.np_random.choice(["random", "flee"])
            other_agent = OtherAgent(
                position=pos,
                agent_id=f"other_{i}",
                behavior=behavior
            )
            self.other_agents.append(other_agent)
            
        obs = self._get_observation()
        info = self._get_info()
        
        if self.render_mode == "human":
            self.render()
            
        return obs, info

    def step(
        self,
        action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Runs one environment step."""
        prev_obs = self._get_observation()
        self.step_count += 1
        
        # Action feedback stats
        food_eaten_reward = 0.0
        water_drunk_reward = 0.0
        social_interaction_reward = 0.0
        wall_bump = False
        predator_struck = False
        
        ar, ac = self.agent_pos
        
        # Calculate energy, hunger, and hydration decays for this step based on action
        if action < 8:
            # Movement action
            is_diagonal = action in [1, 3, 5, 7]
            e_decay = self.energy_decay * (2.0 if is_diagonal else 1.5)
            h_increase = self.hunger_decay * (1.5 if is_diagonal else 1.2)
            hy_decay = self.hydration_decay * (1.8 if is_diagonal else 1.4)
        elif action == 8:
            # Eat
            e_decay = self.energy_decay * 1.0
            h_increase = self.hunger_decay * 1.0
            hy_decay = self.hydration_decay * 1.0
        elif action == 9:
            # Interact (drink or interact with other agent)
            e_decay = self.energy_decay * 1.0
            h_increase = self.hunger_decay * 1.0
            hy_decay = self.hydration_decay * 1.0
        else:
            # Wait
            e_decay = self.energy_decay * 0.5
            h_increase = self.hunger_decay * 0.5
            hy_decay = self.hydration_decay * 0.5
            
        # 2. Apply decays
        self.energy = max(0.0, self.energy - e_decay)
        self.hunger = min(100.0, self.hunger + h_increase)
        self.hydration = max(0.0, self.hydration - hy_decay)
        
        # 3. Apply starvation / dehydration damage
        starvation_damage = self.health_decay if self.hunger >= 90.0 else 0.0
        exhaustion_damage = self.health_decay if self.energy <= 10.0 else 0.0
        dehydration_damage = self.health_decay if self.hydration <= 15.0 else 0.0
        self.health = max(0.0, self.health - (starvation_damage + exhaustion_damage + dehydration_damage))
        
        # 4. Perform the action
        if action < 8:
            # Perform movement
            dr, dc = self.MOVES[action]
            nr, nc = ar + dr, ac + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                if (nr, nc) not in self.wall_positions:
                    self.agent_pos = (nr, nc)
                else:
                    wall_bump = True
            else:
                wall_bump = True
                
        elif action == 8:
            # Eat
            # Check if there is active food at current agent position
            food_found = False
            for food in self.foods:
                if food.position == self.agent_pos and not food.is_depleted:
                    e_val, h_red = food.eat()
                    self.energy = min(100.0, self.energy + e_val)
                    self.hunger = max(0.0, self.hunger - h_red)
                    food_eaten_reward = e_val * 0.5 + h_red * 0.5
                    food_found = True
                    break
                    
        elif action == 9:
            # Interact (drink or interact with other agent)
            # Check for water
            if self.agent_pos in self.water_positions:
                if self.hydration < 95.0:
                    water_drunk_reward = 5.0 + (100.0 - self.hydration) * 0.1
                self.hydration = 100.0
                
            # Check for other agent
            for other in self.other_agents:
                if other.position == self.agent_pos:
                    social_interaction_reward = 10.0
                    break
        
        # 5. Update other entities
        # Update food regrowth
        for food in self.foods:
            food.update()
            
        # Update other agents
        for other in self.other_agents:
            other.update(self.grid_size, self.wall_positions, self.agent_pos)
            
        # Update predators
        for predator in self.predators:
            predator.update(self.step_count, self.grid_size, self.wall_positions, self.agent_pos)
            # Check for predator attack (if sharing same cell)
            if predator.position == self.agent_pos:
                self.health = max(0.0, self.health - predator.attack_damage)
                predator_struck = True
                
        # Generate next observation
        obs = self._get_observation()
        
        # 3. Calculate reward
        reward = self.survival_reward_coefficient
        
        # Drive status penalty
        drive_penalty = -(
            self.hunger_penalty_coeff * (self.hunger / 100.0) +
            self.energy_penalty_coeff * ((100.0 - self.energy) / 100.0) +
            self.hydration_penalty_coeff * ((100.0 - self.hydration) / 100.0)
        )
        reward += drive_penalty
        
        # Actions feedback
        reward += food_eaten_reward
        reward += water_drunk_reward
        reward += social_interaction_reward
        
        if wall_bump:
            reward -= 0.2
            
        if predator_struck:
            reward += self.predator_strike_penalty
            
        # Death penalty
        if self.health <= 0.0:
            reward += self.death_penalty
            
        # Curiosity hook
        if self.curiosity_hook is not None:
            reward += self.curiosity_hook(prev_obs, action, obs)
            
        # Termination conditions
        terminated = self.health <= 0.0
        truncated = self.step_count >= self.max_steps
        
        # Info dictionary
        info = self._get_info()
        info.update({
            "food_eaten_reward": food_eaten_reward,
            "water_drunk_reward": water_drunk_reward,
            "social_interaction_reward": social_interaction_reward,
            "predator_strike": predator_struck,
            "wall_bump": wall_bump,
            "health_loss": (starvation_damage + exhaustion_damage + dehydration_damage)
        })
        
        if self.render_mode == "human":
            self.render()
            
        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Constructs agent-centric ego-centric observation."""
        patch = np.zeros((5, 11, 11), dtype=np.float32)
        ar, ac = self.agent_pos
        
        # Map food by position for quick lookup
        active_food_by_pos = {
            f.position: f for f in self.foods if not f.is_depleted
        }
        
        # Map predators by position
        predator_positions = {p.position for p in self.predators}
        
        # Map other agents by position
        other_agent_positions = {o.position for o in self.other_agents}
        
        for dr in range(-5, 6):
            for dc in range(-5, 6):
                r, c = ar + dr, ac + dc
                patch_r, patch_c = dr + 5, dc + 5
                
                # Check boundaries: out of bounds is treated as Wall
                if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
                    patch[0, patch_r, patch_c] = 1.0
                    continue
                    
                # Wall
                if (r, c) in self.wall_positions:
                    patch[0, patch_r, patch_c] = 1.0
                    
                # Water
                if (r, c) in self.water_positions:
                    patch[1, patch_r, patch_c] = 1.0
                    
                # Food
                if (r, c) in active_food_by_pos:
                    food = active_food_by_pos[(r, c)]
                    patch[2, patch_r, patch_c] = min(1.0, food.energy_value / 50.0)
                    
                # Predator
                if (r, c) in predator_positions:
                    patch[3, patch_r, patch_c] = 1.0
                    
                # Other Agent
                if (r, c) in other_agent_positions:
                    patch[4, patch_r, patch_c] = 1.0
                    
        status = np.array([
            self.health / 100.0,
            self.energy / 100.0,
            self.hunger / 100.0,
            self.hydration / 100.0,
            ar / self.grid_size,
            ac / self.grid_size
        ], dtype=np.float32)
        
        return {
            "patch": patch,
            "status": status
        }

    def _get_info(self) -> Dict[str, Any]:
        """Returns environment status metrics."""
        return {
            "step": self.step_count,
            "health": self.health,
            "energy": self.energy,
            "hunger": self.hunger,
            "hydration": self.hydration,
            "agent_position": self.agent_pos
        }

    def render(self) -> Optional[np.ndarray]:
        """Renders the grid world environment."""
        if self.render_mode is None:
            return None
            
        if self.render_mode == "ansi":
            grid_str = []
            for r in range(self.grid_size):
                row_str = []
                for c in range(self.grid_size):
                    pos = (r, c)
                    if pos == self.agent_pos:
                        row_str.append("A")
                    elif pos in self.wall_positions:
                        row_str.append("#")
                    elif pos in self.water_positions:
                        row_str.append("W")
                    elif any(p.position == pos for p in self.predators):
                        row_str.append("P")
                    elif any(o.position == pos for o in self.other_agents):
                        row_str.append("O")
                    elif any(f.position == pos and not f.is_depleted for f in self.foods):
                        row_str.append("F")
                    else:
                        row_str.append(".")
                grid_str.append(" ".join(row_str))
            return "\n".join(grid_str)
            
        elif self.render_mode in ["human", "rgb_array"]:
            return self._render_pygame()
            
        return None

    def _render_pygame(self) -> Optional[np.ndarray]:
        """Internal Pygame rendering logic."""
        import pygame
        
        if self.window is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.window = pygame.display.set_mode((self.window_size, self.window_size))
                pygame.display.set_caption("PHYLOS GridWorld Survival")
            else:  # rgb_array
                self.window = pygame.Surface((self.window_size, self.window_size))
                
        if self.clock is None:
            self.clock = pygame.time.Clock()
            
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((200, 240, 200))  # Grass green background
        
        cell_size = self.window_size // self.grid_size
        
        # 1. Draw Water
        for r, c in self.water_positions:
            pygame.draw.rect(canvas, (50, 150, 255), (c * cell_size, r * cell_size, cell_size, cell_size))
            
        # 2. Draw Walls
        for r, c in self.wall_positions:
            pygame.draw.rect(canvas, (80, 80, 80), (c * cell_size, r * cell_size, cell_size, cell_size))
            
        # 3. Draw Food items
        for food in self.foods:
            fc = (food.position[1] * cell_size + cell_size // 2, food.position[0] * cell_size + cell_size // 2)
            if not food.is_depleted:
                # Color code food types
                if food.food_type == "berry":
                    color = (255, 50, 50)  # Red
                elif food.food_type == "tuber":
                    color = (150, 100, 50)  # Brown
                else:
                    color = (180, 50, 180)  # Purple
                pygame.draw.circle(canvas, color, fc, int(cell_size * 0.4))
            else:
                # Depleted marker
                pygame.draw.circle(canvas, (220, 200, 180), fc, int(cell_size * 0.15))
                
        # 4. Draw Other Agents
        for other in self.other_agents:
            oc = (other.position[1] * cell_size + cell_size // 2, other.position[0] * cell_size + cell_size // 2)
            pygame.draw.circle(canvas, (0, 200, 200), oc, int(cell_size * 0.4))
            
        # 5. Draw Predators
        for predator in self.predators:
            pr = predator.position[0] * cell_size
            pc = predator.position[1] * cell_size
            # Triangle pointing upwards
            points = [
                (pc + cell_size // 2, pr),
                (pc, pr + cell_size),
                (pc + cell_size, pr + cell_size)
            ]
            pygame.draw.polygon(canvas, (220, 50, 0), points)
            
        # 6. Draw Main Agent
        ac = (self.agent_pos[1] * cell_size + cell_size // 2, self.agent_pos[0] * cell_size + cell_size // 2)
        pygame.draw.circle(canvas, (120, 50, 250), ac, int(cell_size * 0.45))
        
        # 7. Draw HUD (Health, Energy, Hunger, Hydration)
        hud_w, hud_h = 120, 60
        hud_surface = pygame.Surface((hud_w, hud_h), pygame.SRCALPHA)
        hud_surface.fill((0, 0, 0, 120))  # Semi-transparent background
        
        # Health bar (Red)
        pygame.draw.rect(hud_surface, (255, 50, 50), (10, 8, int(100 * (self.health / 100.0)), 5))
        # Energy bar (Yellow)
        pygame.draw.rect(hud_surface, (255, 255, 50), (10, 20, int(100 * (self.energy / 100.0)), 5))
        # Satiation bar (Brown, 100 - Hunger)
        pygame.draw.rect(hud_surface, (150, 100, 50), (10, 32, int(100 * (1.0 - self.hunger / 100.0)), 5))
        # Hydration bar (Blue)
        pygame.draw.rect(hud_surface, (50, 150, 255), (10, 44, int(100 * (self.hydration / 100.0)), 5))
        
        canvas.blit(hud_surface, (5, 5))
        
        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        """Closes the environment and shuts down any active rendering windows."""
        if self.window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None
