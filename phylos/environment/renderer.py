import pygame
import numpy as np
from typing import Tuple, Dict, Any, List, Optional, Set
from phylos.environment.entities import Food, Predator, OtherAgent

class GridWorldRenderer:
    """
    Advanced Pygame visualizer for the PHYLOS Survival Grid World.
    Renders:
    - 32x32 grid tiles (ground, walls, water)
    - Entities (food, other agents, predators)
    - Predator detection radii and active chase vectors
    - Dense side-HUD pane displaying health/hunger/energy stats and the active brain modules/plasticity.
    """
    def __init__(
        self,
        grid_size: int = 32,
        cell_size: int = 16,
        hud_width: int = 280,
        render_fps: int = 10,
        render_mode: str = "human"
    ):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.grid_width = grid_size * cell_size
        self.grid_height = grid_size * cell_size
        self.hud_width = hud_width
        self.width = self.grid_width + self.hud_width
        self.height = self.grid_height
        self.render_fps = render_fps
        self.render_mode = render_mode

        self.window = None
        self.clock = None
        self.font = None
        self.small_font = None
        
        # Define Color Palette
        self.COLOR_BG = (220, 235, 220)          # Soft green/grass
        self.COLOR_GRID = (195, 210, 195)        # Grid line color
        self.COLOR_WALL = (70, 70, 75)           # Dark gray
        self.COLOR_WATER = (40, 130, 240)        # Blue
        self.COLOR_AGENT = (140, 50, 230)        # Purple
        self.COLOR_PREDATOR = (230, 40, 40)      # Bright Red
        self.COLOR_CONSPECIFIC = (30, 180, 180)  # Cyan
        self.COLOR_HUD_BG = (30, 30, 35)         # Dark background for HUD
        self.COLOR_TEXT_PRIMARY = (240, 240, 240)
        self.COLOR_TEXT_MUTED = (160, 160, 160)
        self.COLOR_ACTIVE = (50, 220, 90)        # Bright Green
        self.COLOR_INACTIVE = (120, 120, 125)    # Gray
        
        # Food colors
        self.FOOD_COLORS = {
            "berry": (250, 70, 70),       # Red
            "tuber": (145, 95, 45),       # Brown
            "mushroom": (180, 45, 180)    # Purple
        }

    def _init_pygame(self) -> None:
        """Initializes Pygame window and assets."""
        if self.window is not None:
            return
        
        pygame.init()
        pygame.font.init()
        
        # Load system fonts
        try:
            self.font = pygame.font.SysFont("Consolas", 14)
            self.small_font = pygame.font.SysFont("Consolas", 11)
        except Exception:
            self.font = pygame.font.Font(None, 16)
            self.small_font = pygame.font.Font(None, 12)
            
        if self.render_mode == "human":
            pygame.display.init()
            self.window = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("PHYLOS GridWorld Survival Visualizer")
        else:
            self.window = pygame.Surface((self.width, self.height))
            
        self.clock = pygame.time.Clock()

    def render(
        self,
        env: Any,
        brain: Optional[Any] = None
    ) -> Optional[np.ndarray]:
        """
        Renders a single step of the environment and brain states.
        
        Args:
            env: The GridWorldEnv instance.
            brain: The optional PhylosBrain instance.
            
        Returns:
            RGB array if render_mode is 'rgb_array', otherwise None.
        """
        self._init_pygame()
        
        # Construct surface
        canvas = pygame.Surface((self.width, self.height))
        canvas.fill(self.COLOR_BG)
        
        # 1. Draw Grid Lines
        for r in range(self.grid_size + 1):
            pygame.draw.line(
                canvas, 
                self.COLOR_GRID, 
                (0, r * self.cell_size), 
                (self.grid_width, r * self.cell_size),
                1
            )
        for c in range(self.grid_size + 1):
            pygame.draw.line(
                canvas, 
                self.COLOR_GRID, 
                (c * self.cell_size, 0), 
                (c * self.cell_size, self.grid_height),
                1
            )
            
        # 2. Draw Water
        for r, c in env.water_positions:
            rect = pygame.Rect(c * self.cell_size, r * self.cell_size, self.cell_size, self.cell_size)
            pygame.draw.rect(canvas, self.COLOR_WATER, rect)
            
        # 3. Draw Walls
        for r, c in env.wall_positions:
            rect = pygame.Rect(c * self.cell_size, r * self.cell_size, self.cell_size, self.cell_size)
            pygame.draw.rect(canvas, self.COLOR_WALL, rect)
            
        # 4. Draw Food Items
        for food in env.foods:
            center_x = food.position[1] * self.cell_size + self.cell_size // 2
            center_y = food.position[0] * self.cell_size + self.cell_size // 2
            if not food.is_depleted:
                color = self.FOOD_COLORS.get(food.food_type, (200, 200, 50))
                pygame.draw.circle(canvas, color, (center_x, center_y), int(self.cell_size * 0.35))
            else:
                # Regrowth progress marker
                pygame.draw.circle(canvas, (180, 180, 185), (center_x, center_y), int(self.cell_size * 0.15))
                
        # 5. Draw Other Agents (Conspecifics)
        for other in env.other_agents:
            center_x = other.position[1] * self.cell_size + self.cell_size // 2
            center_y = other.position[0] * self.cell_size + self.cell_size // 2
            pygame.draw.circle(canvas, self.COLOR_CONSPECIFIC, (center_x, center_y), int(self.cell_size * 0.4))
            
        # 6. Draw Predators & Detection / Chase Vectors
        agent_r, agent_c = env.agent_pos
        for predator in env.predators:
            pred_r, pred_c = predator.position
            center_x = pred_c * self.cell_size + self.cell_size // 2
            center_y = pred_r * self.cell_size + self.cell_size // 2
            
            # Draw predator shape (triangle pointing up or towards motion)
            points = [
                (center_x, pred_r * self.cell_size),
                (pred_c * self.cell_size, (pred_r + 1) * self.cell_size),
                ((pred_c + 1) * self.cell_size, (pred_r + 1) * self.cell_size)
            ]
            pygame.draw.polygon(canvas, self.COLOR_PREDATOR, points)
            
            # Draw Detection Cone / Circle
            det_radius_pixels = predator.detection_radius * self.cell_size
            det_surface = pygame.Surface((det_radius_pixels * 2, det_radius_pixels * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                det_surface,
                (230, 40, 40, 35),  # Translucent red detection circle
                (det_radius_pixels, det_radius_pixels),
                det_radius_pixels,
                1
            )
            canvas.blit(det_surface, (center_x - det_radius_pixels, center_y - det_radius_pixels))
            
            # Draw Chase Vector if chasing
            if predator.state == "chasing":
                agent_center_x = agent_c * self.cell_size + self.cell_size // 2
                agent_center_y = agent_r * self.cell_size + self.cell_size // 2
                # Draw thick dashed-like vector line
                pygame.draw.line(
                    canvas,
                    (255, 0, 0),
                    (center_x, center_y),
                    (agent_center_x, agent_center_y),
                    2
                )
                
        # 7. Draw Main Agent
        center_x = agent_c * self.cell_size + self.cell_size // 2
        center_y = agent_r * self.cell_size + self.cell_size // 2
        pygame.draw.circle(canvas, self.COLOR_AGENT, (center_x, center_y), int(self.cell_size * 0.45))
        
        # 8. Draw Side HUD
        hud_rect = pygame.Rect(self.grid_width, 0, self.hud_width, self.height)
        pygame.draw.rect(canvas, self.COLOR_HUD_BG, hud_rect)
        # Vertical divider line
        pygame.draw.line(canvas, (100, 100, 105), (self.grid_width, 0), (self.grid_width, self.height), 2)
        
        # Render HUD content
        self._render_hud_content(canvas, env, brain)
        
        # Blit to window
        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.render_fps)
            return None
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def _render_hud_content(self, canvas: pygame.Surface, env: Any, brain: Optional[Any]) -> None:
        """Helper to draw statistics, drives, and brain active modules in the HUD."""
        start_x = self.grid_width + 15
        y = 15
        
        # Draw Title
        title_surf = self.font.render("PHYLOS MONITORING HUD", True, (255, 215, 0))
        canvas.blit(title_surf, (start_x, y))
        y += 25
        
        # Step count & Stage
        dev_stage = "Unknown"
        lifetime_step = env.step_count
        if brain is not None and hasattr(brain, "state"):
            dev_stage = getattr(brain.state, "developmental_stage", "birth").upper()
            lifetime_step = getattr(brain.state, "step", env.step_count)
        
        step_surf = self.small_font.render(f"Global Steps: {lifetime_step}", True, self.COLOR_TEXT_PRIMARY)
        canvas.blit(step_surf, (start_x, y))
        y += 15
        stage_surf = self.small_font.render(f"Ontogeny Stage: {dev_stage}", True, (0, 200, 255))
        canvas.blit(stage_surf, (start_x, y))
        y += 25
        
        # Homeostatic Drives Section
        drives_header = self.font.render("HOMEOSTATIC DRIVES", True, (255, 255, 255))
        canvas.blit(drives_header, (start_x, y))
        y += 20
        
        drives = [
            ("Health", env.health, (255, 50, 50)),
            ("Energy", env.energy, (255, 220, 50)),
            ("Hunger", env.hunger, (230, 110, 40)),
            ("Hydration", env.hydration, (50, 150, 255))
        ]
        
        bar_w = 160
        bar_h = 10
        
        for name, val, color in drives:
            # Draw label
            label = self.small_font.render(f"{name}: {val:3.1f}%", True, self.COLOR_TEXT_PRIMARY)
            canvas.blit(label, (start_x, y))
            
            # Draw progress bar container
            bx = start_x + 90
            pygame.draw.rect(canvas, (60, 60, 65), (bx, y + 2, bar_w, bar_h))
            
            # Fill bar
            # Hunger works inversely (0% is good, 100% is bad), but let's render the bar representing satiation: 100 - hunger
            fill_pct = val / 100.0
            if name == "Hunger":
                fill_pct = (100.0 - val) / 100.0
            fill_pct = max(0.0, min(1.0, fill_pct))
            
            pygame.draw.rect(canvas, color, (bx, y + 2, int(bar_w * fill_pct), bar_h))
            y += 20
            
        y += 10
        
        # Brain Architecture section
        brain_header = self.font.render("NEURAL ARCHITECTURE", True, (255, 255, 255))
        canvas.blit(brain_header, (start_x, y))
        y += 20
        
        all_possible_modules = [
            "sensory_cortex",
            "limbic",
            "hippocampus",
            "cerebellum",
            "prefrontal",
            "basal_ganglia",
            "social_valence"
        ]
        
        active_modules = []
        plasticity_multipliers = {}
        if brain is not None and hasattr(brain, "state"):
            active_modules = getattr(brain.state, "active_modules", [])
            plasticity_multipliers = getattr(brain.state, "plasticity_multipliers", {})
        else:
            # Fallback based on step if no brain provided
            if env.step_count < 1000:
                active_modules = ["sensory_cortex", "limbic"]
            elif env.step_count < 10000:
                active_modules = ["sensory_cortex", "limbic", "hippocampus", "cerebellum"]
            else:
                active_modules = ["sensory_cortex", "limbic", "hippocampus", "cerebellum", "basal_ganglia", "prefrontal", "social_valence"]
                
        for mod in all_possible_modules:
            is_active = mod in active_modules
            dot_color = self.COLOR_ACTIVE if is_active else self.COLOR_INACTIVE
            
            # Draw bullet point dot
            pygame.draw.circle(canvas, dot_color, (start_x + 5, y + 6), 4)
            
            # Get plasticity text if active
            plast_text = ""
            if is_active and mod in plasticity_multipliers:
                plast_text = f" (pl: {plasticity_multipliers[mod]:.2f})"
            elif not is_active:
                plast_text = " (Locked)"
                
            mod_surf = self.small_font.render(
                f"{mod}{plast_text}", 
                True, 
                self.COLOR_TEXT_PRIMARY if is_active else self.COLOR_TEXT_MUTED
            )
            canvas.blit(mod_surf, (start_x + 15, y))
            y += 18
            
        y += 15
        
        # Last Action status
        action_header = self.font.render("MOTOR / COGNITIVE OUTPUT", True, (255, 255, 255))
        canvas.blit(action_header, (start_x, y))
        y += 20
        
        action_names = {
            0: "Move North",
            1: "Move North-East",
            2: "Move East",
            3: "Move South-East",
            4: "Move South",
            5: "Move South-West",
            6: "Move West",
            7: "Move North-West",
            8: "Consume Food",
            9: "Interact/Drink",
            10: "Wait/Conserve"
        }
        
        last_action = getattr(env, "last_action", None)
        if last_action is not None and last_action in action_names:
            act_text = f"Action: {action_names[last_action]}"
        else:
            act_text = "Action: N/A"
            
        act_surf = self.small_font.render(act_text, True, (255, 220, 100))
        canvas.blit(act_surf, (start_x, y))
        y += 15
        
        # Draw status info
        if hasattr(env, "foods"):
            active_food = sum(1 for f in env.foods if not f.is_depleted)
            food_surf = self.small_font.render(f"Active Food Sources: {active_food}/{len(env.foods)}", True, self.COLOR_TEXT_MUTED)
            canvas.blit(food_surf, (start_x, y))
            y += 15
            
        # Draw synaptic count details if present
        if brain is not None and hasattr(brain, "modules_dict"):
            total_synapses = 0
            pruned_synapses = 0
            for name, m in brain.modules_dict.items():
                if name in active_modules:
                    for p in m.parameters():
                        total_synapses += p.numel()
                    # Check if there is pruning info
                    if hasattr(m, "active_mask"):
                        mask = getattr(m, "active_mask")
                        if mask is not None:
                            pruned_synapses += (mask == 0).sum().item()
                            
            if total_synapses > 0:
                density = (total_synapses - pruned_synapses) / total_synapses
                syn_surf = self.small_font.render(f"Synaptic Density: {density * 100:.1f}%", True, self.COLOR_TEXT_MUTED)
                canvas.blit(syn_surf, (start_x, y))
                y += 15

    def close(self) -> None:
        """Closes Pygame windows and releases display resources."""
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None
            self.font = None
            self.small_font = None
