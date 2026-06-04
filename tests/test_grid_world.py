import pytest
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Dict, Box, Discrete

from phylos.environment.grid_world import GridWorldEnv
from phylos.environment.entities import Food, Predator, Water

def test_grid_world_space_definitions():
    """Verify that the observation and action spaces match Gymnasium specs."""
    env = GridWorldEnv()
    
    # Check action space
    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == 11
    
    # Check observation space
    assert isinstance(env.observation_space, Dict)
    assert "patch" in env.observation_space.spaces
    assert "status" in env.observation_space.spaces
    
    patch_space = env.observation_space.spaces["patch"]
    status_space = env.observation_space.spaces["status"]
    
    assert isinstance(patch_space, Box)
    assert patch_space.shape == (5, 11, 11)
    assert patch_space.dtype == np.float32
    
    assert isinstance(status_space, Box)
    assert status_space.shape == (6,)
    assert status_space.dtype == np.float32

def test_grid_world_reset_determinism():
    """Verify that resetting the environment with the same seed produces identical results."""
    env = GridWorldEnv()
    
    obs1, info1 = env.reset(seed=42)
    pos1 = env.agent_pos
    walls1 = set(env.wall_positions)
    water1 = set(env.water_positions)
    
    obs2, info2 = env.reset(seed=42)
    pos2 = env.agent_pos
    walls2 = set(env.wall_positions)
    water2 = set(env.water_positions)
    
    # Test identical agent starting position and static terrain positions
    assert pos1 == pos2
    assert walls1 == walls2
    assert water1 == water2
    
    # Test identical observations
    np.testing.assert_allclose(obs1["patch"], obs2["patch"])
    np.testing.assert_allclose(obs1["status"], obs2["status"])

def test_grid_world_step_movement():
    """Verify movement actions and wall blocking."""
    env = GridWorldEnv(grid_size=10, num_walls=0, num_water_tiles=0, num_food=0, num_predators=0, num_other_agents=0)
    obs, info = env.reset(seed=123)
    
    # Put agent at (5, 5)
    env.agent_pos = (5, 5)
    
    # Move North (Action 0: offset (-1, 0))
    obs, reward, term, trunc, info = env.step(0)
    assert env.agent_pos == (4, 5)
    
    # Move South-East (Action 3: offset (1, 1))
    obs, reward, term, trunc, info = env.step(3)
    assert env.agent_pos == (5, 6)
    
    # Add a wall at (4, 6) (North-West from (5, 6) is offset (-1, -1) => (4, 5))
    # Let's add a wall at (4, 6) and move North-East (Action 1: offset (-1, 1) => (4, 7))
    env.wall_positions.add((4, 7))
    obs, reward, term, trunc, info = env.step(1)
    # Movement blocked, should stay at (5, 6)
    assert env.agent_pos == (5, 6)
    assert info["wall_bump"] is True

def test_grid_world_survival_decay():
    """Verify homeostatic drive updates and health penalties."""
    env = GridWorldEnv(
        grid_size=10, 
        num_walls=0, 
        num_water_tiles=0, 
        num_food=0, 
        num_predators=0, 
        num_other_agents=0,
        hunger_decay=1.0,
        energy_decay=1.0,
        hydration_decay=1.0,
        health_decay=5.0
    )
    obs, info = env.reset(seed=123)
    
    # Start values
    env.energy = 50.0
    env.hunger = 88.0
    env.hydration = 50.0
    env.health = 100.0
    
    # Wait step (Action 10: wait_energy_decay = energy_decay * 0.5 = 0.5)
    obs, reward, term, trunc, info = env.step(10)
    
    assert env.energy == 49.5
    assert env.hunger == 88.5
    assert env.hydration == 49.5
    assert env.health == 100.0  # Hunger is 88.5, which is < 90.0, so no starvation damage yet
    
    # Move step (Action 0: orthogonal move, e_decay = energy_decay * 1.5 = 1.5, hunger increase = hunger_decay * 1.2 = 1.2)
    obs, reward, term, trunc, info = env.step(0)
    
    assert env.energy == 48.0
    assert env.hunger == 89.7
    assert env.hydration == 48.1  # hydration decay = hydration_decay * 1.4 = 1.4 => 49.5 - 1.4 = 48.1
    
    # Wait step (Action 10: hunger increases by 0.5 => 90.2)
    obs, reward, term, trunc, info = env.step(10)
    assert env.hunger == 90.2
    assert env.health < 100.0  # Should have taken starvation damage because hunger >= 90.0
    assert info["health_loss"] > 0.0

def test_grid_world_eating_drinking():
    """Verify eating food and drinking water restore corresponding drives."""
    env = GridWorldEnv(grid_size=10, num_walls=0, num_water_tiles=0, num_food=0, num_predators=0, num_other_agents=0)
    env.reset(seed=123)
    
    # Place a food item at (3, 3)
    food_item = Food(position=(3, 3), food_type="berry", energy_value=25.0, hunger_reduction=35.0, regrowth_time=10)
    env.foods = [food_item]
    
    # Place agent at (3, 3)
    env.agent_pos = (3, 3)
    env.energy = 50.0
    env.hunger = 50.0
    
    # Eat action (Action 8)
    obs, reward, term, trunc, info = env.step(8)
    
    # Check that energy and hunger are updated
    # Food restores 25 energy, but eat action itself decays energy by energy_decay * 1.0 (0.5)
    # So: 50.0 + 25.0 - 0.5 = 74.5
    assert env.energy == 74.5
    # Hunger reduced by 35.0, but increases by hunger_decay * 1.0 (0.5)
    # So: 50.0 - 35.0 + 0.5 = 15.5
    assert env.hunger == 15.5
    assert food_item.is_depleted is True
    assert info["food_eaten_reward"] > 0.0
    
    # Next, place water at (4, 4) and agent there
    env.water_positions.add((4, 4))
    env.agent_pos = (4, 4)
    env.hydration = 40.0
    
    # Interact action (Action 9)
    obs, reward, term, trunc, info = env.step(9)
    
    # Hydration should be restored to 100.0
    assert env.hydration == 100.0
    assert info["water_drunk_reward"] > 0.0

def test_grid_world_predator_strike():
    """Verify predator chasing and strike behavior."""
    env = GridWorldEnv(grid_size=10, num_walls=0, num_water_tiles=0, num_food=0, num_predators=0, num_other_agents=0)
    env.reset(seed=123)
    
    # Spawn predator at (5, 5) and agent at (5, 6) (distance is 1, within detection radius)
    predator = Predator(position=(5, 5), predator_id="p1", patrol_path=[], detection_radius=5, attack_damage=20.0)
    env.predators = [predator]
    env.agent_pos = (5, 6)
    env.health = 100.0
    
    # Wait step (Action 10)
    obs, reward, term, trunc, info = env.step(10)
    
    # Predator should chase the agent (moves from (5, 5) to (5, 6))
    # And then attack the agent since they end up on the same tile
    assert predator.position == env.agent_pos
    assert env.health == 80.0
    assert info["predator_strike"] is True
    # The step reward should contain predator strike penalty
    assert reward < -20.0

def test_grid_world_curiosity_hook():
    """Verify curiosity hook integration in reward shaping."""
    called_with = []
    
    def my_curiosity(prev, act, curr):
        called_with.append((prev, act, curr))
        return 1.5
        
    env = GridWorldEnv(grid_size=10, num_walls=0, num_water_tiles=0, num_food=0, num_predators=0, num_other_agents=0, curiosity_hook=my_curiosity)
    env.reset(seed=123)
    
    # Execute a step
    obs, reward, term, trunc, info = env.step(10)
    
    # Verify hook was called
    assert len(called_with) == 1
    # Verify curiosity reward was added
    # Without curiosity, wait step reward is around -0.5 (drive penalties for hunger, energy, hydration)
    # With curiosity, it should be increased by 1.5
    assert reward > 0.0
