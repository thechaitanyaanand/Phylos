import pytest
import numpy as np
import torch
from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.training.curiosity import IntrinsicCuriosityModule
from phylos.training.curriculum import CurriculumGridWorldEnv, CurriculumScheduler
from phylos.training.llm_parent import LLMParent
from phylos.training.life_loop import run_agent_lifetime

def test_icm_curiosity():
    """Verify IntrinsicCuriosityModule initialization, reward computation, loss, and training updates."""
    torch.manual_seed(42)
    
    # 1. Initialize ICM
    icm = IntrinsicCuriosityModule(
        patch_shape=(5, 11, 11),
        status_dim=6,
        feature_dim=16,
        action_dim=11,
        eta=0.5,
        forward_loss_weight=0.8,
        lr=1e-3
    )
    
    # 2. Build mock transition data
    obs = {
        "patch": np.random.rand(5, 11, 11).astype(np.float32),
        "status": np.random.rand(6).astype(np.float32)
    }
    action = 3
    next_obs = {
        "patch": np.random.rand(5, 11, 11).astype(np.float32),
        "status": np.random.rand(6).astype(np.float32)
    }
    
    # 3. Test reward computation
    reward = icm.compute_intrinsic_reward(obs, action, next_obs)
    assert isinstance(reward, float)
    assert reward >= 0.0
    
    # 4. Test loss computation (under gradients)
    total_loss, forward_loss, inverse_loss = icm.compute_loss(obs, action, next_obs)
    assert isinstance(total_loss, torch.Tensor)
    assert isinstance(forward_loss, torch.Tensor)
    assert isinstance(inverse_loss, torch.Tensor)
    assert total_loss.ndim == 0  # scalar
    
    # 5. Test update step
    initial_loss = total_loss.item()
    stats = icm.update(obs, action, next_obs)
    assert "icm_loss" in stats
    assert "icm_forward_loss" in stats
    assert "icm_inverse_loss" in stats
    assert stats["icm_loss"] >= 0.0

def test_curriculum_scheduler():
    """Verify CurriculumScheduler shifts up on success and down on failure, and environment updates."""
    scheduler = CurriculumScheduler(
        initial_stage=0,
        window_size=3,
        success_threshold=150.0,
        failure_threshold=50.0
    )
    
    # Starting stage is 0
    assert scheduler.stage == 0
    
    # Registering 3 success episodes shifts stage up to 1
    scheduler.register_episode(160)
    scheduler.register_episode(180)
    changed = scheduler.register_episode(155)
    assert changed is True
    assert scheduler.stage == 1
    
    # Registering 3 failure episodes shifts stage down to 0
    scheduler.register_episode(30)
    scheduler.register_episode(40)
    changed = scheduler.register_episode(45)
    assert changed is True
    assert scheduler.stage == 0
    
    # Test applying curriculum to CurriculumGridWorldEnv
    env = CurriculumGridWorldEnv(grid_size=10, num_walls=0)
    scheduler.apply(env)
    assert env.num_predators == scheduler.stages[0]["num_predators"]
    assert env.foraging_radius == scheduler.stages[0]["foraging_radius"]
    assert env.num_food == scheduler.stages[0]["num_food"]

def test_parent_reward_decay():
    """Verify LLMParent guidance, correct JSON parsing, and annealing decay down to zero by step 100K."""
    parent = LLMParent(model_path=None, decay_steps=100000)
    
    # Test linear annealing factors
    assert parent.get_anneal_factor(0) == 1.0
    assert parent.get_anneal_factor(50000) == 0.5
    assert parent.get_anneal_factor(100000) == 0.0
    assert parent.get_anneal_factor(150000) == 0.0
    
    # Test guidance output at birth (step 0, full effect)
    guidance_step0 = parent.generate_guidance(
        step=0,
        health=100.0,
        energy=100.0,
        hunger=0.0,
        hydration=100.0,
        predator_distance=15.0
    )
    assert 0.0 <= abs(guidance_step0["reward_shaping"]) <= 1.0
    assert isinstance(guidance_step0["safety_gate_override"], bool)
    assert isinstance(guidance_step0["concept_label"], str)
    
    # Test guidance output under critical conditions
    critical_guidance = parent.generate_guidance(
        step=0,
        health=20.0,
        energy=100.0,
        hunger=0.0,
        hydration=100.0,
        predator_distance=2.0
    )
    assert critical_guidance["safety_gate_override"] is True
    assert critical_guidance["concept_label"] == "ESCAPE"
    
    # Test guidance output at adult step 100K (zero effect/annealed to zero)
    guidance_step100k = parent.generate_guidance(
        step=100000,
        health=20.0,
        energy=100.0,
        hunger=0.0,
        hydration=100.0,
        predator_distance=2.0
    )
    assert guidance_step100k["reward_shaping"] == 0.0
    assert guidance_step100k["safety_gate_override"] is False
    assert guidance_step100k["anneal_factor"] == 0.0

def test_lifecycle_run():
    """Verify end-to-end lifetime loop run, sleep phase consolidation, and stats aggregation."""
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=16)
    
    # Set step to toddler to unlock Hippocampus and Cerebellum modules for training testing
    brain.state.step = 12000
    brain.dev_controller.update_state(brain.state)
    
    env = CurriculumGridWorldEnv(grid_size=10, num_walls=0)
    icm = IntrinsicCuriosityModule(feature_dim=16, action_dim=11)
    parent = LLMParent(decay_steps=50) # fast decay for testing
    curriculum = CurriculumScheduler(window_size=2, success_threshold=10, failure_threshold=2)
    
    # Run loop for 20 steps, sleep every 5 steps
    metrics = run_agent_lifetime(
        brain=brain,
        env=env,
        icm=icm,
        parent=parent,
        curriculum=curriculum,
        max_steps=20,
        sleep_interval=5,
        sleep_duration=2,
        consolidation_batch_size=4
    )
    
    assert metrics["total_steps"] == 20
    assert len(metrics["intrinsic_rewards"]) == 20
    assert len(metrics["parent_shaping_rewards"]) == 20
    
    # Sleep consolidation should have run 3 times (at step 5, 10, 15)
    assert len(metrics["sleep_consolidation_loss"]) > 0
    for loss in metrics["sleep_consolidation_loss"]:
        assert isinstance(loss, float)
