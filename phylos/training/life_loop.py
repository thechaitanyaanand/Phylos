import logging
import numpy as np
import torch
from typing import Dict, Any, List, Optional
from phylos.core.brain import PhylosBrain
from phylos.training.curiosity import IntrinsicCuriosityModule
from phylos.training.curriculum import CurriculumGridWorldEnv, CurriculumScheduler
from phylos.training.llm_parent import LLMParent

logger = logging.getLogger(__name__)

def get_predator_distance(patch: np.ndarray) -> float:
    """Computes the Euclidean distance to the closest predator within the Fov patch (11x11)."""
    # Channel 3 is predators
    predator_indices = np.argwhere(patch[3] > 0.0)
    if len(predator_indices) == 0:
        return 15.0  # Safe large distance
    # Center is at (5, 5)
    dists = [float(np.linalg.norm(pos - np.array([5, 5]))) for pos in predator_indices]
    return min(dists)

def get_override_action(obs: Dict[str, np.ndarray], env: CurriculumGridWorldEnv) -> int:
    """
    Computes a safety override action to escape the nearest predator
    by moving in the opposite direction.
    """
    patch = obs["patch"]
    predator_indices = np.argwhere(patch[3] > 0.0)
    
    if len(predator_indices) > 0:
        # Find closest predator relative to center (5, 5)
        dists = [np.abs(r - 5) + np.abs(c - 5) for r, c in predator_indices]
        closest_idx = np.argmin(dists)
        pred_r, pred_c = predator_indices[closest_idx]
        
        # Predator vector relative to agent: (pred_r - 5, pred_c - 5)
        # Move vector is opposite:
        move_r = -(pred_r - 5)
        move_c = -(pred_c - 5)
        
        # Choose direction in env.MOVES (0-7) with highest alignment/dot product
        best_action = 10  # default to Wait (10)
        best_alignment = -999.0
        for act, move in enumerate(env.MOVES):
            alignment = move[0] * move_r + move[1] * move_c
            if alignment > best_alignment:
                best_alignment = alignment
                best_action = act
        return best_action
        
    # If no predator seen but override is active, eat/drink if status is low, else random move
    status = obs["status"]
    if status[2] > 0.7:  # High hunger
        return 8  # Eat
    elif status[3] < 0.3:  # Low hydration
        return 9  # Interact (drink)
    return env.action_space.sample()

def insert_ca3_anchor(hippocampus_module: Any, concept_label: str) -> None:
    """
    Creates a sparse kWTA-compliant prototype pattern matching the concept label,
    and inserts it into CA3 Hopfield memory.
    """
    if not hasattr(hippocampus_module, "memory_buffer"):
        return
        
    state = np.random.get_state()
    # Seed generator with hash of the label to obtain a deterministic prototype per concept
    np.random.seed(abs(hash(concept_label)) % (2**32))
    
    pattern = np.zeros(hippocampus_module.ca3_dim, dtype=np.float32)
    indices = np.random.choice(hippocampus_module.ca3_dim, hippocampus_module.k, replace=False)
    pattern[indices] = 1.0
    
    # Restore random state
    np.random.set_state(state)
    
    # Store into CA3 memory
    pattern_tensor = torch.from_numpy(pattern).to(hippocampus_module.memory_buffer.device)
    hippocampus_module.memory_buffer[hippocampus_module.memory_ptr] = pattern_tensor
    hippocampus_module.memory_ptr = (hippocampus_module.memory_ptr + 1) % hippocampus_module.memory_size

def run_agent_lifetime(
        brain: PhylosBrain,
        env: CurriculumGridWorldEnv,
        icm: IntrinsicCuriosityModule,
        parent: LLMParent,
        curriculum: CurriculumScheduler,
        max_steps: int = 5000,
        sleep_interval: int = 1000,
        sleep_duration: int = 5,
        consolidation_batch_size: int = 32
) -> Dict[str, Any]:
    """
    Executes the main lifetime training loop of a PHYLOS agent.
    Coordinates environment interactions, local plasticity updates, EWC checks,
    LLM parent feedback, curiosity reward shaping, sleep phases, and curriculum shifts.
    """
    # Set curiosity hook in the environment
    env.curiosity_hook = icm.compute_intrinsic_reward
    
    # Apply initial curriculum stages
    curriculum.apply(env)
    
    # Start environment
    obs, info = env.reset()
    
    total_steps = 0
    total_episodes = 0
    episode_steps = 0
    episode_reward = 0.0
    
    last_stage = brain.state.developmental_stage
    
    # Metrics collection
    metrics = {
        "lifetime_rewards": [],
        "intrinsic_rewards": [],
        "parent_shaping_rewards": [],
        "survival_lengths": [],
        "stage_transitions": [],
        "local_loss_history": [],
        "icm_loss_history": [],
        "sleep_consolidation_loss": []
    }
    
    while total_steps < max_steps:
        # 1. Developmental stage check
        current_stage = brain.state.developmental_stage
        if current_stage != last_stage:
            logger.info(f"Step {total_steps}: Agent transitioned developmental stage: {last_stage} -> {current_stage}")
            metrics["stage_transitions"].append((total_steps, last_stage, current_stage))
            last_stage = current_stage
            
        # 2. Periodic sleep/replay memory consolidation phase
        if total_steps > 0 and total_steps % sleep_interval == 0:
            if "hippocampus" in brain.state.active_modules:
                hippo = brain.modules_dict["hippocampus"]
                logger.info(f"Step {total_steps}: Entering sleep phase for memory consolidation ({sleep_duration} steps)...")
                sleep_losses = []
                
                # Save metadata to avoid shape mismatch warning during batch replay
                temp_metadata = brain.state.metadata.copy()
                brain.state.metadata.clear()
                # Set safe defaults
                brain.state.metadata["reward"] = 0.0
                brain.state.metadata["predator_distance"] = 10.0
                
                # Consolidate memories during sleep
                brain.eval()  # Set brain to eval but keep tracking activations
                for _ in range(sleep_duration):
                    batch = hippo.sample_replay(consolidation_batch_size)
                    if batch:
                        # Extract sensory representations
                        sensory_list = [exp["sensory_in"] for exp in batch]
                        sensory_batch = torch.stack(sensory_list).to(next(brain.parameters()).device)
                        
                        # Run dreaming forward pass
                        with torch.no_grad():
                            _ = brain(sensory_batch)
                            
                        # Perform local updates
                        stats = brain.local_learn(brain.last_inputs, brain.last_outputs)
                        if "sensory_cortex" in stats:
                            sleep_losses.append(stats["sensory_cortex"].get("local_loss", 0.0))
                            
                # Restore original metadata
                brain.state.metadata = temp_metadata
                
                if sleep_losses:
                    metrics["sleep_consolidation_loss"].append(float(np.mean(sleep_losses)))
                    
        # 3. Process observation and make action decision
        patch = obs["patch"]
        status = obs["status"]
        
        # Flatten patch (605) and status (6) into single 611-dimensional input
        sensory_input = np.concatenate([patch.flatten(), status])
        sensory_tensor = torch.from_numpy(sensory_input).unsqueeze(0).float().to(next(brain.parameters()).device)
        
        # Run forward pass through brain
        brain.train()
        action_logits = brain(sensory_tensor)
        
        # Extract environment/agent values for LLM Parent
        health = float(status[0] * 100.0)
        energy = float(status[1] * 100.0)
        hunger = float(status[2] * 100.0)
        hydration = float(status[3] * 100.0)
        predator_dist = get_predator_distance(patch)
        
        # Query LLM parent guidance
        guidance = parent.generate_guidance(
            step=total_steps,
            health=health,
            energy=energy,
            hunger=hunger,
            hydration=hydration,
            predator_distance=predator_dist
        )
        
        # Action routing based on LLM parent danger gating
        if guidance["safety_gate_override"]:
            action = get_override_action(obs, env)
        else:
            # Epsilon-greedy exploration policy
            epsilon = max(0.01, 0.1 - (total_steps / 20000.0))
            if np.random.rand() < epsilon:
                action = int(env.action_space.sample())
            else:
                action = int(torch.argmax(action_logits, dim=-1).item())
                
        # Insert CA3 prototype anchor if concept label is generated and hippocampus is active
        if "hippocampus" in brain.state.active_modules:
            insert_ca3_anchor(brain.modules_dict["hippocampus"], guidance["concept_label"])
            
        # 4. Step the environment (automatically runs the registered curiosity hook)
        next_obs, env_reward, terminated, truncated, info = env.step(action)
        
        # Extract intrinsic curiosity reward from the step output
        # env_reward already includes the hook output. Let's compute curiosity separately for logging.
        intrinsic_reward = icm.compute_intrinsic_reward(obs, action, next_obs)
        metrics["intrinsic_rewards"].append(intrinsic_reward)
        
        # Combine env reward (with curiosity) and LLM parent reward shaping
        parent_shaping = guidance["reward_shaping"]
        metrics["parent_shaping_rewards"].append(parent_shaping)
        
        total_step_reward = env_reward + parent_shaping
        episode_reward += total_step_reward
        
        # 5. Local brain plasticity step
        # Set agent metadata for modules (e.g. Limbic uses reward and predator distance)
        brain.state.metadata["reward"] = float(total_step_reward)
        brain.state.metadata["predator_distance"] = predator_dist
        brain.state.metadata["action"] = torch.tensor([action], dtype=torch.long)
        
        local_stats = brain.local_learn(brain.last_inputs, brain.last_outputs)
        if "sensory_cortex" in local_stats:
            metrics["local_loss_history"].append(local_stats["sensory_cortex"].get("local_loss", 0.0))
            
        # 6. Intrinsic Curiosity Model weight updates
        icm_stats = icm.update(obs, action, next_obs)
        metrics["icm_loss_history"].append(icm_stats["icm_loss"])
        
        # Step increment
        total_steps += 1
        episode_steps += 1
        
        # 7. Check for episode completion
        if terminated or truncated:
            metrics["lifetime_rewards"].append(episode_reward)
            metrics["survival_lengths"].append(episode_steps)
            
            # Update curriculum difficulty
            stage_changed = curriculum.register_episode(episode_steps)
            if stage_changed:
                curriculum.apply(env)
                logger.info(f"Curriculum shifted to stage {curriculum.stage}: {curriculum.get_current_params()}")
                
            # Reset episode parameters
            obs, info = env.reset()
            episode_steps = 0
            episode_reward = 0.0
            total_episodes += 1
        else:
            obs = next_obs
            
    # Final episode cleanup if loop exited mid-run
    if episode_steps > 0:
        metrics["lifetime_rewards"].append(episode_reward)
        metrics["survival_lengths"].append(episode_steps)
        
    metrics["total_episodes"] = total_episodes
    metrics["total_steps"] = total_steps
    
    return metrics
