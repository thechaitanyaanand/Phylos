import os
import sys
import argparse
import numpy as np
import torch
import pygame

from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.environment.renderer import GridWorldRenderer
from phylos.training.curriculum import CurriculumGridWorldEnv, CurriculumScheduler
from phylos.training.curiosity import IntrinsicCuriosityModule
from phylos.training.llm_parent import LLMParent
from phylos.training.life_loop import run_agent_lifetime

def get_predator_distance(patch: np.ndarray) -> float:
    """Helper to compute predator distance from patch."""
    predator_indices = np.argwhere(patch[3] > 0.0)
    if len(predator_indices) == 0:
        return 15.0
    dists = [float(np.linalg.norm(pos - np.array([5, 5]))) for pos in predator_indices]
    return min(dists)

def main():
    parser = argparse.ArgumentParser(description="PHYLOS Real-time Pygame Visualizer")
    parser.add_argument("--genome_path", type=str, default="best_genome.json", help="Path to the saved genome JSON file")
    parser.add_argument("--fps", type=int, default=8, help="Frames per second for rendering")
    parser.add_argument("--max_steps", type=int, default=1000, help="Maximum simulation steps")
    parser.add_argument("--stage", type=int, default=1, help="Curriculum stage (0 to 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for environment initialization")
    args = parser.parse_args()

    # 1. Load Genome
    if not os.path.exists(args.genome_path):
        print(f"Genome checkpoint not found at {args.genome_path}. Instantiating default PhylosGenome.")
        genome = PhylosGenome(genome_id="default_visualize")
    else:
        print(f"Loading genome from {args.genome_path}...")
        genome = PhylosGenome.deserialize(args.genome_path)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")  # CPU is sufficient for single visual evaluation

    # 2. Instantiate Environment & Scheduler
    env = CurriculumGridWorldEnv(grid_size=32)
    curriculum = CurriculumScheduler(initial_stage=args.stage)
    curriculum.apply(env)

    # 3. Instantiate Brain
    brain = PhylosBrain(genome, routing_dim=64).to(device)
    # Put brain in evaluation mode but allow local updates tracking activations
    brain.eval()
    
    # Enable hippocampus and sensory cortex for testing if not yet active
    if len(brain.state.active_modules) < 3:
        # Manually unlock more modules for better visual demonstration
        brain.state.step = 12000
        brain.dev_controller.update_state(brain.state)

    # 4. Instantiate custom Pygame Renderer
    renderer = GridWorldRenderer(
        grid_size=32,
        cell_size=16,
        hud_width=280,
        render_fps=args.fps,
        render_mode="human"
    )

    # Reset environment
    obs, info = env.reset(seed=args.seed)
    
    step_count = 0
    total_reward = 0.0
    episode_count = 0
    
    print("\nStarting visualizer. Close the Pygame window or press Ctrl+C in console to exit.")
    
    running = True
    try:
        while running and step_count < args.max_steps:
            # Check for window close events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                        break
            
            if not running:
                break
                
            # Construct brain input
            patch = obs["patch"]
            status = obs["status"]
            sensory_input = np.concatenate([patch.flatten(), status])
            sensory_tensor = torch.from_numpy(sensory_input).unsqueeze(0).float().to(device)
            
            # Predict action values
            with torch.no_grad():
                action_logits = brain(sensory_tensor)
                action = int(torch.argmax(action_logits, dim=-1).item())
                
            # Perform action step
            next_obs, reward, terminated, truncated, info = env.step(action)
            env.last_action = action
            total_reward += reward
            step_count += 1
            
            # Feed current step information back to the brain's state metadata for HUD metrics
            brain.state.step += 1
            brain.dev_controller.update_state(brain.state)
            
            # Record brain activations in last_outputs for HUD sparsity / metrics computation
            # If not already populated, fill with dummy data to avoid HUD rendering crash
            if not hasattr(brain, "last_outputs") or not brain.last_outputs:
                brain.last_outputs = {
                    m: type('DummyOutput', (object,), {'sparsity': 0.05, 'activations': torch.zeros((1, 64))})()
                    for m in brain.state.active_modules
                }
                
            # Render grid and HUD
            renderer.render(env, brain)
            
            if terminated or truncated:
                episode_count += 1
                print(f"Episode {episode_count} ended after {env.step_count} steps. Total Reward: {total_reward:.2f}")
                obs, info = env.reset()
                total_reward = 0.0
            else:
                obs = next_obs
                
    except KeyboardInterrupt:
        print("\nVisualizer terminated by user.")
    finally:
        renderer.close()
        env.close()
        print("Visualizer resources cleaned up. Exit.")

if __name__ == "__main__":
    main()
