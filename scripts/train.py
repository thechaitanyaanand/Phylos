import os
import argparse
from typing import Optional, List, Tuple
import numpy as np
import torch
from tqdm import tqdm

from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.evolution.population import PopulationCoordinator
from phylos.training.curriculum import CurriculumGridWorldEnv, CurriculumScheduler
from phylos.training.curiosity import IntrinsicCuriosityModule
from phylos.training.llm_parent import LLMParent
from phylos.training.life_loop import run_agent_lifetime

def evaluate_population(
    genomes: list,
    steps_per_eval: int,
    device: torch.device,
    nvidia_api_key: Optional[str] = None,
    nvidia_model: str = "nvidia/llama-3.1-nemotron-70b-instruct",
    api_base_url: str = "https://integrate.api.nvidia.com/v1"
) -> tuple:
    """
    Evaluates a population of genomes in the survival environment.
    
    Returns:
        objectives_list: List of [survival_length, average_episode_reward]
        bds_list: List of [exploration_coverage, energy_efficiency]
    """
    from typing import Optional
    objectives_list = []
    bds_list = []
    
    for genome in genomes:
        # 1. Instantiate Brain on target device
        # We can pass routing_dim=64 (or whatever dimension routing uses)
        brain = PhylosBrain(genome, routing_dim=64).to(device)
        
        # 2. Instantiate Environment
        env = CurriculumGridWorldEnv(grid_size=32)
        
        # 3. Instantiate Curriculum, Curiosity, and Parent guidance
        curriculum = CurriculumScheduler(window_size=3, success_threshold=150.0, failure_threshold=50.0)
        icm = IntrinsicCuriosityModule(
            patch_shape=(5, 11, 11),
            status_dim=6,
            feature_dim=16,
            action_dim=11
        ).to(device)
        
        parent = LLMParent(
            decay_steps=steps_per_eval,
            api_key=nvidia_api_key,
            model_name=nvidia_model,
            base_url=api_base_url
        )
        
        # 4. Custom step wrapper to track exploration coverage & energy efficiency
        visited_cells = set()
        energy_history = []
        
        original_step = env.step
        def tracked_step(action):
            obs, reward, term, trunc, info = original_step(action)
            visited_cells.add(env.agent_pos)
            energy_history.append(env.energy)
            return obs, reward, term, trunc, info
            
        env.step = tracked_step
        
        # Ensure we record initial position
        visited_cells.add(env.agent_pos)
        energy_history.append(env.energy)
        
        # 5. Run agent lifetime
        # Lower sleep interval for fast simulation
        metrics = run_agent_lifetime(
            brain=brain,
            env=env,
            icm=icm,
            parent=parent,
            curriculum=curriculum,
            max_steps=steps_per_eval,
            sleep_interval=100,
            sleep_duration=2,
            consolidation_batch_size=8
        )
        
        # 6. Extract Objectives
        survival_lengths = metrics.get("survival_lengths", [0])
        lifetime_rewards = metrics.get("lifetime_rewards", [0.0])
        
        avg_survival = float(np.mean(survival_lengths)) if survival_lengths else 0.0
        avg_reward = float(np.mean(lifetime_rewards)) if lifetime_rewards else 0.0
        
        objectives = [avg_survival, avg_reward]
        
        # 7. Extract Behavioral Descriptors (BDs)
        # Exploration coverage: fraction of 32x32 grid cells visited
        exploration_coverage = len(visited_cells) / (env.grid_size * env.grid_size)
        
        # Energy efficiency: mean energy divided by 100
        energy_efficiency = float(np.mean(energy_history)) / 100.0 if energy_history else 0.0
        
        # Ensure values clamp to [0.0, 1.0] for MAP-Elites grid mapping
        exploration_coverage = max(0.0, min(1.0, exploration_coverage))
        energy_efficiency = max(0.0, min(1.0, energy_efficiency))
        
        bds = [exploration_coverage, energy_efficiency]
        
        objectives_list.append(objectives)
        bds_list.append(bds)
        
    return objectives_list, bds_list

def main():
    parser = argparse.ArgumentParser(description="PHYLOS MAP-Elites Training Entry Point")
    parser.add_argument("--generations", type=int, default=5, help="Number of evolutionary generations")
    parser.add_argument("--pop_size", type=int, default=10, help="Population size per generation")
    parser.add_argument("--steps_per_eval", type=int, default=300, help="Environment steps per evaluation")
    parser.add_argument("--archive_dim", type=int, default=5, help="MAP-Elites grid dimension (dim x dim)")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--load_checkpoint", type=str, default=None, help="Path to load a saved coordinator checkpoint")
    parser.add_argument("--out_genome_path", type=str, default="best_genome.json", help="Path to save the best elite genome")
    parser.add_argument("--nvidia_api_key", type=str, default=None, help="NVIDIA API Key for NIM hosted parent guidance")
    parser.add_argument("--nvidia_model", type=str, default="nvidia/llama-3.1-nemotron-70b-instruct", help="NVIDIA NIM model ID to query")
    parser.add_argument("--api_base_url", type=str, default="https://integrate.api.nvidia.com/v1", help="Base URL for hosted/local OpenAI-compatible LLM endpoint (e.g. http://localhost:11434/v1 for Ollama)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    # Create checkpoint dir
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using device: {device}")

    # Initialize Coordinator
    if args.load_checkpoint and os.path.exists(args.load_checkpoint):
        print(f"Loading population coordinator from checkpoint: {args.load_checkpoint}")
        coordinator = PopulationCoordinator.load_checkpoint(args.load_checkpoint)
    else:
        print("Initializing new population coordinator with ancestor genome...")
        ancestor = PhylosGenome(genome_id="ancestor")
        coordinator = PopulationCoordinator(
            ancestor_genome=ancestor,
            population_size=args.pop_size,
            archive_dims=(args.archive_dim, args.archive_dim),
            bd_ranges=((0.0, 1.0), (0.0, 1.0))
        )

    # Evolution Loop
    for gen in range(coordinator.generation, args.generations):
        print(f"\n--- Generation {gen + 1}/{args.generations} ---")
        
        # Define evaluation wrapper
        def evaluate_fn(pop):
            return evaluate_population(
                pop,
                steps_per_eval=args.steps_per_eval,
                device=device,
                nvidia_api_key=args.nvidia_api_key,
                nvidia_model=args.nvidia_model,
                api_base_url=args.api_base_url
            )
            
        stats = coordinator.step_generation(evaluate_fn)
        
        print(f"Archive Size: {stats['archive_size']}")
        print(f"New elites added: {stats['added_to_archive']}")
        print(f"Average objectives: {stats['average_objectives']}")
        
        # Save checkpoint after each generation
        ckpt_path = os.path.join(args.checkpoint_dir, f"coordinator_gen_{gen + 1}.json")
        coordinator.save_checkpoint(ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

    # Extract best genome from archive
    if coordinator.archive.archive:
        best_entry = None
        best_fitness = -float("inf")
        
        for coords, entry in coordinator.archive.archive.items():
            # Optimize for highest survival steps, tie break with reward sum
            survival_score = entry["objectives"][0]
            reward_score = entry["objectives"][1]
            fitness = survival_score * 1000.0 + reward_score
            
            if fitness > best_fitness:
                best_fitness = fitness
                best_entry = entry
                
        if best_entry is not None:
            best_genome = best_entry["genome"]
            best_genome.serialize(args.out_genome_path)
            print(f"\nBest genome saved to {args.out_genome_path} with coordinates {best_entry['bds']}")
            print(f"Objectives achieved: {best_entry['objectives']}")
        else:
            print("\nNo best entry found in archive.")
    else:
        # Fallback: save first genome from population
        if coordinator.population:
            coordinator.population[0].serialize(args.out_genome_path)
            print(f"\nArchive empty. Saved first population member to {args.out_genome_path}")
        else:
            print("\nNo population/archive available to save.")

if __name__ == "__main__":
    main()
