import json
import numpy as np
import torch
from typing import Dict, Any, List, Optional

class MetricsManager:
    """
    Tracks and logs survival, training, behavioral, and neuro-architectural metrics:
    - Survival steps per episode
    - Active module count per developmental stage
    - Average activation sparsity across all active modules
    - Synaptic density and active-to-total synaptic count ratios
    - Reward averages (environmental, intrinsic, parent)
    """
    def __init__(self):
        # Episode-level history
        self.episode_history: List[Dict[str, Any]] = []
        
        # Step-level metrics buffer (flushed at the end of each episode)
        self.step_buffer: Dict[str, List[float]] = {
            "active_module_count": [],
            "avg_sparsity": [],
            "synaptic_ratio": [],
            "environmental_reward": [],
            "intrinsic_reward": [],
            "parent_reward": [],
            "total_reward": []
        }
        
        self.total_steps = 0
        self.total_episodes = 0

    def log_step(
        self,
        brain: Any,
        env_reward: float,
        intrinsic_reward: float,
        parent_reward: float,
        total_reward: float
    ) -> None:
        """
        Logs metrics from a single execution step.
        
        Args:
            brain: PhylosBrain instance.
            env_reward: Base reward from environment.
            intrinsic_reward: Intrinsic curiosity reward.
            parent_reward: LLM Parent reward shaping.
            total_reward: Combined reward.
        """
        self.total_steps += 1
        
        # 1. Active module count
        active_modules = []
        if hasattr(brain, "state") and hasattr(brain.state, "active_modules"):
            active_modules = brain.state.active_modules
        active_count = len(active_modules)
        self.step_buffer["active_module_count"].append(float(active_count))
        
        # 2. Average activation sparsity
        sparsity_list = []
        if hasattr(brain, "last_outputs") and brain.last_outputs:
            for name, out in brain.last_outputs.items():
                if name in active_modules:
                    # Try to get pre-calculated sparsity from module output
                    if hasattr(out, "sparsity") and out.sparsity is not None:
                        sparsity_list.append(float(out.sparsity))
                    elif hasattr(out, "activations") and out.activations is not None:
                        # Fallback: compute manually
                        act = out.activations
                        # Sparsity defined as proportion of values near zero (< 1e-4)
                        near_zero = (torch.abs(act) < 1e-4).float().mean().item()
                        sparsity_list.append(float(near_zero))
                        
        avg_sparsity = float(np.mean(sparsity_list)) if sparsity_list else 0.0
        self.step_buffer["avg_sparsity"].append(avg_sparsity)
        
        # 3. Synaptic count ratio (non-zero weights / total weights)
        total_synapses = 0
        active_synapses = 0
        if hasattr(brain, "modules_dict"):
            for name, m in brain.modules_dict.items():
                if name in active_modules:
                    for param_name, param in m.named_parameters():
                        if "weight" in param_name:
                            total_synapses += param.numel()
                            active_synapses += int((param != 0.0).sum().item())
                            
        synaptic_ratio = float(active_synapses / total_synapses) if total_synapses > 0 else 1.0
        self.step_buffer["synaptic_ratio"].append(synaptic_ratio)
        
        # 4. Reward logs
        self.step_buffer["environmental_reward"].append(float(env_reward))
        self.step_buffer["intrinsic_reward"].append(float(intrinsic_reward))
        self.step_buffer["parent_reward"].append(float(parent_reward))
        self.step_buffer["total_reward"].append(float(total_reward))

    def log_episode(self, survival_steps: int) -> Dict[str, Any]:
        """
        Finalizes logging for the current episode, aggregates step buffers, and saves the summary.
        
        Args:
            survival_steps: The number of survival steps achieved in this episode.
            
        Returns:
            The aggregated episode dictionary.
        """
        self.total_episodes += 1
        
        # Aggregate step buffer
        episode_summary = {
            "episode_idx": self.total_episodes,
            "survival_steps": survival_steps,
            "mean_active_modules": float(np.mean(self.step_buffer["active_module_count"])) if self.step_buffer["active_module_count"] else 0.0,
            "mean_sparsity": float(np.mean(self.step_buffer["avg_sparsity"])) if self.step_buffer["avg_sparsity"] else 0.0,
            "mean_synaptic_ratio": float(np.mean(self.step_buffer["synaptic_ratio"])) if self.step_buffer["synaptic_ratio"] else 1.0,
            "sum_environmental_reward": float(np.sum(self.step_buffer["environmental_reward"])),
            "sum_intrinsic_reward": float(np.sum(self.step_buffer["intrinsic_reward"])),
            "sum_parent_reward": float(np.sum(self.step_buffer["parent_reward"])),
            "sum_total_reward": float(np.sum(self.step_buffer["total_reward"]))
        }
        
        self.episode_history.append(episode_summary)
        
        # Reset step buffer
        for k in self.step_buffer:
            self.step_buffer[k].clear()
            
        return episode_summary

    def get_summary_stats(self, last_n_episodes: Optional[int] = None) -> Dict[str, float]:
        """
        Computes average statistics over the entire history or the last N episodes.
        """
        history = self.episode_history
        if last_n_episodes is not None:
            history = history[-last_n_episodes:]
            
        if not history:
            return {
                "avg_survival_steps": 0.0,
                "avg_modules_active": 0.0,
                "avg_sparsity": 0.0,
                "avg_synaptic_ratio": 1.0,
                "avg_episode_reward": 0.0
            }
            
        return {
            "avg_survival_steps": float(np.mean([e["survival_steps"] for e in history])),
            "avg_modules_active": float(np.mean([e["mean_active_modules"] for e in history])),
            "avg_sparsity": float(np.mean([e["mean_sparsity"] for e in history])),
            "avg_synaptic_ratio": float(np.mean([e["mean_synaptic_ratio"] for e in history])),
            "avg_episode_reward": float(np.mean([e["sum_total_reward"] for e in history]))
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializes historical logs into a dict."""
        return {
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
            "episode_history": self.episode_history
        }

    def save_checkpoint(self, filepath: str) -> None:
        """Saves the logged history to a JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load_checkpoint(cls, filepath: str) -> "MetricsManager":
        """Loads and rebuilds a metrics history from a JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        manager = cls()
        manager.total_steps = data["total_steps"]
        manager.total_episodes = data["total_episodes"]
        manager.episode_history = data["episode_history"]
        return manager
