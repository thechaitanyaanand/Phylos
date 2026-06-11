import os
import tempfile
import pytest
import numpy as np
import torch
import subprocess
import sys

from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.environment.renderer import GridWorldRenderer
from phylos.benchmarks.metrics import MetricsManager
from phylos.benchmarks.profiler import HardwareProfiler
from phylos.training.curriculum import CurriculumGridWorldEnv

def test_renderer_rgb_array():
    """Verify that the renderer initializes and produces valid RGB frame arrays without showing a display window."""
    env = CurriculumGridWorldEnv(grid_size=32)
    env.reset(seed=123)
    
    # Initialize in rgb_array mode for headless testing
    renderer = GridWorldRenderer(
        grid_size=32,
        cell_size=16,
        hud_width=200,
        render_mode="rgb_array"
    )
    
    try:
        # Create a dummy brain structure to mock state & outputs
        genome = PhylosGenome()
        brain = PhylosBrain(genome, routing_dim=16)
        
        # Unlocks hippocampus for testing
        brain.state.step = 15000
        brain.dev_controller.update_state(brain.state)
        
        # Populate dummy last_outputs
        brain.last_outputs = {
            m: type('DummyOutput', (object,), {'sparsity': 0.05, 'activations': torch.zeros((1, 16))})()
            for m in brain.state.active_modules
        }
        
        # Perform rendering
        frame = renderer.render(env, brain)
        
        assert frame is not None
        assert isinstance(frame, np.ndarray)
        # Dimensions should match: width (grid_size * cell_size + hud_width) = 32*16+200 = 712, height = 32*16 = 512
        assert frame.shape == (512, 712, 3)
        assert frame.dtype == np.uint8
        
    finally:
        renderer.close()
        env.close()

def test_metrics_serialization():
    """Verify metrics logging, aggregation, and JSON save/load checkpoint integrity."""
    manager = MetricsManager()
    
    # Mock brain for metrics extraction
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=16)
    
    # 1. Log two steps
    # Step 1
    manager.log_step(
        brain=brain,
        env_reward=1.0,
        intrinsic_reward=0.2,
        parent_reward=0.5,
        total_reward=1.7
    )
    # Step 2
    manager.log_step(
        brain=brain,
        env_reward=1.5,
        intrinsic_reward=0.3,
        parent_reward=0.5,
        total_reward=2.3
    )
    
    # 2. Log episode
    summary = manager.log_episode(survival_steps=2)
    
    assert summary["episode_idx"] == 1
    assert summary["survival_steps"] == 2
    assert summary["sum_environmental_reward"] == 2.5
    assert summary["sum_intrinsic_reward"] == 0.5
    assert summary["sum_parent_reward"] == 1.0
    assert summary["sum_total_reward"] == 4.0
    
    # 3. Test Serialization
    temp_dir = tempfile.gettempdir()
    filepath = os.path.join(temp_dir, "test_metrics_checkpoint.json")
    
    try:
        manager.save_checkpoint(filepath)
        assert os.path.exists(filepath)
        
        # Load from file
        loaded = MetricsManager.load_checkpoint(filepath)
        assert loaded.total_steps == 2
        assert loaded.total_episodes == 1
        assert len(loaded.episode_history) == 1
        
        hist = loaded.episode_history[0]
        assert hist["episode_idx"] == 1
        assert hist["survival_steps"] == 2
        assert hist["sum_total_reward"] == 4.0
        
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

def test_profiler_allocations():
    """Verify that profiler retrieves RAM allocations and estimates model FLOPs correctly."""
    device = torch.device("cpu")
    profiler = HardwareProfiler(device=device)
    
    # Test CPU RAM retrieval
    ram = profiler.get_cpu_memory_mb()
    assert isinstance(ram, float)
    assert ram >= 0.0
    
    # Test CUDA metrics dictionary
    cuda_metrics = profiler.get_cuda_metrics()
    assert "cuda_allocated_mb" in cuda_metrics
    assert "cuda_max_allocated_mb" in cuda_metrics
    assert "cuda_reserved_mb" in cuda_metrics
    
    # Create test brain
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=32)
    
    # Ensure active modules is populated
    brain.state.step = 25000
    brain.dev_controller.update_state(brain.state)
    
    # Estimate FLOPs
    flops = profiler.estimate_flops(brain, batch_size=1)
    assert isinstance(flops, int)
    assert flops > 0
    
    # Get profile summary dict
    summary = profiler.get_profile_summary(brain, batch_size=1)
    assert summary["estimated_flops"] == flops
    assert summary["cpu_memory_mb"] == ram
    assert summary["active_parameters"] > 0
    assert summary["total_parameters"] >= summary["active_parameters"]

def test_cli_help():
    """Verify train and visualize CLI scripts execute --help without error."""
    env = os.environ.copy()
    # Add project root directory to PYTHONPATH
    env["PYTHONPATH"] = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # Test train.py CLI
    train_cmd = [sys.executable, "scripts/train.py", "--help"]
    result_train = subprocess.run(train_cmd, capture_output=True, text=True, env=env)
    assert result_train.returncode == 0
    
    # Test visualize.py CLI
    visualize_cmd = [sys.executable, "scripts/visualize.py", "--help"]
    result_visualize = subprocess.run(visualize_cmd, capture_output=True, text=True, env=env)
    assert result_visualize.returncode == 0
