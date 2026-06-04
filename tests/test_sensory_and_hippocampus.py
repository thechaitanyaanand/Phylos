import torch
import pytest
from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.modules.base import BrainState
from phylos.modules.sensory_cortex import SensoryCortex
from phylos.modules.hippocampus import Hippocampus

def test_sensory_cortex_module():
    """Test SensoryCortex initialization, forward pass, and local learning rule."""
    genome = PhylosGenome()
    routing_dim = 32
    batch_size = 4
    obs_dim = 10
    
    sensory = SensoryCortex(name="sensory_cortex", routing_dim=routing_dim, genome=genome)
    state = BrainState(step=0)
    
    # 1. Forward Pass with 1D raw input
    raw_input = torch.randn((batch_size, obs_dim))
    inputs = {"raw": raw_input}
    
    out = sensory(inputs, state)
    
    # Check outputs shape and type
    assert out.activations.shape == (batch_size, routing_dim)
    assert out.predictions.shape == (batch_size, obs_dim)
    assert out.errors.shape == (batch_size, routing_dim)
    assert isinstance(out.sparsity, float)
    assert 0.0 <= out.sparsity <= 1.0
    
    # Check V2 and IT state cache
    assert "x_1" in out.metadata
    assert "x_2" in out.metadata
    
    # 2. Local Learning Rule
    stats = sensory.local_learn(inputs, out, state)
    assert "local_loss" in stats
    assert "loss_v1_prediction" in stats
    assert "loss_v2_prediction" in stats
    assert "loss_input_reconstruction" in stats
    
    # 3. Pruning
    pruning_stats = sensory.prune_synapses(threshold=0.01)
    assert "pruned_count" in pruning_stats
    assert isinstance(pruning_stats["pruned_count"], int)

def test_hippocampus_module():
    """Test Hippocampus initialization, forward pass, local learning, and replay buffer."""
    genome = PhylosGenome()
    routing_dim = 32
    batch_size = 4
    
    hpc = Hippocampus(name="hippocampus", routing_dim=routing_dim, genome=genome)
    state = BrainState(step=0)
    
    # Mock inputs from other modules
    inputs = {
        "sensory_cortex": torch.randn((batch_size, routing_dim)),
        "limbic": torch.randn((batch_size, routing_dim))
    }
    
    # 1. Forward Pass
    out = hpc(inputs, state)
    
    assert out.activations.shape == (batch_size, routing_dim)
    assert out.predictions.shape == (batch_size, routing_dim)
    assert out.errors.shape == (batch_size, routing_dim)
    assert isinstance(out.sparsity, float)
    assert 0.0 <= out.sparsity <= 1.0
    
    # 2. Local Learning
    stats = hpc.local_learn(inputs, out, state)
    assert "novelty_mse" in stats
    assert "memory_ptr" in stats
    assert "dg_bias_mean" in stats
    assert "replay_buffer_size" in stats
    
    # Verify memory buffer was updated (ptr should advance by batch_size)
    assert hpc.memory_ptr == batch_size % hpc.memory_size
    assert len(hpc.replay_buffer) == batch_size
    
    # 3. Replay Buffer sampling
    sample = hpc.sample_replay(batch_size=2)
    assert len(sample) == 2
    assert "sensory_in" in sample[0]
    assert "recalled_sensory" in sample[0]
    assert "novelty_error" in sample[0]

def test_brain_integration():
    """Test full integration of concrete modules into PhylosBrain."""
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=32)
    
    # Check that sensory_cortex and hippocampus are indeed concrete implementations
    assert isinstance(brain.modules_dict["sensory_cortex"], SensoryCortex)
    
    # In infant stage, hippocampus becomes active
    # Let's advance step to infant stage (step >= 1000)
    brain.state.step = 1005
    brain.dev_controller.update_state(brain.state)
    
    assert "hippocampus" in brain.state.active_modules
    assert isinstance(brain.modules_dict["hippocampus"], Hippocampus)
    
    # Run forward pass
    sensory_input = torch.randn((2, 10))
    action_out = brain(sensory_input)
    
    # Fallback/action output check
    assert action_out.shape == (2, 11)
    
    # Run learning step
    # Mock last inputs/outputs
    last_inputs = {
        "sensory_cortex": {"raw": sensory_input},
        "hippocampus": {"sensory_cortex": torch.randn((2, 32))}
    }
    
    # Run forward again to get module outputs
    sensory_out = brain.modules_dict["sensory_cortex"]({"raw": sensory_input}, brain.state)
    hpc_out = brain.modules_dict["hippocampus"]({"sensory_cortex": sensory_out.activations}, brain.state)
    
    last_outputs = {
        "sensory_cortex": sensory_out,
        "hippocampus": hpc_out
    }
    
    stats = brain.local_learn(last_inputs, last_outputs)
    assert "sensory_cortex" in stats
    assert "hippocampus" in stats
    assert "local_loss" in stats["sensory_cortex"]
    assert "novelty_mse" in stats["hippocampus"]
