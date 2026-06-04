import pytest
import torch
from phylos.core.genome import PhylosGenome
from phylos.core.brain import PhylosBrain
from phylos.modules.base import BrainState, ModuleOutput
from phylos.modules.limbic import LimbicSystem
from phylos.modules.cerebellum import Cerebellum
from phylos.modules.basal_ganglia import BasalGanglia
from phylos.modules.social_valence import SocialValence

def test_limbic_module():
    """Verify LimbicSystem initialization, forward pass, and local learning."""
    limbic = LimbicSystem(name="limbic", routing_dim=32, drive_count=3, learning_rate=1e-2)
    assert limbic.name == "limbic"
    assert limbic.routing_dim == 32
    
    # Verify parameter tracking
    params = limbic.get_evolvable_params()
    assert params["drive_count"] == 3
    
    # Input matching routing_dim
    inputs = {
        "sensory_cortex": torch.randn((2, 32)),
        "hippocampus": torch.randn((2, 32))
    }
    state = BrainState(step=5)
    state.metadata["reward"] = 1.0
    state.metadata["predator_distance"] = 2.0
    
    # Forward pass
    output = limbic(inputs, state)
    assert isinstance(output, ModuleOutput)
    assert output.activations.shape == (2, 32)
    assert output.predictions.shape == (2, 1)
    assert output.errors.shape == (2, 1)
    
    # Sparsity
    sparsity = limbic.get_sparsity()
    assert 0.0 <= sparsity <= 1.0
    
    # Local Learn
    stats = limbic.local_learn(inputs, output, state)
    assert "limbic_loss" in stats
    assert "critic_loss" in stats
    assert "valence_loss" in stats

def test_cerebellum_module():
    """Verify Cerebellum initialization, forward pass, and local learning."""
    cerebellum = Cerebellum(name="cerebellum", routing_dim=32, expansion_factor=8, learning_rate=1e-2)
    assert cerebellum.name == "cerebellum"
    
    # Verify parameters
    params = cerebellum.get_evolvable_params()
    assert params["expansion_factor"] == 8
    
    inputs = {
        "sensory_cortex": torch.randn((3, 32)),
        "prefrontal": torch.randn((3, 32))
    }
    state = BrainState(step=10)
    
    # Forward pass
    output = cerebellum(inputs, state)
    assert isinstance(output, ModuleOutput)
    assert output.activations.shape == (3, 32)
    assert output.predictions.shape == (3, 32)
    assert output.errors.shape == (3, 32)
    
    # Sparsity check
    sparsity = cerebellum.get_sparsity()
    assert 0.0 <= sparsity <= 1.0
    
    # Local Learn
    stats = cerebellum.local_learn(inputs, output, state)
    assert "cerebellum_loss" in stats
    assert "climbing_error_norm" in stats

def test_basal_ganglia_module():
    """Verify BasalGanglia initialization, forward pass, and local learning."""
    bg = BasalGanglia(name="basal_ganglia", routing_dim=32, action_dim=11, learning_rate=1e-2)
    assert bg.name == "basal_ganglia"
    
    inputs = {
        "sensory_cortex": torch.randn((2, 32)),
        "limbic": torch.randn((2, 32))
    }
    state = BrainState(step=20)
    state.metadata["action"] = torch.tensor([1, 5], dtype=torch.long)
    state.metadata["reward"] = 0.5
    
    # Forward pass
    output = bg(inputs, state)
    assert isinstance(output, ModuleOutput)
    assert output.activations.shape == (2, 32)
    assert output.predictions.shape == (2, 11)
    
    # Local Learn
    stats = bg.local_learn(inputs, output, state)
    assert "basal_ganglia_loss" in stats
    assert "policy_loss" in stats

def test_social_valence_module():
    """Verify SocialValence initialization, forward pass, and local learning."""
    social = SocialValence(name="social_valence", routing_dim=32, learning_rate=1e-2)
    assert social.name == "social_valence"
    
    inputs = {
        "sensory_cortex": torch.randn((2, 32)),
        "prefrontal": torch.randn((2, 32))
    }
    state = BrainState(step=50)
    state.metadata["social_reward"] = 2.0
    state.metadata["competitor_present"] = 1.0
    
    # Forward pass
    output = social(inputs, state)
    assert isinstance(output, ModuleOutput)
    assert social.get_sparsity() >= 0.0
    
    # Local Learn
    stats = social.local_learn(inputs, output, state)
    assert "social_valence_loss" in stats
    assert "mean_cooperation" in stats

def test_prune_synapses_all_modules():
    """Verify synaptic pruning logic on the new modules."""
    limbic = LimbicSystem(name="limbic", routing_dim=32)
    cerebellum = Cerebellum(name="cerebellum", routing_dim=32)
    bg = BasalGanglia(name="basal_ganglia", routing_dim=32)
    social = SocialValence(name="social_valence", routing_dim=32)
    
    for module in [limbic, cerebellum, bg, social]:
        stats = module.prune_synapses(threshold=100.0) # very high threshold to ensure pruning
        assert stats["pruned_count"] > 0

def test_integrated_brain_forward():
    """Verify end-to-end forward and learning with all modules active in PhylosBrain."""
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=32)
    
    # Advance state to adult to make all modules active
    brain.state.step = 600000
    brain.dev_controller.update_state(brain.state)
    
    assert "basal_ganglia" in brain.state.active_modules
    assert "limbic" in brain.state.active_modules
    assert "cerebellum" in brain.state.active_modules
    assert "social_valence" in brain.state.active_modules
    
    # Input batch size = 2, feature dimension = 10
    sensory = torch.randn((2, 10))
    
    # Forward pass
    action_out = brain(sensory)
    
    # Gated actions should be of shape (2, 11)
    assert action_out.shape == (2, 11)
    
    # Local learning step
    # Construct last_inputs and last_outputs
    last_inputs = {
        "sensory_cortex": {"raw": sensory},
        "limbic": {"sensory_cortex": torch.randn((2, 32))},
        "cerebellum": {"sensory_cortex": torch.randn((2, 32))},
        "basal_ganglia": {"sensory_cortex": torch.randn((2, 32))},
        "social_valence": {"sensory_cortex": torch.randn((2, 32))}
    }
    
    last_outputs = {}
    for m in brain.state.active_modules:
        mod = brain.modules_dict[m]
        # Run a quick forward with mock inputs to populate last outputs
        inputs = last_inputs.get(m, {"sensory_cortex": torch.randn((2, 32))})
        last_outputs[m] = mod(inputs, brain.state)
        
    stats = brain.local_learn(last_inputs, last_outputs)
    assert brain.state.step == 600001
    assert "limbic" in stats
    assert "cerebellum" in stats
    assert "basal_ganglia" in stats
    assert "social_valence" in stats
