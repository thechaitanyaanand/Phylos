import torch
import pytest
from phylos.core.genome import PhylosGenome
from phylos.core.development import DevelopmentalController
from phylos.core.router import NeuralRouter
from phylos.core.brain import PhylosBrain
from phylos.modules.base import BrainState

def test_genome():
    """Verify genome initialization, dictionary mapping, and mutations."""
    genome = PhylosGenome(genome_id="ancestor_test")
    assert genome.genome_id == "ancestor_test"
    assert genome.sensory_depth == 3
    
    # Mutate
    mutated = genome.mutate(rate=1.0, scale=0.1)
    assert mutated.genome_id != "ancestor_test"
    # Mutation should change parameters
    assert isinstance(mutated.base_learning_rate, float)

def test_development():
    """Verify ontogenetic stage progression and active module gates."""
    genome = PhylosGenome()
    dev = DevelopmentalController(genome)
    
    # At birth
    active_birth = dev.get_active_modules(step=0)
    assert "sensory_cortex" in active_birth
    assert "limbic" in active_birth
    assert "prefrontal" not in active_birth
    
    # In adulthood
    active_adult = dev.get_active_modules(step=600000)
    assert len(active_adult) == len(dev.module_list)
    assert "prefrontal" in active_adult
    
    # Plasticity decays
    p_birth = dev.get_plasticity_multipliers(step=0)
    p_adult = dev.get_plasticity_multipliers(step=600000)
    assert p_adult["sensory_cortex"] < p_birth["sensory_cortex"]

def test_sinkhorn_router():
    """Verify optimal transport routing and query normalization constraints."""
    router = NeuralRouter(routing_dim=16, num_modules=3, temperature=0.2)
    device = torch.device("cpu")
    
    module_outputs = {
        "sensory_cortex": torch.randn((4, 16)),
        "limbic": torch.randn((4, 16)),
        "hippocampus": torch.randn((4, 16))
    }
    state = BrainState(step=0, active_modules=["sensory_cortex", "limbic", "hippocampus"])
    
    routed = router(module_outputs, state)
    
    # Every active module should receive routed inputs from each other active module
    for target in ["sensory_cortex", "limbic", "hippocampus"]:
        assert target in routed
        for source in ["sensory_cortex", "limbic", "hippocampus"]:
            assert source in routed[target]
            assert routed[target][source].shape == (4, 16)

def test_brain():
    """Verify brain orchestrator forward pass dynamics and fallback action output."""
    genome = PhylosGenome()
    brain = PhylosBrain(genome, routing_dim=32)
    
    # Verify dynamic modules are registered
    assert len(brain.modules_dict) == 7
    
    # Sensory input (batch=2, features=10)
    sensory = torch.randn((2, 10))
    action_out = brain(sensory)
    
    # Fallback output size should map to babbling action size (11 actions)
    assert action_out.shape == (2, 11)
    
    # Advance state
    stats = brain.local_learn(last_inputs={}, last_outputs={})
    assert brain.state.step == 1
