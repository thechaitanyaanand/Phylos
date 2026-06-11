import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional
from phylos.modules.base import BrainState, BrainModule, ModuleOutput
from phylos.core.genome import PhylosGenome
from phylos.core.development import DevelopmentalController
from phylos.core.router import NeuralRouter

class PhylosBrain(nn.Module):
    """
    The orchestrator coordinating the entire modular brain lifecycle.
    Manages the forward step (observe -> route -> decide -> act), developmental stage shifts,
    local Hebbian/predictive updates, EWC consolidation, and synaptic pruning events.
    """
    def __init__(self, genome: PhylosGenome, routing_dim: int = 64):
        super().__init__()
        self.genome = genome
        self.routing_dim = routing_dim
        
        # Instantiate Developmental Controller and state
        self.dev_controller = DevelopmentalController(genome)
        self.state = BrainState(step=0, energy=100.0)
        self.dev_controller.update_state(self.state)
        
        # Thalamus Router (Sinkhorn-Knopp)
        self.router = NeuralRouter(
            routing_dim=routing_dim, 
            num_modules=len(self.dev_controller.module_list),
            temperature=genome.router_temperature
        )
        
        # Prior biases matrix for Thalamic Routing
        self.routing_priors = nn.Parameter(
            torch.tensor(genome.routing_priors, dtype=torch.float32)
        )
        
        # Lazy initialization dictionary for modules
        self.modules_dict = nn.ModuleDict()
        self._initialize_baseline_modules()

    def _initialize_baseline_modules(self) -> None:
        """
        Dynamically initializes modules. If concrete implementations aren't
        yet imported, placeholders are generated to ensure structural completeness.
        """
        # Try to import concrete implementations
        try:
            from phylos.modules.sensory_cortex import SensoryCortex
        except ImportError:
            SensoryCortex = None

        try:
            from phylos.modules.hippocampus import Hippocampus
        except ImportError:
            Hippocampus = None

        # Placeholder Module fallback for development
        class PlaceholderModule(BrainModule):
            def __init__(self, name: str, routing_dim: int):
                super().__init__(name)
                self.routing_dim = routing_dim
                self.dummy_linear = nn.Linear(routing_dim, routing_dim)
                self.raw_proj = None

            def forward(self, inputs: Dict[str, torch.Tensor], state: BrainState) -> ModuleOutput:
                device = next(self.parameters()).device
                batch_size = next(iter(inputs.values())).shape[0] if inputs else 1
                
                processed_tensors = []
                for k, v in inputs.items():
                    val = v.to(device)
                    if k == "raw":
                        # Dynamically initialize projection for raw input if needed
                        if self.raw_proj is None or self.raw_proj.in_features != val.shape[-1]:
                            self.raw_proj = nn.Linear(val.shape[-1], self.routing_dim).to(device)
                        val = torch.tanh(self.raw_proj(val))
                    processed_tensors.append(val)
                    
                if processed_tensors:
                    combined = torch.stack(processed_tensors, dim=0).sum(dim=0)
                else:
                    combined = torch.zeros((batch_size, self.routing_dim), device=device)
                    
                out = torch.tanh(self.dummy_linear(combined))
                return ModuleOutput(activations=out)

        # Import concrete modules if they are available
        try:
            from phylos.modules.limbic import LimbicSystem
        except ImportError:
            LimbicSystem = None
            
        try:
            from phylos.modules.cerebellum import Cerebellum
        except ImportError:
            Cerebellum = None
            
        try:
            from phylos.modules.basal_ganglia import BasalGanglia
        except ImportError:
            BasalGanglia = None
            
        try:
            from phylos.modules.social_valence import SocialValence
        except ImportError:
            SocialValence = None

        for name in self.dev_controller.module_list:
            if name == "sensory_cortex" and SensoryCortex is not None:
                self.modules_dict[name] = SensoryCortex(name, self.routing_dim, self.genome)
            elif name == "hippocampus" and Hippocampus is not None:
                self.modules_dict[name] = Hippocampus(name, self.routing_dim, self.genome)
            elif name == "limbic" and LimbicSystem is not None:
                self.modules_dict[name] = LimbicSystem(
                    name, self.routing_dim, 
                    drive_count=self.genome.limbic_drive_count, 
                    learning_rate=self.genome.hebbian_rate
                )
            elif name == "cerebellum" and Cerebellum is not None:
                self.modules_dict[name] = Cerebellum(
                    name, self.routing_dim, 
                    expansion_factor=self.genome.cerebellum_granule_expansion, 
                    learning_rate=self.genome.hebbian_rate
                )
            elif name == "basal_ganglia" and BasalGanglia is not None:
                self.modules_dict[name] = BasalGanglia(
                    name, self.routing_dim, 
                    action_dim=11, 
                    learning_rate=self.genome.hebbian_rate
                )
            elif name == "social_valence" and SocialValence is not None:
                self.modules_dict[name] = SocialValence(
                    name, self.routing_dim, 
                    learning_rate=self.genome.hebbian_rate
                )
            else:
                self.modules_dict[name] = PlaceholderModule(name, self.routing_dim)

    def register_module(self, name: str, module: BrainModule) -> None:
        """Allows injecting concrete brain module implementations later."""
        if name in self.modules_dict:
            self.modules_dict[name] = module

    def forward(self, sensory_input: torch.Tensor) -> torch.Tensor:
        """
        Runs one step of the brain's lifecycle:
        1. Inject sensory observation.
        2. Gather active module inputs and run Sinkhorn routing.
        3. Propagate activations through active modules.
        4. Select action via basal ganglia.
        
        Args:
            sensory_input: [Batch x Obs_Dim] raw environment state.
        Returns:
            [Batch x Action_Dim] raw action values/gating distributions.
        """
        device = next(self.parameters()).device
        self.dev_controller.update_state(self.state)
        active_names = self.state.active_modules
        
        # 1. Feed sensory_cortex directly with raw input
        # Note: Sensory module must adapt its forward to handle raw inputs when needed
        sensory_module = self.modules_dict["sensory_cortex"]
        
        # Simple dictionary containing inputs
        # Place raw input inside sensory_cortex inputs
        # For simplicity, sensory cortex uses "raw" input, other modules receive routed inputs
        
        # We run a loop of routing-activation cycles
        # In a real brain, routing is continuous. We approximate this with 2 passes
        num_routing_passes = 2
        
        # Initialize activation state for all active modules
        batch_size = sensory_input.shape[0]
        activations = {
            m: torch.zeros((batch_size, self.routing_dim), device=device) for m in active_names
        }
        # Inject raw sensory input
        activations["sensory_cortex"] = sensory_module({"raw": sensory_input.to(device)}, self.state).activations
        
        last_inputs = {}
        last_outputs = {}
        for pass_idx in range(num_routing_passes):
            # Route active activations
            routed = self.router(activations, self.state, self.routing_priors)
            
            # Update each module's activations based on routed inputs
            for m in active_names:
                if m == "sensory_cortex":
                    # Keep raw input plus routed feedback
                    inputs = routed.get(m, {})
                    inputs["raw"] = sensory_input.to(device)
                    m_out = self.modules_dict[m](inputs, self.state)
                    activations[m] = m_out.activations
                else:
                    inputs = routed.get(m, {})
                    m_out = self.modules_dict[m](inputs, self.state)
                    activations[m] = m_out.activations
                if pass_idx == num_routing_passes - 1:
                    last_inputs[m] = inputs
                    last_outputs[m] = m_out

        self.last_inputs = last_inputs
        self.last_outputs = last_outputs
                    
        # 2. Extract final action from Basal Ganglia (or fallback if not yet active)
        if "basal_ganglia" in active_names:
            # Basal ganglia acts as our controller action output (first 11 dimensions)
            return activations["basal_ganglia"][:, :11]
        else:
            # Fallback action selection: raw projection of sensory activations
            # Simple motor babbling projected to grid-world action size (e.g. 11 actions)
            # This is a safe development fallback
            return activations["sensory_cortex"][:, :11]

    def local_learn(self, last_inputs: Dict[str, Dict[str, torch.Tensor]], last_outputs: Dict[str, ModuleOutput]) -> Dict[str, Any]:
        """
        Triggered after environment interaction. Runs the Hebbian/predictive updates
        across all active modules in an ontogenetic step.
        """
        stats = {}
        active_names = self.state.active_modules
        
        for name in active_names:
            module = self.modules_dict[name]
            # Fetch inputs received by this module
            inputs = last_inputs.get(name, {})
            # Fetch outputs produced by this module
            outputs = last_outputs.get(name, None)
            
            if outputs is not None:
                # Apply plasticity multiplier from critical period scheduler
                p_mult = self.state.plasticity_multipliers.get(name, 1.0)
                
                # Run module local update rule (no global backpropagation)
                module_stats = module.local_learn(inputs, outputs, self.state)
                stats[name] = {k: v * p_mult if isinstance(v, (int, float)) else v for k, v in module_stats.items()}
                
        # 3. Dynamic synaptic pruning checkpoint
        if self.dev_controller.should_prune(self.state.step):
            prune_stats = {}
            for name in active_names:
                module = self.modules_dict[name]
                p_stats = module.prune_synapses(self.genome.pruning_threshold)
                prune_stats[name] = p_stats
            stats["pruning"] = prune_stats
            
        # Increment step count
        self.state.step += 1
        return stats
