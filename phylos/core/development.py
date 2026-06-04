import numpy as np
from typing import Dict, List, Set, Tuple
from phylos.modules.base import BrainState
from phylos.core.genome import PhylosGenome

class DevelopmentalController:
    """
    Governs the developmental timeline (ontogeny) of a single agent.
    Unlocks brain regions step-by-step (infant -> adult) and controls critical period
    plasticity decay according to the genome.
    """
    def __init__(self, genome: PhylosGenome):
        self.growth_rate = genome.growth_rate
        self.decay_rate = genome.critical_period_decay
        self.module_list = [
            "sensory_cortex", "limbic", "hippocampus", 
            "cerebellum", "prefrontal", "basal_ganglia", "social_valence"
        ]
        
    def get_stage(self, step: int) -> str:
        """Determines the current developmental stage based on lifetime steps."""
        if step < 1000:
            return "birth"
        elif step < 10000:
            return "infant"
        elif step < 50000:
            return "toddler"
        elif step < 100000:
            return "child"
        elif step < 500000:
            return "adolescent"
        else:
            return "adult"

    def get_active_modules(self, step: int) -> List[str]:
        """
        Calculates which modules are active at a given lifetime step.
        Unlocks complexity sequentially to structure learning.
        """
        stage = self.get_stage(step)
        
        # 1. Birth: Only primary sensory input and basic limbic drives are active
        active = ["sensory_cortex", "limbic"]
        
        # 2. Infant: Unlocks the hippocampus (recording memory) and cerebellum (motion adjustment)
        if stage in ["infant", "toddler", "child", "adolescent", "adult"]:
            active.extend(["hippocampus", "cerebellum"])
            
        # 3. Toddler: Unlocks basal ganglia (for motor selection and habits)
        if stage in ["toddler", "child", "adolescent", "adult"]:
            active.append("basal_ganglia")
            
        # 4. Child: Unlocks prefrontal cortex (working memory and planning)
        if stage in ["child", "adolescent", "adult"]:
            active.append("prefrontal")
            
        # 5. Adolescent: Unlocks social feedback modules
        if stage in ["adolescent", "adult"]:
            active.append("social_valence")
            
        return active

    def get_plasticity_multipliers(self, step: int) -> Dict[str, float]:
        """
        Calculates learning rate multipliers per module.
        Emulates critical periods where plasticity is extremely high early on
        and decays as connections stabilize.
        """
        stage = self.get_stage(step)
        multipliers = {}
        
        for module in self.module_list:
            if module == "sensory_cortex" or module == "limbic":
                # High initial plasticity, decays to a stable baseline
                multipliers[module] = max(0.1, 1.0 / (1.0 + self.decay_rate * (step / 5000.0)))
            elif module == "hippocampus":
                # Hippocampus retains high plasticity throughout life for rapid storage
                multipliers[module] = 1.0
            elif module == "cerebellum" or module == "basal_ganglia":
                # Delayed start, decays during adolescence
                if step < 1000:
                    multipliers[module] = 0.0
                else:
                    multipliers[module] = max(0.2, 1.0 / (1.0 + self.decay_rate * ((step - 1000) / 10000.0)))
            elif module == "prefrontal":
                # Unlocks late, has a delayed critical period
                if step < 10000:
                    multipliers[module] = 0.0
                else:
                    multipliers[module] = max(0.3, 1.0 / (1.0 + self.decay_rate * ((step - 10000) / 50000.0)))
            else:
                # Other modules
                multipliers[module] = max(0.1, 1.0 / (1.0 + self.decay_rate * (step / 20000.0)))
                
        return multipliers

    def should_prune(self, step: int) -> bool:
        """
        Pruning runs primarily during adolescence to clean up connections
        and consolidate pathways.
        """
        stage = self.get_stage(step)
        if stage == "adolescent":
            # Prune every 1000 steps during adolescence
            return step % 1000 == 0
        elif stage == "adult":
            # Less frequent pruning in adulthood
            return step % 5000 == 0
        return False

    def update_state(self, state: BrainState) -> None:
        """Updates the global BrainState object with developmental status."""
        state.developmental_stage = self.get_stage(state.step)
        state.active_modules = self.get_active_modules(state.step)
        state.plasticity_multipliers = self.get_plasticity_multipliers(state.step)
