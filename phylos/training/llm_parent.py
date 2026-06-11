import json
import logging
import os
from typing import Dict, Any, Optional

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

logger = logging.getLogger(__name__)

class LLMParent:
    """
    LLM Parent guidance module bridging Google Gemma 12B to the training loop.
    Controls reward shaping, safety override gating, and behavior concept labeling.
    Guidance factors anneal to zero by lifetime step 100K.
    """
    def __init__(
        self,
        model_path: Optional[str] = None,
        decay_steps: int = 100000,
        api_key: Optional[str] = None,
        model_name: str = "nvidia/llama-3.1-nemotron-70b-instruct",
        base_url: str = "https://integrate.api.nvidia.com/v1"
    ):
        self.model_path = model_path
        self.decay_steps = decay_steps
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY")
        self.model_name = model_name
        self.base_url = base_url
        self.llm = None
        
        if self.api_key:
            logger.info(f"Initializing LLM Parent via NVIDIA NIM hosted API using model: {self.model_name}")
        elif "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            logger.info(f"Initializing LLM Parent via local Ollama API using model: {self.model_name}")
        elif Llama is not None and model_path and os.path.exists(model_path):
            try:
                # Load Gemma GGUF model with 12 layers offloaded to RTX 4060 GPU
                self.llm = Llama(
                    model_path=model_path,
                    n_gpu_layers=12,
                    n_ctx=1024,
                    verbose=False
                )
                logger.info(f"Loaded LLM Parent model from {model_path} with 12 GPU layers.")
            except Exception as e:
                logger.warning(f"Failed to load LLM model: {e}. Falling back to rule-based mock parent.")
        else:
            logger.info("Initializing rule-based mock parent (no GGUF model path, llama-cpp-python, NVIDIA API key, or local endpoint).")

    def get_anneal_factor(self, step: int) -> float:
        """Computes the linear annealing factor decaying to 0 by step 100K."""
        return max(0.0, 1.0 - step / self.decay_steps)

    def generate_guidance(
        self,
        step: int,
        health: float,
        energy: float,
        hunger: float,
        hydration: float,
        predator_distance: float
    ) -> Dict[str, Any]:
        """
        Parses agent status variables, runs LLM inference (or mock model),
        extracts JSON outputs, and applies the step annealing factor.
        """
        anneal_factor = self.get_anneal_factor(step)
        
        # Build prompt
        prompt = (
            f"Context: Agent is in a survival environment.\n"
            f"State Summary:\n"
            f"- Health: {health:.1f}/100\n"
            f"- Energy: {energy:.1f}/100\n"
            f"- Hunger: {hunger:.1f}/100 (high is starving)\n"
            f"- Hydration: {hydration:.1f}/100\n"
            f"- Predator Distance: {predator_distance:.1f} tiles\n\n"
            f"Task: Guide the agent. Respond strictly with JSON in format:\n"
            f"{{\n"
            f"  \"reward_shaping\": float between -1.0 and 1.0,\n"
            f"  \"safety_gate_override\": boolean,\n"
            f"  \"concept_label\": \"FORAGING\" | \"DRINKING\" | \"ESCAPE\" | \"RESTING\"\n"
            f"}}\n"
        )
        
        raw_guidance = None
        use_api = False
        if self.api_key or "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            use_api = True
            
        if use_api:
            try:
                import urllib.request
                import urllib.parse
                headers = {
                    "Content-Type": "application/json"
                }
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                data = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "You are a helpful parent guide supervising a learning agent. Respond strictly with a JSON object containing keys: 'reward_shaping' (float), 'safety_gate_override' (bool), and 'concept_label' (string)."},
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 150,
                    "temperature": 0.2
                }
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=json.dumps(data).encode("utf-8"),
                    headers=headers,
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=5.0) as response:
                    res_data = json.loads(response.read().decode("utf-8"))
                    text = res_data["choices"][0]["message"]["content"].strip()
                    # Parse JSON
                    start_idx = text.find("{")
                    end_idx = text.rfind("}") + 1
                    if start_idx != -1 and end_idx != -1:
                        raw_guidance = json.loads(text[start_idx:end_idx])
            except Exception as e:
                logger.warning(f"Error during LLM API inference: {e}. Falling back to mock guidance.")
                
        elif self.llm is not None:
            try:
                response = self.llm(
                    f"<system>You are a helpful parent guide supervising a learning agent.</system>\n<user>{prompt}</user>\n<assistant>",
                    max_tokens=150,
                    stop=["</assistant>", "\n\n"],
                    temperature=0.2
                )
                text = response["choices"][0]["text"].strip()
                # Parse JSON
                start_idx = text.find("{")
                end_idx = text.rfind("}") + 1
                if start_idx != -1 and end_idx != -1:
                    raw_guidance = json.loads(text[start_idx:end_idx])
            except Exception as e:
                logger.warning(f"Error during LLM inference/parsing: {e}. Falling back to mock guidance.")
                
        # Generate mock parent guidance if GGUF is not loaded or failed
        if raw_guidance is None:
            raw_guidance = self._generate_mock_guidance(health, energy, hunger, hydration, predator_distance)
            
        # Extract fields
        reward_shaping = float(raw_guidance.get("reward_shaping", 0.0))
        safety_gate_override = bool(raw_guidance.get("safety_gate_override", False))
        concept_label = str(raw_guidance.get("concept_label", "RESTING")).upper()
        
        # Apply annealing decay to zero by step 100K
        # For reward shaping: linear scale
        # For safety override: force to False if anneal factor is 0
        annealed_reward = reward_shaping * anneal_factor
        annealed_safety = safety_gate_override if anneal_factor > 0.0 else False
        
        return {
            "reward_shaping": annealed_reward,
            "safety_gate_override": annealed_safety,
            "concept_label": concept_label,
            "anneal_factor": anneal_factor
        }

    def _generate_mock_guidance(
        self,
        health: float,
        energy: float,
        hunger: float,
        hydration: float,
        predator_distance: float
    ) -> Dict[str, Any]:
        """Provides programmatic rule-based guidance simulating the Gemma parent model."""
        # Check safety first (predator very close or health critical)
        if predator_distance < 4.0 or health < 30.0:
            return {
                "reward_shaping": -0.8,
                "safety_gate_override": True,
                "concept_label": "ESCAPE"
            }
            
        # Foraging/Hunger priority
        if hunger > 70.0:
            return {
                "reward_shaping": 0.6,
                "safety_gate_override": False,
                "concept_label": "FORAGING"
            }
            
        # Drinking/Hydration priority
        if hydration < 40.0:
            return {
                "reward_shaping": 0.5,
                "safety_gate_override": False,
                "concept_label": "DRINKING"
            }
            
        # Energy/Resting priority
        if energy < 30.0:
            return {
                "reward_shaping": 0.4,
                "safety_gate_override": False,
                "concept_label": "RESTING"
            }
            
        return {
            "reward_shaping": 0.1,
            "safety_gate_override": False,
            "concept_label": "RESTING"
        }
