"""
Ollama LLM wrapper for local model inference.
Communicates with Ollama's REST API at localhost:11434.
No API keys needed – runs entirely on your machine.
"""

import requests
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class OllamaLLM:
    """
    Wrapper for Ollama local LLM inference.
    Supports TinyLlama, Phi-3, Gemma, and any model installed via Ollama.
    """
    
    def __init__(self, model_name: str = None, base_url: str = None):
        """
        Args:
            model_name: Ollama model name (e.g., 'tinyllama', 'phi3:mini')
            base_url: Ollama server URL (default: http://localhost:11434)
        """
        self.model_name = model_name or config.DEFAULT_LLM_MODEL
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.generate_url = f"{self.base_url}/api/generate"
        self.tags_url = f"{self.base_url}/api/tags"
    
    def is_available(self) -> bool:
        """Check if Ollama server is running and reachable."""
        try:
            response = requests.get(self.base_url, timeout=5)
            return response.status_code == 200
        except requests.ConnectionError:
            return False
    
    def is_model_installed(self) -> bool:
        """Check if the specified model is installed in Ollama."""
        try:
            response = requests.get(self.tags_url, timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                # Check for exact match or partial match (e.g., 'tinyllama:latest')
                return any(
                    self.model_name in name or name.startswith(self.model_name)
                    for name in model_names
                )
            return False
        except Exception:
            return False
    
    def list_models(self) -> list:
        """List all models installed in Ollama."""
        try:
            response = requests.get(self.tags_url, timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [m["name"] for m in models]
            return []
        except Exception:
            return []
    
    def generate(self, prompt: str, temperature: float = 0.7, 
                 max_tokens: int = 1024) -> str:
        """
        Generate a response using the Ollama model.
        
        Args:
            prompt: The full prompt to send to the model
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum number of tokens to generate
            
        Returns:
            Generated response text
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        
        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=120  # 2 minute timeout for slower models
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                return f"Error: Ollama returned status {response.status_code}: {response.text}"
        
        except requests.ConnectionError:
            return ("Error: Cannot connect to Ollama. "
                    "Please make sure Ollama is running (open Ollama app or run 'ollama serve').")
        except requests.Timeout:
            return "Error: Ollama request timed out. The model may be too large for your hardware."
        except Exception as e:
            return f"Error: {str(e)}"
    
    def generate_stream(self, prompt: str, temperature: float = 0.7,
                        max_tokens: int = 1024):
        """
        Generate a streaming response (yields chunks of text).
        Useful for Streamlit's streaming display.
        
        Args:
            prompt: The full prompt to send
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Yields:
            Chunks of response text
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        
        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                stream=True,
                timeout=120
            )
            
            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        chunk = data.get("response", "")
                        if chunk:
                            yield chunk
                        if data.get("done", False):
                            break
            else:
                yield f"Error: Ollama returned status {response.status_code}"
        
        except requests.ConnectionError:
            yield "Error: Cannot connect to Ollama. Please make sure Ollama is running."
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def get_info(self) -> dict:
        """Return information about this LLM instance."""
        model_info = config.LLM_MODELS.get(self.model_name, {})
        return {
            "model_name": self.model_name,
            "description": model_info.get("description", "Custom model"),
            "base_url": self.base_url,
            "available": self.is_available(),
            "installed": self.is_model_installed()
        }
