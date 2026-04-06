"""
LLM Manager – Factory for creating and managing LLM instances.
Allows easy switching between different Ollama models.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from llm.ollama_llm import OllamaLLM


def get_llm(model_name: str = None) -> OllamaLLM:
    """
    Factory function to create an OllamaLLM instance.
    
    Args:
        model_name: Model name (e.g., 'tinyllama', 'phi3:mini', 'gemma:2b')
                    If None, uses DEFAULT_LLM_MODEL from config
    
    Returns:
        OllamaLLM instance
    """
    if model_name is None:
        model_name = config.DEFAULT_LLM_MODEL
    
    return OllamaLLM(model_name=model_name)


def list_available_models() -> list:
    """
    List all models currently installed in Ollama.
    
    Returns:
        List of model name strings
    """
    llm = OllamaLLM()
    return llm.list_models()


def check_ollama_status() -> dict:
    """
    Check the status of Ollama and all configured models.
    
    Returns:
        Dict with 'server_running', 'models' status
    """
    llm = OllamaLLM()
    server_running = llm.is_available()
    
    models_status = {}
    for model_key, model_info in config.LLM_MODELS.items():
        model_llm = OllamaLLM(model_name=model_key)
        models_status[model_key] = {
            "description": model_info["description"],
            "installed": model_llm.is_model_installed() if server_running else False
        }
    
    return {
        "server_running": server_running,
        "models": models_status
    }
