"""LLM
Purpose: one chat call to an OpenAI-compatible API (JSON mode, retries on 429/5xx).
Input:   a system prompt and a user prompt
Output:  the model's reply text
Uses LLM: yes
Files:   client.py — LLMClient protocol, get_client factory, OpenAICompatClient
"""

from .client import LLMClient, LLMError, LLMTimeout, get_client

__all__ = ["LLMClient", "LLMError", "LLMTimeout", "get_client"]
