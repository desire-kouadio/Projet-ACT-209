from openai import OpenAI
from anthropic import Anthropic

from src.config import settings


AVAILABLE_MODELS = {
    "gpt-4o-mini": {"provider": "openai", "description": "OpenAI — Rapport qualité/prix"},
    "claude-haiku-4-5-20251001": {"provider": "anthropic", "description": "Anthropic — Rapide, bon en français"},
}


def call_llm(messages: list[dict], model: str = "gpt-4o-mini",
             temperature: float = 0.3, max_tokens: int = 1024) -> dict:
    provider = AVAILABLE_MODELS[model]["provider"]

    if provider == "openai":
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "content": response.choices[0].message.content,
            "tokens_input": response.usage.prompt_tokens,
            "tokens_output": response.usage.completion_tokens,
            "model": model,
        }

    elif provider == "anthropic":
        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_msgs = [m for m in messages if m["role"] != "system"]
        response = client.messages.create(
            model=model,
            system=system_msg,
            messages=user_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "content": response.content[0].text,
            "tokens_input": response.usage.input_tokens,
            "tokens_output": response.usage.output_tokens,
            "model": model,
        }

    raise ValueError(f"Provider inconnu: {provider}")
