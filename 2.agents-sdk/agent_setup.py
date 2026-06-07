# agent_setup.py
import os
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import load_dotenv

load_dotenv()

# Cliente apuntado a OpenRouter (NO a OpenAI)
_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Tracing apagado: sin OPENAI_API_KEY el SDK te llenaría la consola de warnings
set_tracing_disabled(True)

def make_model(model_name: str = "openai/gpt-5-mini"):
    """Devuelve un modelo del Agents SDK apuntado a OpenRouter.

    Ejemplos de model_name:
      - "openai/gpt-5-mini"
      - "anthropic/claude-sonnet-4.5"
      - "deepseek/deepseek-v4-flash"
    """
    return OpenAIChatCompletionsModel(
        model=model_name,
        openai_client=_client,
    )