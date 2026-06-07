# foundations_setup.py
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "deepseek/deepseek-v4-flash"   # cámbialo por "deepseek/deepseek-v4-flash" para ahorrar

def chat(messages, **kwargs):
    """Atajo: manda mensajes y devuelve el texto de la respuesta."""
    resp = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
    return resp.choices[0].message.content

