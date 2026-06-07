from agents import Agent, Runner
from agent_setup import make_model

agente = Agent(
    name="Asistente",
    instructions="Eres un asistente útil que responde de forma concisa en español.",
    model=make_model(),
)

resultado = Runner.run_sync(agente, "¿Qué es un agente de IA en una frase?")
print(resultado.final_output)