from pydantic import BaseModel
from agents import (
    Agent, Runner, input_guardrail,
    GuardrailFunctionOutput, RunContextWrapper,
    InputGuardrailTripwireTriggered,
)
from agent_setup import make_model

class CheckScope(BaseModel):
    es_sobre_programacion: bool
    razon: str

# Un agente "juez" que evalúa si la consulta está en scope
juez = Agent(
    name="Juez de scope",
    instructions="Determina si la consulta del usuario es sobre programación.",
    model=make_model(),
    output_type=CheckScope,
)

@input_guardrail
async def solo_programacion(ctx: RunContextWrapper, agent, input_data) -> GuardrailFunctionOutput:
    resultado = await Runner.run(juez, input_data, context=ctx.context)
    check = resultado.final_output
    return GuardrailFunctionOutput(
        output_info=check,
        tripwire_triggered=not check.es_sobre_programacion,  # dispara si NO es de programación
    )

asistente = Agent(
    name="Asistente Dev",
    instructions="Ayudas exclusivamente con dudas de programación.",
    model=make_model(),
    input_guardrails=[solo_programacion],
)

# Consulta válida
r = Runner.run_sync(asistente, "¿Cómo declaro una lista en Python?")
print(r.final_output)

# Consulta fuera de scope -> dispara el guardrail
try:
    Runner.run_sync(asistente, "¿Cuál es la capital de Francia?")
except InputGuardrailTripwireTriggered:
    print("⛔ Bloqueado: consulta fuera de scope (no es de programación).")
