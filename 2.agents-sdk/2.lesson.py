from agents import Agent, Runner, function_tool
from agent_setup import make_model

@function_tool
def sumar(a: float, b: float) -> float:
    """Suma dos números y devuelve el resultado."""
    return a + b

@function_tool
def potencia(base: float, exponente: float) -> float:
    """Eleva 'base' a la 'exponente'."""
    return base ** exponente

calculadora = Agent(
    name="Calculadora",
    instructions=(
        "Eres una calculadora. Usa SIEMPRE las tools para operar, "
        "nunca calcules de memoria. Responde solo con el número final."
    ),
    model=make_model(),
    tools=[sumar, potencia],
)

resultado = Runner.run_sync(calculadora, "¿Cuánto es 2 elevado a 10, más 24?")
print(resultado.final_output)   # 1048