# Mini-curso: OpenAI Agents SDK (autocontenido, vía OpenRouter)

> Todo corre **local + OpenRouter**. Cero emails, cero SendGrid, cero web search, cero integraciones externas. Solo Python y el SDK. Cada bloque de código es ejecutable tal cual en un notebook o script.

---

## Lección 0 — Setup (hazlo una sola vez)

### Instalar

```bash
uv add openai-agents python-dotenv pydantic
```

> El paquete se llama `openai-agents` aunque lo importes como `agents`. No te confundas.

### Tu `.env`

```
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
```

### El helper reutilizable (la clave para el pichirre 😎)

Crea un archivo `agent_setup.py`. Esto centraliza la configuración de OpenRouter para que en cada lección solo importes `make_model()` y no repitas el boilerplate.

```python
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
```

**Por qué esto funciona**: el `OpenAIChatCompletionsModel` fuerza al SDK a usar el endpoint `chat/completions` (que OpenRouter sí expone) en vez de la Responses API (que OpenRouter no expone). Es el truco que hace que todo el curso de Ed corra con tu OpenRouter.

---

## Lección 1 — Tu primer agente

Un `Agent` es solo una definición: nombre + instrucciones + modelo. El `Runner` lo ejecuta.

```python
from agents import Agent, Runner
from agent_setup import make_model

agente = Agent(
    name="Asistente",
    instructions="Eres un asistente útil que responde de forma concisa en español.",
    model=make_model(),
)

resultado = Runner.run_sync(agente, "¿Qué es un agente de IA en una frase?")
print(resultado.final_output)
```

**Conceptos:**
- `instructions` = el system prompt. Define el comportamiento del agente.
- `Runner.run_sync()` = versión síncrona. En notebooks Jupyter puedes usar la async: `await Runner.run(agente, "...")`.
- `resultado.final_output` = el texto final de la respuesta.

**Analogía .NET**: el `Agent` es como una clase de servicio configurada; el `Runner` es el orquestador que la ejecuta y maneja su ciclo de vida.

---

## Lección 2 — Tools (function calling)

Una tool es una función Python que el agente puede decidir invocar. El decorador `@function_tool` genera el schema automáticamente leyendo tus **type hints** y el **docstring**.

```python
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
```

**Qué pasó por dentro (el loop que el Runner automatiza):**

1. El modelo recibe la pregunta y ve que tiene `sumar` y `potencia` disponibles.
2. Decide llamar `potencia(2, 10)` → el Runner la ejecuta → devuelve 1024.
3. Decide llamar `sumar(1024, 24)` → el Runner la ejecuta → devuelve 1048.
4. El modelo responde "1048".

Antes (Lección manual) escribías ese `if tool_calls` a mano. Ahora el Runner lo hace solo, **encadenando varias tools** hasta resolver.

> ⚠️ **Importante sobre type hints y docstrings**: dejan de ser opcionales. El `@function_tool` los lee para construir el contrato con el modelo. Sin type hints, el modelo no sabe qué tipo de argumento mandar. Sin docstring, no sabe cuándo usar la tool.

---

## Lección 3 — Structured outputs con Pydantic

Para tu mundo .NET (todo fuertemente tipado), esto te va a gustar: puedes forzar que el agente devuelva un **objeto tipado** en vez de texto libre.

```python
from pydantic import BaseModel
from agents import Agent, Runner
from agent_setup import make_model

class AnalisisSentimiento(BaseModel):
    sentimiento: str       # "positivo" | "negativo" | "neutral"
    confianza: float       # 0.0 a 1.0
    palabras_clave: list[str]

analista = Agent(
    name="Analista de sentimiento",
    instructions="Analiza el sentimiento del texto del usuario.",
    model=make_model(),
    output_type=AnalisisSentimiento,   # <-- la magia
)

resultado = Runner.run_sync(
    analista,
    "El nuevo deploy rompió producción y nadie avisó. Estoy furioso."
)

analisis = resultado.final_output      # ya es un objeto AnalisisSentimiento
print(analisis.sentimiento)            # negativo
print(analisis.confianza)              # 0.95
print(analisis.palabras_clave)         # ['deploy', 'producción', 'furioso']
print(type(analisis))                  # <class '...AnalisisSentimiento'>
```

`output_type` le dice al SDK que valide la respuesta contra ese modelo Pydantic. Si el modelo devuelve algo que no encaja, el SDK reintenta. El `final_output` ya no es string: es una instancia tipada que puedes usar directo.

**Analogía .NET**: es como deserializar la respuesta del LLM a un DTO con validación automática, pero el LLM "sabe" la forma del DTO de antemano y la respeta.

> Nota: GPT y Claude hacen structured output muy bien. Modelos más pequeños a veces fallan el schema. Si usas DeepSeek V4 Flash, funciona bien; modelos diminutos pueden batallar.

---

## Lección 4 — Handoffs (el plato fuerte) 🎯

Un **handoff** es cuando un agente delega el control a OTRO agente. El caso clásico: un agente de **triage** que decide a qué especialista mandar la consulta.

Por debajo, los handoffs se implementan como tools automáticas: el SDK le da al agente triage una "tool de transferencia" por cada agente en su lista `handoffs`. El modelo decide a cuál transferir según el contenido.

### Ejemplo: asistente de desarrollo con 3 especialistas

```python
from agents import Agent, Runner
from agent_setup import make_model

# --- Agentes especialistas (a quienes se delega) ---

agente_python = Agent(
    name="Experto Python",
    instructions=(
        "Eres un experto en Python. Respondes dudas de sintaxis, librerías "
        "y buenas prácticas de Python de forma concisa y con ejemplos."
    ),
    model=make_model(),
)

agente_devops = Agent(
    name="Experto DevOps",
    instructions=(
        "Eres un experto en DevOps: Docker, CI/CD, contenedores, despliegues. "
        "Respondes de forma práctica y orientada a soluciones."
    ),
    model=make_model(),
)

agente_dotnet = Agent(
    name="Experto .NET",
    instructions=(
        "Eres un experto en .NET y C#. Respondes sobre el ecosistema .NET, "
        "ASP.NET, EF Core, patrones y arquitectura."
    ),
    model=make_model(),
)

# --- Agente triage (el que enruta) ---

triage = Agent(
    name="Triage",
    instructions=(
        "Eres el punto de entrada de un asistente de desarrollo. "
        "Analiza la consulta del usuario y transfiérela al especialista correcto: "
        "Python, DevOps o .NET. No respondas tú la consulta técnica, solo enruta."
    ),
    model=make_model(),
    handoffs=[agente_python, agente_devops, agente_dotnet],   # <-- handoffs
)

# --- Probamos con distintas consultas ---

for pregunta in [
    "¿Cómo hago un list comprehension con condición en Python?",
    "¿Cómo persisto un volumen en docker-compose?",
    "¿Cómo configuro inyección de dependencias en ASP.NET Core?",
]:
    resultado = Runner.run_sync(triage, pregunta)
    print(f"\n❓ {pregunta}")
    print(f"🤖 (respondió: {resultado.last_agent.name})")
    print(resultado.final_output)
```

**Qué observar:**
- `resultado.last_agent.name` te dice **qué agente terminó respondiendo**. Verás que el triage enruta cada pregunta al especialista correcto sin que tú lo programes — el LLM decide.
- El triage NO responde las dudas técnicas; solo transfiere. Eso lo logras en sus `instructions`.
- Una vez transferido, el agente especialista responde con SU contexto y SUS instrucciones.

### Handoffs vs Tools — la diferencia conceptual

| | **Tool** | **Handoff** |
|---|---|---|
| Qué hace | Ejecuta una función y **devuelve** el control al agente original | **Transfiere** el control a otro agente completo |
| Quién responde al final | El agente original (usa el resultado de la tool) | El agente al que se transfirió |
| Caso de uso | "Necesito un dato/cálculo y sigo yo" | "Esto le toca a otro especialista" |

**Analogía .NET**: una tool es como llamar un método y usar su return. Un handoff es como un patrón **Chain of Responsibility** — pasas la petición al siguiente handler y ese se encarga de responderla, no vuelve a ti.

---

## Lección 5 — Handoffs con tools combinadas

Lo potente es combinar: el triage enruta, y cada especialista tiene SUS propias tools. Aquí un ejemplo autocontenido con un "catálogo" simulado en memoria (un dict, sin DB ni APIs externas).

```python
from agents import Agent, Runner, function_tool
from agent_setup import make_model

# "Base de datos" en memoria (autocontenida)
INVENTARIO = {
    "laptop": {"stock": 12, "precio": 899.0},
    "monitor": {"stock": 5, "precio": 249.0},
    "teclado": {"stock": 0, "precio": 79.0},
}

@function_tool
def consultar_stock(producto: str) -> str:
    """Consulta el stock disponible de un producto."""
    p = INVENTARIO.get(producto.lower())
    if not p:
        return f"No existe el producto '{producto}'."
    return f"{producto}: {p['stock']} unidades disponibles."

@function_tool
def consultar_precio(producto: str) -> str:
    """Consulta el precio de un producto."""
    p = INVENTARIO.get(producto.lower())
    if not p:
        return f"No existe el producto '{producto}'."
    return f"{producto}: ${p['precio']:.2f}"

# Especialistas con sus tools
agente_inventario = Agent(
    name="Inventario",
    instructions="Respondes consultas de stock usando tu tool.",
    model=make_model(),
    tools=[consultar_stock],
)

agente_ventas = Agent(
    name="Ventas",
    instructions="Respondes consultas de precios usando tu tool.",
    model=make_model(),
    tools=[consultar_precio],
)

triage = Agent(
    name="Triage Tienda",
    instructions=(
        "Enruta consultas: si preguntan por disponibilidad/stock, transfiere a "
        "Inventario. Si preguntan por precio/costo, transfiere a Ventas."
    ),
    model=make_model(),
    handoffs=[agente_inventario, agente_ventas],
)

for q in ["¿Tienen teclados disponibles?", "¿Cuánto cuesta el monitor?"]:
    r = Runner.run_sync(triage, q)
    print(f"\n❓ {q}\n🤖 ({r.last_agent.name}) {r.final_output}")
```

Aquí ves la arquitectura completa de agentic AI: **un router + especialistas + tools**. Esto es el esqueleto de casi cualquier sistema multi-agente del mundo real.

---

## Lección 6 — Guardrails (bonus, resuena con tu compliance bancario)

Un guardrail valida el input (o output) ANTES de que el agente principal trabaje. Útil para bloquear consultas fuera de scope.

```python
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
```

**Analogía .NET**: es como un middleware de validación / un `ActionFilter` que corre antes del handler y puede cortar la request si no cumple una regla. El "tripwire" es el corto-circuito.

---

## Lección 7 — Sessions (memoria entre turnos)

Por default cada `Runner.run` es sin memoria. Para conversaciones con contexto, usa una `Session`.

```python
from agents import Agent, Runner, SQLiteSession
from agent_setup import make_model

agente = Agent(
    name="Conversador",
    instructions="Eres un asistente conversacional en español.",
    model=make_model(),
)

# Sesión en memoria (o pásale un path para persistir en disco)
sesion = SQLiteSession("charla_001")

Runner.run_sync(agente, "Me llamo Alberto y soy dev .NET.", session=sesion)
r = Runner.run_sync(agente, "¿Cómo me llamo y a qué me dedico?", session=sesion)
print(r.final_output)   # Recuerda: "Alberto, dev .NET"
```

La `Session` guarda el historial automáticamente entre llamadas. Sin ella, el segundo `run` no tendría idea de quién eres.

---

## Proyecto final mini (autocontenido)

Junta todo: un **sistema de soporte multi-agente** con triage, especialistas, tools en memoria, structured output y memoria de sesión. Cero servicios externos.

```python
from pydantic import BaseModel
from agents import Agent, Runner, function_tool, SQLiteSession
from agent_setup import make_model

# Datos en memoria
TICKETS = {}
_next_id = [1]

@function_tool
def crear_ticket(titulo: str, prioridad: str) -> str:
    """Crea un ticket de soporte. prioridad: baja|media|alta."""
    tid = _next_id[0]; _next_id[0] += 1
    TICKETS[tid] = {"titulo": titulo, "prioridad": prioridad, "estado": "abierto"}
    return f"Ticket #{tid} creado: '{titulo}' (prioridad {prioridad})."

@function_tool
def consultar_ticket(ticket_id: int) -> str:
    """Consulta el estado de un ticket por su ID."""
    t = TICKETS.get(ticket_id)
    return f"Ticket #{ticket_id}: {t}" if t else f"No existe el ticket #{ticket_id}."

soporte = Agent(
    name="Soporte",
    instructions="Gestionas tickets de soporte usando tus tools.",
    model=make_model(),
    tools=[crear_ticket, consultar_ticket],
)

faq = Agent(
    name="FAQ",
    instructions="Respondes preguntas generales sobre el producto de forma breve.",
    model=make_model(),
)

triage = Agent(
    name="Triage",
    instructions=(
        "Enruta: si el usuario quiere crear o consultar un ticket, transfiere a "
        "Soporte. Si es una pregunta general, transfiere a FAQ."
    ),
    model=make_model(),
    handoffs=[soporte, faq],
)

sesion = SQLiteSession("soporte_alberto")

for q in [
    "Crea un ticket: 'El login falla en producción', prioridad alta",
    "¿Qué horario de atención tienen?",
    "Consulta el estado del ticket 1",
]:
    r = Runner.run_sync(triage, q, session=sesion)
    print(f"\n❓ {q}\n🤖 ({r.last_agent.name}) {r.final_output}")
```

---

## Resumen mental (el mapa completo)

```
Agent          → definición: nombre + instrucciones + modelo (+ tools, handoffs, output_type)
Runner         → ejecuta el agente y automatiza el loop de tool calls
@function_tool → convierte una función Python en tool (lee type hints + docstring)
output_type    → fuerza respuesta tipada con Pydantic
handoffs       → delega el control a otro agente (Chain of Responsibility)
guardrails     → validan input/output antes/después (middleware)
Session        → memoria de conversación entre turnos
```

**Todo lo de este curso funciona vía OpenRouter** con el helper `make_model()`. Lo único que NO funciona vía OpenRouter (y que este mini-curso evita a propósito): tracing nativo de OpenAI y built-in tools (`web_search`, `file_search`, `code_interpreter`).

---

## Notas para el pichirre estratégico 😎

- Cambia el modelo en cualquier lección pasando otro string a `make_model("deepseek/deepseek-v4-flash")` para comparar costo/calidad.
- Para handoffs y tools, usa modelos con buen function calling: `openai/gpt-5-mini`, `anthropic/claude-sonnet-4.5` o `deepseek/deepseek-v4-flash` funcionan bien. Evita modelos diminutos para multi-agente: fallan las transferencias.
- Si algún día quieres el tracing visual de Ed (es didáctico), pon $5 en OpenAI y usa `set_tracing_export_api_key(...)` en vez de `set_tracing_disabled(True)`. La inferencia sigue por OpenRouter (barato); OpenAI solo recibe los traces (no consume tokens de inferencia).
