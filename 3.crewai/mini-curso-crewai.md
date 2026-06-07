# Mini-curso: CrewAI (autocontenido, vía OpenRouter)

> CrewAI modela equipos de agentes como una "tripulación" (crew): cada agente tiene un **rol**, una **meta** y un **backstory**, y ejecuta **tareas**. Mentalidad distinta al Agents SDK: aquí piensas en términos de "empleados con roles" colaborando. Todo corre vía OpenRouter, autocontenido, sin emails ni web search.

---

## Lección 0 — Setup (ojo: CrewAI usa LiteLLM, no el cliente de OpenAI)

### Instalar

```bash
uv add crewai
```

### `.env`

```
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
```

### El detalle importante del pichirre 😎

CrewAI **no usa el SDK de OpenAI** como el Agents SDK. Usa **LiteLLM** por debajo, que tiene su propia forma de nombrar modelos. El formato para OpenRouter es `openrouter/<proveedor>/<modelo>`.

```python
# crew_setup.py
import os
from crewai import LLM
from dotenv import load_dotenv

load_dotenv()

def make_llm(model: str = "openrouter/openai/gpt-5-mini"):
    """LLM de CrewAI apuntado a OpenRouter.

    Ejemplos de model:
      - "openrouter/openai/gpt-5-mini"
      - "openrouter/anthropic/claude-sonnet-4.5"
      - "openrouter/deepseek/deepseek-v4-flash"
    """
    return LLM(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
```

> ⚠️ **Dos gotchas que te van a ahorrar horas:**
> 1. El prefijo `openrouter/` es obligatorio. Sin él, LiteLLM intenta ir a `api.openai.com` y falla con `AuthenticationError`.
> 2. **No actives `memory=True` en el Crew** en este curso. La memoria de CrewAI necesita un endpoint de embeddings que por default apunta a OpenAI — sin key de OpenAI te llena de errores. Para aprender, déjala apagada (es el default).

---

## Lección 1 — Los 4 conceptos core

CrewAI se reduce a:

- **Agent** — un "empleado": tiene `role`, `goal`, `backstory` y un `llm`.
- **Task** — una unidad de trabajo: `description`, `expected_output` y el `agent` que la hace.
- **Crew** — la tripulación: junta agentes + tareas y define cómo se ejecutan.
- **Process** — cómo se coordinan las tareas: `sequential` (en orden) o `hierarchical` (un manager delega).

### El crew mínimo

```python
from crewai import Agent, Task, Crew
from crew_setup import make_llm

llm = make_llm()

escritor = Agent(
    role="Redactor técnico",
    goal="Explicar conceptos técnicos de forma clara y breve",
    backstory="Eres un redactor con 10 años explicando software a no técnicos.",
    llm=llm,
    verbose=True,
)

tarea = Task(
    description="Explica qué es una API REST en 3 frases simples.",
    expected_output="Un párrafo de 3 frases, lenguaje sencillo.",
    agent=escritor,
)

crew = Crew(agents=[escritor], tasks=[tarea], verbose=True)

resultado = crew.kickoff()
print(resultado)
```

**Observa:**
- El `role`, `goal` y `backstory` juntos forman la "personalidad" del agente (es el system prompt, repartido en 3 campos).
- `expected_output` guía el formato de la respuesta. CrewAI lo usa para que el agente sepa cuándo terminó.
- `crew.kickoff()` arranca todo y devuelve el resultado de la última tarea.

**Analogía .NET**: el `Agent` es como una clase de servicio con una responsabilidad clara (SRP). El `Crew` es el orquestador que coordina varios servicios para cumplir un caso de uso.

---

## Lección 2 — Proceso secuencial (varios agentes en cadena)

El patrón más común: agentes que trabajan en orden, donde la salida de una tarea alimenta la siguiente. CrewAI pasa el contexto automáticamente.

```python
from crewai import Agent, Task, Crew, Process
from crew_setup import make_llm

llm = make_llm()

investigador = Agent(
    role="Investigador",
    goal="Reunir los puntos clave sobre un tema",
    backstory="Eres meticuloso identificando lo esencial de cualquier tema.",
    llm=llm, verbose=True,
)

redactor = Agent(
    role="Redactor",
    goal="Convertir investigación en texto claro",
    backstory="Transformas notas técnicas en explicaciones accesibles.",
    llm=llm, verbose=True,
)

tarea_investigar = Task(
    description="Identifica 4 puntos clave sobre qué es Docker y para qué sirve.",
    expected_output="Una lista de 4 puntos concisos.",
    agent=investigador,
)

tarea_redactar = Task(
    description="Usando la investigación, escribe un párrafo introductorio sobre Docker.",
    expected_output="Un párrafo de 4-5 frases, claro y fluido.",
    agent=redactor,
    context=[tarea_investigar],   # <-- recibe la salida de la tarea anterior
)

crew = Crew(
    agents=[investigador, redactor],
    tasks=[tarea_investigar, tarea_redactar],
    process=Process.sequential,    # en orden
    verbose=True,
)

print(crew.kickoff())
```

El `context=[tarea_investigar]` es la clave: le dice a la segunda tarea que use el resultado de la primera. Sin él, el redactor no vería la investigación.

---

## Lección 3 — Tools personalizadas (autocontenidas)

Las tools en CrewAI se definen con el decorador `@tool`. Aquí una local, sin servicios externos.

```python
from crewai import Agent, Task, Crew
from crewai.tools import tool
from crew_setup import make_llm

llm = make_llm()

# "Base de datos" en memoria
PRECIOS = {"laptop": 899, "monitor": 249, "teclado": 79}

@tool("Consultar precio")
def consultar_precio(producto: str) -> str:
    """Devuelve el precio de un producto del catálogo."""
    precio = PRECIOS.get(producto.lower())
    return f"{producto}: ${precio}" if precio else f"No existe '{producto}'."

vendedor = Agent(
    role="Asesor de ventas",
    goal="Ayudar a clientes con precios de productos",
    backstory="Conoces el catálogo y siempre verificas precios con tu herramienta.",
    llm=llm,
    tools=[consultar_precio],   # <-- le das la tool
    verbose=True,
)

tarea = Task(
    description="El cliente pregunta cuánto cuesta una laptop y un teclado. Responde con ambos precios.",
    expected_output="Los precios de laptop y teclado.",
    agent=vendedor,
)

crew = Crew(agents=[vendedor], tasks=[tarea], verbose=True)
print(crew.kickoff())
```

El agente decide cuándo llamar la tool (igual que en function calling), pero CrewAI maneja el loop por ti.

---

## Lección 4 — Inputs dinámicos con `kickoff`

Para que el crew sea reutilizable, parametrizas las tareas con `{variables}` y pasas valores en `kickoff`.

```python
from crewai import Agent, Task, Crew
from crew_setup import make_llm

llm = make_llm()

analista = Agent(
    role="Analista",
    goal="Analizar temas técnicos",
    backstory="Eres claro y estructurado.",
    llm=llm, verbose=True,
)

tarea = Task(
    description="Explica las ventajas y desventajas de {tecnologia} en 4 puntos.",
    expected_output="2 ventajas y 2 desventajas.",
    agent=analista,
)

crew = Crew(agents=[analista], tasks=[tarea], verbose=True)

# Reutilizable: cambias el input sin tocar el código
for tech in ["microservicios", "monolitos"]:
    print(f"\n===== {tech.upper()} =====")
    print(crew.kickoff(inputs={"tecnologia": tech}))
```

El `{tecnologia}` se rellena con lo que pases en `inputs`. Esto hace tu crew un "template" reutilizable.

---

## Lección 5 — Proceso jerárquico (un manager delega)

En vez de orden fijo, un **manager** decide qué agente hace qué y en qué orden. Más flexible, pero menos predecible.

```python
from crewai import Agent, Task, Crew, Process
from crew_setup import make_llm

llm = make_llm()

backend = Agent(
    role="Desarrollador Backend",
    goal="Resolver dudas de backend y APIs",
    backstory="Experto en diseño de APIs y bases de datos.",
    llm=llm, verbose=True,
)

frontend = Agent(
    role="Desarrollador Frontend",
    goal="Resolver dudas de frontend y UI",
    backstory="Experto en interfaces y experiencia de usuario.",
    llm=llm, verbose=True,
)

tarea = Task(
    description=(
        "Un cliente quiere una pantalla de login que valide contra una API. "
        "Coordina una respuesta que cubra tanto el frontend como el backend."
    ),
    expected_output="Una respuesta integrada con la parte de frontend y la de backend.",
)

crew = Crew(
    agents=[backend, frontend],
    tasks=[tarea],
    process=Process.hierarchical,   # jerárquico
    manager_llm=make_llm(),          # el LLM que actúa de manager
    verbose=True,
)

print(crew.kickoff())
```

En modo jerárquico, el `manager_llm` analiza la tarea, decide qué agente(s) involucrar y coordina. Fíjate que la `Task` aquí **no tiene `agent=`** asignado — el manager lo decide.

**Sequential vs Hierarchical:**

| | **Sequential** | **Hierarchical** |
|---|---|---|
| Orden de tareas | Fijo, lo defines tú | El manager decide |
| Predecible | Sí | No |
| Costo | Menor | Mayor (el manager añade llamadas) |
| Cuándo | Flujo claro y conocido | Coordinación compleja/dinámica |

---

## Proyecto final mini (autocontenido)

Un equipo de contenido: investigador → redactor → editor, en secuencia, con una tool local.

```python
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from crew_setup import make_llm

llm = make_llm()

# Tool local: un "glosario" en memoria
GLOSARIO = {
    "kubernetes": "Orquestador de contenedores para automatizar despliegue y escalado.",
    "ci/cd": "Integración y entrega continua: automatiza pruebas y despliegues.",
}

@tool("Consultar glosario")
def glosario(termino: str) -> str:
    """Devuelve la definición de un término técnico si existe."""
    return GLOSARIO.get(termino.lower(), "Término no encontrado en el glosario.")

investigador = Agent(
    role="Investigador", goal="Reunir definiciones precisas",
    backstory="Verificas términos con el glosario antes de afirmar nada.",
    llm=llm, tools=[glosario], verbose=True,
)
redactor = Agent(
    role="Redactor", goal="Escribir contenido claro",
    backstory="Conviertes definiciones en explicaciones amenas.",
    llm=llm, verbose=True,
)
editor = Agent(
    role="Editor", goal="Pulir y dar consistencia",
    backstory="Revisas tono, claridad y errores.",
    llm=llm, verbose=True,
)

t1 = Task(
    description="Busca en el glosario las definiciones de 'kubernetes' y 'ci/cd'.",
    expected_output="Las dos definiciones tal cual del glosario.",
    agent=investigador,
)
t2 = Task(
    description="Escribe un párrafo introductorio que conecte ambos conceptos.",
    expected_output="Un párrafo fluido de 4-5 frases.",
    agent=redactor, context=[t1],
)
t3 = Task(
    description="Edita el párrafo: mejora claridad y corrige cualquier error.",
    expected_output="La versión final pulida del párrafo.",
    agent=editor, context=[t2],
)

crew = Crew(
    agents=[investigador, redactor, editor],
    tasks=[t1, t2, t3],
    process=Process.sequential,
    verbose=True,
)

print(crew.kickoff())
```

---

## Resumen mental

```
Agent    → role + goal + backstory + llm (+ tools)   = un "empleado"
Task     → description + expected_output + agent      = una unidad de trabajo
Crew     → agents + tasks + process                   = la tripulación
Process  → sequential (orden fijo) | hierarchical (manager delega)

context=[tarea_previa]   → encadena salidas entre tareas
@tool                    → define una herramienta local
kickoff(inputs={...})    → rellena {variables} para reutilizar el crew
```

---

## CrewAI vs OpenAI Agents SDK — para que tengas el mapa mental

| | **OpenAI Agents SDK** | **CrewAI** |
|---|---|---|
| Mentalidad | Agentes + handoffs (transferencias) | Empleados con roles + tareas |
| Backend | SDK de OpenAI (`base_url` swap) | LiteLLM (`openrouter/...`) |
| Coordinación | Handoffs entre agentes | Process sequential / hierarchical |
| Estructura | Programática, flexible | Más declarativa, "rol → meta → tarea" |
| Mejor para | Flujos custom, control fino | Equipos con roles claros y pipelines |

No es "uno mejor que otro": son **dos formas de pensar el mismo problema**. Ed te los muestra ambos para que elijas según el caso. CrewAI brilla cuando la metáfora de "equipo con roles" encaja natural con tu problema.

---

## Notas pichirre 😎

- Cambia de modelo con `make_llm("openrouter/deepseek/deepseek-v4-flash")` para abaratar. CrewAI con DeepSeek V4 sale baratísimo.
- Mantén `verbose=True` mientras aprendes: ves el "pensamiento" de cada agente y entiendes qué pasa. Apágalo en producción.
- **No actives memoria** (`memory=True`) en este curso sin configurar embeddings — te ahorra el dolor de cabeza de los errores de OpenAI embeddings.
- Si ves un `AuthenticationError` apuntando a `api.openai.com`, casi siempre es que olvidaste el prefijo `openrouter/` en el nombre del modelo.
