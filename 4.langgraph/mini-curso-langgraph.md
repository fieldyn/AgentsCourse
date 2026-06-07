# Mini-curso: LangGraph (autocontenido, vía OpenRouter)

> LangGraph modela agentes como **grafos**: nodos (funciones) conectados por aristas (edges), con un **estado** que fluye entre ellos. Es el más "bajo nivel" y explícito de los frameworks — más control, más verboso. Si CrewAI piensa en "empleados con roles", LangGraph piensa en "máquina de estados". Todo corre vía OpenRouter, autocontenido.

---

## Lección 0 — Setup

### Instalar

```bash
uv add langgraph langchain-openai
```

### `.env`

```
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
```

### Helper

LangGraph usa los chat models de LangChain. `ChatOpenAI` acepta `base_url` y `api_key`, así que apuntarlo a OpenRouter es directo.

```python
# graph_setup.py
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

def make_llm(model: str = "openai/gpt-5-mini"):
    """Chat model apuntado a OpenRouter.

    Ejemplos de model:
      - "openai/gpt-5-mini"
      - "anthropic/claude-sonnet-4.5"
      - "deepseek/deepseek-v4-flash"
    """
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
```

---

## Lección 1 — El modelo mental (esto es lo más importante)

LangGraph tiene 3 piezas:

- **State** — un diccionario tipado (`TypedDict`) que viaja por el grafo. Cada nodo lo lee y devuelve actualizaciones.
- **Node** — una función que recibe el estado y devuelve un dict con los campos que actualiza.
- **Edge** — una conexión entre nodos. Define el flujo. Pueden ser fijas o **condicionales** (decididas en runtime).

Dos nodos especiales: `START` (entrada) y `END` (salida).

**Analogía .NET**: piensa en una **máquina de estados** (como Stateless o Workflow Foundation). El `State` es el contexto compartido, los nodos son los estados/handlers, las edges son las transiciones. Las edges condicionales son transiciones con guardas.

---

## Lección 2 — El grafo mínimo

Un solo nodo que transforma el estado.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define el estado
class State(TypedDict):
    texto: str

# 2. Define un nodo (función estado -> actualización)
def mayusculas(state: State) -> dict:
    return {"texto": state["texto"].upper()}

# 3. Construye el grafo
grafo = StateGraph(State)
grafo.add_node("mayusculas", mayusculas)
grafo.add_edge(START, "mayusculas")
grafo.add_edge("mayusculas", END)

app = grafo.compile()

# 4. Ejecuta
resultado = app.invoke({"texto": "hola alberto"})
print(resultado)   # {'texto': 'HOLA ALBERTO'}
```

**Flujo**: `START → mayusculas → END`. El estado entra como `{"texto": "hola alberto"}`, el nodo lo transforma, sale actualizado. Sin LLM todavía — esto es solo la mecánica del grafo.

---

## Lección 3 — Varios nodos en secuencia

Encadenas nodos con edges. El estado acumula campos.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from graph_setup import make_llm

llm = make_llm()

class State(TypedDict):
    tema: str
    borrador: str
    resumen: str

def escribir(state: State) -> dict:
    resp = llm.invoke(f"Escribe un párrafo sobre: {state['tema']}")
    return {"borrador": resp.content}

def resumir(state: State) -> dict:
    resp = llm.invoke(f"Resume esto en una frase: {state['borrador']}")
    return {"resumen": resp.content}

grafo = StateGraph(State)
grafo.add_node("escribir", escribir)
grafo.add_node("resumir", resumir)
grafo.add_edge(START, "escribir")
grafo.add_edge("escribir", "resumir")     # el borrador alimenta el resumen
grafo.add_edge("resumir", END)

app = grafo.compile()

resultado = app.invoke({"tema": "qué es Docker", "borrador": "", "resumen": ""})
print("📝", resultado["borrador"])
print("\n🎯", resultado["resumen"])
```

Cada nodo solo devuelve los campos que cambia; LangGraph fusiona eso en el estado. Por eso `resumir` puede leer el `borrador` que escribió el nodo anterior.

> Esto es el patrón **prompt chaining** que viste en Foundations, pero ahora como grafo explícito.

---

## Lección 4 — Estado con mensajes (el patrón real de chat)

Para agentes conversacionales, el estado guarda una lista de **mensajes**. LangGraph trae un "reducer" especial, `add_messages`, que **acumula** mensajes en vez de sobrescribirlos.

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from graph_setup import make_llm

llm = make_llm()

class State(TypedDict):
    messages: Annotated[list, add_messages]   # <-- el reducer acumula

def chatbot(state: State) -> dict:
    respuesta = llm.invoke(state["messages"])
    return {"messages": [respuesta]}           # se AÑADE, no reemplaza

grafo = StateGraph(State)
grafo.add_node("chatbot", chatbot)
grafo.add_edge(START, "chatbot")
grafo.add_edge("chatbot", END)

app = grafo.compile()

resultado = app.invoke({"messages": [{"role": "user", "content": "Hola, ¿qué eres?"}]})
print(resultado["messages"][-1].content)
```

La clave es `Annotated[list, add_messages]`: sin el reducer, cada nodo sobrescribiría los mensajes; con él, se **van apilando** (user → assistant → user → ...). Es la base de cualquier chat con LangGraph.

---

## Lección 5 — Edges condicionales (routing)

Aquí brilla LangGraph: una función decide a qué nodo ir según el estado. Esto es el routing del patrón Foundations, pero como bifurcación del grafo.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from graph_setup import make_llm

llm = make_llm()

class State(TypedDict):
    consulta: str
    categoria: str
    respuesta: str

def clasificar(state: State) -> dict:
    cat = llm.invoke(
        f"Clasifica en UNA palabra ('tecnica' o 'general'): {state['consulta']}"
    ).content.strip().lower()
    return {"categoria": "tecnica" if "tecnica" in cat else "general"}

def responder_tecnico(state: State) -> dict:
    r = llm.invoke(f"Como soporte técnico, responde: {state['consulta']}")
    return {"respuesta": r.content}

def responder_general(state: State) -> dict:
    r = llm.invoke(f"Como atención general, responde: {state['consulta']}")
    return {"respuesta": r.content}

# La función de ruteo: lee el estado y devuelve el nombre del próximo nodo
def rutear(state: State) -> str:
    return "tecnico" if state["categoria"] == "tecnica" else "general"

grafo = StateGraph(State)
grafo.add_node("clasificar", clasificar)
grafo.add_node("tecnico", responder_tecnico)
grafo.add_node("general", responder_general)

grafo.add_edge(START, "clasificar")
grafo.add_conditional_edges(        # <-- bifurcación
    "clasificar", rutear,
    {"tecnico": "tecnico", "general": "general"},
)
grafo.add_edge("tecnico", END)
grafo.add_edge("general", END)

app = grafo.compile()

for q in ["No me compila el proyecto", "¿Qué horario tienen?"]:
    r = app.invoke({"consulta": q, "categoria": "", "respuesta": ""})
    print(f"\n[{r['categoria']}] {q}\n→ {r['respuesta']}")
```

`add_conditional_edges` toma el nodo origen, la función de ruteo, y un mapa `{retorno_de_la_funcion: nodo_destino}`. **Esta es la pieza que hace a LangGraph un agente y no solo un pipeline.**

---

## Lección 6 — Agente con tools (la forma rápida: prebuilt)

LangGraph trae un agente ReAct prearmado. Es lo más rápido para tener un agente con tools.

```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from graph_setup import make_llm

llm = make_llm()

@tool
def obtener_stock(producto: str) -> str:
    """Consulta el stock disponible de un producto."""
    stock = {"laptop": 12, "monitor": 0}
    return f"{producto}: {stock.get(producto.lower(), 'no encontrado')} unidades"

agente = create_react_agent(llm, tools=[obtener_stock])

resultado = agente.invoke({"messages": [{"role": "user", "content": "¿Hay laptops en stock?"}]})
print(resultado["messages"][-1].content)
```

`create_react_agent` construye internamente el grafo agente (modelo ↔ tools en loop) por ti. Para empezar, perfecto. Pero conviene entender qué hace por dentro → siguiente lección.

---

## Lección 7 — El agente a mano (el patrón canónico de LangGraph)

Aquí está el corazón de LangGraph: el **loop modelo ↔ tools** construido explícitamente con un edge condicional. Entender esto es entender LangGraph de verdad.

```python
from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from graph_setup import make_llm

@tool
def sumar(a: float, b: float) -> float:
    """Suma dos números."""
    return a + b

@tool
def multiplicar(a: float, b: float) -> float:
    """Multiplica dos números."""
    return a * b

herramientas = [sumar, multiplicar]
llm = make_llm().bind_tools(herramientas)   # el modelo "sabe" de las tools

class State(TypedDict):
    messages: Annotated[list, add_messages]

def modelo(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

grafo = StateGraph(State)
grafo.add_node("modelo", modelo)
grafo.add_node("tools", ToolNode(herramientas))   # nodo que ejecuta las tools

grafo.add_edge(START, "modelo")
# Si el modelo pidió una tool -> "tools"; si no -> END
grafo.add_conditional_edges("modelo", tools_condition)
grafo.add_edge("tools", "modelo")    # tras ejecutar la tool, vuelve al modelo (loop)

app = grafo.compile()

resultado = app.invoke({"messages": [
    {"role": "user", "content": "¿Cuánto es (3 + 4) por 5?"}
]})
print(resultado["messages"][-1].content)   # 35
```

**Cómo fluye el loop:**
1. `START → modelo`: el modelo ve la pregunta.
2. `tools_condition`: ¿el modelo pidió una tool?
   - **Sí** → va a `tools` (que la ejecuta) → vuelve a `modelo`.
   - **No** → va a `END` (terminó).
3. El ciclo `modelo → tools → modelo` se repite hasta que el modelo responde sin pedir tools.

Es el **mismo agent loop del `while`** que escribiste en Foundations, pero modelado como grafo con un edge condicional que cierra el ciclo. `ToolNode` y `tools_condition` son los helpers que LangGraph te da para no escribirlo a mano.

---

## Lección 8 — Memoria (checkpointing)

LangGraph persiste el estado entre invocaciones con un "checkpointer". Le pasas un `thread_id` y recuerda la conversación.

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from graph_setup import make_llm

llm = make_llm()

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

grafo = StateGraph(State)
grafo.add_node("chatbot", chatbot)
grafo.add_edge(START, "chatbot")
grafo.add_edge("chatbot", END)

memoria = MemorySaver()
app = grafo.compile(checkpointer=memoria)   # <-- con memoria

config = {"configurable": {"thread_id": "charla_alberto"}}

app.invoke({"messages": [{"role": "user", "content": "Me llamo Alberto, dev .NET."}]}, config)
r = app.invoke({"messages": [{"role": "user", "content": "¿Cómo me llamo?"}]}, config)
print(r["messages"][-1].content)   # recuerda: Alberto
```

El `thread_id` identifica la conversación. Misma id = misma memoria. Cambias la id = conversación nueva desde cero. `MemorySaver` guarda en RAM; hay checkpointers para SQLite/Postgres si quieres persistencia real.

---

## Proyecto final mini (autocontenido)

Un agente de soporte con tools locales, routing implícito vía el modelo, y memoria.

```python
from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from graph_setup import make_llm

# Tools locales (autocontenidas)
TICKETS = {}
_id = [1]

@tool
def crear_ticket(titulo: str) -> str:
    """Crea un ticket de soporte y devuelve su ID."""
    tid = _id[0]; _id[0] += 1
    TICKETS[tid] = {"titulo": titulo, "estado": "abierto"}
    return f"Ticket #{tid} creado: {titulo}"

@tool
def estado_ticket(ticket_id: int) -> str:
    """Consulta el estado de un ticket por ID."""
    t = TICKETS.get(ticket_id)
    return f"Ticket #{ticket_id}: {t}" if t else f"No existe #{ticket_id}"

herramientas = [crear_ticket, estado_ticket]
llm = make_llm().bind_tools(herramientas)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def modelo(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

grafo = StateGraph(State)
grafo.add_node("modelo", modelo)
grafo.add_node("tools", ToolNode(herramientas))
grafo.add_edge(START, "modelo")
grafo.add_conditional_edges("modelo", tools_condition)
grafo.add_edge("tools", "modelo")

app = grafo.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "soporte"}}

for q in [
    "Crea un ticket: el login falla en producción",
    "¿Cuál es el estado del ticket 1?",
]:
    r = app.invoke({"messages": [{"role": "user", "content": q}]}, config)
    print(f"\n❓ {q}\n🤖 {r['messages'][-1].content}")
```

---

## Resumen mental

```
State      → TypedDict que fluye por el grafo (usa add_messages para chat)
Node       → función: estado -> dict de actualizaciones
Edge       → conexión fija entre nodos
conditional edge → función que decide el próximo nodo en runtime (routing/loop)
START / END → entrada y salida del grafo

bind_tools(tools)         → el modelo "sabe" qué tools puede pedir
ToolNode(tools)           → nodo que EJECUTA las tools
tools_condition           → edge condicional: ¿pidió tool? -> tools, ¿no? -> END
create_react_agent        → atajo que arma el agente entero por ti
MemorySaver + thread_id   → memoria entre invocaciones
```

El patrón estrella es el loop **`modelo → (¿tool?) → tools → modelo`** de la Lección 7. Si lo entiendes, entiendes LangGraph.

---

## LangGraph vs los otros — el mapa completo

| | **Foundations** | **Agents SDK** | **CrewAI** | **LangGraph** |
|---|---|---|---|---|
| Nivel | Todo a mano | Medio | Alto (declarativo) | Bajo (explícito) |
| Mentalidad | Loops y prompts | Agentes + handoffs | Empleados + tareas | Máquina de estados / grafo |
| Control | Total (tú escribes todo) | Bueno | Menor (el framework decide) | Total pero estructurado |
| Backend OpenRouter | SDK OpenAI (`base_url`) | SDK OpenAI (`OpenAIChatCompletionsModel`) | LiteLLM (`openrouter/...`) | LangChain (`ChatOpenAI base_url`) |
| Mejor para | Aprender, prototipos simples | Flujos custom con handoffs | Equipos con roles claros | Flujos complejos, ciclos, control de estado |

**Cuándo elegir LangGraph**: cuando necesitas control fino del flujo, ciclos complejos, branches condicionales, o estado que persiste y se inspecciona. Es el favorito para agentes "serios" en producción justo por ese control. La contra: más código y conceptos que CrewAI.

---

## Notas pichirre 😎

- Cambia modelo con `make_llm("deepseek/deepseek-v4-flash")`. Para el loop de tools, usa modelos con buen function calling (gpt-5-mini, claude-sonnet, deepseek-v4).
- Si un grafo se queda en loop infinito (`modelo → tools → modelo` sin parar), LangGraph tiene un límite de recursión (`recursion_limit` en config) que lo corta. Súbelo o bájalo según necesites: `config={"recursion_limit": 10, ...}`.
- Para **visualizar el grafo** (muy didáctico): `app.get_graph().draw_mermaid()` te imprime el diagrama en formato Mermaid. Útil para entender flujos complejos.
- LangGraph no necesita key de OpenAI para nada si usas `ChatOpenAI` con `base_url` de OpenRouter — a diferencia de CrewAI, no tiene el problema de embeddings por default.
