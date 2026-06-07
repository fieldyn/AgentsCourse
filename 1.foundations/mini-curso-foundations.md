# Mini-curso: Foundations (agentic desde cero, sin framework)

> La base que Ed enseña en la primera semana. Aquí **no hay framework**: construyes los patrones agentic a mano con el SDK de OpenAI puro. Entender esto es clave, porque Agents SDK / CrewAI / LangGraph son solo abstracciones sobre lo que ves aquí. Todo corre vía OpenRouter, autocontenido, sin integraciones externas.

---

## Lección 0 — Setup

### Instalar

```bash
uv add openai python-dotenv
```

### `.env`

```
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
```

### Helper

```python
# foundations_setup.py
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "openai/gpt-5-mini"   # cámbialo por "deepseek/deepseek-v4-flash" para ahorrar

def chat(messages, **kwargs):
    """Atajo: manda mensajes y devuelve el texto de la respuesta."""
    resp = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
    return resp.choices[0].message.content
```

---

## Lección 1 — La llamada cruda

Antes de agentes, lo más básico: una llamada de chat. Un agente no es magia, es esto en un loop con tools.

```python
from foundations_setup import chat

respuesta = chat([
    {"role": "system", "content": "Eres un asistente conciso en español."},
    {"role": "user", "content": "Explica qué es un LLM en una frase."},
])
print(respuesta)
```

**Conceptos:**
- `messages` es una lista de turnos con `role` (`system`, `user`, `assistant`, `tool`).
- El `system` define el comportamiento. El `user` es la petición.
- La API **no tiene memoria**: cada llamada es independiente. Si quieres "conversación", tú acumulas los mensajes y los reenvías completos cada vez.

---

## Lección 2 — Function calling a mano

Esto es el corazón. El modelo no ejecuta tu función — solo te dice "quiero llamarla con estos argumentos". TÚ la ejecutas y le devuelves el resultado.

```python
import json
from foundations_setup import client, MODEL

# 1. Tu función real
def obtener_temperatura(ciudad: str) -> str:
    datos = {"quito": "18°C", "guayaquil": "31°C", "cuenca": "15°C"}
    return datos.get(ciudad.lower(), "ciudad desconocida")

# 2. La describes al modelo (schema JSON, a mano)
tools = [{
    "type": "function",
    "function": {
        "name": "obtener_temperatura",
        "description": "Devuelve la temperatura actual de una ciudad",
        "parameters": {
            "type": "object",
            "properties": {
                "ciudad": {"type": "string", "description": "Nombre de la ciudad"}
            },
            "required": ["ciudad"],
        },
    },
}]

messages = [{"role": "user", "content": "¿Qué temperatura hace en Quito?"}]

# 3. Primera llamada: el modelo decide usar la tool
resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
msg = resp.choices[0].message

# 4. ¿Pidió una tool?
if msg.tool_calls:
    messages.append(msg)                       # guardamos la petición
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        resultado = obtener_temperatura(args["ciudad"])   # TÚ ejecutas
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": resultado,
        })
    # 5. Segunda llamada: el modelo ya tiene el dato y responde
    final = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    print(final.choices[0].message.content)
```

**El ciclo (memorízalo)**: pides → el modelo pide tool → tú ejecutas → devuelves resultado → el modelo responde. Todo framework agentic automatiza exactamente este loop.

---

## Lección 3 — El agent loop (varias tools encadenadas)

Un agente de verdad encadena tools hasta resolver. Aquí lo haces con un `while`.

```python
import json
from foundations_setup import client, MODEL

def sumar(a, b): return a + b
def multiplicar(a, b): return a * b

FUNCIONES = {"sumar": sumar, "multiplicar": multiplicar}

tools = [
    {"type": "function", "function": {
        "name": "sumar", "description": "Suma dos números",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}},
    {"type": "function", "function": {
        "name": "multiplicar", "description": "Multiplica dos números",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}},
]

def agente(pregunta, max_iter=10):
    messages = [
        {"role": "system", "content": "Usa las tools para calcular. Nunca calcules de memoria."},
        {"role": "user", "content": pregunta},
    ]
    for _ in range(max_iter):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        msg = resp.choices[0].message
        if not msg.tool_calls:           # no pide más tools -> terminó
            return msg.content
        messages.append(msg)
        for call in msg.tool_calls:      # ejecuta todas las tools pedidas
            args = json.loads(call.function.arguments)
            resultado = FUNCIONES[call.function.name](**args)
            messages.append({
                "role": "tool", "tool_call_id": call.id, "content": str(resultado),
            })
    return "Se alcanzó el máximo de iteraciones."

print(agente("¿Cuánto es (3 + 4) multiplicado por 5?"))   # 35
```

El `max_iter` es tu red de seguridad — sin él, un modelo confundido podría llamar tools en bucle infinito (y quemarte créditos). **Todos los frameworks tienen este límite por dentro.**

---

# Los 5 patrones agentic (lo que Ed enseña en Foundations)

Estos patrones vienen del paper de Anthropic *"Building Effective Agents"*. Son la diferencia entre un **workflow** (pasos predefinidos) y un **agente** (decide el flujo). Todo lo construyes con la función `chat()` del setup.

---

## Patrón 1 — Prompt chaining (encadenamiento)

Descompones una tarea en pasos secuenciales, donde la salida de uno alimenta al siguiente. Determinístico: tú defines el orden.

```python
from foundations_setup import chat

# Paso 1: generar idea
idea = chat([{"role": "user", "content": "Dame una idea de feature para una app de finanzas. Una frase."}])
print("💡", idea)

# Paso 2: la salida del paso 1 alimenta el paso 2
historia = chat([{"role": "user", "content": f"Convierte esta idea en una historia de usuario: {idea}"}])
print("📋", historia)

# Paso 3: criterios de aceptación a partir del paso 2
criterios = chat([{"role": "user", "content": f"Escribe 3 criterios de aceptación para: {historia}"}])
print("✅", criterios)
```

**Cuándo usarlo**: tareas con pasos claros y fijos (idea → historia → criterios). Más confiable que pedir todo de una.

**Analogía .NET**: un pipeline de transformación, como encadenar LINQ `.Select().Where().Select()` — cada etapa recibe el output de la anterior.

---

## Patrón 2 — Routing (enrutamiento)

Un primer modelo **clasifica** la entrada y la dirige al manejo correcto. Es el "triage" hecho a mano.

```python
from foundations_setup import chat

def enrutar(consulta):
    categoria = chat([
        {"role": "system", "content":
         "Clasifica la consulta en UNA palabra: 'tecnica', 'facturacion' o 'general'. Solo la palabra."},
        {"role": "user", "content": consulta},
    ]).strip().lower()

    prompts = {
        "tecnica": "Eres soporte técnico. Responde con pasos concretos.",
        "facturacion": "Eres del área de facturación. Responde sobre pagos y cobros.",
        "general": "Eres atención general. Responde amablemente.",
    }
    system = prompts.get(categoria, prompts["general"])
    respuesta = chat([
        {"role": "system", "content": system},
        {"role": "user", "content": consulta},
    ])
    return categoria, respuesta

for q in ["No me carga la app", "¿Por qué me cobraron doble?", "¿Qué horario tienen?"]:
    cat, resp = enrutar(q)
    print(f"\n[{cat}] {q}\n→ {resp}")
```

**Cuándo usarlo**: distintos tipos de input necesitan distinto tratamiento. Separar la clasificación del manejo mejora la calidad de ambos.

---

## Patrón 3 — Parallelization (paralelización)

Corres varias llamadas **en paralelo** y agregas resultados. Útil para velocidad o para obtener múltiples perspectivas.

```python
from concurrent.futures import ThreadPoolExecutor
from foundations_setup import chat

idea = "Una app que automatiza la conciliación bancaria"

perspectivas = {
    "Técnico": "Evalúa la viabilidad TÉCNICA de esta idea en 2 frases.",
    "Negocio": "Evalúa el potencial de NEGOCIO de esta idea en 2 frases.",
    "Riesgos": "Identifica los RIESGOS principales de esta idea en 2 frases.",
}

def evaluar(item):
    rol, instruccion = item
    return rol, chat([
        {"role": "system", "content": instruccion},
        {"role": "user", "content": idea},
    ])

# Las 3 llamadas corren a la vez
with ThreadPoolExecutor() as ex:
    resultados = list(ex.map(evaluar, perspectivas.items()))

for rol, opinion in resultados:
    print(f"\n[{rol}] {opinion}")

# Agregación: un modelo sintetiza las 3 perspectivas
sintesis = chat([
    {"role": "user", "content":
     "Sintetiza estas perspectivas en una recomendación final:\n" +
     "\n".join(f"{r}: {o}" for r, o in resultados)},
])
print(f"\n🎯 SÍNTESIS: {sintesis}")
```

**Cuándo usarlo**: tareas independientes que pueden correr a la vez (3 evaluaciones, 5 traducciones), o cuando quieres varias opiniones y luego consolidar.

**Analogía .NET**: `Task.WhenAll()` — disparas varias operaciones concurrentes y esperas a que todas terminen para agregar.

---

## Patrón 4 — Orchestrator-workers (orquestador-trabajadores)

Un modelo "orquestador" **descompone dinámicamente** una tarea en subtareas (no predefinidas), las reparte a "workers", y combina. La diferencia con prompt chaining: aquí el orquestador decide los pasos en runtime.

```python
import json
from foundations_setup import chat

def orquestar(objetivo):
    # 1. El orquestador descompone en subtareas (formato JSON)
    plan_json = chat([
        {"role": "system", "content":
         "Descompón el objetivo en 2-3 subtareas. Responde SOLO un array JSON de strings, sin texto extra."},
        {"role": "user", "content": objetivo},
    ])
    subtareas = json.loads(plan_json.strip().strip("```json").strip("```").strip())
    print("📐 Plan:", subtareas)

    # 2. Cada worker resuelve su subtarea
    resultados = []
    for sub in subtareas:
        r = chat([
            {"role": "system", "content": "Resuelve la subtarea de forma breve y concreta."},
            {"role": "user", "content": sub},
        ])
        resultados.append(f"• {sub}\n  {r}")

    # 3. Combinar
    final = chat([
        {"role": "user", "content":
         f"Objetivo: {objetivo}\n\nResultados de subtareas:\n" + "\n".join(resultados) +
         "\n\nIntegra todo en una respuesta final coherente."},
    ])
    return final

print(orquestar("Planear el lanzamiento de un feature de pagos recurrentes"))
```

**Cuándo usarlo**: tareas complejas donde no sabes de antemano cuántos pasos hay ni cuáles. El orquestador improvisa el plan.

---

## Patrón 5 — Evaluator-optimizer (generador-evaluador)

Un modelo genera, otro **critica**, y el primero **refina** según la crítica. Loop de mejora iterativa.

```python
from foundations_setup import chat

def generar_y_refinar(tarea, max_rondas=3):
    borrador = chat([{"role": "user", "content": tarea}])

    for ronda in range(max_rondas):
        # El evaluador critica
        critica = chat([
            {"role": "system", "content":
             "Eres un crítico exigente. Si el texto es excelente responde EXACTAMENTE 'APROBADO'. "
             "Si no, da 1-2 mejoras concretas."},
            {"role": "user", "content": f"Tarea: {tarea}\n\nTexto:\n{borrador}"},
        ])
        print(f"\n--- Ronda {ronda + 1} ---\n📝 {borrador}\n🔍 Crítica: {critica}")

        if "APROBADO" in critica.upper():
            print("✅ Aprobado.")
            break

        # El generador refina según la crítica
        borrador = chat([
            {"role": "user", "content":
             f"Tarea: {tarea}\n\nTu texto anterior:\n{borrador}\n\nMejóralo según esta crítica:\n{critica}"},
        ])
    return borrador

resultado = generar_y_refinar("Escribe un eslogan corto para una herramienta de conciliación bancaria")
print(f"\n🏁 FINAL: {resultado}")
```

**Cuándo usarlo**: cuando la calidad importa y hay criterios claros para evaluar (código, textos, traducciones). El loop generar→criticar→refinar mejora el resultado.

**Analogía .NET**: como un ciclo de code review automatizado — alguien propone, otro revisa con criterios, se itera hasta pasar el quality gate.

---

## Workflows vs Agentes — la distinción clave

| | **Workflow** (patrones 1-3) | **Agente** (patrones 4-5 + tool loop) |
|---|---|---|
| Quién decide el flujo | Tú, en el código | El LLM, en runtime |
| Predecible | Sí | No (decide sobre la marcha) |
| Cuándo usar | Tarea conocida con pasos fijos | Tarea abierta, pasos variables |
| Costo / latencia | Bajo, controlable | Mayor (más llamadas) |

**Regla de oro de Anthropic**: empieza con lo más simple. Usa un workflow si puedes; usa un agente solo cuando la tarea realmente requiere decisiones dinámicas. No todo necesita ser "agéntico".

---

## Resumen mental

```
chat()                → la llamada cruda (sin memoria)
function calling      → el modelo pide, TÚ ejecutas, devuelves resultado
agent loop (while)    → encadena tools hasta resolver (con max_iter de seguridad)

Workflows (flujo fijo):
  prompt chaining     → pasos secuenciales, salida alimenta entrada
  routing             → clasifica y dirige
  parallelization     → varias llamadas a la vez + agregación

Agentes (flujo dinámico):
  orchestrator-workers → descompone en runtime y reparte
  evaluator-optimizer  → genera → critica → refina (loop)
```

Cuando pases a Agents SDK o CrewAI, **vas a reconocer todo esto debajo del capó**. Los frameworks solo te ahorran escribir el `while` y los schemas a mano.
