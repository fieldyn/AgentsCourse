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