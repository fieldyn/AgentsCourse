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
