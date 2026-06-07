import json
from foundations_setup import MODEL, client

def sumar_tool(a: int, b: int) -> int:
    """tool que suma dos números enteros."""
    return a + b

def multiplicar_tool(a: int, b: int) -> int:
    """tool que multiplica dos números enteros."""
    return a * b

# print(sumar_tool(3, 5))  # Debería imprimir 8
# print(multiplicar_tool(3, 5))  # Debería imprimir 15
FUNCTIONS = {
    "sumar": sumar_tool,
    "multiplicar": multiplicar_tool,
}
tools = [
    {
        "type": "function",
        "function": {
            "name": "sumar",
            "description": "Suma dos números enteros",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "Primer número"},
                    "b": {"type": "integer", "description": "Segundo número"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiplicar",
            "description": "Multiplica dos números enteros",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "Primer número"},
                    "b": {"type": "integer", "description": "Segundo número"},
                },
                "required": ["a", "b"],
            },
        },
    },
]

def agent(pregunta, max_iter=10):
    messages = [
        {"role": "system",
                  "content": "Usa solo tools para calcular, no hagas cálculos tú mismo."},
                {"role": "user",
                  "content": pregunta}
                  ]
    for _ in range(max_iter):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools, tool_choice="auto")
        msg = resp.choices[0].message
        if msg.tool_calls:
            messages.append(msg)  # guardamos la petición
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments)
                resultado = FUNCTIONS[call.function.name](**args)  # TÚ ejecutas
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": str(resultado),
                })
        else:
            return msg.content
    return "Lo siento, no pude resolver la pregunta."
print(agent("¿Cuánto es (3 + 5) * 2?"))  # Debería imprimir 16