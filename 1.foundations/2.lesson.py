from foundations_setup import MODEL, chat, client
import json

def obtener_temperatura_tool(ciudad:str) -> str:
    """tool que devuelve la temperatura actual de una ciudad dada usando un API de clima ficticio."""
    datos_ficticios = {
        "Madrid": {"temperatura": 25, "condicion": "soleado"},
        "París": {"temperatura": 18, "condicion": "nublado"},
        "Londres": {"temperatura": 15, "condicion": "lluvioso"},
        "Quito": {"temperatura": 20, "condicion": "soleado"},
    }
    return json.dumps(datos_ficticios.get(ciudad, {"error": "Ciudad no encontrada"}))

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

messages = [
    {"role": "system", "content": "Eres un asistente que responde preguntas sobre el clima usando la función 'obtener_temperatura'."},
    {"role": "user", "content": "¿Cuál es la temperatura actual en París?"}
]   
request = {
    "model": "deepseek/deepseek-v4-flash",
    "messages": messages,
    "tools": tools,
    "tool_choice": "auto",
}
msg = client.chat.completions.create(**request).choices[0].message
if msg.tool_calls:
    messages.append(msg)                       # guardamos la petición
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        resultado = obtener_temperatura_tool(args["ciudad"])   # TÚ ejecutas
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": resultado,
        })
    # 5. Segunda llamada: el modelo ya tiene el dato y responde
    final = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    print(final.choices[0].message.content)