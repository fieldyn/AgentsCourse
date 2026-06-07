from foundations.foundations_setup import chat

respuesta = chat([
    {"role": "system", "content": "Eres un asistente útil y preciso."},
    {"role": "user", "content": "¿Cuál es la capital de Francia?"}
])

print(respuesta)