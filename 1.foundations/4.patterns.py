from foundations_setup import chat
## Patrón 1 — Prompt chaining (encadenamiento)

# Paso 1: generar idea
idea = chat([{"role": "user", "content": "Dame una idea de feature para una app de finanzas. Una frase."}])
print("💡", idea)

# Paso 2: la salida del paso 1 alimenta el paso 2
historia = chat([{"role": "user", "content": f"Convierte esta idea en una historia de usuario: {idea}"}])
print("📋", historia)

# Paso 3: criterios de aceptación a partir del paso 2
criterios = chat([{"role": "user", "content": f"Escribe 3 criterios de aceptación para: {historia}"}])
print("✅", criterios)