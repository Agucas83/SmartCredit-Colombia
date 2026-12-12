import streamlit as st
import pandas as pd
import joblib
import os

# Cargar modelos

modelo = joblib.load(
    "models/modelo_riesgo.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

modelo_mlp = joblib.load(
    "models/modelo_mlp.pkl"
)

def buscar_documentacion(pregunta):
    
    carpeta_rag = "rag"
    
    resultados = []

    for archivo in os.listdir(carpeta_rag):

        ruta = os.path.join(carpeta_rag, archivo)

        with open(ruta, "r", encoding="utf-8") as f:

            contenido = f.read()

            resultados.append(
                f"Documento: {archivo}\n\n{contenido}"
            )

    return "\n\n".join(resultados)

st.title("SmartCredit Colombia")

st.subheader(
    "Evaluación Inteligente de Riesgo Crediticio"
)

edad = st.number_input(
    "Edad",
    min_value=18,
    max_value=100,
    value=30
)

ingresos = st.number_input(
    "Ingresos Mensuales",
    min_value=0,
    value=3000
)

endeudamiento = st.slider(
    "Endeudamiento (%)",
    0,
    100,
    50
)

historial = st.selectbox(
    "Historial Crediticio",
    [
        "Bueno",
        "Regular",
        "Malo"
    ]
)

if historial == "Bueno":
    historial_num = 2

elif historial == "Regular":
    historial_num = 1

else:
    historial_num = 0

if st.button("Analizar Cliente"):

    datos = pd.DataFrame([[
        edad,
        ingresos,
        endeudamiento,
        historial_num
    ]])

    datos = scaler.transform(datos)

    riesgo = modelo.predict(
        datos
    )[0]

    riesgo_mlp = modelo_mlp.predict(
    datos
    )[0]

    if riesgo == 1:

        st.error(
            "Cliente con Riesgo Alto"
        )

    else:

        st.success(
            "Crédito Aprobado"
        )

    st.subheader(
        "Resultado Red Neuronal MLP"
    )

    if riesgo_mlp == 1:

        st.error(
            "MLP: Riesgo Alto"
        )

    else:

        st.success(
            "MLP: Crédito Aprobado"
        )

st.divider()

st.subheader(
    "Consulta Documental Financiera (RAG)"
)

pregunta = st.text_input(
    "Realiza una pregunta"
)

if st.button("Consultar Documentos"):

    respuesta = buscar_documentacion(
        pregunta
    )

    st.text_area(
        "Información encontrada",
        respuesta,
        height=300
    )