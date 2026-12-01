# Predicción de movimientos bursátiles mediante minería de tweets: comparación de una LSTM con atención y BERTweet.

## Resumen

El proposito de este proyecto es analizar en que medida los tweets 
realizados por una empresa nos pueden servir como indicador del estado de esta en la bolsa de valores.
Como dataset se hizo uso de `StockNet` conjunto de datos que integra tweets y precios históricos de **88** acciones estadounidenses durante el periodo 2014–2016.

`
Los precios se utilizarán exclusivamente para construir las etiquetas. Las entradas de los modelos serán los tweets publicados antes de la sesión bursátil objetivo. De esta manera, el proyecto permanece centrado en minería de texto y no se convierte en un ejercicio de predicción de precios mediante variables numéricas.
`

Los modelos para esta primera etapa del proyecto se tiene pensado en:
    1. Un LSTM unidireccional + modulo de atención
    2. BERTweet preentrenado y ajustado para la misma tarea de clasificación
Ambos modelos recibirán los mismos grupos de tweets y producirán una predicción por combinación de acción y fecha.

## Planteamiento del problema

### Pregunta de investigación

¿En qué medida un modelo LSTM con atención sobre palabras y un Transformer preentrenado para tweets (BERTweet) pueden clasificar la dirección del movimiento bursátil de una acción a partir de publicaciones disponibles antes de la siguiente sesión de mercado?

### Objetivo en general

Comparar el desempeño del modelo de BERTweet con el de `LSTM` con atención para verificar en que mejora esta versión base y en que aspectos la mejora.

### Objetivos específicos

1. Mediante el corpus `StockNet` extraer los componentes financieros  
2. Construir observaciones acción-fecha con etiqueta binarias según los extraigamos del dataset
3. Implementar una LSTM de una capa con atención lineal sobre los estados ocultos de las palabras como baseline.
4. Ajustar BERTweet para la misma tarea y con las mismas observaciones.
5. Evaluar y comparar los modelos con una partición temporal y métricas apropiadas para clasificación.

### Alcance y exclusiones

**Lo que se lograra:** tweets en inglés, datos de acciones de StockNet, clasificación binaria, una LSTM con atención, BERTweet, validación temporal, métricas y análisis de errores.

**Lo que no se planea para esta etapa:** predicción del precio exacto, recomendaciones de inversión, simulación de trading, análisis causal, incorporación de noticias externas, indicadores técnicos como características de entrada, modelos de forecasting numérico y comparación de múltiples arquitecturas Transformer.

## Dataset

- Repositorio oficial: https://github.com/yumoxu/stocknet-dataset
- Artículo científico: Xu, Y. y Cohen, S. B. (2018), Stock Movement Prediction from Tweets and Historical Prices, ACL. https://aclanthology.org/P18-1183/

---

| Directorio | Contenido | Uso en el proyecto |
|---|---|---|
| `tweet/preprocessed` | JSON con `text`, `user_id_str` y `created_at` | Entrada textual principal |
| `tweet/raw` | Registros originales de Twitter | Consultar solo cuando sea necesario |
| `price/raw` | CSV con fecha, Open, High, Low, Close, Adj Close y Volume | Construcción de etiquetas |
| `price/preprocessed` | TXT con movimiento porcentual y precios normalizados | Consulta auxiliar; no será la fuente principal de etiquetas |

---

## Definición de la tarea y creación de etiquetas

### Unidad de análisis

La unidad de predicción será una combinación acción–fecha de entrada, identificada por:

- ticker: símbolo bursátil
- input_date: fecha en la que se publicaron los tweets y para la que existe un precio de cierre
- target_date: siguiente fecha disponible en el archivo de precios para el mismo ticker
- group_id: identificador único formado por ticker e input_date
- tweets: hasta cinco publicaciones del ticker correspondientes a input_date
- input_adj_close: precio ajustado de cierre en input_date
- target_adj_close: precio ajustado de cierre en target_date
- target_return: rendimiento entre ambos cierres
- label: clase binaria del movimiento.

La etiqueta pertenece al grupo acción–fecha, no a cada tweet de forma independiente. Cada grupo producirá una única predicción

---

## Estructura recomendada del proyecto

```text
stocknet-text-mining/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── experiment.yaml
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_labeled_dataset.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_model_dataset_preparation.ipynb
│   ├── 05_lstm_attention.ipynb
│   ├── 06_bertweet_finetuning.ipynb
│   └── 07_evaluation.ipynb
├── src/
│   ├── load_data.py
│   ├── build_labels.py
│   ├── align_tweets.py
│   ├── lstm_attention.py
│   ├── bertweet_model.py
│   └── evaluate.py
├── reports/
│   ├── figures/
│   └── tables/
└── data/                  # local; no subir al repositorio
```

Para ahorrar tiempo, el desarrollo inicial puede hacerse en notebooks. Las funciones se moverán a `src/` cuando el pipeline esté estable.

## Riesgos y limitaciones

1. **Antigüedad del corpus:** StockNet contiene datos de 2014–2016; los resultados no describen necesariamente el mercado actual.
2. **Ruido textual:** algunos tweets pueden no contener información financiera relevante.
3. **Mercado multifactorial:** los movimientos bursátiles dependen de numerosos factores que no están representados por los tweets.
4. **Filtrado de la zona neutral:** las etiquetas excluyen movimientos pequeños; por tanto, el resultado no representa todos los días de mercado.
5. **Desigualdad en cantidad de tweets:** los grupos pueden contener cantidades distintas de publicaciones. Se limitarán a cinco tweets por ticker–fecha (si hay menos, se usarán los disponibles) y se reportará cuántos grupos se excluyen por falta de texto.
6. **Atención no equivale a causalidad:** los pesos de atención indican cómo se construyó una representación dentro del modelo, pero no demuestran que una palabra haya causado el movimiento bursátil ni constituyen una explicación completa.
7. **Preentrenamiento de BERTweet:** el corpus de preentrenamiento se solapa temporalmente con StockNet. No se puede descartar la presencia de textos idénticos o similares, aunque esto no implica por sí solo que el modelo haya visto las etiquetas bursátiles del proyecto.
8. **Generalización:** el rendimiento se evalúa en un periodo histórico y en las acciones seleccionadas; no garantiza resultados en otros periodos, mercados o activos.
9. **Condiciones de uso:** se citarán el repositorio y el artículo de StockNet y se revisarán los términos aplicables al contenido derivado de Twitter y Yahoo Finance antes de redistribuir cualquier dato.