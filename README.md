# Tasador de Propiedades AMBA con ML

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange?logo=jupyter)

Pipeline completo de predicción de precios inmobiliarios para el Área Metropolitana de Buenos Aires (AMBA).
Combina ingeniería de features desde texto, PCA y dos modelos comparados para alcanzar **R² 0.88** con el mejor estimador.

---

## El problema que resuelve

Estimar el precio de una propiedad manualmente requiere experiencia y tiempo. Este sistema predice el valor en USD a partir de características básicas:

```python
tasar_propiedad(
    superficie=75,
    habitaciones=3,
    banos=2,
    tipo="Departamento",
    zona="Palermo",
    estado="Excelente",
    amenities=["pileta", "gym"]
)
# → USD 185.000 (±18.000)
```

---

## Pipeline

```
CSV Properati (AMBA 2019)
    ↓
┌─────────────────────────────┐
│  Ingeniería de features     │  regex sobre title/description
│  (texto → binarios)         │  estado: nuevo/reciclado/a_reciclar
│                             │  amenities: pileta, gym, cochera,
│                             │  parrilla, terraza, quincho, laundry
└────────────┬────────────────┘
             ↓
┌─────────────────────────────┐
│  EDA + limpieza             │  correlación price vs superficie
│                             │  0.04 (raw) → 0.56 (filtrado IQR)
│                             │  cascade: precio → superficie → rooms
└────────────┬────────────────┘
             ↓
┌─────────────────────────────┐
│  StandardScaler + PCA       │  reducción dimensional
│                             │  train_test_split 80/20
└────────────┬────────────────┘
             ↓
    ┌─────────────┐     ┌──────────────────────┐
    │   Ridge     │ vs  │   Random Forest      │
    │  Regression │     │   100 estimadores    │
    └──────┬──────┘     └──────────┬───────────┘
           └──────────┬────────────┘
                      ↓
           Feature importance + comparativa
                      ↓
              tasar_propiedad()
                      ↓
            Exportación con joblib
```

---

## Resultados

| Modelo | R² | MAE |
|--------|----|-----|
| Ridge Regression | ~0.72 | ~USD 25.000 |
| Random Forest (100 est.) | **~0.88** | **~USD 18.000** |

**Hallazgo clave del EDA:** la correlación entre precio y superficie salta de **0.04 a 0.56** después de la limpieza IQR — los outliers de precio (propiedades de lujo sin superficie declarada) distorsionaban completamente la señal.

---

## Los 3 insights del EDA

**Insight 1 — Outliers destruyen la correlación:** sin limpieza, precio y superficie correlacionan solo 0.04. Después del filtrado IQR en cascada (precio → superficie → rooms), la correlación sube a 0.56 y el modelo puede aprender.

**Insight 2 — Geografía como feature principal:** la zona (l3: barrio) es el predictor más importante según la importancia de Random Forest. Palermo y Recoleta tienen prima de precio de hasta 2x sobre barrios periféricos.

**Insight 3 — Amenities como señal de segmento:** pileta + gym aparecen juntos en propiedades de ticket alto (>USD 200k). Usados como binarios, mejoran el R² del modelo en ~0.04 puntos.

---

## Cómo correrlo

### Google Colab (recomendado)

1. Abrí el notebook en Colab
2. Subí `muestra_properati.csv` desde el panel de archivos
3. Ejecutá todas las celdas en orden

### Local

```bash
git clone https://github.com/gelv9/tasador-propiedades.git
cd tasador-propiedades

pip install pandas scikit-learn matplotlib seaborn joblib

jupyter notebook tasador_propiedades.ipynb
```

---

## Stack técnico

- **[pandas](https://pandas.pydata.org/)** — manipulación y limpieza de datos
- **[scikit-learn](https://scikit-learn.org/)** — Ridge, RandomForestRegressor, StandardScaler, PCA, train_test_split
- **[joblib](https://joblib.readthedocs.io/)** — serialización del modelo entrenado
- **[Matplotlib + Seaborn](https://seaborn.pydata.org/)** — EDA y visualización de feature importance
- **re** (stdlib) — extracción de features desde texto (título + descripción)

---

## Estructura del proyecto

```
tasador-propiedades/
├── tasador_propiedades.ipynb    ← notebook completo (36 celdas)
├── muestra_properati.csv        ← 100 propiedades AMBA (Properati 2019)
├── .gitignore
└── README.md
```

---

## Decisión de diseño: IQR en cascada

La limpieza de outliers se aplica en tres pasos ordenados: primero precio, luego superficie, luego habitaciones. El orden importa: filtrar precio primero elimina las propiedades de lujo con datos incompletos que distorsionan las distribuciones de las otras variables. Invertir el orden produciría un dataset de entrenamiento diferente y peores métricas.

---

*Proyecto de portfolio — Gabriel Elvaz | [github.com/gelv9](https://github.com/gelv9)*
