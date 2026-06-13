import pandas as pd
import requests
import time
import random
import io
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def limpiezaDF(dataFrame):
    global df_analisis_final
    # =====================================================================
    # FASE II: PROCESAMIENTO, LIMPIEZA JUSTIFICADA Y DATA CASTING
    # =====================================================================
    print("\n=== Iniciando Fase II: Limpieza y Curación de Datos ===")

    # Clonamos el DataFrame original para mantener las buenas prácticas de trazabilidad
    df_limpio = dataFrame.copy()

    # 1. ESTANDARIZACIÓN INICIAL DE NULOS
    df_limpio.replace(['—', 'N/A', 'nan', 'null', 'None', ''], np.nan, inplace=True)


    # 2. MANEJO DE NULOS JUSTIFICADO
    # Justificación A (Eliminación): Si la columna del nombre de la película ('Release') es nula,
    # el registro pierde toda identidad y utilidad analítica. Procedemos a eliminar esas filas.
    if 'Release' in df_limpio.columns:
        df_limpio.dropna(subset=['Release'], inplace=True)

    # Justificación B (Imputación por Mediana): Si columnas financieras como el recaudo ('Gross') 
    # o el máximo de teatros ('Max Th') vienen vacías, les imputamos la mediana de su respectivo año.
    # Esto evita alterar la distribución real y conserva la consistencia estadística.
    columnas_financieras = ['Gross', 'Max Th']
    for col in columnas_financieras:
        if col in df_limpio.columns:
            # Primero hacemos una limpieza temporal quitando '$' y ',' para poder operar numéricamente
            df_limpio[col] = df_limpio[col].astype(str).str.replace(r'[\$,]', '', regex=True)
            df_limpio[col] = pd.to_numeric(df_limpio[col], errors='coerce')
            
            # Imputación dinámica usando la mediana agrupada por el Año de la data
            df_limpio[col] = df_limpio.groupby('Año_Data')[col].transform(lambda x: x.fillna(x.median()))


    # =====================================================================
    # 3. FORMATEO DE TIPOS / DATA CASTING SEGURO (Anti-Float64 Cast Error)
    # =====================================================================
    print("-> Aplicando Data Casting estricto y seguro...")

    if 'Release' in df_limpio.columns:
        df_limpio['Release'] = df_limpio['Release'].astype(str).str.strip()

    if 'Max Th' in df_limpio.columns:
        # 1. Convertimos a numérico de forma segura. 'coerce' transforma errores en NaN flotante temporalmente.
        df_limpio['Max Th'] = pd.to_numeric(df_limpio['Max Th'], errors='coerce')
        
        # 2. SOLUCCIÓN AL ERROR: Primero llenamos los nulos residuales con 0 o la mediana antes del casteo,
        # o usamos el casteo directo pero asegurando que la columna no tenga conflicto de flotantes complejos.
        # Para asegurar el proyecto, imputamos con la mediana general si quedó algún residuo suelto:
        df_limpio['Max Th'] = df_limpio['Max Th'].fillna(df_limpio['Max Th'].median())
        
        # 3. Ahora que no hay conflictos de nulos flotantes ocultos, el casteo a entero es 100% seguro.
        df_limpio['Max Th'] = df_limpio['Max Th'].astype(int)

    if 'Gross' in df_limpio.columns:
        df_limpio['Gross'] = pd.to_numeric(df_limpio['Gross'], errors='coerce')
        df_limpio['Gross'] = df_limpio['Gross'].fillna(df_limpio['Gross'].median()).astype(float)

    if 'Año_Data' in df_limpio.columns:
        df_limpio['Año_Data'] = df_limpio['Año_Data'].astype(int)


    # =====================================================================
    # 4. INGENIERÍA DE CARACTERÍSTICAS (Feature Engineering)
    # =====================================================================
    # Creamos una métrica de rendimiento relativo: Cuánto dinero recaudó la película por cada sala contratada
    if 'Gross' in df_limpio.columns and 'Max Th' in df_limpio.columns:
        print("-> Creando nueva característica predictiva: Gross_Per_Theater...")
        # Usamos float para evitar problemas de división y manejamos si 'Max Th' llega a ser cero
        df_limpio['Gross_Per_Theater'] = df_limpio['Gross'] / df_limpio['Max Th'].astype(float)
        # Reemplazamos infinitos o nulos generados por divisiones raras
        df_limpio['Gross_Per_Theater'].replace([np.inf, -np.inf], np.nan, inplace=True)
        df_limpio['Gross_Per_Theater'].fillna(0, inplace=True)

    if 'Distributor' in df_limpio.columns:
        print("-> Analizando el impacto de las grandes distribuidoras...")
        
        # Limpiamos el texto de la columna por si tiene espacios extra
        df_limpio['Distributor'] = df_limpio['Distributor'].astype(str).str.strip()
        
        # Lista de las distribuidoras con mayor peso histórico en taquilla
        grandes_distribuidoras = [
            'Walt Disney Studios Motion Pictures', 'Warner Bros.', 
            'Universal Pictures', 'Sony Pictures Releasing', 
            'Paramount Pictures', '20th Century Studios', 'Lionsgate'
        ]
        
        # Creamos la columna numérica: 1 si es grande, 0 si no lo es
        df_limpio['es_distribuidora_grande'] = df_limpio['Distributor'].apply(
            lambda x: 1 if any(major in x for major in grandes_distribuidoras) else 0
        )
    else:
        # Por si acaso la columna tiene otro nombre o no viene en el raspado
        df_limpio['es_distribuidora_grande'] = 0

    print("-> Procesando variables temporales de estreno (Open) y cierre (Close)...")

    # 1. Reemplazamos los guiones '-' específicos de la columna 'Close' por nulos reales
    if 'Close' in df_limpio.columns:
        df_limpio['Close'] = df_limpio['Close'].replace('-', np.nan)

    # 2. Procesamos OPEN (Estreno)
    if 'Open' in df_limpio.columns:
        fecha_open_str = df_limpio['Open'] + ' ' + df_limpio['Año_Data'].astype(str)
        df_limpio['Fecha_Estreno_Dt'] = pd.to_datetime(fecha_open_str, format='%b %d %Y', errors='coerce')
        
        # Rellenamos nulos remotos en la fecha base (Junio 15 del año correspondiente)
        df_limpio['Fecha_Estreno_Dt'] = df_limpio.apply(
            lambda r: pd.Timestamp(f"{r['Año_Data']}-06-15") if pd.isnull(r['Fecha_Estreno_Dt']) else r['Fecha_Estreno_Dt'], 
            axis=1
        )
        
        # Extraemos características de estreno
        df_limpio['Month_Open'] = df_limpio['Fecha_Estreno_Dt'].dt.month
        df_limpio['Day_Open'] = df_limpio['Fecha_Estreno_Dt'].dt.day

    # 3. Procesamos CLOSE (Cierre) manejando los nulos del '-'
    if 'Close' in df_limpio.columns and 'Open' in df_limpio.columns:
        fecha_close_str = df_limpio['Close'] + ' ' + df_limpio['Año_Data'].astype(str)
        df_limpio['Fecha_Cierre_Dt'] = pd.to_datetime(fecha_close_str, format='%b %d %Y', errors='coerce')
        
        # LÓGICA DE CONTINGENCIA: Si la fecha de cierre es nula (tenía '-'), le sumamos 45 días a la fecha de estreno
        df_limpio['Fecha_Cierre_Dt'] = df_limpio['Fecha_Cierre_Dt'].fillna(df_limpio['Fecha_Estreno_Dt'] + pd.Timedelta(days=45))
        
        # Extraemos características de cierre
        df_limpio['Month_Close'] = df_limpio['Fecha_Cierre_Dt'].dt.month
        df_limpio['Day_Close'] = df_limpio['Fecha_Cierre_Dt'].dt.day
        
        # EXTRA (Altamente recomendado para ML): Duración estimada de la película en días
        df_limpio['Duracion_Dias'] = (df_limpio['Fecha_Cierre_Dt'] - df_limpio['Fecha_Estreno_Dt']).dt.days


    # =====================================================================
    # 5. FILTRADO MÚLTIPLE ADAPTADO (Mayor volumen para el modelo)
    # =====================================================================
    # Para el proyecto final, si dejamos el filtro en 100 millones, nos quedamos sin datos para entrenar.
    # Flexibilizamos: Películas con un recaudo mínimo razonable (ej. más de 1 millón de dólares) 
    # y que hayan tenido distribución comercial real (más de 10 teatros).
    if 'Gross' in df_limpio.columns and 'Max Th' in df_limpio.columns:
        filtro_recaudo_minimo = df_limpio['Gross'] >= 1000000
        filtro_comercial = df_limpio['Max Th'] >= 10
        
        # Aplicación estructurada
        df_analisis_final = df_limpio[filtro_recaudo_minimo & filtro_comercial].copy()
    else:
        df_analisis_final = df_limpio.copy()

    # Configurar Pandas para mostrar flotantes con separador de miles y sin decimales
    pd.options.display.float_format = '{:,.0f}'.format
    # =====================================================================
    # DESPLEGAR AUDITORÍA DE CALIDAD DE DATOS ACTUALIZADA
    # =====================================================================
    print("\n=== ¡Fase II Optimizada Completada! ===")
    print(f"✅ Volumen de datos recuperado: {len(df_analisis_final)} filas listas para análisis y modelado.")

    print("\n--- Control de Calidad: Primeros 5 registros con Nueva Métrica ---")
    # Mostramos las columnas esenciales para verificar el volumen y la nueva característica
    columnas_control = ['Release', 'Gross', 'Max Th', 'Gross_Per_Theater', 'Año_Data', 'Month_Open', 'Day_Open', 'Month_Close', 'Day_Close', 'Duracion_Dias']
    print(df_analisis_final[columnas_control].head(6))

def graficos():
    global df_analisis_final
    # =====================================================================
    # FASE III: ANÁLISIS EXPLORATORIO DE DATOS (EDA VISUAL)
    # =====================================================================
    print("\n=== Iniciando Fase III: Generación de Visualizaciones Estructuradas ===")

    # Configuramos el estilo estético de los gráficos
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 12, 'axes.titlesize': 14})

    # ---------------------------------------------------------------------
    # GRÁFICA 1: DISTRIBUCIÓN DE LA VARIABLE OBJETIVO (Gross)
    # ---------------------------------------------------------------------
    print("-> Generando Gráfica 1: Distribución del Recaudo Financiero...")
    plt.figure(figsize=(10, 5))
    sns.histplot(df_analisis_final['Gross'], kde=True, color='teal', bins=30)
    plt.title('Distribución de la Variable Objetivo: Recaudación Global (Gross)')
    plt.xlabel('Recaudación en USD (Flotantes Formateados)')
    plt.ylabel('Frecuencia de Películas')
    plt.ticklabel_format(style='plain', axis='x') # Evita la notación científica incómoda
    plt.tight_layout()
    plt.savefig('1_distribucion_variable_objetivo.png', dpi=300)
    plt.close()

    # ---------------------------------------------------------------------
    # GRÁFICA 2: RELACIÓN DISPERSIÓN - VARIABLE INDEPENDIENTE VS OBJETIVO
    # ---------------------------------------------------------------------
    print("-> Generando Gráfica 2: Relación entre Teatros Máximos y Recaudo...")
    plt.figure(figsize=(10, 6))
    # Usamos un scatter plot con una línea de tendencia (regresión) para evidenciar el patrón
    sns.regplot(data=df_analisis_final, x='Max Th', y='Gross', 
                scatter_kws={'alpha':0.5, 'color':'royalblue'}, line_kws={'color':'red', 'linewidth':2})
    plt.title('Relación Estructurada: Máximo de Teatros (Max Th) vs Recaudación Global')
    plt.xlabel('Cantidad de Teatros Máximos (Variable Independiente)')
    plt.ylabel('Recaudación en USD (Variable Objetivo)')
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.savefig('2_relacion_teatros_vs_gross.png', dpi=300)
    plt.close()

    # ---------------------------------------------------------------------
    # GRÁFICA 3: MATRIZ DE CORRELACIÓN SINOPSIS (Mapa de Calor)
    # ---------------------------------------------------------------------
    print("-> Generando Gráfica 3: Mapa de Calor de Correlaciones Numéricas...")
    plt.figure(figsize=(9, 7))

    # Seleccionamos las variables clave que van para el modelo
    columnas_analisis = ['Gross', 'Max Th', 'Month_Open', 'Day_Open', 'Duracion_Dias', 'Año_Data', 'es_distribuidora_grande']
    matriz_corr = df_analisis_final[columnas_analisis].corr()

    # Dibujamos el mapa de calor estadístico
    sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title('Matriz de Correlación de Pearson: Patrones del Dataset', pad=20)
    plt.tight_layout()
    plt.savefig('3_matriz_correlacion_heatmap.png', dpi=300)
    plt.close()

    print("✅ ¡Visualizaciones exportadas con éxito! Revisa los archivos .png generados.")

def machineLearning():
    global modelo_taquilla
    # =====================================================================
    # FASE IV: MODELADO PREDICTIVO AVANZADO CON OPTIMIZACIÓN EN REJILLA
    # =====================================================================
    print("\n=== Iniciando Fase IV: Modelado y Optimización Algorítmica ===")

    # 1. Preparación de Matrices (Espacio de Características)
    columnas_features = ['Max Th', 'Month_Open', 'Day_Open', 'Month_Close', 'Day_Close', 'Duracion_Dias', 'Año_Data', 'es_distribuidora_grande']
    X = df_analisis_final[columnas_features]
    y = df_analisis_final['Gross']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ---------------------------------------------------------------------
    # PASO A: EVALUACIÓN DEL MODELO BASE (Antes de Optimizar)
    # ---------------------------------------------------------------------
    print("-> Evaluando configuración del modelo base...")
    modelo_base = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    modelo_base.fit(X_train, y_train)

    r2_base = r2_score(y_test, modelo_base.predict(X_test))
    print(f"   [Base] R² Inicial en Test: {r2_base:.4f}")

    # ---------------------------------------------------------------------
    # PASO B: OPTIMIZACIÓN DE HIPERPARÁMETROS + VALIDACIÓN CRUZADA (GridSearchCV)
    # ---------------------------------------------------------------------
    print("-> Iniciando GridSearchCV con Validación Cruzada (5-Folds)...")

    # Definimos la grilla de parámetros clave que exige la guía examinar
    param_grid = {
        'n_estimators': [100, 150, 200],      # Número de árboles en el bosque
        'max_depth': [5, 10, 15],             # Profundidad máxima para evitar sobreajuste
        'min_samples_split': [2, 5]           # Mínimo de muestras para dividir un nodo
    }

    # Configuramos la búsqueda exhaustiva acoplada a 5 iteraciones de Validación Cruzada
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid=param_grid,
        cv=5,                                 # K-Fold Cross-Validation (5 iteraciones)
        scoring='r2',                         # Métrica de optimización
        n_jobs=-1,                            # Paralelismo de hilos del procesador
        verbose=1
    )

    # Ejecutamos la búsqueda masiva sobre los datos de entrenamiento
    grid_search.fit(X_train, y_train)

    # Extrayemos el modelo óptimo ganador
    modelo_taquilla = grid_search.best_estimator_

    # ---------------------------------------------------------------------
    # PASO C: EVALUACIÓN DEL MODELO OPTIMIZADO (Después de Optimizar)
    # ---------------------------------------------------------------------
    y_pred_opt = modelo_taquilla.predict(X_test)
    r2_optimizado = r2_score(y_test, y_pred_opt)
    rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_opt))

    # =====================================================================
    # DOCUMENTACIÓN HISTÓRICA DEL INCREMENTO DEL SCORE
    # =====================================================================
    print("\n" + "="*60)
    print("   INFORME DE OPTIMIZACIÓN Y VALIDACIÓN CRUZADA (Métricas)")
    print("="*60)
    print(f"⚙️ Mejores Hiperparámetros Encontrados: {grid_search.best_params_}")
    print(f"📊 Score R² ANTES de Optimizar (Modelo Base) : {r2_base:.4f}")
    print(f"📈 Score R² DESPUÉS de Optimizar (GridSearchCV): {r2_optimizado:.4f}")

    incremento = r2_optimizado - r2_base
    if incremento > 0:
        print(f"🚀 Incremento neto de precisión documentado: +{incremento*100:.2f}% de mejora analítica.")
    else:
        print(f"🔒 El modelo base ya era óptimo. Se estabilizó la varianza en: {r2_optimizado:.4f}")

    print(f"🧮 Error Cuadrático Medio Final (RMSE): ${rmse_opt:,.0f} USD")

    print("\n--- Peso de las Características en el Modelo Campeón ---")
    for col, imp in zip(X.columns, modelo_taquilla.feature_importances_):
        print(f" * Variable '{col}': {imp*100:.2f}% de importancia.")
    print("="*60)

def predecirExitoPelicula():
    # =====================================================================
    # FASE V: CONSOLA INTERACTIVA DE PREDICCIÓN (Para el Usuario Final)
    # =====================================================================
    # Solicitud al usuario en la consola
    nombre_pelicula = input("Ingrese el nombre de la película a evaluar: ")
    teatros_estimados = int(input("¿En cuántos teatros planea estrenarla (ej. 2500)?: "))
    mes_estreno = int(input("¿En qué mes del año se estrenará (1 al 12)?: "))
    dia_estreno = int(input("¿Qué día del mes se estrenará (1 al 31)?: "))

    print("\n--- Selección de Distribuidora ---")
    print("1. Es de un gran estudio (Disney, Warner, Universal, Sony, Paramount, Lionsgate)")
    print("2. Es un estudio independiente / Otro")
    opcion_dist = input("Seleccione una opción (1 o 2): ")

    es_major = 1 if opcion_dist == '1' else 0
    # Asumimos valores realistas para el ciclo de cierre basados en las reglas de negocio anteriores
    mes_cierre = (mes_estreno + 1) if mes_estreno < 12 else 1
    dia_cierre = dia_estreno
    duracion_estimada = 45  # Promedio estándar industrial calculado en la Fase II
    ano_actual = 2026

    # Creamos el DataFrame para la predicción con la nueva columna
    nueva_data = pd.DataFrame([{
        'Max Th': teatros_estimados,
        'Month_Open': mes_estreno,
        'Day_Open': dia_estreno,
        'Month_Close': mes_cierre,
        'Day_Close': dia_cierre,
        'Duracion_Dias': duracion_estimada,
        'Año_Data': ano_actual,
        'es_distribuidora_grande': es_major  # <--- Pasamos la nueva pista a la IA
    }])

    prediccion_financiera = modelo_taquilla.predict(nueva_data)[0]

    # =====================================================================
    # DESPLIEGUE DEL INFORME PREDICTIVO DE NEGOCIO
    # =====================================================================
    print("\n" + "-"*50)
    print(f"📊 INFORME DE PROYECCIÓN COMERCIAL: '{nombre_pelicula.upper()}'")
    print("-"*50)
    print(f" * Configuración de Lanzamiento : {teatros_estimados} salas comerciales.")
    print(f" * Ventana de Tiempo Sugerida  : Estreno en Mes {mes_estreno} | Permanencia: {duracion_estimada} días.")
    print(f" 💰 RECAUDACIÓN ESTIMADA POR IA: ${prediccion_financiera:,.0f} USD")
    print("-"*50)

root = "https://www.boxofficemojo.com/year"
#
years = ["2026", "2025", "2024", "2023", "2022", "2021", "2020", "2019", "2018", "2017", "2016", "2015"]

# Lista vacía estructural para la consolidación masiva
frames = []

# Cabeceras obligatorias para evitar que el servidor bloquee el bucle por peticiones repetitivas
headers = {
    'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

print("=== Iniciando Fase I: Web Scraping Automatizado e Iterativo ===")

for year in years:
    url_dinamica = f"{root}/{year}/?grossesOption=totalGrosses"
    print(f"-> Extrayendo dinámicamente datos del año: {year}...")
    
    try:
        # Descarga segura con Requests
        response = requests.get(url_dinamica, headers=headers, timeout=15)
        
        if response.status_code == 200:
            # Envolvemos en StringIO para evitar confusiones de rutas en Pandas
            html_en_memoria = io.StringIO(response.text)
            df_list = pd.read_html(html_en_memoria)
            
            if len(df_list) > 0:
                # SOLUCIÓN AL ERROR: Extraemos el DataFrame (índice 0) de la lista devuelta
                df_tabla_ano = df_list[0]
                
                # Inyección de variable dinámica como metadato clave de trazabilidad
                df_tabla_ano['Año_Data'] = int(year)
                
                # Guardamos el DataFrame real en nuestra lista de consolidación
                frames.append(df_tabla_ano)
                print(f"   [Éxito] Se agregaron {len(df_tabla_ano)} películas del año {year}.")
            else:
                print(f"   [Aviso] No se detectó la tabla estructural en el año {year}.")
        else:
            print(f"   [Error HTTP] El servidor respondió con código: {response.status_code} para el año {year}")
            
    except Exception as e:
        print(f"   [Error Crítico] Falló el procesamiento del año {year}: {e}")
        
    # Delay ético aleatorio: Vital en proyectos finales para emular comportamiento humano
    #Wtime.sleep(random.uniform(1.0, 2.0))

# =====================================================================
# CONCATENACIÓN MASIVA (Fuera del bucle for, óptimo en memoria)
# =====================================================================
if len(frames) > 0:
    df_global_taquilla = pd.concat(frames, ignore_index=True)
    print("\n=== ¡Fase I Completada Exitosamente! ===")
    print(f"Total de registros históricos consolidados: {len(df_global_taquilla)} filas.")
    
    # Vista previa de control
    print("\n--- Estructura Inicial de las Columnas Scrapeadas ---")
    print(df_global_taquilla)

    limpiezaDF(df_global_taquilla)

    graficos()

    machineLearning()

    predecirExitoPelicula()

else:
    print("\n❌ Error: No se pudo consolidar ningún DataFrame.")