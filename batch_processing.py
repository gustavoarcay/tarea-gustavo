"""
PROCESAMIENTO EN BATCH con PySpark (DataFrames + RDDs)
Dataset: Diabetes Prediction Dataset (Kaggle - iammustafatz)
Columnas esperadas:
  gender, age, hypertension, heart_disease, smoking_history,
  bmi, HbA1c_level, blood_glucose_level, diabetes

Uso:
  spark-submit batch_processing.py
  spark-submit batch_processing.py --input data/diabetes_prediction_dataset.csv --output output
"""
import argparse
import os
import sys

from pyspark.sql import SparkSession
import pyspark.sql.functions as F

# Intentar importar config (si se ejecuta desde la carpeta del proyecto)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import config
    DEFAULT_CSV = config.CSV_PATH
except Exception:
    DEFAULT_CSV = "data/diabetes_prediction_dataset.csv"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=DEFAULT_CSV, help="Ruta al CSV")
    p.add_argument("--output", default="output", help="Carpeta de salida (png + parquet)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    spark = (SparkSession.builder
             .appName("DiabetesBatchEDA")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print(f"\n=== 1. CARGA DESDE FUENTE ORIGINAL: {args.input} ===")
    # Si el CSV completo no existe, usar la muestra para que el programa no falle
    if not os.path.exists(args.input):
        fallback = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "muestra.csv")
        print(f"ADVERTENCIA: no se encontró {args.input}. Usando muestra: {fallback}")
        args.input = fallback

    df = (spark.read
          .option("header", True)
          .option("inferSchema", True)
          .csv(args.input))

    print("Esquema original:")
    df.printSchema()
    total_ini = df.count()
    print(f"Filas iniciales: {total_ini}")
    print("Muestra:")
    df.show(5, truncate=False)

    # ---------- 2. LIMPIEZA ----------
    print("\n=== 2. LIMPIEZA ===")
    # Normalizar nombres (por si vienen con espacios)
    for c in df.columns:
        df = df.withColumnRenamed(c, c.strip())

    # Tipos esperados
    # gender: string, smoking_history: string, resto numéricos + diabetes etiqueta
    print("Nulos por columna (antes de limpiar):")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()

    # a) Eliminar duplicados
    n_antes = df.count()
    df = df.dropDuplicates()
    print(f"Duplicados eliminados: {n_antes - df.count()}")

    # b) Normalizar texto
    if "gender" in df.columns:
        df = df.withColumn("gender", F.trim(F.col("gender")))
    if "smoking_history" in df.columns:
        df = df.withColumn("smoking_history", F.lower(F.trim(F.col("smoking_history"))))
        # Unificar valores típicos: never, former, current, ever, no info, not current
        df = df.withColumn("smoking_history",
                           F.when(F.col("smoking_history").isin("no info", "no_info", "unknown", ""), "no info")
                           .otherwise(F.col("smoking_history")))

    # c) Filtros de rango válidos
    df = df.filter((F.col("age") >= 0) & (F.col("age") <= 120))
    df = df.filter((F.col("bmi") > 10) & (F.col("bmi") < 100))
    df = df.filter(F.col("blood_glucose_level").isNotNull() & (F.col("blood_glucose_level") > 0))

    # d) Imputar nulos numéricos con la mediana aproximada
    for col in ["bmi", "HbA1c_level", "blood_glucose_level", "age"]:
        if col in df.columns and df.filter(F.col(col).isNull()).count() > 0:
            mediana = df.approxQuantile(col, [0.5], 0.01)[0]
            print(f"Imputando nulos de {col} con mediana={mediana}")
            df = df.na.fill({col: mediana})
    if "smoking_history" in df.columns:
        df = df.na.fill({"smoking_history": "no info"})
    if "gender" in df.columns:
        df = df.na.fill({"gender": "Other"})

    print("Nulos por columna (después de limpiar):")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()
    print(f"Filas después de limpieza: {df.count()}")

    # ---------- 3. TRANSFORMACIÓN ----------
    print("\n=== 3. TRANSFORMACIÓN ===")
    df = df.withColumn("age_group",
                       F.when(F.col("age") < 30, "joven (<30)")
                       .when(F.col("age") < 50, "adulto (30-49)")
                       .when(F.col("age") < 65, "adulto mayor (50-64)")
                       .otherwise("tercera edad (65+)"))
    df = df.withColumn("bmi_category",
                       F.when(F.col("bmi") < 18.5, "bajo peso")
                       .when(F.col("bmi") < 25, "normal")
                       .when(F.col("bmi") < 30, "sobrepeso")
                       .otherwise("obesidad"))
    df = df.withColumn("glucose_category",
                       F.when(F.col("blood_glucose_level") < 100, "normal (<100)")
                       .when(F.col("blood_glucose_level") < 126, "prediabetes (100-125)")
                       .otherwise("diabetes (>=126)"))
    df = df.withColumn("riesgo_hba1c",
                       F.when(F.col("HbA1c_level") < 5.7, "normal")
                       .when(F.col("HbA1c_level") < 6.5, "prediabetes")
                       .otherwise("diabetes"))

    df.show(5)

    # ---------- 4. EDA con DataFrames ----------
    print("\n=== 4. ANÁLISIS EXPLORATORIO (DataFrames) ===")
    print("--- Descriptivos numéricos ---")
    df.describe(["age", "bmi", "HbA1c_level", "blood_glucose_level"]).show()

    print("--- Prevalencia de diabetes (0=no, 1=sí) ---")
    prev = df.groupBy("diabetes").count().orderBy("diabetes")
    prev.show()
    prev_pd = prev.toPandas()
    total = prev_pd["count"].sum()
    prev_pd["porcentaje"] = (prev_pd["count"] / total * 100).round(2)
    print(prev_pd.to_string(index=False))

    print("--- Diabetes por género ---")
    df.groupBy("gender", "diabetes").count().orderBy("gender", "diabetes").show()

    print("--- Diabetes por grupo de edad ---")
    df.groupBy("age_group", "diabetes").count().orderBy("age_group", "diabetes").show()

    print("--- Diabetes por tabaquismo ---")
    df.groupBy("smoking_history", "diabetes").count().orderBy("smoking_history").show()

    print("--- Promedios según diabetes ---")
    df.groupBy("diabetes").agg(
        F.avg("age").alias("edad_prom"),
        F.avg("bmi").alias("bmi_prom"),
        F.avg("HbA1c_level").alias("hba1c_prom"),
        F.avg("blood_glucose_level").alias("glucosa_prom"),
        F.avg("hypertension").alias("tasa_hiper"),
        F.avg("heart_disease").alias("tasa_cardio"),
    ).show()

    print("--- Correlaciones con diabetes ---")
    for col in ["age", "bmi", "HbA1c_level", "blood_glucose_level", "hypertension", "heart_disease"]:
        try:
            print(f"corr({col}, diabetes) = {df.stat.corr(col, 'diabetes'):.4f}")
        except Exception as e:
            print(f"No se pudo calcular corr({col}): {e}")

    # ---------- 5. EDA con RDDs (requisito: usar RDDs) ----------
    print("\n=== 5. ANÁLISIS CON RDDs ===")
    # Ejemplo 1: conteo por smoking_history con RDD
    rdd = df.select("smoking_history", "diabetes").rdd
    conteo_fumador = (rdd.map(lambda r: (str(r[0]), 1))
                      .reduceByKey(lambda a, b: a + b)
                      .collect())
    print("Conteo por smoking_history (RDD):", sorted(conteo_fumador))

    # Ejemplo 2: glucosa promedio por clase diabetes con RDD
    rdd2 = df.select("diabetes", "blood_glucose_level").rdd
    prom_gluc = (rdd2.map(lambda r: (int(r[0]), (float(r[1]), 1)))
                 .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
                 .mapValues(lambda s_c: round(s_c[0] / s_c[1], 2))
                 .collect())
    print("Glucosa promedio por diabetes (RDD):", sorted(prom_gluc))

    # Ejemplo 3: tasa de diabetes por género con RDD
    rdd3 = df.select("gender", "diabetes").rdd
    tasa_genero = (rdd3.map(lambda r: (str(r[0]), (int(r[1]), 1)))
                   .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
                   .mapValues(lambda s_c: round(s_c[0] / s_c[1], 4))
                   .collect())
    print("Tasa de diabetes por género (RDD):", sorted(tasa_genero))

    # Guardar dataset limpio para el productor de Kafka
    clean_path = os.path.join(args.output, "diabetes_limpio.parquet")
    df.write.mode("overwrite").parquet(clean_path)
    print(f"\nDataset limpio guardado en: {clean_path} (lo usa el productor de Kafka)")

    # ---------- 6. VISUALIZACIÓN BATCH ----------
    print("\n=== 6. VISUALIZACIÓN BATCH ===")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set(style="whitegrid")

        pdf = df.select("gender", "age", "hypertension", "heart_disease",
                        "smoking_history", "bmi", "HbA1c_level",
                        "blood_glucose_level", "diabetes",
                        "age_group", "bmi_category", "glucose_category").toPandas()

        # 1) Distribución de diabetes
        plt.figure(figsize=(6, 4))
        ax = sns.countplot(data=pdf, x="diabetes")
        plt.title("Distribución de diabetes (0=no, 1=sí)")
        plt.xlabel("diabetes"); plt.ylabel("conteo")
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                        ha="center", va="bottom")
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "01_distribucion_diabetes.png")); plt.close()

        # 2) Glucosa por diabetes
        plt.figure(figsize=(7, 4))
        sns.boxplot(data=pdf, x="diabetes", y="blood_glucose_level")
        plt.title("Glucosa en sangre según diabetes")
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "02_glucosa_por_diabetes.png")); plt.close()

        # 3) Tasa de diabetes por grupo de edad
        plt.figure(figsize=(8, 4))
        tasa_edad = pdf.groupby("age_group")["diabetes"].mean().reindex(
            ["joven (<30)", "adulto (30-49)", "adulto mayor (50-64)", "tercera edad (65+)"])
        tasa_edad.plot(kind="bar")
        plt.title("Tasa de diabetes por grupo de edad")
        plt.ylabel("proporción con diabetes"); plt.xticks(rotation=15)
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "03_tasa_por_edad.png")); plt.close()

        # 4) Tasa por tabaquismo
        plt.figure(figsize=(8, 4))
        tasa_fum = pdf.groupby("smoking_history")["diabetes"].mean().sort_values()
        tasa_fum.plot(kind="barh")
        plt.title("Tasa de diabetes por historial de tabaquismo")
        plt.xlabel("proporción con diabetes")
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "04_tasa_por_tabaquismo.png")); plt.close()

        # 5) Histograma HbA1c
        plt.figure(figsize=(7, 4))
        sns.histplot(data=pdf, x="HbA1c_level", hue="diabetes", kde=True, bins=30)
        plt.title("Distribución de HbA1c por diabetes")
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "05_hba1c_hist.png")); plt.close()

        # 6) BMI por categoría
        plt.figure(figsize=(8, 4))
        sns.countplot(data=pdf, x="bmi_category",
                      order=["bajo peso", "normal", "sobrepeso", "obesidad"], hue="diabetes")
        plt.title("Categoría de BMI vs diabetes")
        plt.xticks(rotation=10)
        plt.tight_layout(); plt.savefig(os.path.join(args.output, "06_bmi_vs_diabetes.png")); plt.close()

        print(f"Gráficos guardados en carpeta: {args.output}/")
        for f in sorted(os.listdir(args.output)):
            if f.endswith(".png"):
                print(" -", f)
    except Exception as e:
        print(f"No se pudieron generar gráficos: {e}")
        print("Instala: pip install matplotlib seaborn pandas")

    spark.stop()
    print("\n=== FIN BATCH OK ===")


if __name__ == "__main__":
    main()
