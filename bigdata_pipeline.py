from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("BiasAudit") \
    .getOrCreate()

df = spark.read.csv(
    "data/synthetic_data.csv",
    header=True,
    inferSchema=True
)

df.show(5)