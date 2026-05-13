
import importlib
import csv_handler

importlib.reload(csv_handler)

df_clean_with_features = csv_handler.load_data(
    "../data/processed/df_clean_with_features.csv"
)

df_clean_with_features.head()







