import pandas as pd

def load_data():
    df_2024 = pd.read_csv("data/raw/day-ahead-auktion-de-lu-2024.csv", header=1)
    df_2025 = pd.read_csv("data/raw/day-ahead-auktion-de-lu-2025.csv", header=1)

    df_2024_2025 = pd.concat([df_2024, df_2025], ignore_index=True)

    df_2024_2025.columns = ["date", "price"]


    return df_2024_2025