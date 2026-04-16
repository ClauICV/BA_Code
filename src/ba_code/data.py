import pandas as pd

class Data:

    def __init__(self):
        self.df = None

    def load_data(self):
        df_2024 = pd.read_csv("data/raw/day-ahead-auktion-de-lu-2024.csv", skiprows=2)
        df_2025 = pd.read_csv("data/raw/day-ahead-auktion-de-lu-2025.csv", skiprows=2)

        df_2024_2025 = pd.concat([df_2024, df_2025], ignore_index=True)

        df_2024_2025.columns = ["date", "price"]
        df_2024_2025["date"] = pd.to_datetime(df_2024_2025["date"])

        self.df_2024_2025 = df_2024_2025
        return df_2024_2025