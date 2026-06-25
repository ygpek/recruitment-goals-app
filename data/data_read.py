import pandas as pd
from data_preparation_utils import convert_stats

stats = pd.read_csv("cleaned_full_data.csv", delimiter="|")

stats = convert_stats(stats)

print(stats)
