import json

import pandas as pd

from ml.config.settings import DATA_PATH

df = pd.read_csv(DATA_PATH)

sample = df.drop("Class", axis=1).iloc[0]

with open("sample_request.json", "w") as f:
    json.dump(sample.to_dict(), f, indent=4)

print("sample_request.json created.")