import json
import pandas as pd
from sklearn.model_selection import train_test_split
import requests
import time
import numpy as np

def clean_data(obj):
    if isinstance(obj, dict):
        return {k: clean_data(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_data(v) for v in obj]
    elif isinstance(obj, float) and np.isnan(obj):
        return None
    elif hasattr(obj, 'item'): # numpy types
        val = obj.item()
        if isinstance(val, float) and np.isnan(val):
            return None
        return val
    return obj

# 1. Create A/B test
print("Creating A/B test...")
ab_test_data = {
    "title": "Random Forest vs Extra Trees",
    "created_by": "Piotr",
    "parent_mlalgorithm_1": 1,
    "parent_mlalgorithm_2": 2
}
try:
    r = requests.post("http://127.0.0.1:8000/api/v1/abtests", data=ab_test_data)
    ab_test = r.json()
except:
    r = requests.get("http://127.0.0.1:8000/api/v1/abtests")
    ab_test = r.json()

print("A/B test response:", ab_test)
if isinstance(ab_test, list):
    ab_test_id = ab_test[-1]['id']
elif 'id' in ab_test:
    ab_test_id = ab_test['id']
else:
    ab_test_id = 1

# 2. Load dataset
print("Loading data...")
df = pd.read_csv('https://raw.githubusercontent.com/pplonski/datasets-for-start/master/adult/data.csv', skipinitialspace=True)

x_cols = [c for c in df.columns if c != 'income']
X = df[x_cols]
y = df['income']

# 3. Data split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1234)

# 4. Run simulation (100 samples)
print("Running simulation...")
for i in range(100):
    input_data = dict(X_test.iloc[i])
    # Clean data for JSON compliance
    input_data = clean_data(input_data)
    target = y_test.iloc[i]
    
    # Predict
    r = requests.post("http://127.0.0.1:8000/api/v1/income_classifier/predict?status=ab_testing", json=input_data)
    response = r.json()
    
    # Provide feedback
    requests.put("http://127.0.0.1:8000/api/v1/mlrequests/{}".format(response["request_id"]), data={"feedback": target})
    
    if (i+1) % 20 == 0:
        print(f"Processed {i+1} samples...")

# 5. Stop A/B test
print("Stopping A/B test...")
r = requests.post(f"http://127.0.0.1:8000/api/v1/stop_ab_test/{ab_test_id}")
print("A/B test finished summary:", r.json())
