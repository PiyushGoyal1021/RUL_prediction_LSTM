"""Update dashboard.html with the new model results from dashboard_data.json"""
import json
import re
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

# Read the dashboard data
with open(os.path.join(script_dir, "dashboard_data.json"), "r") as f:
    data = json.load(f)

# Read the dashboard template
with open(os.path.join(script_dir, "dashboard.html"), "r", encoding="utf-8") as f:
    html = f.read()

# Serialize data to JSON string
data_json = json.dumps(data)

# Replace the const D = {...}; line (which spans a single long line in the original)
new_html = re.sub(r'const D = \{.*?\};', 'const D = ' + data_json + ';', html, flags=re.DOTALL)

with open(os.path.join(script_dir, "dashboard.html"), "w", encoding="utf-8") as f:
    f.write(new_html)

print("Dashboard updated successfully!")
print(f"  FD001 RMSE: {data['metrics']['fd001']['rmse']}")
print(f"  FD002 RMSE: {data['metrics']['fd002']['rmse']}")
print(f"  FD001 MAE:  {data['metrics']['fd001']['mae']}")
print(f"  FD002 MAE:  {data['metrics']['fd002']['mae']}")
