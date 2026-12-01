
import json
import urllib.request

API = "http://127.0.0.1:8000"

v1 = [1.0] + [0.0] * 127
v2 = [0.0, 1.0] + [0.0] * 126
v3 = [0.9, 0.1] + [0.0] * 126

payload = {
    "items": [
        {"id": "apple", "vector": v1,
         "metadata": {"label": "Apple", "category": "Fruit"}},
        {"id": "banana", "vector": v2,
         "metadata": {"label": "Banana", "category": "Fruit"}},
        {"id": "similar_apple", "vector": v3,
         "metadata": {"label": "Similar Apple", "category": "Fruit"}}
    ]
}

request = urllib.request.Request(
    API + "/vectors",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urllib.request.urlopen(request) as response:
        print("INSERTION SUCCESSFUL")
        print(json.dumps(json.loads(response.read()), indent=2))
except Exception as error:
    print("Insertion failed:", error)

print("\nCOPY THIS INTO THE DASHBOARD SEARCH:")
print(json.dumps(v1))
