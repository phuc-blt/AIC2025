import requests

response = requests.get("http://127.0.0.1:8399/search_rrf?text=red car fast&search_chung=0")
print(response.json())