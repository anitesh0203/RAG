# debug.py
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from ingestion.loader import get_client

client = get_client()
collections = client.list_collections()

print("=== Collections in ChromaDB ===")
for col in collections:
    name = col.name
    count = client.get_collection(name).count()
    print(f"  name  : '{name}'")
    print(f"  chunks: {count}")
    print()