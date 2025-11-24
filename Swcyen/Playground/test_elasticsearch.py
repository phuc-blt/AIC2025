from elasticsearch import Elasticsearch

es = Elasticsearch("http://localhost:8765")

es.index(index="docs", document={"content": "lucene is fast"})
es.index(index="docs", document={"content": "hello world"})

results = es.search(index="docs", query={"match": {"content": "lucene"}})
for hit in results["hits"]["hits"]:
    print(hit["_source"]["content"])
