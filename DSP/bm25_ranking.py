import BM25
import pandas as pd

# csv containing header names and paragraph texts
df = pd.read_csv("sections.csv")

# load csv file
corpus = BM25.load("sections.csv", document_column="Text")

# build the search index
retriever = BM25.index(corpus)

# get top 5 results
queries = ["Welk gedrag heeft iemand met 1p36?"]
results = retriever.search(queries, k=5)

# print the top results for the query
for result in results[0]:
    print(f"Score: {result['score']:.2f} | Document: {result['document']} | Header: {df.iloc[result['id']]['Header']}")
    print("\n")
