import BM25
import pandas as pd
from transformers import AutoModelForSequenceClassification
from transformers.trainer_utils import set_seed 

# set random seed
set_seed(42)

# csv containing header names and paragraph texts
df = pd.read_csv("all_folders_1p36.csv")

# load csv file
corpus = BM25.load("all_folders_1p36.csv", document_column="text")

# build the search index
retriever = BM25.index(corpus)

# get top 5 results
queries = ["Welk gedrag heeft iemand met 1p36?"]
results = retriever.search(queries, k=5)

# obtain the top-5 ranked documents and put them in a list
ranked_documents = []

# obtain the corresponding headers of the top-5 ranked documents and put them in a list
headers_list = []

# obtain the corresponding folders of the top-5 ranked documents and put them in a list
folders_list = []

# loop through the ranked results
for result in results[0]:
    ranked_documents.append(result['document'])
    headers_list.append(df.iloc[result['id']]['header'])
    folders_list.append(df.iloc[result['id']]['folder'])

# get reranker model
model = AutoModelForSequenceClassification.from_pretrained(
    'jinaai/jina-reranker-v2-base-multilingual',
    torch_dtype="auto",
    trust_remote_code=True,
)

# use cpu (because gpu is not available for us)
model.to('cpu')
model.eval()

# define query and document passages
query = "Welk gedrag heeft iemand met 1p36?"
documents = ranked_documents

# construct sentence pairs
sentence_pairs = [[query, doc] for doc in documents]

# compute scores between sentence pairs
scores = model.compute_score(sentence_pairs, max_length=128)

# make corresponding pairs/tuples between header and score
pairs_header_score = list(zip(headers_list, scores, folders_list))

# sort list of tuples by their second element from high scores to low scores
sorted_list = sorted(pairs_header_score, key=lambda x: x[1], reverse=True)

# print the top-5 re-ranked passages by their header names and scores
for pair in sorted_list: 
    print(f'Score: {pair[1]} | Folder: {pair[2]} | Header: {pair[0]}')
    # print("\n")
