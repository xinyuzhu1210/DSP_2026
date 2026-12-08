import BM25
import pandas as pd
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from transformers.trainer_utils import set_seed 
from transformers import AutoModelForSequenceClassification


def bm25_search_build_idx(path_input_csv):
    df = pd.read_csv(path_input_csv)

    # load csv file
    corpus = BM25.load(path_input_csv, document_column="text")

    # build the search index
    retriever = BM25.index(corpus)

    return df, corpus, retriever


def bm25_search(df, corpus, retriever, input_query, k): 
    # get top 5 results
    queries = [input_query]
    results = retriever.search(queries, k=k)
    
    folder_top5 = []
    header_top5 = []
    document_top5 = []

    # obtain the folder and header names of the top 5
    for result in results[0]:
        # print(f"Score: {result['score']:.2f} | Document: {result['document']} | Header: {df.iloc[result['id']]['header']}")
        folder_top5.append(df.iloc[result['id']]['folder'].strip().lower())
        header_top5.append(df.iloc[result['id']]['header'].strip().lower())
        document_top5.append(result['document'])

    return results[0], document_top5, folder_top5, header_top5


def average_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

def load_e5_model(path_input_csv): 
    set_seed(42)

    # read data csv and drop any nan rows
    df = pd.read_csv(path_input_csv)
    df = df.dropna()

    # obtain the header names and their respective texts
    text_column_to_list = df['text'].tolist()
    header_column_to_list = df['header'].tolist()
    folder_column_to_list = df['folder'].tolist()

    # put all header/passage texts in the right format
    new_list = []
    for item in text_column_to_list: 
        item = "passage: " + item
        new_list.append(item)

    # obtain the multilingual E5 model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-small')
    model = AutoModel.from_pretrained('intfloat/multilingual-e5-small')

    return header_column_to_list, folder_column_to_list, new_list, tokenizer, model


def e5_search(header_column_to_list, folder_column_to_list, new_list, tokenizer, model, input_query):
    # put defined query in the right format
    query_list = ['query: ' + input_query] 

    # combine query and passages together to give as input for our model
    input_texts = query_list + new_list

    # tokenize the input texts
    batch_dict = tokenizer(input_texts, max_length=128, padding=True, truncation=True, return_tensors='pt')

    # obtain the output embeddings
    outputs = model(**batch_dict)
    embeddings = average_pool(outputs.last_hidden_state, batch_dict['attention_mask'])

    # normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=1)
    scores = (embeddings[:1] @ embeddings[1:].T) * 100

    # final scores are converted to list type
    list_scores = scores.squeeze().tolist()

    # make corresponding pairs/tuples between header and score
    pairs_header_score = list(zip(header_column_to_list, list_scores, folder_column_to_list))

    # sort list of tuples by their second element from high scores to low scores
    sorted_list = sorted(pairs_header_score, key=lambda x: x[1], reverse=True)

    folder_top5 = []
    header_top5 = []
    # obtain the top-5 ranked passages by their header names and folders
    for pair in sorted_list[:5]: 
        # print(f'Score: {pair[1]} | Folder: {pair[2]} | Header: {pair[0]}')
        folder_top5.append(pair[2].strip().lower())
        header_top5.append(pair[0].strip().lower())

    return sorted_list[:5], folder_top5, header_top5

def jina_reranker_load_model(path_input_csv): 
    # set random seed
    set_seed(42)

    # build bm25 index
    df, corpus, retriever = bm25_search_build_idx(path_input_csv)

    # get reranker model
    model = AutoModelForSequenceClassification.from_pretrained(
        'jinaai/jina-reranker-v2-base-multilingual',
        torch_dtype="auto",
        trust_remote_code=True,
    )

    # use cpu (because gpu is not available for us)
    model.to('cpu')
    model.eval()

    return df, corpus, retriever, model

def bm25_jina_reranker(df, corpus, retriever, model, input_query, k):
    # get the top 5 documents, folder names, and headers
    _, ranked_documents, folders_list, headers_list =  bm25_search(df, corpus, retriever, input_query, k)

    # define query and document passages
    query = input_query
    documents = ranked_documents

    # construct sentence pairs
    sentence_pairs = [[query, doc] for doc in documents]

    # compute scores between sentence pairs
    scores = model.compute_score(sentence_pairs, max_length=128)

    # make corresponding pairs/tuples between header and score
    pairs_header_score = list(zip(headers_list, scores, folders_list))

    # sort list of tuples by their second element from high scores to low scores
    sorted_list = sorted(pairs_header_score, key=lambda x: x[1], reverse=True)

    folder_top5 = []
    header_top5 = []
    # obtain the top-5 re-ranked passages by their header names and folders
    for pair in sorted_list[:5]: 
        # print(f'Score: {pair[1]} | Folder: {pair[2]} | Header: {pair[0]}')
        folder_top5.append(pair[2].strip().lower())
        header_top5.append(pair[0].strip().lower())

    return sorted_list[:5], folder_top5, header_top5


def top_5_acc(path_test_csv, path_input_csv, search_model):
    # read test csv
    df_test = pd.read_csv(path_test_csv)

    # obtain the test queries, true label header, and true label folders
    test_query_list = df_test['Query'].tolist()
    true_header_label_list = df_test['Header containing the answer'].tolist()
    true_folder_list = df_test['Folder'].tolist()

    exist_in_top5 = 0

    # choose the model and load its relevant models, retrievers, and tokenizers (so that it does not be reloaded in the for loop)
    if search_model == "bm25": 
        df, corpus, retriever = bm25_search_build_idx(path_input_csv)
    elif search_model == "e5":
        header_column_to_list, folder_column_to_list, new_list, tokenizer, model = load_e5_model(path_input_csv)
    elif search_model == "jina_reranker":
        df, corpus, retriever, model = jina_reranker_load_model(path_input_csv)

    # loop through the test queries
    for idx in range(len(test_query_list)):
        # choose the model and obtain their search results (mainly their folder and header names)
        if search_model == "bm25": 
            _, _, folders, headers = bm25_search(df, corpus, retriever, input_query=test_query_list[idx], k=5)
        elif search_model == "e5":
            _, folders, headers = e5_search(header_column_to_list, folder_column_to_list, new_list, tokenizer, model, input_query=test_query_list[idx])
        elif search_model == "jina_reranker":
            _, folders, headers = bm25_jina_reranker(df, corpus, retriever, model, test_query_list[idx], k=20)

        # check whether the test header is in the top-5 retrieved headers
        if true_header_label_list[idx].strip().lower() in headers:
            # loop through the top-5 retrieved headers
            for item in range(len(headers)):
                # only consider headers where their folders also match
                if true_header_label_list[idx].strip().lower() ==  headers[item] and true_folder_list[idx].strip().lower() == folders[item]:
                    # add one if one of the top-5 headers matches the true header
                    exist_in_top5 += 1

    # calculate top-5 accuracy
    top_5_acc = exist_in_top5/len(test_query_list)
    return top_5_acc


def mrr_5(path_test_csv, path_input_csv, search_model):
    # read test csv
    df_test = pd.read_csv(path_test_csv)

    # obtain the test queries, true label header, and true label folders
    test_query_list = df_test['Query'].tolist()
    true_header_label_list = df_test['Header containing the answer'].tolist()
    true_folder_list = df_test['Folder'].tolist()

    reciprocal_rank = 0

    # choose the model and load its relevant models, retrievers, and tokenizers (so that it does not be reloaded in the for loop)
    if search_model == "bm25": 
        df, corpus, retriever = bm25_search_build_idx(path_input_csv)
    elif search_model == "e5":
        header_column_to_list, folder_column_to_list, new_list, tokenizer, model = load_e5_model(path_input_csv)
    elif search_model == "jina_reranker":
        df, corpus, retriever, model = jina_reranker_load_model(path_input_csv)

    # loop through the test queries
    for idx in range(len(test_query_list)):
        # choose the model and obtain their search results (mainly their folder and header names)
        if search_model == "bm25": 
            _, _, folders, headers = bm25_search(df, corpus, retriever, input_query=test_query_list[idx], k=5)
        elif search_model == "e5":
            _, folders, headers = e5_search(header_column_to_list, folder_column_to_list, new_list, tokenizer, model, input_query=test_query_list[idx])
        elif search_model == "jina_reranker":
            _, folders, headers = bm25_jina_reranker(df, corpus, retriever, model, test_query_list[idx], k=20)

        # check whether the test header is in the top-5 retrieved headers
        if true_header_label_list[idx].strip().lower() in headers:
            # loop through the top-5 retrieved headers
            for item in range(len(headers)):
                # only consider headers where their folders also match
                if true_header_label_list[idx].strip().lower() ==  headers[item] and true_folder_list[idx].strip().lower() == folders[item]:
                    # calculate reciprocal rank
                    reciprocal_rank += 1/(item+1)
        else: 
            # if relevant header is not in top-5, set reciprocal rank to 0
            reciprocal_rank += 0

    # calculate mean reciprocal rank
    mrr_5_score = reciprocal_rank/len(test_query_list)
    return mrr_5_score

# accuracy@5 search methods
# acc_bm25 = top_5_acc(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="bm25")
# print("Top-5 accuracy =", acc_bm25)

acc_e5 = top_5_acc(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="e5")
print("Top-5 accuracy = ", acc_e5)

# acc_reranker = top_5_acc(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="jina_reranker")
# print("Top-5 accuracy = ", acc_reranker)

# MRR@5 search method
# mrr_bm25 = mrr_5(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="bm25")
# print("MRR@5 score =", mrr_bm25)

mrr_e5 = mrr_5(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="e5")
print("MRR@5 score =", mrr_e5)

# mrr_reranker = mrr_5(path_test_csv = "1p36_persona_queries_150_test.csv", path_input_csv = "all_folders_1p36.csv", search_model="jina_reranker")
# print("MRR@5 score =", mrr_reranker)