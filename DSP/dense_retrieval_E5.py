import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from transformers.trainer_utils import set_seed 
import pandas as pd

# set random seed
set_seed(42)

def average_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

# read data csv and drop nan rows
df = pd.read_csv("all_folders_1p36.csv")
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

# put defined query in the right format
query_list = ['query: Welk gedrag heeft iemand met 1p36?']

# combine query and passages together to give as input for our model
input_texts = query_list + new_list

# obtain the multilingual E5 model and tokenizer
tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-small')
model = AutoModel.from_pretrained('intfloat/multilingual-e5-small')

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

# print the top-5 ranked passages by their header names and scores
for pair in sorted_list[:5]: 
    print(f'Score: {pair[1]} | Folder: {pair[2]} | Header: {pair[0]}')
    # print("\n")
