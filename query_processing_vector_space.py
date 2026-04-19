import json
from nltk.stem import WordNetLemmatizer
import re
import math



wnl = WordNetLemmatizer()
ALPHA = 0.005 #Filter result


'''
Lemmatize stop words
'''
stop_words = set()
with open("Stopword-List.txt",'r') as file:
    for line in file:
        if line.strip() == '':
            continue
        stop_words.add(wnl.lemmatize(line.strip().lower()))

with open("tf.json", "r") as f:
    tf = json.load(f)
with open("df.json", "r") as f:
    df = json.load(f)
with open("doc_map.json", "r") as f:
    doc_map = json.load(f)

N = len(doc_map) #56 docs

'''
build idf
'''
idf = {}
for term, term_df in df.items():
    if term_df > 0:
        idf[term] = math.log(N / term_df)


'''
tf-idf with normalization
'''
doc_norm_sq = {}
for term, postings in tf.items():
    term_idf = idf.get(term, 0)
    if term_idf == 0:
        continue
    for doc_id, term_tf in postings.items():
        weight = term_tf * term_idf
        doc_norm_sq[doc_id] = doc_norm_sq.get(doc_id, 0) + (weight ** 2)

doc_norm = {doc_id: math.sqrt(norm_sq) for doc_id, norm_sq in doc_norm_sq.items()}

'''
process query
'''
def preprocess_query(query):
    query_list = re.findall(r'[a-zA-Z]+', query)
    lemmatized_query = [wnl.lemmatize(word.lower()) for word in query_list]
    return [word for word in lemmatized_query if word not in stop_words]


'''
Modified by claude 
To fix for gold queries
but very few pass successfully
'''
def query_processing(query, alpha=ALPHA, top_k=None):
    filtered_query = preprocess_query(query)
    query_tf = {}
    for term in filtered_query:
        query_tf[term] = query_tf.get(term, 0) + 1

    query_vector = {}
    for term, freq in query_tf.items():
        term_idf = idf.get(term, 0)
        if term_idf > 0:
            query_vector[term] = freq * term_idf

    if not query_vector:
        return []

    query_norm = math.sqrt(sum(weight ** 2 for weight in query_vector.values()))
    if query_norm == 0:
        return []

    dot_products = {}
    for term, query_weight in query_vector.items():
        postings = tf.get(term, {})
        for doc_id, term_tf in postings.items():
            dot_products[doc_id] = dot_products.get(doc_id, 0) + (query_weight * term_tf * idf[term])

    scores = {}
    for doc_id, dot_product in dot_products.items():
        denominator = query_norm * doc_norm.get(doc_id, 0)
        if denominator > 0:
            scores[doc_id] = dot_product / denominator

    results = {doc: score for doc, score in scores.items() if score >= alpha}
    ranked = sorted(results.items(), key=lambda x: x[1], reverse=True)

    if top_k is not None:
        ranked = ranked[:top_k]

    return [(doc_map[str(doc_id)], score) for doc_id, score in ranked]


def result_to_ids(result):
    reverse_map = {name: doc_id for doc_id, name in doc_map.items()}
    return {reverse_map[filename] for filename, score in result}


while True:
    query = input("Enter Query ('exit' to return): ")
    if query == 'exit':
        break
    result = query_processing(query)
    print("length = ",len(result))
    print(result_to_ids(result))
    
    

