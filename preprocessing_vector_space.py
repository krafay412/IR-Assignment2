from pathlib import Path
from nltk.stem import WordNetLemmatizer
import re
import json

'''
import nltk
nltk.download('wordnet')
'''

wnl = WordNetLemmatizer()
MIN_TF = 1
MIN_DF = 1
DATASET_DIR = Path("./Trump Speechs")

'''
Load stopwords to array after applying lemmatization
'''
def load_stop_words(path):
    stop_words = set()
    with open(path, 'r') as file:
        for line in file:
            token = line.strip()
            if token:
                stop_words.add(wnl.lemmatize(token.lower()))
    return stop_words


def get_number(path):
    return int(path.stem.split('_')[1])

'''
Lemmatize all terms
'''
def normalize_terms(text, stop_words):
    words = re.findall(r'[a-zA-Z]+', text)
    lemmatized = [wnl.lemmatize(word.lower()) for word in words]
    return [term for term in lemmatized if term not in stop_words]


def build_tf_df(directory_path, stop_words):
    tf = {}
    doc_map = {}

    for doc_id, file_path in enumerate(sorted(directory_path.iterdir(), key=get_number)):
        if not file_path.is_file():
            continue

        doc_id_str = str(doc_id)
        doc_map[doc_id_str] = file_path.name
        with open(file_path, 'r') as file:
            for line in file:
                sentence = line.strip()
                if not sentence:
                    continue

                for term in normalize_terms(sentence, stop_words):
                    if term not in tf:
                        tf[term] = {doc_id_str: 1}
                    else:
                        tf[term][doc_id_str] = tf[term].get(doc_id_str, 0) + 1
    if MIN_TF > 1:
        for term, postings in list(tf.items()):
            filtered_postings = {doc_id: freq for doc_id, freq in postings.items() if freq >= MIN_TF}
            if filtered_postings:
                tf[term] = filtered_postings
            else:
                del tf[term]

    df = {term: len(postings) for term, postings in tf.items() if len(postings) >= MIN_DF}
    tf = {term: postings for term, postings in tf.items() if term in df}

    return tf, df, doc_map

def main():
    stop_words = load_stop_words("Stopword-List.txt")
    tf, df, doc_map = build_tf_df(DATASET_DIR, stop_words)

    with open("tf.json", "w") as f:
        json.dump(tf, f, indent=4)
    with open("df.json", "w") as f:
        json.dump(df, f, indent=4)
    with open("doc_map.json", "w") as f:
        json.dump(doc_map, f, indent=4)

    print(f"Indexed {len(doc_map)} documents and {len(df)} features")


if __name__ == "__main__":
    main()
