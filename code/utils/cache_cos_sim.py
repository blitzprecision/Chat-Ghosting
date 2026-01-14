import argparse
import torch
from transformers import BertTokenizer, BertModel
from simcse import SimCSE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer
import string
import time
from tqdm import tqdm
import numpy as np
import pickle as pkl
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing


# Initialize the lemmatizer and other constants outside the function
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))
translator = str.maketrans('', '', string.punctuation)

def preprocesser(text):
    # Localize global variables for faster access
    local_lemmatizer = lemmatizer
    # local_stemmer = stemmer
    local_stop_words = stop_words
    local_translator = translator

    # Convert to lowercase and strip leading/trailing spaces
    text = text.lower().strip()

    # Replace special tokens only if present
    if '<eou>' in text or '[eou]' in text:
        text = text.replace("<eou>", "").replace("[eou]", "")
    
    # Remove punctuation, tokenize, filter stopwords, and lemmatize in a single pass
    tokens = [
        local_lemmatizer.lemmatize(word) 
        # local_stemmer.stem(word)
        for word in word_tokenize(text.translate(local_translator)) 
        if word not in local_stop_words
    ]
    
    return " ".join(tokens)


def load_suffix_scores(completions_file):
    completions = {}
    with open(completions_file, 'r') as f:
        for line in tqdm(f, desc='Loading Completions'):
            prefix, suffix_scores_str = line.strip().split('\t')
            suffix_scores = eval(suffix_scores_str)
            completions[prefix] = suffix_scores
    return completions

def preprocess_suffixes(prefix, suffix_scores, progress_counter):
    preprocessed_suffixes = [
        (suffix, preprocesser(suffix), score_str)
        for suffix, score_str in suffix_scores
    ]
    with progress_counter.get_lock():
        progress_counter.value += 1
    return prefix, preprocessed_suffixes


def main(context_suffix_file, completions_file, eval_file, doc_file, vectorizer_path, vectorize, pp_suffix_path, preprocess_suffix, model, bert="tfidf", debug=False):
    if bert=="tfidf":
        if debug:
            print("Running in debug mode...")
        # Read and preprocess document
        start = time.time()
        if vectorize:
            print("Vectorizing...")
            with open(doc_file, "r") as f:
                text = f.read()
            text = preprocesser(text)
            
            # Initialize TF-IDF vectorizer and fit on the document
            vectorizer = TfidfVectorizer() 
            vectorizer.fit([text])
            
            with open(vectorizer_path, 'wb') as f:
                pkl.dump(vectorizer, f)
        else:
            print("Reading from saved vectorizer file...")
            with open(vectorizer_path, 'rb') as f:
                vectorizer = pkl.load(f)
        
        # Load completions and preprocess suffixes
        completions = load_suffix_scores(completions_file)
        if preprocess_suffix:
            print("Preprocessing suffixes...")
            if model=="qb":
                preprocessed_suffixes = {prefix: [(prefix+suffix, preprocesser(prefix+suffix), score_str) for suffix, score_str in suffix_scores] 
                                for prefix, suffix_scores in tqdm(completions.items(), desc='Preprocessing Suffixes')}
            else:
                preprocessed_suffixes = {prefix: [(suffix, preprocesser(suffix), score_str) for suffix, score_str in suffix_scores] 
                                for prefix, suffix_scores in tqdm(completions.items(), desc='Preprocessing Suffixes')}
            # save preprocessed suffixes
            with open(pp_suffix_path, 'wb') as f:
                pkl.dump(preprocessed_suffixes, f)
        else:
            print("Load preprocessed suffixes")
            with open(pp_suffix_path, 'rb') as f:
                preprocessed_suffixes = pkl.load(f)
                    
        count_preds = 0
        count_non_zero = 0
        # Process context and suffixes
        results = []
        with open(context_suffix_file, 'r') as f:
            for line in tqdm(f):
                line = line.replace('<eou>', '[EOU]')
                context = '[EOU]'.join(line.split('[EOU]')[:-1])
                context_vector = vectorizer.transform([preprocesser(context)])
                
                prefix_suffix = line.split('[EOU]')[-1]
                prefix_suffix_parts = prefix_suffix.split('\t')
                    
                if len(prefix_suffix_parts) == 2:
                    prefix, ground_truth = prefix_suffix_parts
                    
                    if prefix in preprocessed_suffixes:
                        # suffix_vectors = vectorizer.transform([suffix for _, suffix, _ in preprocessed_suffixes[prefix]])
                        suffix_list = [suffix for _, suffix, _ in preprocessed_suffixes[prefix]]
                        completions_ = []
                        
                        if suffix_list:  # Check if the list is not empty
                            suffix_vectors = vectorizer.transform(suffix_list)
                            cosine_sims = cosine_similarity(context_vector, suffix_vectors).flatten()
                            
                        
                            for (suffix, pp_suffix, score_str), sim in zip(preprocessed_suffixes[prefix], cosine_sims):
                                count_preds += 1
                                if not debug:
                                    completions_.append([suffix, score_str, sim])
                                else:
                                    if sim!=0.0:
                                        count_non_zero += 1
                                    completions_.append([pp_suffix, preprocesser(context), score_str, sim])
                            
                        results.append(f'{prefix}\t{ground_truth.rstrip()}\t{completions_}\n')
        
        with open(eval_file, "w+") as f:
            f.writelines(results)
        
        end = time.time()
        total_time = end - start
        print(f"Total time taken: {total_time}")
        print(f"Average time taken: {total_time/1000}")
        print(f"Total predictions: {count_preds}")
        print(f"Non-zero predictions: {count_non_zero}")
    else:
        start = time.time()
        print("Using SimCSE for semantic similarity...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = SimCSE("princeton-nlp/sup-simcse-bert-base-uncased")
        
        # Load completions file
        completions = load_suffix_scores(completions_file)
        
        # Process context and suffixes
        results = []
        with open(context_suffix_file, 'r') as f:
            for line in tqdm(f):
                line = line.replace('<eou>', '[EOU]')
                context = '[EOU]'.join(line.split('[EOU]')[:-1])
                
                prefix_suffix = line.split('[EOU]')[-1]
                prefix_suffix_parts = prefix_suffix.split('\t')
                
                if len(prefix_suffix_parts) == 2:
                    prefix, ground_truth = prefix_suffix_parts
                    
                    if prefix in completions:
                        if model=="qb":
                            suffixes = [prefix+suffix for suffix, _ in completions[prefix]]
                        else:
                            suffixes = [suffix for suffix, _ in completions[prefix]]
                            
                        # Compute cosine similarities
                        cosine_sims = model.similarity(context, suffixes)
                        
                        completions_ = []
                        for (suffix, score_str), sim in zip(completions[prefix], cosine_sims):
                            if model=="qb":
                                completions_.append([prefix+suffix, score_str, sim])
                            else:
                                completions_.append([suffix, score_str, sim])
                        results.append(f'{prefix}\t{ground_truth.rstrip()}\t{completions_}\n')
        
        # Write results to eval file
        with open(eval_file, "w+") as f:
            f.writelines(results)
        
        end = time.time()
        total_time = end - start
        print(f"Total time taken: {total_time}")
        print(f"Average time taken: {total_time/1000}")
        # print(f"Total predictions: {count_preds}")
        # print(f"Non-zero predictions: {count_non_zero}")
        
        print("SimCSE-based semantic similarity calculation completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute scaled scores for predicted suffixes using TF-IDF and cosine similarity")
    parser.add_argument("--context_suffix_file", help="Path to the file containing context and suffixes")
    parser.add_argument("--completions_file", help="Path to the file containing prefix and predicted suffixes with scores")
    parser.add_argument("--eval_file", help="Path to the evaluation file")
    parser.add_argument("--doc_file", help="Path to file containing documents for tfidf")
    parser.add_argument("--vectorizer_path", help="Path to save the tf_idf vectorizer")
    parser.add_argument("--vectorize", type=int, choices=[0, 1], help="Whether to vectorize the document")
    parser.add_argument("--pp_suffix_path", help="Path to save the preprocessed suffixes")
    parser.add_argument("--preprocess_suffix", type=int, choices=[0, 1], help="Whether to preprocess the suffixes")
    parser.add_argument("--debug", required=False, action='store_true', help="Mode")
    parser.add_argument("--model", required=True, choices=["mpc", "mpc.suffix", "qb"])
    parser.add_argument("--embedding_method", type=str, choices=["tfidf", "simcse"], help="Which embedding method to use")
    args = parser.parse_args()

    main(args.context_suffix_file, args.completions_file, args.eval_file, args.doc_file, args.vectorizer_path, args.vectorize, args.pp_suffix_path, args.preprocess_suffix, args.model, args.embedding_method, args.debug)
