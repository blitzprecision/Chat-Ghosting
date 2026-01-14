import argparse
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import cosine
import numpy as np
from simcse import SimCSE
from tqdm import tqdm
import time
import string

def get_bert_embeddings(text, model, tokenizer):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :].numpy()  # Using CLS token embedding
    return embeddings

def calculate_cosine_similarity(embedding1, embedding2):
    return cosine_similarity(embedding1.reshape(1, -1), embedding2.reshape(1, -1))[0][0]

def load_suffix_scores(completions_file):
    completions = {}
    gt_list = []
    with open(completions_file, 'r') as f:
        for line in f:
            prefix, ground_truth, suffix_scores_str = line.strip().split('\t')
            suffix_scores = eval(suffix_scores_str)
            completions[prefix] = suffix_scores
            # if (prefix=="perfect . but what i ’ m concerned about mos"):
            #     print(prefix, ground_truth, suffix_scores)
            gt_list.append((prefix, ground_truth))
    return completions, gt_list

def main(completions_file, eval_file, delta, params, model, bert=1):
    if bert == -1:
        start = time.time()
        
        completions, gt_list = load_suffix_scores(completions_file)

        
        results = []
        for (prefix, ground_truth) in tqdm(gt_list, desc='Reranking'):
            max_score = -np.inf
            best_suffix = ""
            prediction = ""
            first_suffix = ""
            first_suffix_cosim = -np.inf
            first_suffix_score = -np.inf
            FLAG_MT_EXISTS = 0
            
            # if(prefix=="perfect . but what i ’ m concerned about mos"):
            #     print(prefix, ground_truth, completions[prefix])
            
            for i, (predicted_suffix, score_str, cosine_sim) in enumerate(completions[prefix]):
                # if we cant get any completion thn ignore
                if model=='mpc' or model=='mpc.suffix':
                    if predicted_suffix == prefix:
                        continue
                    if i==0 and score_str.split(':')[0]=='MT':
                        FLAG_MT_EXISTS = 1
                    if FLAG_MT_EXISTS == 1 and score_str.split(':')[0]=='ST':
                        continue
                    score = float(score_str.split(":")[1])
                else:
                    score = float(score_str)
                    
                scaled_score = params[0] * (2 * score - 1) + params[1] * cosine_sim + params[2] * ( 2 * (1/(len(predicted_suffix)+1)) - 1 )
                # scaled_score = score * cosine_sim
                
                if i==0:
                    first_suffix = predicted_suffix
                    first_suffix_score = scaled_score
                    first_suffix_cosim = cosine_sim
                    max_score = scaled_score
                    best_suffix = predicted_suffix
                else:
                    # print(cosine_sim, type(cosine_sim))
                    if cosine_sim - first_suffix_cosim > delta:
                        if scaled_score > max_score:
                            max_score = scaled_score
                            best_suffix = predicted_suffix
                    else:
                        max_score = first_suffix_score
                        best_suffix = first_suffix
            
            if best_suffix is not None:
                prediction = best_suffix
            if max_score == -np.inf:
                max_score = 0.0
            # results.append(f'{prefix}\t{ground_truth.rstrip()}\t{prediction[len(prefix):]}\t{max_score}\t1\n')  
            results.append(f'{prefix}\t{ground_truth.rstrip()}\t{prediction}\t{max_score}\t1\n')  
        
        with open(eval_file, "w") as f:
            f.writelines(results)
        
        end = time.time()
        total_time = end - start   
        print("total time taken: ", total_time)
        print("average time taken: ", total_time/1000)
    # else:
    #     # Load BERT model and tokenizer
    #     tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    #     model = BertModel.from_pretrained("bert-base-uncased")
    #     model.eval()
        
    #     # Load simCSE model
    #     model2 = SimCSE("princeton-nlp/sup-simcse-bert-base-uncased")

    #     # Load completions file
    #     completions = load_suffix_scores(completions_file)
    #     # Process context and suffixes
    #     with open(context_suffix_file, 'r') as f:
    #         for line in f:
    #             line = line.replace('<eou>', '[EOU]')
    #             last_eou_index = line.rfind('[EOU]')  # Find the index of last <eou>
    #             context = line[:last_eou_index]  # Context is everything before the last <eou>
    #             prefix_suffix = line[last_eou_index + 5:].strip()
    #             prefix_suffix_parts = prefix_suffix.split('\t')
                
    #             if len(prefix_suffix_parts) == 2:  # Check if there are two parts (prefix and suffix)
    #                 prefix, suffix = prefix_suffix_parts
    #                 prefix = prefix.strip()
                    
    #                 max_score = -np.inf
    #                 best_suffix = None
                    
    #                 for predicted_suffix, score_str in completions[prefix]:
    #                     predicted_suffix, score = predicted_suffix.strip(), float(score_str)
    #                     if bert:
    #                         suffix_embedding = get_bert_embeddings(predicted_suffix, model, tokenizer)
    #                         cosine_sim = calculate_cosine_similarity(context_embedding, suffix_embedding) - calculate_cosine_similarity(context_embedding, prefix_embedding)
    #                     else:
    #                         cosine_sim = model2.similarity(context, predicted_suffix) - model2.similarity(context, prefix)
    #                         scaled_score = score * cosine_sim
    #                     if scaled_score > max_score:
    #                         max_score = scaled_score
    #                         best_suffix = predicted_suffix
                            
    #                 if best_suffix is not None:
    #                     prediction = best_suffix[len(prefix):]
    #                 with open(eval_file, "a") as f:
    #                     f.write(f'{prefix}\t{suffix}\t{prediction}\t{max_score}\t1\n')



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute scaled scores for predicted suffixes using BERT embeddings and cosine similarity")
    parser.add_argument("--completions_file", help="Path to the file containing prefix and predicted suffixes with scores")
    parser.add_argument("--eval_file", help="Path to the evaluation file")
    parser.add_argument("--delta", help="Difference between the original and reranked suggestion")
    parser.add_argument("--alpha", type=float, help="Alpha value for scaling the scores")
    parser.add_argument("--beta", type=float, help="Beta value for scaling the cosine sim")
    parser.add_argument("--gamma", type=float, help="Gamma value for scaling the length factor")
    parser.add_argument("--model", choices=["mpc", "mpc.suffix", "qb"], default="mpc", help="Model type")
    args = parser.parse_args()

    main(args.completions_file, args.eval_file, float(args.delta), [float(args.alpha), float(args.beta), float(args.gamma)], args.model, bert=-1)
