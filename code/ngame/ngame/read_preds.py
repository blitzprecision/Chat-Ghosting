import json
import sys
import scipy.sparse as sp
import numpy as np

class TrieNode:
    def __init__(self):
        self.children = {}  # Dictionary to store children nodes
        self.id = -1  # Unique ID for the string that ends at this node, -1 if none

class Trie:
    def __init__(self, scores_matrix):
        self.root = TrieNode()
        self.scores_matrix = scores_matrix

    def insert(self, string_id, string):
        current_node = self.root
        for char in string:
            if char not in current_node.children:
                current_node.children[char] = TrieNode()
            current_node = current_node.children[char]
        current_node.id = string_id
    
    def search(self, prefix, prefix_id):
        current_node = self.root
        best_score = -1
        best_string_id = -1
        
        # print(1)

        for char in prefix:
            if char not in current_node.children:
                return best_string_id
            current_node = current_node.children[char]

        queue = [current_node]

        while queue:
            node = queue.pop(0)
            if node.id != -1:
                score = self.scores_matrix[prefix_id, node.id]
                if score > best_score:
                    best_score = score
                    best_string_id = node.id
            # print("best till  now: ", best_string_id, best_score)
            queue.extend(child for child in node.children.values())

        return best_string_id, best_score

    def search_(self, prefix, prefix_index):
        current_node = self.root
        best_score = -1
        best_string_id = -1

        # print("prefix searched: ", prefix)
        
        for char in prefix:
            if char not in current_node.children:
                break
            current_node = current_node.children[char]
            if current_node.id != -1:
                score = self.scores_matrix[prefix_index, current_node.id]
                if score > best_score:
                    best_score = score
                    best_string_id = current_node.id

        return best_string_id, best_score

def get_key_from_value(my_map, value):
    for key, val in my_map.items():
        if val == value:
            return key
    return None

pred_path = sys.argv[1]
dataset = sys.argv[2]
typess = sys.argv[3]

# Load the .npz file
data = f'{pred_path}/tst_predictions_knn.npz'
data1 = f'{pred_path}/tst_predictions_clf.npz'
# tst_queries = "./code/ngame/data/LF-DDC-seen/tst.raw.txt"
# tst_labels = "./data/DDC/seen/test_formatted.txt"

tst_queries = f"./code/ngame/data/LF-{dataset}-{typess}/tst.raw.txt"

# tst_queries = f"./code/ngame/data/LF-{dataset}-{typess}/tst.raw.txt"
tst_labels = f"./data/{dataset}/{typess}/test_formatted.txt"

# Load the .npz file as a CSR matrix
matrix = sp.load_npz(data).tocsr()
matrix2 = sp.load_npz(data1).tocsr()

with open(f"./code/ngame/data/LF-{dataset}-{typess}/label_id_map.json", "r") as f:
    suffix_label_map = json.load(f)

reversed_suffix_label_map = {v: k for k, v in suffix_label_map.items()}
lbl_list = list(suffix_label_map.keys())

lbl_trie_knn = Trie(matrix)
lbl_trie_clf = Trie(matrix2)

for k,v in suffix_label_map.items():
    lbl_trie_knn.insert(v, k)
    lbl_trie_clf.insert(v, k)

tq, tl, atq = [], [], []

with open(tst_queries, "r") as f:
    for line in f:
        tq.append(line)

with open(tst_labels, "r") as f:
    for line in f:
        atq.append(line.split("\t")[0])
        tl.append(line.split("\t")[1])

op = []

for i in range(100):
    # try:
        if(i%1000==0):
            print(i)
        
        query_idx = i
        q = tq[i].strip()
        aq = atq[i]
        lbl = tl[i].rstrip("\n")

        pred_lbl = ""
        score = 0.0

        remq = aq.strip(q)
        remq = remq.strip()
        
        print(remq)
        check_lbl = remq + lbl

        # top_indices, top_scores = [], []

        # # Get indices of top 10 scores for matrix
        # for index, score in zip(matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]], matrix.data[matrix.indptr[i]:matrix.indptr[i+1]]):
        #     if len(top_scores) < 10:
        #         top_indices.append(index)
        #         top_scores.append(score)
        #     else:
        #         min_score_index = top_scores.index(min(top_scores))
        #         if score > top_scores[min_score_index]:
        #             top_indices[min_score_index] = index
        #             top_scores[min_score_index] = score

        # top_indices2, top_scores2 = [], []

        # # Get indices of top 10 scores for matrix2
        # for index, score in zip(matrix2.indices[matrix2.indptr[i]:matrix2.indptr[i+1]], matrix2.data[matrix2.indptr[i]:matrix2.indptr[i+1]]):
        #     if len(top_scores2) < 10:
        #         top_indices2.append(index)
        #         top_scores2.append(score)
        #     else:
        #         min_score_index = top_scores2.index(min(top_scores2))
        #         if score > top_scores2[min_score_index]:
        #             top_indices2[min_score_index] = index
        #             top_scores2[min_score_index] = score

        # top_labels = [reversed_suffix_label_map[j] for j in top_indices]
        # top_labels2 = [reversed_suffix_label_map[j] for j in top_indices2]
        
        # for j in range(10):
        #     pred_lbl_clf = top_labels2[j]
        #     pred_lbl_knn = top_labels[j]

        #     if check_lbl.startswith(pred_lbl_clf):
        #         pred_lbl = pred_lbl_clf
        #         score = top_scores2[j]
        #     elif check_lbl.startswith(pred_lbl_knn) and top_scores[j] > score:
        #         pred_lbl = pred_lbl_knn
        #         score = top_scores[j]

        #     if not pred_lbl:
        #         if top_scores[j] > top_scores2[j]:
        #             pred_lbl = top_labels[j]
        #             score = top_scores[j]
        #         else:
        #             pred_lbl = top_labels2[j]
        #             score = top_scores2[j]

        #         if score > 0.95:
        #             score = 0.0
        print(remq, len(remq))
        if(remq==""):
            print(remq)
            print("here")
            row_start = matrix.indptr[query_idx]
            row_end = matrix.indptr[query_idx+1]
            row_data = matrix.data[row_start:row_end]
            row_indices = matrix.indices[row_start:row_end]
            
            score = max(row_data)
            pred_lbl = reversed_suffix_label_map[row_indices[np.argmax(row_data)]]
        else:
            pred_lbl_clf, pred_score_clf = lbl_trie_clf.search(remq, query_idx)
            pred_lbl_knn, pred_score_knn = lbl_trie_knn.search(remq, query_idx)
            
            if(pred_lbl_clf==-1 and pred_lbl_knn==-1):
                pred_lbl = ""
                score = 0.0
            elif(pred_score_clf>pred_score_knn):
                pred_lbl = reversed_suffix_label_map[pred_lbl_clf]
                score = pred_score_clf
            else:
                pred_lbl = reversed_suffix_label_map[pred_lbl_knn]
                score = pred_score_knn    

        if pred_lbl!="":
            print(pred_lbl, suffix_label_map[pred_lbl], float(score))
        pred_lbl = pred_lbl.strip(remq)

        dict_data = {
            "input": aq,
            "ground truth": lbl,
            "predicted label": pred_lbl,
            "score": score
        }
        op.append(dict_data)
    # except Exception as e:
    #     print(e)
    #     print("Error in processing")

print("Started dumping")

with open(f"out.{typess}.{dataset.lower()}.ngame", "w") as f:
    for data in op:
        f.write(f'{data["input"]}\t{data["ground truth"]}\t{data["predicted label"]}\t{data["score"]}\t1\n')
        
with open(f"out.range.{typess}.{dataset.lower()}.ngame", "w") as f:
    for data in op:
        f.write(f'{data["input"]}\t{data["ground truth"]}\t{data["predicted label"]}\t{data["score"]}\t1\t1\n')

print("Predictions saved.")
