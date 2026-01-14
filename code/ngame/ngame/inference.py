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
        best_string_id = -1
        best_score = -1
        
        for char in prefix:
            if char not in current_node.children:
                return None
            current_node = current_node.children[char]
        return current_node
    
    def search(self, prefix, prefix_id):
        current_node = self.root
        best_score = -1
        best_string_id = -1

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
            queue.extend(child for child in node.children.values())

        return best_string_id

# Example usage:
if __name__ == "__main__":
    # Example CSR matrix of scores
    scores_data = np.array([[0.5, 0.7, 0.81, 0.85],  # Example scores data for prefix 0
                            [0.75, 0.65, 0.85, 0.8],  # Example scores data for prefix 1
                            [0.7, 0.6, 0.8, 0.75],  # Example scores data for prefix 2
                            [0.8, 0.7, 0.9, 0.85]])  # Example scores data for prefix 3
    trie = Trie(scores_data)

    # Inserting strings into trie
    strings = ["apple", "banana", "app", "appricot"]
    for i, string in enumerate(strings):
        trie.insert(i, string)

    # Searching for a prefix
    prefix_index = 0  # Assume prefix index
    prefix = "ap"
    best_string_id = trie.search(prefix, prefix_index)
    if best_string_id != -1:
        print("Best matching string for prefix index {}: {}".format(prefix_index, strings[best_string_id]))
    else:
        print("No matching string found for prefix index {}.".format(prefix_index))