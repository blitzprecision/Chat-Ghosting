train_file = "/home/bishals/Chat-AutoSuggest-Project/code/ngame/data/LF-DDC-69K/train_queries_ddc.txt"
test_file = "/home/bishals/Chat-AutoSuggest-Project/code/ngame/data/LF-DDC-69K/test_queries_ddc.txt"

from collections import Counter
import re
ngrams = {
    'unigrams': Counter(),
    'bigrams': Counter(),
    'trigrams': Counter()
}
ngrams2 = {
    'unigrams': Counter(),
    'bigrams': Counter(),
    'trigrams': Counter()
}
print(1)
x = 0
with open (train_file, "r") as f:
    for text in f:
        x=x+1
        words = text.split()
        ngrams['unigrams'] +=  Counter(words)
        ngrams['bigrams'] += Counter(zip(words, words[1:]))
        ngrams['trigrams'] += Counter(zip(words, words[1:], words[2:]))
        if(x%500==0):
            print(x, " done")
        
print(2)
with open (test_file, "r") as f:
    for text in f:
        words = text.split()
        ngrams2['unigrams'] +=  Counter(words)
        ngrams2['bigrams'] += Counter(zip(words, words[1:]))
        ngrams2['trigrams'] += Counter(zip(words, words[1:], words[2:]))
print(3) 
unigrams_freq_1 = [ngram for ngram, freq in ngrams['unigrams'].items() if freq == 1]
bigrams_freq_1 = [ngram for ngram, freq in ngrams['bigrams'].items() if freq == 1]
trigrams_freq_1 = [ngram for ngram, freq in ngrams['trigrams'].items() if freq == 1]
print(4)
print("Unigrams with frequency 1 train:", len(unigrams_freq_1))
print("Bigrams with frequency 1 train:", len(bigrams_freq_1))
print("Trigrams with frequency 1 train:", len(trigrams_freq_1))
print(5)
unigrams_freq_1 = [ngram for ngram, freq in ngrams2['unigrams'].items() if freq == 1]
bigrams_freq_1 = [ngram for ngram, freq in ngrams2['bigrams'].items() if freq == 1]
trigrams_freq_1 = [ngram for ngram, freq in ngrams2['trigrams'].items() if freq == 1]
print(6)
print("Unigrams with frequency 1 test:", len(unigrams_freq_1))
print("Bigrams with frequency 1 test:", len(bigrams_freq_1))
print("Trigrams with frequency 1 test:", len(trigrams_freq_1))
print(7)
total_unigrams = sum(ngrams['unigrams'].values())
total_bigrams = sum(ngrams['bigrams'].values())
total_trigrams = sum(ngrams['trigrams'].values())

total_unigrams2 = sum(ngrams2['unigrams'].values())
total_bigrams2 = sum(ngrams2['bigrams'].values())
total_trigrams2 = sum(ngrams2['trigrams'].values())

print("Total 1: ", total_unigrams, total_unigrams2)
print("Total 2:  ", total_bigrams, total_bigrams2)
print("Total 3: ", total_trigrams, total_trigrams2)