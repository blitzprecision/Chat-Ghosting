cnt = []

with open("./LF-checkDSTC-seen/lbl.raw.txt", "r") as f:
  for line in f:
    suffix_cnt = len(line.split())
    # if(suffix_cnt>25):
    #   print(suffix.split())
    cnt.append(suffix_cnt)

print(sum(cnt)/len(cnt))

# Sort the list
cnt.sort()

# Calculate the index of the 90th percentile
index_90th_percentile = int(len(cnt) * 0.9)

# Get the token count at the 90th percentile
token_count_90th_percentile = cnt[index_90th_percentile]

print("90th percentile token count:", token_count_90th_percentile)

import matplotlib.pyplot as plt
import numpy as np

plt.hist(cnt, bins=np.arange(min(cnt), max(cnt) + 2) - 0.5, align='left', rwidth=1)
plt.xlabel("Number of tokens")
plt.ylabel("Frequency")
plt.title("Histogram of suffix token counts")
plt.savefig("HISTLABELS.png")