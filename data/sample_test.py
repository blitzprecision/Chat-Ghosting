# take a txt file and find the average number of characters in each line and sample out (with seed) 400k / avg_number_of_chars lines from the file and save to a new file 
import random

with open("/home/bishals/external/Chat-AutoSuggest-Project/data/SGP/test_full.txt", "r") as f:
    content = f.readlines()
    print("Number of lines: ", len(content))
    avg = sum([len(c.split('\t')[-1]) for c in content]) / len(content)
    print("Average number of characters in each line: ", avg)
    print("Sampling out 400k / avg_number_of_chars lines")
    random.seed(42)
    sample = random.sample(content, min(int(400000//avg), len(content)))
    with open("/home/bishals/external/Chat-AutoSuggest-Project/data/SGP/test.txt", "w") as f:
        for s in sample:
            f.write(s)
    print("Done!")