test_file = "/home/bishals/Chat-AutoSuggest-Project/data/DDC/seen/test_formatted.txt"
test_raw_file = "/home/bishals/Chat-AutoSuggest-Project/code/ngame/data/LF-check/tst.raw.txt"
test_inputs = []

print("reading...")
with open(test_file, "r") as f:
    for line in f:
        prefix, _ = line.split("\t")
        if (prefix[-1] == " "):
            test_inputs.append(prefix)
        else:
            pl = prefix.split()
            pl = pl[:-1]
            prefix = " ".join(pl)        
            test_inputs.append(prefix)

with open(test_raw_file, "w") as f:
    for p in test_inputs:
        f.write(f"{p}\n")
print("done...")
        