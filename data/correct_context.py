import argparse
import string
import os


def strip_last_punctuation(text):
    if text and text[-1] in string.punctuation + "‘’。“”":
        return text[:-1]
    return text


def correct(line: str, d: str) -> str:
    # line = line.lower()
    # print(line)
    context = line.split("\t")[0]
    query = line.split("\t")[1]
    query = query.strip()
    if d == "ddc":
        query = strip_last_punctuation(query)
    query = query.strip()
    return context + "\t" + query


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--d", type=str, required=True, help="data ddc / dstc7")
    args = argparser.parse_args()
    train = (
        "data/" + (lambda x: "cDDC" if x == "ddc" else "cDSTC7")(args.d) + "/train.txt"
    )
    val = "data/" + (lambda x: "cDDC" if x == "ddc" else "cDSTC7")(args.d) + "/val.txt"
    non_context_train = (
        "data/" + (lambda x: "DDC" if x == "ddc" else "DSTC7")(args.d) + "/train.txt"
    )
    non_context_val = (
        "data/" + (lambda x: "DDC" if x == "ddc" else "DSTC7")(args.d) + "/val.txt"
    )

    with open(train, "r") as f:
        train_lines = f.readlines()
    with open(non_context_train, "r") as f:
        non_context_train_lines = f.readlines()
    new_train_lines = [correct(line, args.d) for line in train_lines]
    assert len(train_lines) == len(new_train_lines)

    with open(val, "r") as f:
        val_lines = f.readlines()
    with open(non_context_val, "r") as f:
        non_context_val_lines = f.readlines()
    new_val_lines = [correct(line, args.d) for line in val_lines]
    assert len(val_lines) == len(new_val_lines)

    new_train = train.replace("cDDC", "NcDDC").replace("cDSTC7", "NcDSTC7")
    new_val = val.replace("cDDC", "NcDDC").replace("cDSTC7", "NcDSTC7")
    if not os.path.exists(os.path.dirname(new_train)):
        os.makedirs(os.path.dirname(new_train))
    with open(new_train, "w") as f:
        for line in new_train_lines:
            f.write(line + "\n")
    with open(new_val, "w") as f:
        for line in new_val_lines:
            f.write(line + "\n")
