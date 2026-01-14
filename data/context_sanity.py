import argparse
from copy import copy
RED = "\033[91m"
RED_ = "\033[0m"


GREEN = "\033[92m"
GREEN_ = "\033[0m"

YELLOW = "\033[93m"
YELLOW_ = "\033[0m"

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inp', type=str, required = True)
    parser.add_argument('--cinp', type=str, required = True)
    parser.add_argument('--test_formatted', action='store_true')
    args = parser.parse_args()
    with open(args.inp, 'r') as f:
        inp = f.readlines()
    with open(args.cinp, 'r') as f:
        cinp = f.readlines()
    
    res_inp = copy(inp)
    res_cinp = copy(cinp)

    # print(inp[:5])
    # print(cinp[:5])
    # if len(inp) != len(cinp):
    #     print("Length mismatch")

    if args.test_formatted:
        for i in range(min(len(inp), len(cinp))):
            inp[i] = inp[i].lower()
            cinp[i] = cinp[i].lower()
            inp[i] = inp[i].strip('\n').split('\t')[-1]
            cinp[i] = cinp[i].strip('\n').split('\t')[-1]
            if inp[i] != cinp[i]:
                print(f"mismatch at index {i}")
                print(f"sent_from cinp: {GREEN}{cinp[i]}{GREEN_}")
                print(f"sent_from inp: {GREEN}{inp[i]}{GREEN_}")
                print(f"total line from inp: {YELLOW}{res_inp[i]}{YELLOW_}")
                print(f"total line from cinp: {YELLOW}{res_cinp[i]}{YELLOW_}")
                for j in range(min(len(inp[i]), len(cinp[i]))):
                    if inp[i][j] != cinp[i][j]:
                        print(f"{RED}{inp[i][j]}{RED_}", end="")
                    else:
                        print(inp[i][j], end="")
                exit(0)
    else:
        for i in range(min(len(inp), len(cinp))):
            inp[i] = inp[i].lower()
            cinp[i] = cinp[i].lower()
            if inp[i].strip() != cinp[i].split("<eou>")[-1].strip():
                print(f"mismatch at index {i}")
                # print(inp[i], cinp[i], sep="\n")
                sent = cinp[i].split("<eou>")[-1]
                inp[i] = inp[i].strip()
                print(f"sent_from cinp: {GREEN}{sent}{GREEN_}")
                print(f"sent_from inp: {GREEN}{inp[i]}{GREEN_}")
                for j in range(min(len(inp[i]), len(sent))):
                    if inp[i][j] != sent[j]:
                        print(f"{RED}{inp[i][j]}{RED_}", end="")
                    else:
                        print(inp[i][j], end="")
                exit(0)

    print("passed all tests")