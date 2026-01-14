import sys
sys.path.append('.')
from data.correct_context import correct
import argparse
import tqdm

"""
read queries from stdin corresponding each line
randomly generate a prefix and print along with query in a single line with a tab
skip queries that do not meet the condition provided
"""





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inp', type=str, required = True)
    parser.add_argument('--context', action='store_true')
    args = parser.parse_args()
    args.d = "ddc" if "ddc" in args.inp.lower() else "dstc7"
    
    print(args.d)
    
    # read line by line and find intersection

    with open(args.inp, 'r') as f:
        f = f.readlines()

    output_file = args.inp.replace(".txt", "_formatted.txt")

    with open(output_file, 'w') as fw:
        for query in tqdm.tqdm(f):
            query = query.lower()
            if(args.context):
                # query = correct(query, args.d)
                breaking_sentence = query.split("\t")[-1]
                breaking_sentence = breaking_sentence.strip()
                context = query.split("\t")[0]
                context = context.strip()
                n = len(breaking_sentence)
                if n < 2:
                    continue
                for l in range(1, n):
                    if('\t'.join([''.join([context, breaking_sentence[:l]]), breaking_sentence[l:]]) + "\n" == ' h\tow are you'):
                        print("whoa")
                    fw.write('\t'.join([''.join([context, breaking_sentence[:l]]), breaking_sentence[l:]]) + "\n")
            else:
                query = query.strip()
                n = len(query)
                if n < 2:
                    continue
                for l in range(1, n):
                    fw.write('\t'.join([query[:l], query[l:]]) + "\n")


if __name__ == '__main__':
    main()
