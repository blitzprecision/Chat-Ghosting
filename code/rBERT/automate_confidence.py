import sys
from confidence import execute
import argparse
import os
import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--multi', action='store_true')
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument('--model_name', type=str, default="bert-base-uncased")
    parser.add_argument("--bs", type=int, default=8)
    args = parser.parse_args()

    outfiles = ['outputs/' + i for i in os.listdir('outputs') if i.startswith("out.") and not (i.endswith(".rBERT") or i.endswith(".part1") or i.endswith(".part2")) and not "cddc" in i and "ddc" in i and "range" not in i]
    print(len(outfiles), "files found", file=sys.stderr)
    c = 0;
    for outfile in tqdm.tqdm(outfiles):
        c+=1
        print("Processing", outfile, file=sys.stderr)
        print("Progress: ", c, "/", len(outfiles), file=sys.stderr)
        args.old_outfile = outfile
        args.new_outfile = outfile + ".rBERT"
        try:
            execute(args)
        except Exception as e:
            print("Error processing", outfile, file=sys.stderr)
            print(e, file=sys.stderr)