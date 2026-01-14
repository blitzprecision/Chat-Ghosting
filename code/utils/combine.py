# combine seen unseen data
import os
import argparse
from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, required=True)
    args = parser.parse_args()
    x = os.listdir(args.dir)
    seen = [os.path.join(args.dir, i) for i in x if i.startswith('out.seen.')]
    unseen = [os.path.join(args.dir, i) for i in x if i.startswith('out.unseen.')]
    seen = seen[-3:]
    print(seen, unseen)
    for i in tqdm(seen):
        if(i.replace("seen", "unseen") in unseen):
            with open(i, 'r') as f:
                lines = f.readlines()
            with open(i.replace("seen", "all"), 'w') as f:
                f.writelines(lines)
            with open(i.replace("seen", "unseen"), 'r') as f:
                lines = f.readlines()
            with open(i.replace("seen", "all"), 'a') as f:
                f.writelines(lines)
        else:
            print("skipping ", i)
