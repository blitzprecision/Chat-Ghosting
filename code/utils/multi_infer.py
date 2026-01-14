import argparse
import os
import fnmatch
from multiprocessing import Pool
from tqdm import tqdm

CKPT_FOLDER = "./"
# CKPT_FOLDER = "../../mnt/"


FILES = [
    "out.seen.sgp.t5",
    "out.seen.oasst.t5",
    "out.seen.csgp.t5",
    "out.seen.coasst.t5",
    "out.unseen.sgp.t5",
    "out.unseen.oasst.t5",
    "out.unseen.csgp.t5",
    "out.unseen.coasst.t5",
    "out.seen.sgp.gpt2",
    "out.seen.oasst.gpt2",
    "out.seen.csgp.gpt2",
    "out.seen.coasst.gpt2",
    "out.unseen.sgp.gpt2",
    "out.unseen.oasst.gpt2",
    "out.unseen.csgp.gpt2",
    "out.unseen.coasst.gpt2",
]


CKPT_NAME = {
    "T5": {
        "OASST": "t5-base-bluesy-charcoal-owl/epoch_16",
        "SGP": "t5-base-hazy-charcoal-moth/epoch_32",
        "cSGP": "t5-base-boozy-cerulean-shark/epoch_39",
        "cOASST": "t5-base-homely-white-oyster/epoch_9",
    },
    "GPT2": {
        "SGP": "gpt2-muzzy-seashell-terrier/epoch_16",
        "OASST": "gpt2-ready-linen-serval/epoch_21",
        "cOASST": "gpt2-lovely-tangerine-retriever/epoch_24",
        "cSGP": "gpt2-shaggy-harlequin-wolf/epoch_39",
    },
}


model_links = {
    "t5-base-bluesy-charcoal-owl-epoch_16.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EZSwGw6qsppNnE4pZ2FofxABTShwAijEVBGhjZPdktpk0A?e=xXXBQD",
    "t5-base-hazy-charcoal-moth-epoch_39.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EUm1tukPWwZDuJdxVR7dXJ8B2ux1_dh15Tp8j7MukqELSQ?e=tWa6dM",
    "t5-base-boozy-cerulean-shark-epoch_39.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EQcNqBjz_otFn2uy7WDRfhMB87eMf9t-eEG086tMKlX5Nw?e=vA55aD",
    "gpt2-shaggy-harlequin-wolf-epoch_39.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EX0z3j6tcvVBiqgsehActFABIDyJG-Da1S54HWWSEYBwaA?e=bLyWzN",
    "t5-base-homely-white-oyster-epoch_9.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EWSQeZrkydtFl707XrjUcxIBWO5lfU0OLCJvUo-n4WIIuw?e=g6moIZ",
    "gpt2-ready-linen-serval-epoch_21.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EU7iF-J7t_5Ig_8uObYKJ0QBxB1cho4iYDljv9SovCBb9A?e=aTct90",
    "t5-base-hazy-charcoal-moth-epoch_32.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EXg_eQI_11FOtjMWVOsj9AQBUcik3hffPTD643jkrnSFcA?e=xrKcqE",
    "gpt2-muzzy-seashell-terrier-epoch_16.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/Eb686U0WNPNBnYftOauC7K8BBo0gN2recF6Qvt4x5tM8MA?e=W2Vsh4",
    "gpt2-lovely-tangerine-retriever-epoch_24.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EdJgyAeoK1dEqqrdh-YUwWYBOnns4hY6QeSDNV1KrvDx4Q?e=eJ8zbk",
}


def get_model_link(model_name):
    """Returns the download link for a given model name."""
    return model_links.get(model_name)  # Appends .pth to align with the keys.


def get_model_name(file_name):
    if "t5" in file_name:
        return "T5"
    elif "gpt2" in file_name:
        return "GPT2"
    raise ValueError("Invalid model name")


def get_split_type(file_name):
    if "unseen" in file_name:
        return "unseen"
    elif "seen" in file_name:
        return "seen"
    raise ValueError("Invalid split type")


def get_dataset_name(file_name):
    if "csgp" in file_name:
        return "cSGP"
    elif "coasst" in file_name:
        return "cOASST"
    elif "sgp" in file_name:
        return "SGP"
    elif "oasst" in file_name:
        return "OASST"
    raise ValueError("Invalid dataset name")


def get_test_formatted_file(file_name):
    dataset = get_dataset_name(file_name)
    split_type = get_split_type(file_name)
    return f"data/{dataset}/{split_type}/test_formatted.txt"


def has_context(file_name):
    return "csgp" in file_name or "coasst" in file_name


def exec(args):
    fl, args, gpu, start, end = args
    name = (
        CKPT_NAME[get_model_name(fl)][get_dataset_name(fl)].replace("/", "-") + ".pth"
    )
    outfl = fl
    if start or end:
        outfl = f"{fl}.se.{start}.{end}"
    cmd = f"export CUDA_VISIBLE_DEVICES={gpu}; python code/{get_model_name(fl)}/infer.py --inp {get_test_formatted_file(fl)} --out {outfl} --ckpt {CKPT_FOLDER}{name} --bs {args.bs} {'--context' if has_context(fl) else ''} {'--start' if start is not None else ''} {start} {'--end' if end is not None else ''} {end} {'--resume' if args.resume else ''} {'--wandb' if args.wandb else ''}"
    print(cmd)
    if args.execute:
        os.system(cmd)
    # os.system(cmd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ngpus", type=int, default=2)
    parser.add_argument("--prune", type=str, default="*")
    parser.add_argument("--nodnld", action="store_true")
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    VISIBLE_DEVICES = [i for i in range(args.ngpus)]
    pattern = args.prune
    files = [file for file in FILES if fnmatch.fnmatch(file, pattern)]
    print(files)
    for idx, file in enumerate(files):
        name = (
            CKPT_NAME[get_model_name(file)][get_dataset_name(file)].replace("/", "-")
            + ".pth"
        )
        link = get_model_link(name)[:-9]
        cmd = f"./onedrive.sh {link} {CKPT_FOLDER}{name}"
        print(cmd)
        if not args.nodnld:
            os.system(cmd)
        else:
            print("Skipping download of model")
        n_lines = len(open(get_test_formatted_file(file)).readlines())
        n_lines_per_gpu = n_lines // args.ngpus
        tasks = [
            (file, args, i, i * n_lines_per_gpu, (i + 1) * n_lines_per_gpu)
            for i in range(args.ngpus)
        ]
        print(tasks)
        with Pool(args.ngpus) as p:
            r = list(tqdm(p.imap(exec, tasks), total=args.ngpus))
