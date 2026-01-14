import argparse
import os


RED = "\033[91m"
_RED = "\033[0m"


FILES = [
    # "out.seen.sgp.t5",
    # "out.seen.oasst.t5",
    "out.seen.csgp.t5",
    # "out.seen.coasst.t5",
    "out.unseen.sgp.t5",
    # "out.unseen.oasst.t5",
    "out.unseen.csgp.t5",
    # "out.unseen.coasst.t5",
    "out.seen.sgp.gpt2",
    # "out.seen.oasst.gpt2",
    "out.seen.csgp.gpt2",
    # "out.seen.coasst.gpt2",
    "out.unseen.sgp.gpt2",
    # "out.unseen.oasst.gpt2",
    "out.unseen.csgp.gpt2",
    # "out.unseen.coasst.gpt2"
]


CKPT_NAME = {
    "T5": {
        "OASST": "t5-base-bluesy-charcoal-owl/epoch_16",
        "SGP": "t5-base-hazy-charcoal-moth/epoch_32",
        "cSGP": "t5-base-boozy-cerulean-shark/epoch_39",
        "cOASST": "t5-base-homely-white-oyster/epoch_9"
    },
    "GPT2": {
        "SGP": "gpt2-muzzy-seashell-terrier/epoch_16",
        "OASST": "gpt2-ready-linen-serval/epoch_21",
        "cOASST": "gpt2-lovely-tangerine-retriever/epoch_24",
        "cSGP": "gpt2-shaggy-harlequin-wolf/epoch_39"
    }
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
    "gpt2-lovely-tangerine-retriever-epoch_24.pth": "https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EdJgyAeoK1dEqqrdh-YUwWYBOnns4hY6QeSDNV1KrvDx4Q?e=eJ8zbk"
}



def get_model_link(model_name):
    """Returns the download link for a given model name."""
    return model_links.get(model_name) # Appends .pth to align with the keys.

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



# for model_name in t5_models:
#     model_link = get_model_link(t5_models[model_name].replace("/", "-") + ".pth")
#     print(f"{model_name}: {model_link}")

# for model_name in gpt2_models:
#     model_link = get_model_link(gpt2_models[model_name].replace("/", "-") + ".pth")
#     print(f"{model_name}: {model_link}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--ngpus", type=int, default=1)
    parser.add_argument("--prune", type = str, default = "*")
    args = parser.parse_args()
    pattern = args.prune
    for idx, file in enumerate(FILES):
        print(f"{RED}File {idx + 1}/{len(FILES)}{_RED}")
        name = CKPT_NAME[get_model_name(file)][get_dataset_name(file)].replace("/", "-")  + ".pth"
        link = get_model_link(name)[:-9]
        # print(link)
        cmd = f"./onedrive.sh {link} {name}"
        print(cmd)
        # os.system(cmd)
        cmd = f"python code/{get_model_name(file)}/infer.py --inp {get_test_formatted_file(file)} --out {file} --ckpt {name} --bs 4 {'--context' if has_context(file) else ''}"
        print(cmd)
        # os.system(f"python code/{get_model_name(file)}/infer.py --inp {get_test_formatted_file(file)} --out {file} --ckpt {get_model_link(file)} --bs 4 {'--context' if has_context(file) else ''}")
