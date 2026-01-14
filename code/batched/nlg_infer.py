import os
import argparse
from termcolor import colored
import os
from glob import glob



STATES = {0, 1, 2, 3}



ALL_JOBS = [
    ['gpt2', 'cDDC', '2', 'seen'],
    ['gpt2', 'cDDC', '4', 'seen'],
    ['gpt2', 'cDDC', 'inf', 'seen'],
    ['gpt2', 'cDSTC7', '2', 'unseen'],
    ['gpt2', 'cDSTC7', '4', 'unseen'],
    ['gpt2', 'cDSTC7', 'inf', 'unseen'],
    ['gpt2', 'cDSTC7', 'inf', 'seen'],
    ['t5', 'cDSTC7', '2', 'seen'],
    ['t5', 'cDSTC7', '4', 'seen'],
    ['t5', 'cDSTC7', 'inf', 'seen'],
    ['t5', 'cDSTC7', '2', 'unseen'],
    ['t5', 'cDSTC7', '4', 'unseen'],
    ['t5', 'cDSTC7', 'inf', 'unseen'],
    ['t5', 'cDDC', '2', 'seen'],
    ['t5', 'cDDC', '4', 'seen'],
    ['t5', 'cDDC', 'inf', 'seen'],
    ['gpt2', 'cDDC', '2', 'unseen'],
    ['gpt2', 'cDDC', '4', 'unseen'],
    ['gpt2', 'cDDC', 'inf', 'unseen'],
    ['t5', 'cDDC', '2', 'unseen'],
    ['t5', 'cDDC', '4', 'unseen'],
    ['t5', 'cDDC', 'inf', 'unseen'],
    ['gpt2', 'cDSTC7', '2', 'seen'],
    ['gpt2', 'cDSTC7', '4', 'seen'],
]




LINES_BY_DATASET = {
    'cDDC': {
        'seen': 8681,
        'unseen': 438188,
    },
    'cDSTC7': {
        'seen': 220049,
        'unseen': 216367,
    },
}




def get_outfile(job):
    model = job[0]
    dataset = job[1]
    num = job[2]
    split = job[3]
    if 'batched_outputs' not in os.listdir():
        os.mkdir('batched_outputs')
    return f"batched_outputs/out.{split}.{dataset}.{model}.c{num}".lower()




DONE = [
    job for job in ALL_JOBS if os.path.exists(get_outfile(job)) and len(open(get_outfile(job)).readlines()) >= LINES_BY_DATASET[job[1]][job[3]]
]

print(colored(f"Done jobs: {DONE}", 'green'))


def get_jobs(state):
    jobs = []
    for i in range(len(ALL_JOBS)):
        if i % len(STATES) == state and ALL_JOBS[i] not in DONE:
            jobs.append(ALL_JOBS[i])
    return jobs



MODELS_DIR_BY_STATE = {
    i: "batched_models_" + str(i) for i in STATES
}

for path in MODELS_DIR_BY_STATE.values():
    if not os.path.exists(path):
        os.mkdir(path)


JOBS_BY_STATE = {
    i: get_jobs(i) for i in STATES
}


BATCHSIZE_BY_STATE = {
    0: 4,
    1: 4,
    2: 8,
    3: 8,
}

ADDITIONAL_MODEL_CONFIG = {
    't5': {
        'infer_script': 'code/T5/infer.py',
        'model_name': 't5-base',
    },
    'gpt2': {
        'infer_script': 'code/GPT2/infer.py',
        'model_name': 'gpt2',
    }
}





CONFIG = {
    'gpt2': {
        'cDDC': {
            '2': {
                'name': 'gpt2-skanky-rust-meerkat/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/Ed9Bz0cSoNFHsCLC-WIp8ckBrCYrjD3hTuV2QFvtx2Qd5Q?e=5rTBos'
            },
            '4': {
                'name': 'gpt2-gamy-flax-numbat/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EYSbAWXi0oRMiXTqFjidezMBhHxdsdcGS5aNjBjCtx7I3Q?e=tBAuv7'
            },
            'inf': {
                'name': 'gpt2-paltry-lavender-frise/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EenzQLn7PitFpqfEW-X0_nwBJcBxEqSEb2VZQNTQGwVN2g?e=uRDyAX'
            } 
        },
        'cDSTC7':{
            '2':{
                'name': 'gpt2-gamy-chartreuse-termite/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/ETq1NHZ4Ik5BlCuqCViUX14B0QVCLGlDDAEuOKvTQqD0Gg?e=eI1FWe'
            },
            '4':{
                'name': 'gpt2-squirrely-purple-retriever/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EZAeIiFoMw1DoByl-wjmIEwBGGtUkYuyah4VMH7YGLbOpw?e=aZXmr6'
            },
            'inf':{
                'name': 'gpt2-ready-jade-shrimp/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EfdJ9bK0RqdGvVwPkD4tGcoBdSi6m2tyPYeT7j8J_KXnLg?e=3XvrIE'
            }
        }
    },
    't5': {
        'cDDC': {
            '2': {
                'name': 't5-base-muggy-amaranth-corgi/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/ET3bHi5pBpxFjQL5zFIZbEQBEVmHTYx_812c4QDZ63o9Qg?e=kqjfeH'
            },
            '4': {
                'name': 't5-base-fuzzy-lilac-insect/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EY5CretWFiJFgZLAWNqySzEBGyYKW3I-cb3A-h7fSrN-Gg?e=JCDtIo'
            },
            'inf': {
                'name': 't5-base-woozy-olivine-maltese/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/ERHsPW_yNKFIqGllujzP2FsBTB4LHpjS63jDgreFFNg-5A?e=3ctu7h'
            } 
        },
        'cDSTC7':{
            '2':{
                'name': 't5-base-hazy-vermilion-collie/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/ESKXcMqEw8ZBoyfcB_QLsAIBFTSMtV_utAQxkTVGBXH1iQ?e=fsZo9n'
            },
            '4':{
                'name': 't5-base-beady-goldenrod-termite/epoch_39.pth',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EZqkLMAiyZ9MjdZaEplYnHYBYIEVEV1axn8xxAgX-3t6OQ?e=HfaFaW'
            },
            'inf':{
                'name': 't5-base-grumpy-sapphire-barracuda',
                'url': 'https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/ESKFuKaQOYhGuf0XEtvxvz4BGqL7zI4QdkPQLlSG9vZncA?e=nsK9hg'
            }
        }
    }
}


dataset = {
    'cDDC' : {
        'seen' : 'data/NcDDC/seen/test_formatted.txt',
        'unseen' : 'data/NcDDC/unseen/test_formatted.txt'
    },
    'cDSTC7' : {
        'seen' : 'data/NcDSTC7/seen/test_formatted.txt',
        'unseen' : 'data/NcDSTC7/unseen/test_formatted.txt'
    }
}


def get_dataset_config(job):
    dataset_name = job[1]
    split = job[3]
    max_context = job[2]
    return {
        'dataset_path': dataset[dataset_name][split],
        'max_context': max_context,
        'context': 'cddc' in dataset_name.lower() or 'cddc' in dataset_name.lower()
    }



def get_model_config(job):
    model = job[0]
    dataset = job[1]
    num = job[2]
    return CONFIG[model][dataset][num]


def get_model_path(model_config, state, force = False):
    name = model_config['name']
    url = model_config['url']
    name = MODELS_DIR_BY_STATE[state] + '/' + name.replace('/', '-')
    # print(colored(f"Downloading model using {url} for {name}", 'green'))
    # if not force and os.path.exists(name):
    #     return name
    # if len(os.listdir(MODELS_DIR_BY_STATE[state])) > 0:
    #     os.system(f"rm -r {MODELS_DIR_BY_STATE[state]}/*")
    command = f"./onedrive.sh {url.split('?e=')[0]} {name}"
    print(f"Download model using command \n{colored('rm -r ' + MODELS_DIR_BY_STATE[state] + '/*', 'red')}\n{colored(command, 'yellow')}")
    # os.system(f"./onedrive.sh {url.split('?e=')[0]} {name}")
    return name

def sort_files_by_time(folder_path, oldest_first=True):
    files = glob(os.path.join(folder_path, '*'))
    files.sort(key=os.path.getmtime, reverse=not oldest_first)
    return files







def get_command(config):
    model = config['model_name']
    script = config['infer_script']
    # model_path = "hello"
    model_path = config['model_path']
    dataset_path = config['dataset_path']
    outfile = config['outfile']
    batch_size = config['batch_size']
    command = f"python {script} --inp {dataset_path} --out {outfile} --ckpt '{model_path}' --bs {batch_size} --model_name {model}"
    if 'context' in config:
        command += ' --context'
        if config['max_context'] != 'inf':
            command += f' --max_context {config["max_context"]}'
    return command



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=int, required=True)
    args = parser.parse_args()
    state = args.state
    print("number of jobs", len(JOBS_BY_STATE[state]))
    for job in JOBS_BY_STATE[state]:
        print(colored(f"Starting job {job}", 'green'))
        try:
            model_config = get_model_config(job)
            dataset_config = get_dataset_config(job)
            model_path = get_model_path(model_config, state)
            # model_path = "hello"

            config = {
                **model_config,
                **ADDITIONAL_MODEL_CONFIG[job[0]],
                **dataset_config,
                'outfile': get_outfile(job),
                'model_path': model_path,
                'batch_size': BATCHSIZE_BY_STATE[state]
            }
        except Exception as e:
            print(colored(f"Error in job {job}", 'red'))
            print(e)
            continue

        # print(config)
        command = get_command(config)
        print(colored(command, 'yellow'))
        # status = os.system(command)
        # if status != 0:
        #     print(colored(f"Error happened in job {job}", 'red'))
        #     continue


if __name__ == '__main__':
    main()
