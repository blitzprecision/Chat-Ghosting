# Chat-AutoSuggest-Project

## Models
Download NLG Models
```sh
./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/ETfTf0UgdjJBgqB7WdFlgxMB-tCBok0r_CmjXk56ihSIfA T5_DDC.pth
./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/EUwgh_juw75KnjU2fTFMw20B9DTwcC2QQlbeJ86BqmRE_g GPT2_DSTC7.pth
./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/ESqpDzxipeJFvzdiK-3LjHcBP5MJpR3Qd69HwBemweLvdw T5_DSTC7.pth
./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/EbJmeFy5vZhJlOa7GhPDIJ8BoSvGZYbQh9rlfi0b_nLXsQ GPT2_DDC.pth
```

## Installation


```sh
conda create -n myenv -python=3.8
conda activate myenv
pip install -r requirements.txt
```

## Installing pyxclib

```sh
cd code/ngame
git clone https://github.com/kunaldahiya/pyxclib.git
cd pyxclib
python3 setup.py install --user
```

## Overview
Each method is different. However, for evaluation, the final output format is same. i.e. a text file in the following format(tab separated), 

#### Threshold Prefix GT_Suffix Pred_Suffix Confidence #ofsubwords

## Training and Prediction
For each method, there is a ```README.md``` in the respective subfolder in ```code/```

## Evaluating the predictions
The following is an example to evaluate MPC method
```sh
python code/eval/eval.py --input ./eval.mpc --output ./resultsMPC.csv --model MPC
```
Note: ```model {QB, MPC}```. For Custom threshold checking, add a custom thresh_check in ```thresh_checks``` and add mapping in ```eval.py```.

## Analysis
```
python analysis/graphs.py --eval_file eval.DSTC7.static.T5 --result_file resultsDSTC7staticT5.csv --output_dir results/DSTC7_STATIC_T5
```

# Installing QueryBlazer
```
cd code
git clone https://github.com/sm745052/Queryblazer_edit Queryblazer
```
# getting perplexity 
```
python data/perplexity.py --inp data/DDC
```