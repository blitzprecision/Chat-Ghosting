4 experiments need to be conducted in this part:

1. DDC Seen
2. DDC Unseen
3. DSTC7 Seen
4. DSTC7 Unseen

In each experiment these 2 steps need to be conducted:

## Step1: Data Preparation

```sh
cd code/ngame/ngame/run_scripts
sh prepare_data.sh ../../data/<DATASET_NAME> 128
```

``DATASET_NAME`` for each experiment is:
1. LF-DDC-seen
2. LF-DDC-unseen
3. LF-DSTC-seen
4. LF-DSTC-unseen

## Step2: Training

```sh
cd code/ngame/ngame/run_scripts
sh run_main.sh <GPU_ID> SiameseXML++ ../../data/<DATASET_NAME> <CONFIG>_<EXP_NO> 80 <CONFIG> <TRAINING MODE>
```
- replace the ``<GPU_ID>`` with the GPU you want to use
- replace the ``<EXP_NO>`` with the experiment number being run
- replace the ``<CONFIG>`` with the config for each experiment:
    1. ddc_seen
    2. ddc_unseen
    3. dstc_seen
    4. dstc_unseen
- replace the ``<DATASET_NAME>`` for each experiment is:
    1. LF-DDC-seen
    2. LF-DDC-unseen
    3. LF-DSTC-seen
    4. LF-DSTC-unseen
- replace the ``<TRAINING_MODE>`` according to requirment:
    1. siamese - this is used to train the Encoder network by Siamese training
    2. extreme - once the Siamese checkpoints are saved you can start the extreme classifier weights training
    3. predict - this is for inferencing once both the siamese and extreme classifier trainings are completed

## Inferencing (no need to run this)

```sh
python code/ngame/ngame/read_preds.py code/ngame/results/SiameseXML++/STransformer/LF-DDC-69K/v_ddc_<EXP_NO>_80/extreme
```

results will be stored in ```code/ngame/results/SiameseXML++/STransformer/<DATASET_NAME>/v_<CONFIG>_<EXP_NO>_80/extreme/```

#### NOTE: ``tst_predictions_clf.npz`` and ``tst_predictions_knn.npz`` are the required result files

test predictions JSON file will be stored in ```code/ngame/ngame/predictions.json```

model ckpts will be stored in ```code/ngame/models/SiameseXML++/STransformer/<DATASET_NAME>/v_<CONFIG>_<EXP_NO>_80/```

Checkpoint folder/files explanation:
1. ``extreme/``: contains ckpts for extreme classification model
2. ``siamese/``: contains ckpts for ngame encoder model
3. ``checkpoint_net_<epoch>.pkl``: pickle file for the model at epoch ``<epoch>``
4. ``Z.pkl``: fine-tuned intermediate model representation
