## Training

```sh
accelerate launch --main_process_port 5344 --multi_gpu --num_processes 2 code/GPT2/train.py --train_data data/DSTC7/train.txt --val_data data/DSTC7/val.txt --bs 12 --wandb --eval_every 7500
```

change num process according to number of gpus provided.


```sh
python code/GPT2/infer.py --inp data/DSTC7/test_formatted.txt --out out.txt --ckpt "$folder/epoch_$epoch.pth" --bs 12
```
