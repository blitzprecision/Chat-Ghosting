#./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/EZEH1R8y-15FjAyCgB7-Z7gBiJsPTKk15_VpKw1sZPodWA T5_cDDC.pth
#python code/T5/range_infer.py --inp data/cDDC/seen/test_formatted.txt --out out.range.seen.cddc.t5 --ckpt "T5_cDDC.pth" --mdmax_length 128 > logs.range.seen.cddc.t5.txt --context
#python code/T5/infer.py --inp data/cDDC/seen/test_formatted.txt --out out.seen.cddc.t5 --ckpt "T5_cDDC.pth" --mdmax_length 128 > logs.seen.cddc.t5.txt --context --bs 10
#python code/T5/range_infer.py --inp data/cDDC/unseen/test_formatted.txt --out out.range.unseen.cddc.t5 --ckpt "T5_cDDC.pth" --mdmax_length 128 > logs.range.unseen.cddc.t5.txt --context
#python code/T5/infer.py --inp data/cDDC/unseen/test_formatted.txt --out out.unseen.cddc.t5 --ckpt "T5_cDDC.pth" --mdmax_length 128 > logs.unseen.cddc.t5.txt --context --bs 10
#rm T5_cDDC.pth
#python code/T5/infer.py --inp data/cDSTC7/unseen/test_formatted.txt --out out.unseen.cdstc7.t5 --ckpt "T5_cDSTC7.pth" --mdmax_length 128 > logs.unseen.t5.cdstc7.txt --model_name "t5-base" --context --bs 20
#python code/T5/infer.py --inp data/cDSTC7/seen/test_formatted.txt --out out.seen.cdstc7.t5 --ckpt "T5_cDSTC7.pth" --mdmax_length 128 > logs.seen.t5.cdstc7.txt --model_name "t5-base" --context --bs 20
#rm T5_cDDC.pth



./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/EdGLyFeEFjVGoQDMyULYZ3UBK13wauh3KfVr1oP9b_ddow GPT2_cDDC.pth
python code/GPT2/range_infer.py --inp data/cDDC/seen/test_formatted.txt --out out.range.seen.cddc.gpt2 --ckpt "GPT2_cDDC.pth" --mdmax_length 128 > logs.range.seen.cddc.gpt2.txt --context
python code/GPT2/infer.py --inp data/cDDC/seen/test_formatted.txt --out out.seen.cddc.gpt2 --ckpt "GPT2_cDDC.pth" --mdmax_length 128 > logs.seen.cddc.gpt2.txt --context --bs 10
python code/GPT2/range_infer.py --inp data/cDDC/unseen/test_formatted.txt --out out.range.unseen.cddc.gpt2 --ckpt "GPT2_cDDC.pth" --mdmax_length 128 > logs.range.unseen.cddc.gpt2.txt --context
python code/GPT2/infer.py --inp data/cDDC/unseen/test_formatted.txt --out out.unseen.cddc.gpt2 --ckpt "GPT2_cDDC.pth" --mdmax_length 128 > logs.unseen.cddc.gpt2.txt --context --bs 10
# rm GPT2_cDDC.pth



./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/sm745052_kgpian_iitkgp_ac_in/Ee8N9RbG_xhPpu_Ye4CPjxUB3Ch6X9U-zsgO4CGBgQ1_ew GPT2_cDSTC7.pth
python code/GPT2/range_infer.py --inp data/cDSTC7/seen/test_formatted.txt --out out.range.seen.cdstc7.gpt2 --ckpt "GPT2_cDSTC7.pth" --mdmax_length 128 > logs.range.seen.cdstc7.gpt2.txt --context
python code/GPT2/infer.py --inp data/cDSTC7/seen/test_formatted.txt --out out.seen.cdstc7.gpt2 --ckpt "GPT2_cDSTC7.pth" --mdmax_length 128 > logs.seen.cdstc7.gpt2.txt --context --bs 10
python code/GPT2/range_infer.py --inp data/cDSTC7/unseen/test_formatted.txt --out out.range.unseen.cdstc7.gpt2 --ckpt "GPT2_cDSTC7.pth" --mdmax_length 128 > logs.range.unseen.cdstc7.gpt2.txt --context
python code/GPT2/infer.py --inp data/cDSTC7/unseen/test_formatted.txt --out out.unseen.cdstc7.gpt2 --ckpt "GPT2_cDSTC7.pth" --mdmax_length 128 > logs.unseen.cdstc7.gpt2.txt --context --bs 10
# rm GPT2_cDSTC7.pth
