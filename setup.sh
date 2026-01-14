echo "Downloading data.zip"
./onedrive.sh https://iitkgpacin-my.sharepoint.com/:u:/g/personal/anubhabmandal_kgpian_iitkgp_ac_in/EUZURMZVvYlIhkF0hf79WeUB7zqTO4K044_WkVIrd8h0XA data.zip
echo "Unzipping data.zip"
unzip data.zip
echo "Removing data.zip"
rm data.zip
conda create --name myenv python=3.8.17
python -m pip install -r requirements.txt