This is an experiment codebase for training and inferening SLMs. This is just to provide a starter code to get high level understanding. Feel free to modify the code for your use-case.

**1.Conda Setup**<br>
```
>conda create --name slm python=3.9 -y
>conda activate nlg
>pip install -r requirements.txt
```
please check conda [installation](https://docs.conda.io/en/latest/miniconda.html) if you don't have conda installed.

**2.Few-shot prompting using SLMs**
We have divided the input two categories: contextual and non-contextual. For each of them we utilize the slightly modified GPT4 prompts.
- contextual input: last 5 conversations + current prefix
- non-contextual input: current prefix

We have limited input token capacity for SLMs model (e.g. 2048 tokens for Phi-2) and we need to accomodate the contextual prompt along with its few examples in the prompt and also spare some token for output generation. We followed the strategy of using only lastest 5 conversation along with prefx for contextual prompting. We have also added the argument to control max number of words to be specified in the contextual/non-contextual prompt.

a) run the following to execute the non-contextual prompting:
```
>chmod +x generate.sh
>./generate.sh
```

b) run the following to execute the contextual prompting:
```
>chmod +x contextual_generate.sh
>./contextual_generate.sh
```