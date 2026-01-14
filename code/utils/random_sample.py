import random
import sys
def sample_lines(input_file, output_file, num_samples):
    with open(input_file, 'r', encoding='utf-8') as infile:
        lines = infile.readlines()

    # Randomly sample num_samples lines
    sampled_lines = random.sample(lines, num_samples)

    with open(output_file, 'w', encoding='utf-8') as outfile:
        outfile.writelines(sampled_lines)

# Specify the input and output file names and the number of samples
input_file = sys.argv[1]
output_file = sys.argv[2]
num_samples = 1000

# Call the function to sample lines
sample_lines(input_file, output_file, num_samples)
