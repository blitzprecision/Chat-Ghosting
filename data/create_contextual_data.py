import re
import sys

def remove_trailing_punctuation(sentence):
        # Using regular expression to remove trailing punctuation
        return re.sub(r'[^\w\s]$', '', sentence)
    
if __name__=="__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]

    with open(input_file, 'r') as inp:
        with open(output_file, 'w') as out:
            for line in inp:
                new_line = remove_trailing_punctuation(line)
                out.write(new_line)
        