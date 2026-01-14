import argparse
import string
import os

def add_context(line, context_by_query):
    key = ''.join(line.split('\t'))
    if key not in context_by_query:
        print(f"KeyError: '{key}' not found in context_by_query")
        return "CONTEXT_NOT_FOUND\t" + line 
    return context_by_query[key] + line.split('\t')[0] + '\t' + line.split('\t')[1]


def strip_last_punctuation(text):
    if text and text[-1] in string.punctuation + '‘’。':
        return text[:-1]
    return text


if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--d', type=str, required=True, help='data ddc / dstc7')
    argparser.add_argument('--s', type=str, required=True, help = 'split s / u / a')
    args = argparser.parse_args()
    test_formatted = 'data/' + (lambda x: 'DDC' if x == 'ddc' else 'DSTC7')(args.d) + (lambda x: '/seen' if x == 's' else '/unseen' if x == 'u' else '/all')(args.s) + '/test_formatted.txt'
    context_file = 'data/' + (lambda x: 'cDDC' if x == 'ddc' else 'cDSTC7')(args.d) + '/test.txt'
    # print(test_formatted)
    # print(context_file)
    
    context_by_query = {}
    with open(context_file, 'r') as f:
        for line in f:
            # line = line.strip()
            # print(line)
            line = line.lower()
            context = line.split('\t')[0]
            query = line.split('\t')[1]
            #strip trailing punctiuation
            query = query.strip()
            # if args.d == 'ddc':
            #     query = strip_last_punctuation(query)
            query = query.strip()
            # print(query)
            # if("food here deserves its reputation" in line):
            #     print(line)
            #     print(query)
            context_by_query[query] = context
    
    new_lines = []
    with open(test_formatted, 'r') as f:
        for line in f:
            # pass
            # print(line.strip(), context_by_query)
            new_lines.append(add_context(line.strip(), context_by_query))
    
    new_test_file = test_formatted.replace('DDC', 'NcDDC').replace('DSTC7', 'NcDSTC7')
    # new_test_file = 'out.txt'
    if not os.path.exists(os.path.dirname(new_test_file)):
        os.makedirs(os.path.dirname(new_test_file))
    print(new_test_file)
    with open(new_test_file, 'w') as f:
        for line in new_lines:
            f.write(line + '\n')