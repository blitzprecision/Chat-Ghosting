import argparse

def compare_files(file1_path, file2_path):
    with open(file1_path, 'r') as file1, open(file2_path, 'r') as file2:
        file1_lines = file1.readlines()
        file2_lines = file2.readlines()

        # Get the maximum number of lines to handle files of different lengths
        max_lines = max(len(file1_lines), len(file2_lines))

        for i in range(max_lines):
            # Retrieve lines with empty string as default if one file is shorter
            line1 = file1_lines[i].strip() if i < len(file1_lines) else ""
            line2 = file2_lines[i].strip() if i < len(file2_lines) else ""

            if line1 != line2:
                print(f"Line {i + 1} differs:")
                print(f"File 1: {line1}")
                print(f"File 2: {line2}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compare two files line by line and print the differences.")
    parser.add_argument('--file1', type=str, help="Path to the first file")
    parser.add_argument('--file2', type=str, help="Path to the second file")
    
    args = parser.parse_args()
    
    compare_files(args.file1, args.file2)
