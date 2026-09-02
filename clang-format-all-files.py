import pathlib
import subprocess

directories = ['include', 'src']

# Collect files
files = []
for dir in directories:
    files.extend(path.relative_to('.') for path in pathlib.Path(dir).rglob('*.[h|c]pp'))

output = subprocess.run(['clang-format-22', '-i', *files], capture_output=True)
print(output)