import pathlib
import subprocess

directories = ['include', 'src']

# Collect files
files = []
for dir in directories:
    files.extend(path.relative_to('.') for path in pathlib.Path(dir).rglob('*.[h|c]pp'))

output = subprocess.run(['clang-format-22', '-i', '-style=file', *files], stderr=True)
if output.stderr:
    print(str(output.stderr))
