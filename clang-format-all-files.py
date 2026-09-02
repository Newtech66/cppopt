import os
import subprocess

directories = ['include', 'src']

# Collect files
files = []
for dir in directories:
    for file in os.listdir(os.fsencode(dir)):
        files.append(dir + '/' + os.fsdecode(file))

subprocess.run(['clang-format-22', '-i', *files])
