import psutil
import torch
import transformers
import sys 
import shutil

print(f"Python version {sys.version}")

memory = psutil.virtual_memory().total / (1024.0 ** 3)
total, used, free = shutil.disk_usage("/")
gib = 1024**3

print(f"RAM in GB: {memory}")
print(f"Torch version: {torch.__version__}")
print(f"transformers version: {transformers.__version__}")
print(f"Viso: {total / gib:.2f} GiB")
print(f"Užimta: {used / gib:.2f} GiB")
print(f"Laisva: {free / gib:.2f} GiB")
print("device     :", "cuda" if torch.cuda.is_available() else "cpu")

from huggingface_hub import get_token
print("HF token present:", get_token() is not None)