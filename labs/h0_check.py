import sys
import torch
import transformers

print("python     :", sys.version.split()[0])
print("torch      :", torch.__version__)
print("cuda avail :", torch.cuda.is_available())
print("device     :", "cuda" if torch.cuda.is_available() else "cpu")
print("transformers:", transformers.__version__)