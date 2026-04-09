import torch
print("AI Engine is Ready!") if torch.cuda.is_available() else print("AI Engine is Ready on CPU!")