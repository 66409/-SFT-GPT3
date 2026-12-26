from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from LLM import Block
from transformers import AutoTokenizer
from LLM import Net

BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_DIR = BASE_DIR / "minimind2_tokenizer"
MODEL_PATH = BASE_DIR / "GPT3-32M预训练.pth"

device="cuda"

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR,local_files_only=True)
vocab_size=len(tokenizer)


ckbt=torch.load(MODEL_PATH,map_location=device,weights_only=True)

model = Net().to(device)
model.load_state_dict(ckbt["model"])   #加载模型
model.eval()  #模型评估
token_embedding=nn.Embedding.from_pretrained(
    ckbt["token_embedding"]["weight"].float(),freeze=True).to(device)

#输入

@torch.no_grad()

def tuili(max_new_tokens=64):
    while True:
        pre = input("请输入提示词：(输入单空格则终止程序）")

        if pre == " ":
            print("GPT3推理结束")
            break

        ids = tokenizer.encode(pre, add_special_tokens=False)
        if len(ids) > 511:
            ids = ids[-511:]

        for _ in range(max_new_tokens):
            if len(ids) >= 512:
                break

            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            x = token_embedding(input_ids)
            logits = model(x)
            next_id = torch.argmax(logits[:, -1, :], dim=-1).item()

            if next_id == tokenizer.eos_token_id:
                break
            ids.append(next_id)

        print(tokenizer.decode(ids, skip_special_tokens=True))


tuili()
