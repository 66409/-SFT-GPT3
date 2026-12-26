from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from LLM import Net


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "GPT3-32M预训练+SFT微调.pth"
TOKENIZER_DIR = BASE_DIR / "minimind2_tokenizer"


def build_prompt(question, tokenizer):
    # 和 SFT微调.py 一样分段编码，最后停在助手即将回答的位置。
    parts = [
        "<|im_start|>user\n",
        f"{question}<|im_end|>",
        "\n",
        "<|im_start|>assistant\n",
    ]
    ids = []
    for text in parts:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
    return ids


@torch.inference_mode()
def generate(question, tokenizer, model, token_embedding, history=None):
    if history is None:
        history = []

    current = build_prompt(question, tokenizer)
    max_len = model.Embedding.num_embeddings  # 位置编码最多支持 512 个 token
    if len(current) >= max_len:
        return "问题太长，请缩短后再试。"

    # 每个 turn 保存一整轮问答的 token。优先保留当前问题和最近的对话。
    ids = [token for turn in history for token in turn] + current
    # 给回答预留 64 个位置，有更多空间时可以继续生成。
    while history and len(ids) + 64 > max_len:
        oldest = history.pop(0)
        del ids[:len(oldest)]

    prompt_len = len(ids)
    device = token_embedding.weight.device
    while len(ids) < max_len:
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        x = token_embedding(input_ids)
        logits = model(x)

        # 贪心解码：每次只选最后一个位置上分数最高的 token。
        next_id = logits[0, -1].argmax().item()
        if next_id == tokenizer.eos_token_id:  # <|im_end|>
            break
        ids.append(next_id)

    # 只保存本轮新增的内容，补上训练时助手回答末尾的 <|im_end|> 和换行。
    answer_ids = ids[prompt_len:]
    if answer_ids:
        ending = [tokenizer.eos_token_id] + tokenizer.encode("\n", add_special_tokens=False)
        history.append(current + answer_ids + ending)
    return tokenizer.decode(answer_ids, skip_special_tokens=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)

    # SFT 保存了两个部分，分别还原模型和词嵌入层。
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = Net()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    token_embedding = nn.Embedding.from_pretrained(
        checkpoint["token_embedding"]["weight"], freeze=True
    ).to(device)

    history = []
    print("GPT3 已就绪。输入“清空”开始新对话，输入“退出”或单个空格结束。")
    while True:
        question = input("你：")
        if question == " " or question.strip() == "退出":
            break
        if question.strip() == "清空":
            history.clear()
            print("已清空对话历史。")
            continue
        if not question.strip():
            continue
        answer = generate(question, tokenizer, model, token_embedding, history)
        print("回答：" + answer)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n对话已结束。")
