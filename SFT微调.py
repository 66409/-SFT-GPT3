import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from transformers import AutoTokenizer
from torch.utils.data import IterableDataset,DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from LLM import Net

BASE_DIR = Path(__file__).resolve().parent
device="cuda"
tokenizer=AutoTokenizer.from_pretrained(BASE_DIR / "minimind2_tokenizer",
    local_files_only=True)

log_path = Path(__file__).with_name("SFT训练时长.log")
pretrained_path = BASE_DIR / "GPT3-32M预训练.pth"


def log(message):
    """同时显示在控制台，并追加到脚本旁边的日志文件。"""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_until_2am():
    # 按本机时间计算。02:00 这一分钟启动就直接运行，之后启动则等到明天。
    now = datetime.now().replace(second=0, microsecond=0)
    target = now.replace(hour=2, minute=0)
    if target < now:
        target += timedelta(days=1)

    log(f"计划于 {target:%Y-%m-%d %H:%M:%S} 开始加载模型")
    while True:
        remaining = (target - datetime.now()).total_seconds()
        if remaining <= 0:
            return
        time.sleep(min(60, remaining))


def format_duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


#数据预处理
data_path=BASE_DIR / "data" / "sft_mini_512.jsonl"
def encode(text):
    return tokenizer.encode(text,add_special_tokens=False)

def oneline(message,max_len=512):
        ids = []
        labels = []

        for msg in message:
            role = msg["role"]
            content = msg["content"]

            # 分别进行分词
            header = encode(f"<|im_start|>{role}\n")
            body = encode(f"{content}<|im_end|>")
            newline = encode("\n")

            # 构建完整输入
            ids.extend(header)
            ids.extend(body)
            ids.extend(newline)

            # 身份标记不计算损失
            labels.extend([-100] * len(header))

            # 判断当前消息的身份
            if role == "assistant":
                labels.extend(body)
            else:
                labels.extend([-100] * len(body))

            # 换行符不计算损失
            labels.extend([-100] * len(newline))
        assert len(ids) == len(labels)
        x=torch.tensor(ids[:-1],dtype=torch.long)
        y=torch.tensor(labels[1:],dtype=torch.long)

        x=x[:max_len]  #截断
        y=y[:max_len]
        pad_size=max_len-len(x)
        x=F.pad(x,(0,pad_size),value=0)   #填充
        y=F.pad(y,(0,pad_size),value=-100)
        return x,y

class SFTdata(IterableDataset):
    def __init__(self,path,max_len=512):
        super().__init__()
        self.path=path
        self.max_len=max_len

    def __iter__(self):
        with open(self.path,"r",encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                message=json.loads(line)["conversations"]
                if any(not msg["content"].strip() for msg in message):
                    continue
                x,y=oneline(message,self.max_len)
                if (y != -100).any():
                    yield x,y


def main():
    # 等待前检查环境，避免到凌晨才发现缺少文件或 CUDA 不可用。
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 PyTorch 运行环境")
    for path in (Path(data_path), pretrained_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    wait_until_2am()
    log("开始加载模型")
    dataset = SFTdata(data_path)
    loader = DataLoader(dataset, batch_size=16, num_workers=0)

    # 加载预训练好的 GPT3 和词表
    GPT3 = Net().to(device)
    ckrt = torch.load(pretrained_path, map_location=device, weights_only=True)
    GPT3.load_state_dict(ckrt["model"])
    token_embedding = nn.Embedding.from_pretrained(
        ckrt["token_embedding"]["weight"], freeze=True).to(device)

    opt = optim.AdamW(GPT3.parameters(), lr=3e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    GPT3.train()
    vocal_size = len(tokenizer)

    # 等 GPU 完成初始化后再计时，排除定时等待、模型加载和最终保存。
    torch.cuda.synchronize(device)
    log("开始训练")
    start = time.perf_counter()
    status = "训练中断"
    try:
        for step, (x, y) in enumerate(loader, start=1):
            x = x.to(device)
            y = y.to(device)
            x = token_embedding(x)
            opt.zero_grad()
            logits = GPT3(x)
            loss = F.cross_entropy(logits.reshape(-1, vocal_size), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(GPT3.parameters(), max_norm=1.0)
            opt.step()
            if step == 1 or step % 100 == 0:
                loss_value = loss.item()
                elapsed = format_duration(time.perf_counter() - start)
                log(f"第 {step} 步，损失 {loss_value:.4f}，已训练 {elapsed}")

        torch.cuda.synchronize(device)
        status = "训练完成"
    finally:
        elapsed = format_duration(time.perf_counter() - start)
        log(f"{status}，训练时长 {elapsed}（时:分:秒）")

    torch.save({"model": GPT3.state_dict(),
                "token_embedding": token_embedding.state_dict()},
               BASE_DIR / "GPT3-32M预训练+SFT微调.pth")
    log("微调权重已保存")


if __name__ == "__main__":
    main()
