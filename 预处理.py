import json
import random
import numpy as np
from pathlib import Path
from itertools import batched
from transformers import AutoTokenizer


# 数据集路径
BASE_DIR = Path(__file__).resolve().parent
root = BASE_DIR / "data"

# 分词器路径
tok_dir = BASE_DIR / "minimind2_tokenizer"


def prepare(source, out_dir):

    train_path = out_dir / "hq_train.bin"
    val_path = out_dir / "hq_val.bin"

    # 避免重复处理和覆盖已有文件
    if train_path.exists() or val_path.exists():
        raise FileExistsError("输出文件已存在")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        str(tok_dir),
        local_files_only=True
    )

    # 固定随机种子
    rng = random.Random(1)

    # 统计数据
    rows = 0
    n_train = 0
    n_val = 0

    with (
        source.open("r", encoding="utf-8") as f,
        train_path.open("xb") as train,
        val_path.open("xb") as val
    ):

        # 每批处理1024行，直到整个文件读取完毕
        for step, lines in enumerate(batched(f, 1024), start=1):

            # 提取每行的文本
            texts = [
                json.loads(line)["text"]
                for line in lines
                if line.strip()
            ]

            if not texts:
                continue

            # 批量分词
            batch_ids = tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_attention_mask=False
            )["input_ids"]

            # 遍历每条分词结果
            for ids in batch_ids:

                # 转换为二进制数据
                buf = np.asarray(ids, dtype=np.uint16).tobytes()

                # 1%验证集，99%训练集
                if rng.random() < 0.01:
                    val.write(buf)
                    n_val += len(ids)

                else:
                    train.write(buf)
                    n_train += len(ids)

            rows += len(texts)

            # 打印进度
            if step % 50 == 0:
                print(f"已处理 {rows:,} 行，共 {n_train+n_val:,} 个token")

    print("数据处理完成")
    print("训练集Token数量：", n_train)
    print("验证集Token数量：", n_val)
    print("总Token数量：", n_train + n_val)


if __name__ == "__main__":
    prepare(root / "pretrain_hq.jsonl", root)
