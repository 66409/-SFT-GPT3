#库调用区
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
from transformers import AutoTokenizer
import json
import numpy as np
from safetensors.torch import load_file

BASE_DIR = Path(__file__).resolve().parent


"""模型结构部分"""
class Block(nn.Module):  #堆叠的块
    def __init__(self,n_heads=8,d_model=512,d_ff=2048):
        super().__init__()
        self.lorm1=nn.LayerNorm(d_model)
        self.lorm2=nn.LayerNorm(d_model)
        self.FFN=nn.Sequential(nn.Linear(d_model,d_ff),nn.GELU(),nn.Linear(d_ff,d_model))
        self.q=nn.Linear(d_model,d_model,bias=False)
        self.k=nn.Linear(d_model,d_model,bias=False)
        self.v=nn.Linear(d_model,d_model,bias=False)
        self.w=nn.Linear(d_model,d_model,bias=False)
        self.n_heads=n_heads
        self.d_model=d_model
        self.t=d_model//n_heads
    def forward(self,x):   #(B,T,d_model)
        B,T,C=x.shape
        x1=self.lorm1(x)

        # 拆分多头 (B,T,C) -> (B,T,H,D) -> (B,H,T,D)
        q=self.q(x1).view(B,T,self.n_heads,self.t).transpose(1,2)  #view可以直接改变形状和增加维度
        k=self.k(x1).view(B,T,self.n_heads,self.t).transpose(1,2)
        v=self.v(x1).view(B,T,self.n_heads,self.t).transpose(1,2)

        # 所有头并行计算因果注意力
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)

        # 合并多头 (B,H,T,D) -> (B,T,H,D) -> (B,T,C)
        a=a.transpose(1,2).contiguous().view(B,T,C)
        score=self.w(a)
        x2=score+x
        x3=self.lorm2(x2)
        x4=self.FFN(x3)
        x5=x2+x4
        return x5


class Net(nn.Module):
    def __init__(self, n_layer=8, n_vca=6400, d_model=512,max_len=512):
        super().__init__()
        # 每个 token ID 对应一个可训练的 d_model 维向量
        self.Embedding = nn.Embedding(max_len, d_model) #可学习的位置编码
        nn.init.normal_(self.Embedding.weight, mean=0, std=0.02)  #更改位置编码的初始化
        self.layers = nn.ModuleList([Block(d_model=d_model) for _ in range(n_layer)])
        self.FFN = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_vca))

    def forward(self, x):
        B,T,C=x.shape
        pos=torch.arange(T,device=x.device)
        x = x+self.Embedding(pos)  # 整数 ID (B,T) -> 向量 (B,T,d_model)
        for block in self.layers:
            x = block(x)  # 把这一层的输出传给下一层
        return self.FFN(x)  # (B,T,n_vca)

if __name__=="__main__":
    # MiniMind2 的词表有 6400 个 token，向量维度由模型的 d_model 决定
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR / "minimind2_tokenizer",
                       local_files_only=True )
    vocab_size = len(tokenizer)
    vocal=tokenizer.get_vocab()
    weight=load_file(BASE_DIR / "MiniMind2-Small-embedding.safetensors"
                     )["weight"].float()


    #超参数定义区
    #n_heads=8,d_model=512,d_ff=2048,batch=64


    #定义随机种子
    def seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    seed(1)


    """大头部分   数据处理    输出是大小为B,T，C"""
    #数据集文件大小1,63GB 行数1412103  token数4,4亿    所有行结尾标记<|im_end|>
    #训练集和测试集已经经过预处理
    #训练集形状： (432047036,) 测试集形状： (4358988,)
    #类型 <class 'numpy.memmap'> <class 'numpy.memmap'>
    train_data=np.memmap(BASE_DIR / "data" / "hq_train.bin",dtype=np.uint16,mode="r")
    val_data=np.memmap(BASE_DIR / "data" / "hq_val.bin",dtype=np.uint16,mode="r")

    def get_batch(data=train_data,B=16,T=512,device="cuda"):
        starts=np.random.randint(0,len(data)-T,size=B)  #随机取索引，参数为（下界，上界，个数）得到一个整数的16元素的列表
        batch=np.stack([data[i:i+T+1] for i in starts])   #大小为(16,)
        batch=torch.tensor(batch,dtype=torch.long,device=device)
        x=batch[:,:-1]
        y=batch[:,1:]
        return x,y  #返回的是（B，512）的token索引，也就是tokenID

    token_embedding=nn.Embedding.from_pretrained(weight,freeze=True).cuda()  #使用分词器对应的训练好的词表


    #设置定时启动
    # import time
    # from datetime import datetime
    # if not torch.cuda.is_available():
    #     raise RuntimeError("CUDA不可用，请检查运行环境")
    # # 设置训练开始时间
    # start_time = datetime(2026, 12, 21, 1, 0, 0)
    # print(f"计划训练时间：{start_time}")
    # while True:
    #     remaining = (start_time - datetime.now()).total_seconds()
    #     if remaining <= 0:
    #         break
    #     time.sleep(min(60, remaining))
    # print("时间到了，开始训练！")


    model=Net().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),
                                   lr=3e-4,betas=(0.9,0.95),eps=1e-8,weight_decay=0.1)
    model.train()

    for epoch in range(50000):
        x,y=get_batch()
        x=token_embedding(x)
        optimizer.zero_grad(set_to_none= True) #梯度清零
        logits=model(x)
        loss=F.cross_entropy(logits.reshape(-1,vocab_size),y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if (epoch+1) % 1000 == 0:
            print(f"已训练{epoch+1}轮，损失loss为{loss.item():.4f}")

            torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "token_embedding": token_embedding.state_dict(),
                    "epoch": epoch + 1,
                    "loss": loss.item()
                }, BASE_DIR / "GPT3-32M预训练.pth")

            print("模型保存成功")
