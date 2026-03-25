import os
from transformers import AutoModel, AutoTokenizer

# 设置保存模型的路径
# model_name = "meta-llama/Llama-2-7b-hf"
# save_directory = "/root/autodl-tmp/models/Llama-2-7b-hf"

model_name = "meta-llama/Llama-3.2-1B"
save_directory = "/root/autodl-tmp/work/models/Llama-3.2-1B"

# 创建目录（如果不存在）
os.makedirs(save_directory, exist_ok=True)

# 添加你的 Hugging Face Token
token = ""  # 请替换为你的实际 token

# 下载模型和分词器
try:
    model = AutoModel.from_pretrained(model_name, cache_dir=save_directory, token=token)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=save_directory, token=token)

    # 保存模型和分词器到指定路径
    model.save_pretrained(save_directory)
    tokenizer.save_pretrained(save_directory)

    print(f"模型和分词器已成功下载并保存到 {save_directory}")
except Exception as e:
    print(f"下载模型时发生错误: {e}")
