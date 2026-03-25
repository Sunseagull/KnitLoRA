import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List
from torch.nn.modules.module import T
from myloralib.config import KnitLoraConfig


class LoRALayer():
    def __init__(
            self,
            r: int,
            lora_alpha: int,
            lora_dropout: float,
            merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.dropout_para = lora_dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.merged = False
        self.merge_weights = merge_weights


class LoraBlock(nn.Module, LoRALayer):
    def __init__(self, in_feature, out_feature, linear_weight: torch.Tensor, lora_config: KnitLoraConfig, knit_structure, grad=True, res_flag: int = 0):
        nn.Module.__init__(self)
        LoRALayer.__init__(self, r=lora_config.rank, lora_alpha=lora_config.lora_alpha, lora_dropout=lora_config.lora_dropout,
                           merge_weights=lora_config.merge_weights)
        
        self.scaling = self.lora_alpha / self.r
        self.lora_A = nn.Parameter(linear_weight.new_zeros((self.r, in_feature)))
        self.lora_B = nn.Parameter(linear_weight.new_zeros((out_feature, self.r)))

        self.requires_grad_(grad)
        self.res_flag = res_flag
        self.knit_structure = knit_structure
        self.xa = None
        self.xb = None

    def load_lora(self, lora_a: torch.Tensor, lora_b: torch.Tensor):
        assert lora_a.shape == self.lora_A
        assert lora_b.shape == self.lora_B
        self.lora_A = lora_a.to(self.lora_A)
        self.lora_B = lora_a.to(self.lora_B)

    def jisuanA(self, x: torch.Tensor):
        return self.lora_dropout(x) @ self.lora_A.transpose(0, 1)
    
    def jisuanB(self, x: torch.Tensor):
        return (self.lora_dropout(x) @ self.lora_B.transpose(0, 1)) * self.scaling
        # return (x @ self.lora_B.transpose(0, 1)) * self.scaling
        
    def forward(self, x: torch.Tensor, pre_xa: torch.Tensor = None):
        if self.r > 0:
            if self.res_flag==3 or self.knit_structure == 2:
                cur_xa = self.lora_dropout(x) @ self.lora_A.transpose(0, 1)
                self.xa = cur_xa
                if pre_xa is None:
                    return (cur_xa @ self.lora_B.transpose(0, 1)) * self.scaling
                else:
                    return ((cur_xa + pre_xa) @ self.lora_B.transpose(0, 1)) * self.scaling
            elif self.knit_structure == 3:
                cur_xa = self.lora_dropout(x) @ self.lora_A.transpose(0, 1)
                if pre_xa is None:
                    self.xb = (cur_xa @ self.lora_B.transpose(0, 1)) * self.scaling
                    return self.xb
                else:
                    self.xb = (cur_xa @ self.lora_B.transpose(0, 1)) * self.scaling + pre_xa
                    return self.xb
            else:
                return (self.lora_dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
        else:
            return 0

    def merge(self):
        return self.lora_B @ self.lora_A * self.scaling

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

# class MultiheadAttention(nn.Module):
#     def __init__(self, embed_size, heads):
#         super(MultiheadAttention, self).__init__()
#         self.embed_size = embed_size
#         self.heads = heads
#         self.head_dim = embed_size // heads

#         assert (
#             self.head_dim * heads == embed_size
#         ), "Embedding size must be divisible by heads"

#         self.values = nn.Linear(embed_size, embed_size, bias=False)
#         self.keys = nn.Linear(embed_size, embed_size, bias=False)
#         self.queries = nn.Linear(embed_size, embed_size, bias=False)
#         self.fc_out = nn.Linear(embed_size, embed_size)

#     def forward(self, x):
#         N = x.shape[0]  # 批量大小
#         length = x.shape[1]  # 序列长度
#         value_len, key_len, query_len = length, length, length

#         # 分别对 values, keys 和 queries 进行线性变换
#         values = self.values(x)
#         keys = self.keys(x)
#         queries = self.queries(x)

#         # 重塑
#         values = values.view(N, value_len, self.heads, self.head_dim)
#         keys = keys.view(N, key_len, self.heads, self.head_dim)
#         queries = queries.view(N, query_len, self.heads, self.head_dim)

#         # 转置，使每个头的维度在最前面
#         values = values.transpose(1, 2)  # N, heads, value_len, head_dim
#         keys = keys.transpose(1, 2)      # N, heads, key_len, head_dim
#         queries = queries.transpose(1, 2)  # N, heads, query_len, head_dim

#         # 计算注意力
#         energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])  # 矩阵乘法
#         attention = F.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)  # 计算 softmax

#         out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(N, query_len, self.heads * self.head_dim)  # 组合多头

#         out = self.fc_out(out)  # 最后的线性变换
#         return out
        
class KnitLoraLinear(nn.Linear):
    
    def __init__(
            self,
            old_module: nn.Linear,
            resconfig: KnitLoraConfig,
            name: str,
            **kwargs
    ):
        nn.Linear.__init__(self, old_module.in_features, old_module.out_features, bias=(old_module.bias is not None), **kwargs)
        self.resconfig: KnitLoraConfig = resconfig
        self.merged = False
        self.cur_lora_index = resconfig.start_index
        self.r = resconfig.rank
        self.loras = nn.ModuleList()
        self.fan_in_fan_out = False

        self.name = name
        self.pre_lora = None
        self.cur_input: torch.Tensor = None
        self.cur_output: torch.Tensor = None
        self.number = -1
        self.merge_4_win = []
        self.merge_5_win = []
        self.pre2 = 5

        self.froc = -1
        self.alpha = -1
        self.froc1 = -1
        self.alpha1 = -1

        # if self.resconfig.res_flag == 1 and self.resconfig.change_structure == 0:
        #     self.temp_flag = temp_flag
        #     self.lora_list = lora_list
        #     self.prenum = 0
        #     if len(self.lora_list[self.temp_flag]) >= 1:
        #         for i in range(len(self.lora_list[self.temp_flag])-1, -1, -1):
        #             if self.lora_list[self.temp_flag][i].in_features == self.in_features and self.lora_list[self.temp_flag][i].out_features == self.out_features:
        #                 self.prenum += 1
        #             else:
        #                 break
        #     if(self.prenum == 0):
        #         self.prenum += 1
        #     self.heads = 8
        #     self.attention = MultiheadAttention(self.in_features, self.heads)
        #     self.linear_layer = nn.Linear(self.prenum*self.out_features, self.in_features, bias=True)
        #     # 初始化权重为均值0、标准差0.01的正态分布  
        #     nn.init.normal_(self.linear_layer.weight, mean=0.0, std=0.01)
        #     nn.init.zeros_(self.linear_layer.bias)    # 初始化偏置为零

        for i in range(resconfig.lora_num):
            self.loras.append(LoraBlock(self.in_features, self.out_features, old_module.weight, resconfig, self.resconfig.knit_structure, grad=True, res_flag=self.resconfig.res_flag))
        self.reset_parameters()
        self.weight = old_module.weight
        self.weight.requires_grad = False
        if old_module.bias is not None:
            self.bias = old_module.bias
            self.bias.requires_grad = False

    def change_lora(self):
        assert self.cur_lora_index + 1 < self.resconfig.lora_num, "Error: out of lora index!"
        if self.cur_lora_index == -100:
            self.cur_lora_index = 0
        else:
            self.cur_lora_index += 1
        self.loras[self.cur_lora_index].requires_grad_(True)
        return self.cur_lora_index

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'loras'):
            for i in range(self.resconfig.lora_num):
                self.loras[i].reset_parameters()

    @torch.no_grad()
    def calculate_froc(self):
        assert (self.resconfig.res_flag == 1 or self.resconfig.res_flag == 3 or self.resconfig.knit_structure == 1), "Error: calculate_froc is called in error!"
        if self.resconfig.res_flag == 1 and self.resconfig.knit_structure == 0:
            if self.resconfig.merge_flag == 3:
                temp_merge = self.weight
                for i in range(self.cur_lora_index + 1):
                    temp_merge += self.loras[i].lora_A.transpose(0, 1) @ self.loras[i].lora_B.transpose(0, 1)
                self.froc = torch.norm(temp_merge, p='fro').item()
            elif self.resconfig.merge_flag == 4:
                if len(self.merge_4_win) == 0:
                    self.froc = 0
                else:
                    self.froc = np.mean(self.merge_4_win)
            else:
                raise Exception("Error: merge_flag is wrong!")
        elif self.resconfig.knit_structure == 1:
            if self.resconfig.knit_merge_type == "dp_merge":
                temp_merge = self.weight
                for i in range(self.cur_lora_index + 1):
                    temp_merge += self.loras[i].lora_A.transpose(0, 1) @ self.loras[i].lora_B.transpose(0, 1)
                self.froc = torch.norm(temp_merge, p='fro').item()
            elif self.resconfig.knit_merge_type == "di_merge":
                if len(self.merge_4_win) == 0:
                    self.froc = 0
                else:
                    self.froc = np.mean(self.merge_4_win)
                if len(self.merge_5_win) == 0:
                    self.froc1 = 0
                else:
                    self.froc1 = np.mean(self.merge_5_win)
            else:
                raise Exception("Error: knit_merge_type is wrong!")
        elif self.resconfig.res_flag == 3:
            if self.resconfig.merge_flag == 3:
                if len(self.merge_4_win) == 0:
                    self.froc = 0
                else:
                    self.froc = np.mean(self.merge_4_win)
            elif self.resconfig.merge_flag == 4:
                if len(self.merge_4_win) == 0:
                    self.froc = 0
                else:
                    self.froc = np.mean(self.merge_4_win)
            else:
                raise Exception("Error: merge_flag is wrong!")
        else:
            raise Exception("Error: res_flag is wrong!")

    @torch.no_grad()
    def calculate_alpha(self):
        assert (self.resconfig.res_flag == 1 or self.resconfig.res_flag == 3 or self.resconfig.knit_structure == 1), "Error: calculate_alpha is called in error!"
        assert self.froc >= 0, f"Error: froc is {self.froc} in {self.name}!"
        alpha1 = self.alpha1
        if self.resconfig.res_flag == 1 and self.resconfig.knit_structure == 0:
            if self.resconfig.merge_flag == 3:
                if self.pre_lora is None or self.pre_lora.pre_lora is None:
                    alpha = 1
                else:
                    alpha = self.pre_lora.pre_lora.froc / self.pre_lora.froc
            elif self.resconfig.merge_flag == 4:
                if self.pre_lora is None or self.froc == 0 or self.pre_lora.froc == 0:
                    alpha = 1
                else:
                    alpha = self.pre_lora.froc / self.froc
            else:
                raise Exception("Error: merge_flag is wrong!")
        elif self.resconfig.knit_structure == 1:
            if self.resconfig.knit_merge_type == "dp_merge":
                if self.pre_lora is None or self.pre_lora.pre_lora is None:
                    alpha = 1
                    alpha1 = 1
                else:
                    alpha = self.pre_lora.pre_lora.froc / self.pre_lora.froc
                    
                    base_froc = self.pre_lora.froc
                    if base_froc == 0:
                        alpha1 = 1
                    else:
                        alpha1 = 0
                        temp_lora = self.pre_lora.pre_lora
                        while temp_lora is not None:
                            alpha1 += temp_lora.froc / base_froc
                            temp_lora = temp_lora.pre_lora
            elif self.resconfig.knit_merge_type == "di_merge":
                if self.pre_lora is None or self.froc == 0 or self.pre_lora.froc == 0:
                    alpha = 1
                else:
                    alpha = self.pre_lora.froc / self.froc
                if self.froc == 0 or self.froc1 == 0:
                    alpha1 = 1
                else:
                    alpha1 = self.froc1 / self.froc
            else:
                raise Exception("Error: knit_merge_type is wrong!")
        elif self.resconfig.res_flag == 3:
            if self.resconfig.merge_flag == 3:
                alpha = 0
            elif self.resconfig.merge_flag == 4:
                temp_lora = self
                alpha = 0
                index = 0
                while temp_lora.pre_lora is not None and index < self.resconfig.pre_num:
                    temp_lora = temp_lora.pre_lora
                    if self.froc == 0 or temp_lora.froc == 0:
                        temp_alpha = 1
                    else:
                        temp_alpha = temp_lora.froc / self.froc
                    alpha += temp_alpha
                    index += 1
            else:
                raise Exception("Error: merge_flag is wrong!")
        else:
            raise Exception("Error: res_flag is wrong!")
        self.alpha = alpha
        self.alpha1 = alpha1

    # def concatenate_features(self, feature_tensors):
    #     self.output_tensor: torch.Tensor = None
    #     if len(feature_tensors) != 0:
    #         # 拼接所有有效的输出张量
    #         self.output_tensor = torch.cat(feature_tensors, dim=-1)
    #         return self.linear_layer(self.output_tensor)
    #     else:
    #         return None
        
    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        result = F.linear(x, T(self.weight), bias=self.bias)
        if self.r > 0:
            if self.resconfig.res_flag == 1 and self.resconfig.knit_structure == 0:
                if self.resconfig.merge_flag != 0 and not self.training:
                    assert self.alpha >= 0, f"Error: alpha is -1 in {self.name}!"
                    result += (1 + self.alpha) * self.loras[0](x)
                else:
                    if self.resconfig.merge_flag == 4 and ((temp_norm := torch.norm(x, p='fro').item()) > 0):
                        if len(self.merge_4_win) >= self.resconfig.merge_4_len:
                            self.merge_4_win.pop(0)
                        assert temp_norm > 0, f"Error: temp_norm is {temp_norm} in {self.name}!"
                        self.merge_4_win.append(temp_norm)
                    self.cur_input = x
                    if self.pre_lora is None:
                        pre_x = x
                    else:
                        pre_x = self.pre_lora.cur_input
                    for i in range(self.cur_lora_index+1):
                        result += self.loras[i](x + pre_x)
            elif self.resconfig.knit_structure == 1:
                if self.resconfig.knit_merge_type != "none" and not self.training:
                    assert self.alpha >= 0, f"Error: alpha is -1 in {self.name}!"
                    result += (1 + self.alpha1) * self.loras[0](x)
                else:
                    self.cur_input = x
                    if self.pre_lora is None:
                        pre_x = x
                    else:
                        pre_x = self.pre_lora.mix_x
                    if self.resconfig.knit_merge_type == "di_merge" and ((temp_norm := torch.norm(x, p='fro').item()) > 0) and ((temp_norm1 := torch.norm(pre_x, p='fro').item()) > 0):
                        if len(self.merge_4_win) >= self.resconfig.merge_4_len:
                            self.merge_4_win.pop(0)
                        assert temp_norm > 0, f"Error: temp_norm is {temp_norm} in {self.name}!"
                        self.merge_4_win.append(temp_norm)
                        if len(self.merge_5_win) >= 50:
                            self.merge_5_win.pop(0)
                        assert temp_norm1 > 0, f"Error: temp_norm1 is {temp_norm1} in {self.name}!"
                        self.merge_5_win.append(temp_norm1)
                    self.mix_x = x + pre_x
                    for i in range(self.cur_lora_index+1):
                        result += self.loras[i](self.mix_x)
            elif self.resconfig.knit_structure == 2:
                cur_lora = self
                if(self.pre_lora is None):
                    temp_xa = None
                else:
                    temp_xa = torch.zeros_like(self.pre_lora.loras[0].xa)
                    count = 0
                    while(cur_lora.pre_lora is not None):
                        cur_lora = cur_lora.pre_lora
                        temp_xa += cur_lora.loras[0].jisuanA(x)
                        count+=1
                        if(count == self.pre2):
                            break
                result += self.loras[0](x, temp_xa)
            elif self.resconfig.knit_structure == 3:
                cur_lora = self
                xa = cur_lora.loras[0].jisuanA(x)
                if(self.pre_lora is None):
                    temp_xb = None
                else:
                    temp_xb = torch.zeros_like(self.pre_lora.loras[0].xb)
                    count = 0
                    while(cur_lora.pre_lora is not None):
                        cur_lora = cur_lora.pre_lora
                        temp_xb += cur_lora.loras[0].jisuanB(xa)
                        count+=1
                        if(count == self.pre2):
                            break
                result += self.loras[0](x, temp_xb)
            elif self.resconfig.res_flag == 2:
                cur_lora = self
                for i in range(self.resconfig.pre_num+1):
                    for j in range(self.cur_lora_index + 1):
                        result += cur_lora.loras[j](x)
                    if cur_lora.pre_lora is None:
                        break
                    else:
                        cur_lora = cur_lora.pre_lora
            elif self.resconfig.res_flag == 3:
                if not self.training and self.resconfig.merge_flag != 0:
                    assert self.alpha >= 0, f"Error: alpha is -1 in {self.name}!"
                    if self.resconfig.merge_flag == 3:
                        for j in range(self.cur_lora_index + 1):
                            if self.pre_lora is None:
                                temp_xa = None
                            else:
                                temp_xa = torch.zeros_like(self.pre_lora.loras[0].xa)
                                cur_lora = self
                                for i in range(self.resconfig.pre_num):
                                    cur_lora = cur_lora.pre_lora
                                    if cur_lora is None:
                                        break
                                    temp_value = cur_lora.loras[j](x)
                                    assert cur_lora.loras[j].xa is not None, f"Error: xa is None in {cur_lora.name}, this block is {self.name} when merging!"
                                    if self.froc == 0 or cur_lora.froc == 0:
                                        temp_alpha = 1
                                    else:
                                        temp_alpha = cur_lora.froc / self.froc
                                    temp_xa += cur_lora.loras[j].xa.clone() * temp_alpha
                            result += self.loras[j](x, temp_xa)
                    elif self.resconfig.merge_flag == 4:
                        result += (1 + self.alpha) * self.loras[0](x)
                    else:
                        raise Exception("Error: merge_flag is wrong!")
                else:
                    for j in range(self.cur_lora_index + 1):
                        if self.pre_lora is None:
                            temp_xa = None
                        else:
                            temp_xa = torch.zeros_like(self.pre_lora.loras[0].xa)
                            cur_lora = self
                            for i in range(self.resconfig.pre_num):
                                cur_lora = cur_lora.pre_lora
                                if cur_lora is None:
                                    break
                                assert cur_lora.loras[j].xa is not None, f"Error: xa is None in {cur_lora.name}, this block is {self.name}!"
                                temp_xa += cur_lora.loras[j].xa
                        result += self.loras[j](x, temp_xa)
                    if self.resconfig.merge_flag == 4 and ((temp_norm := torch.norm(self.loras[0].xa, p='fro').item()) > 0):
                        if len(self.merge_4_win) >= self.resconfig.merge_4_len:
                            self.merge_4_win.pop(0)
                        assert temp_norm > 0, f"Error: temp_norm is {temp_norm} in {self.name}!"
                        self.merge_4_win.append(temp_norm)
                    elif self.resconfig.merge_flag == 3 and ((temp_norm := torch.norm(x, p='fro').item()) > 0):
                        if len(self.merge_4_win) >= self.resconfig.merge_4_len:
                            self.merge_4_win.pop(0)
                        assert temp_norm > 0, f"Error: temp_norm is {temp_norm} in {self.name}!"
                        self.merge_4_win.append(temp_norm)
            elif self.resconfig.res_flag == 0:
                for i in range(self.cur_lora_index+1):
                    result += self.loras[i](x)
            else:
                raise Exception("Error: res_flag is wrong!")
        self.cur_output = result
        return result



class Linear(nn.Linear, LoRALayer):
    
    def __init__(
            self,
            in_features: int,
            out_features: int,
            r: int = 0,
            lora_alpha: int = 1,
            lora_dropout: float = 0.,
            fan_in_fan_out: bool = False,
            
            merge_weights: bool = True,
            **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                if self.r > 0:
                    self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = True

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w

        if self.r > 0 and not self.merged:
            result = F.linear(x, T(self.weight), bias=self.bias)
            result += (self.lora_dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)