from dataclasses import dataclass

@dataclass
class KnitLoraConfig:
    rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    start_index : int = -100
    target_modules: str = "q.k.v.o.f"
    lora_num: int = 1
    merge_weights: bool = True
    res_flag: int = 0
    merge_flag: int = 0
    pre_num: int = 0
    merge_4_len: int = 100

    # KnitLoRA specific parameters
    knit_structure: int = 0  # 0: None, 1: In-Dense, 2: A-Dense, 3: B-Dense
    knit_merge_type: str = "none"  # "none", "di_merge", "dp_merge"

    
    def to_json_string(self):
        return self.__dict__
