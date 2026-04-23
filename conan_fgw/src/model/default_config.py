from dataclasses import dataclass

@dataclass
class DefaultConfig: 
    dist_func_enc: str = 'S2'
    dist_func_dec: str = 'S2'
    eps_enc: float = 0.1
    eps_dec: float = 0.01
    lse_enc: bool = False
    lse_dec: bool = True
    coeff_dec: float = 1
    scale: str = 'min_max_total'
    factor: float = 1.0
    emb_dim: int = 64
    num_heads: int = 4
    num_layers: int = 3
    qkv_dim: int = 512
    mlp_dim: int = 512
    attention_dropout_rate: float = 0.1