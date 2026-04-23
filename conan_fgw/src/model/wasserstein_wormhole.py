import torch 
from torch import nn
from .default_config import DefaultConfig

config = DefaultConfig()

def scaled_dot_product(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor, 
        x_covalent_nodes = None,
        weights: torch.Tensor = None, 
        scale_weights: float = 1, 
        deterministic: bool = False, 
        dropout_rate: float = 0.0
): 
    #q, k, v: [num_conformers, 4, N, 32]
    #weights: [num_conformers,1,1,N]
    
    attn_logits = torch.matmul(q, torch.permute(k, (0,1,3,2))) # [num_conformers, 4, N, N]
    attn_logits = attn_logits/torch.sqrt(torch.tensor(q.shape[-1]))

    if x_covalent_nodes is not None: 
        x_covalent_norm = x_covalent_nodes/x_covalent_nodes.norm(dim=1)[:, None]
        attn_bias = torch.mm(x_covalent_norm, x_covalent_norm.T) # [N, N]
        attn_logits = attn_logits + attn_bias[None, None, ...]
    
    if weights is not None: 
        attn_logits = attn_logits + torch.log(weights/scale_weights + torch.finfo(torch.float32).tiny)
        attn_logits = torch.where(weights == 0, -9e15, attn_logits)
        attn_logits = torch.where(weights == 1, 9e15, attn_logits)
    
    attention = torch.nn.functional.softmax(attn_logits, dim=-1)
    
    if not deterministic and dropout_rate > 0.0: 
        keep_prob = 1.0 - dropout_rate
        keep = torch.bernoulli(torch.full(attention.shape, keep_prob)).to(attention.device)
        multiplier = keep/keep_prob
        attention = attention*multiplier
    
    values = torch.matmul(attention,v)
    return values, attention

class WeightedMultiheadAttention(nn.Module): 
    def __init__(self, scale_weights=1.0): 
        super().__init__()
        self.scale_weights = scale_weights
        self.qkv_proj = nn.Linear(config.emb_dim, 3*config.emb_dim)
    def forward(self, x, weights = None, x_covalent_nodes= None, deterministic = True):
        batch_size, seq_length, _ = x.shape
        assert x.shape[-1] == config.emb_dim
        if weights is not None: 
            weights = weights[:, None, None, :]
        
        qkv = self.qkv_proj(x) #[num_conformers, N, 3*config.emb_dim]
        qkv = qkv.reshape(batch_size, seq_length, config.num_heads, -1) #here we have to make sure that emb_dim % num_heads = 0 
        qkv = torch.permute(qkv, (0,2,1,3)) # [Batch, Head, SeqLen, Dims] (num_conformers, 4, N, 96)
        q, k, v = torch.tensor_split(qkv, 3, dim= -1) # [num_conformers, 4, N, 32]

        values, attention = scaled_dot_product(q,
                                               k,
                                               v, 
                                               x_covalent_nodes = x_covalent_nodes,
                                               weights = weights, 
                                               scale_weights = self.scale_weights, 
                                               deterministic = deterministic, 
                                               dropout_rate = config.attention_dropout_rate)
        values = torch.permute(values, (0,2,1,3))
        values = values.reshape(batch_size, seq_length, config.emb_dim)

        return values

class EncoderBlock(nn.Module): 
    def __init__(self, scale_weights=1.0): 
        super().__init__()
        self.scale_weights = scale_weights
        self.mha = WeightedMultiheadAttention(scale_weights)
        self.layernorm1 = nn.LayerNorm(config.emb_dim)
        self.feedforward = nn.Sequential(nn.Linear(config.emb_dim, config.mlp_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(config.mlp_dim, config.emb_dim))
        self.layernorm2 = nn.LayerNorm(config.emb_dim)
    def forward(self, inputs, weights, x_covalent_nodes, deterministic): 
        x = self.mha(x = inputs, 
                     weights = weights, 
                     x_covalent_nodes = x_covalent_nodes,
                     deterministic = deterministic) + inputs
        x = self.layernorm1(x)
        x = x + self.feedforward(x)
        output = self.layernorm2(x)

        return output

class EncoderModel(nn.Module):
    def __init__(self, scale_weights=1.0, inp_dim=64):
        super().__init__()
        self.scale_weights = scale_weights
        self.inp_dim = inp_dim
        self.embedding = nn.Linear(inp_dim, config.emb_dim)
        self.attention_layers = nn.ModuleList([EncoderBlock(scale_weights) for i in range(config.num_layers)])
        self.feedforward = nn.Sequential(nn.Linear(config.emb_dim, config.mlp_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(config.mlp_dim, config.emb_dim))

    def forward(self, inputs, weights, x_covalent_nodes, deterministic): 
        #inputs: [num_conformers, N, 64]
        #weights: [num_conformers, N]
        x = self.embedding(inputs) # [num_conformers, N, config.emb_dim]

        for attention_layer in self.attention_layers: 
            x = attention_layer(inputs = x, 
                                weights = weights, 
                                x_covalent_nodes = x_covalent_nodes,
                                deterministic = deterministic) #shape of x right now: [num_conformers,N,128 ]

        x = torch.sum(x*weights[:,:,None], dim=1)/torch.sum(weights, dim=1, keepdim=True) # [num_conformers, 128]
        output = x + self.feedforward(x) # [num_conformers, 128]

        return output

class DecoderBlock(nn.Module): 
    def __init__(self): 
        super().__init__()
        self.mha = WeightedMultiheadAttention()
        self.layernorm1 = nn.LayerNorm(config.emb_dim)
        self.feedforward = nn.Sequential(nn.Linear(config.emb_dim, config.mlp_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(config.mlp_dim, config.emb_dim))
        self.layernorm2 = nn.LayerNorm(config.emb_dim)

    def forward(self, inputs, deterministic): 
        x = self.mha(x = inputs, 
                     deterministic = deterministic) + inputs
        x = self.layernorm1(x)
        x = x + self.feedforward(x)
        output = self.layernorm2(x)

        return output

class DecoderModel(nn.Module): 
    def __init__(self, out_seq_len, inp_dim):
        super().__init__()
        self.out_seq_len = out_seq_len
        self.inp_dim = inp_dim
        self.multiplyer = nn.Linear(config.emb_dim, config.emb_dim*out_seq_len)
        self.attention_layers = nn.ModuleList([DecoderBlock() for i in range(config.num_layers)])
        self.feedforward = nn.Sequential(nn.Linear(config.emb_dim, config.mlp_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(config.mlp_dim, config.emb_dim))
        self.layernorm = nn.LayerNorm(config.emb_dim)
        self.unembedding = nn.Linear(config.emb_dim, inp_dim)
        
    def forward(self, inputs, deterministic): 
        x = self.multiplyer(inputs).reshape(inputs.shape[0], self.out_seq_len, config.emb_dim)

        for attention_layer in self.attention_layers: 
            x = attention_layer(inputs = x, deterministic = deterministic) #shape of x right now: [num_conformers,out_seq_len,128]
        x = x + self.feedforward(x)
        x = self.layernorm(x)
        output = self.unembedding(x)

        return output

class Wormhole3d(nn.Module):
    def __init__(self, out_seq_len, inp_dim, scale_weights, scale_out, min_val, max_val, use_decoder = True, predict_pos = False): 
        super().__init__()
        self.out_seq_len = out_seq_len
        self.inp_dim = inp_dim
        self.scale_weights = scale_weights
        self.scale_out = scale_out
        self.min_val = min_val
        self.max_val = max_val
        self.use_decoder = use_decoder

        self.encoder = EncoderModel(scale_weights, inp_dim)
        if self.use_decoder:
            print('Using Decoder for point cloud reconstruction')
            if predict_pos: 
                print('Predicting coordinates of reconstructed point cloud')
                inp_dim_dec = inp_dim + 3 #must predict coordinates (x,y,z) of each point (hence plus 3)
            else: 
                inp_dim_dec = inp_dim
            self.decoder = DecoderModel(out_seq_len, inp_dim_dec)
            
            if self.scale_out: 
                print('Normalize output of Decoder to [-1,1]')
            else: 
                print('Output of Decoder is not normalized')
        else: 
            print('Disable Decoder for point cloud reconstruction')

    def encode(self, batched_data, deterministic = True):
        # input: same as forward
        # output: [num_conformers, 128]
        enc = self.encoder(inputs = batched_data['x'], weights = batched_data['prob_measure'], x_covalent_nodes= batched_data['x_covalent_nodes'], deterministic = deterministic)
        return enc

    def decode(self, enc, deterministic = True): 
        #input: [num_conformers, 128]
        #output: [num_conformers, out_seq_len, 64|67]
        dec = None
        if self.use_decoder:
            dec = self.decoder(inputs = enc, deterministic = deterministic)
            if self.scale_out: 
                dec = torch.nn.functional.sigmoid(dec)*(self.max_val-self.min_val) + self.min_val
        else: 
            print('Wormhole does not have Decoder, will return None.')

        return dec

    def forward(self, batched_data, deterministic = True):
        #x: [num_conformers, N, 64]
        #prob_measure: [num_conformers, N]
        #edge_index: [num_conformers, N, N]
        enc = self.encoder(inputs = batched_data['x'], weights = batched_data['prob_measure'], x_covalent_nodes = batched_data['x_covalent_nodes'], deterministic = deterministic)
        dec = None

        if self.use_decoder:
            dec = self.decoder(inputs = enc, deterministic = deterministic)
            if self.scale_out: 
                dec = torch.nn.functional.sigmoid(dec)*(self.max_val-self.min_val) + self.min_val

        return (enc, dec)
