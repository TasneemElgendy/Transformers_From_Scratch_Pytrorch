import torch
import torch.nn as nn
from typing import Tuple


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = x * torch.sqrt(torch.tensor(self.embedding_dim, dtype=torch.float32))
        return x
    
    
"""
PE_matrix: 2i -> even indices, 2i+1 -> odd indices
"""

class PositionalEncoding(nn.Module):
    def __init__(self, seq_len: int, embedding_dims: int, dropout: float) -> None:
        super().__init__()
        self.pe_matrix  = torch.zeros(seq_len, embedding_dims)
        self.seq_len = seq_len
        self.embedding_dims = embedding_dims
        self.sentence_positions = torch.arrange(0, self.seq_len, dtype = torch.float32)
        two_i = torch.arange(0, self.embedding_dims, step= 2, dtype= torch.float32)
        wi = torch.exp((-1 * two_i) * torch.log(10000) / self.embedding_dims)
        self.pe_matrix[:, 0::2] = torch.sin(self.sentence_positions * wi)
        self.pe_matrix[:, 1::2] = torch.cos(self.sentence_positions * wi)
        self.pe_matrix = self.pe_matrix.unsqueeze(0)
        self.register_buffer("pe_matrix", self.pe_matrix)
        self.dropout = nn.Dropout(dropout)
        return 
    
    def forward (self, x: torch.Tensor) -> torch.Tensor:
        # x shape = (batch_size, seq_len ,embeding_dim)
        x = x + self.pe_matrix[:, :x.shape[1], :].requires_grad_(False)
        x = self.dropout(x)

        return x
    
        
class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 1e-9):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))
        return
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        x  = (x - mean) / (std + self.eps)
        x = self.gamma * x + self.beta
        return x
    
class FeedForward(nn.Module):
    def __init__(self, embedding_dims :int, hidden_dims : int, dropout: float) -> None:
        super().__init__()
        self.embedding_dims = embedding_dims
        self.hidden_dims = hidden_dims
        self.dropout = nn.Dropout(dropout)
        self.layer1 = nn.Linear(self.embedding_dims, self.hidden_dims)
        self.layer2 = nn.Linear(self.hidden_dims, self.embedding_dims)

        return
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        
        return x
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim :int, h: int, dropout: float) -> None:
        super().__init__()
        self.embedding_dims = embedding_dim
        self.h = h
        self.d_k = embedding_dim // h
        assert self.embedding_dims % h == 0 , "embedding_dim must be divisible by h"
        self.w_q = nn.Linear(embedding_dim, embedding_dim)
        self.w_k = nn.Linear(embedding_dim, embedding_dim)
        self.w_v = nn.Linear(embedding_dim, embedding_dim)
        self.w_o = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        return 
    
    @ staticmethod
    def calc_attention(multi_head_q: torch.Tensor, multi_head_k: torch.Tensor, multi_head_v: torch.Tensor, src_mask : torch.Tensor, dropout_layer : nn.Dropout) -> Tuple[torch.Tensor, torch.Tensor]:
        d_k = multi_head_q.shape[-1]
        # q shape = batch_size, h, seq_len, d_k
        # k shape = batch_size, h, seq_len, d_k
        # v shape = batch_size, h, seq_len, d_k
        attention_score = torch.matmul(multi_head_q, multi_head_k.transpose(-1,-2))
        attention_score = attention_score / torch.sqrt(torch.tensor(d_k))
        
        if src_mask is not None:
            src_mask = (1 - src_mask) * -1e9
            attention_score = attention_score + src_mask   
            
        attention_score = torch.softmax(attention_score, dim=-1)
        if dropout_layer is not None:
            attention_score = dropout_layer(attention_score)        
        attention_output = torch.matmul(attention_score, multi_head_v)

        return  attention_output,attention_score
    def forward(self, q: torch.Tensor, k:torch.Tensor, v:torch.Tensor, mask:torch.Tensor)-> torch.Tensor:
        q_prime = self.w_q(q)
        k_prime = self.w_k(k)
        v_prime = self.w_v(v)
        
        #shape = batch_size, seq_len, embedding_dim
        # shape = batch_size, seq_len, h, d_k
        q_prime = q_prime.view(q_prime.shape[0], q_prime.shape[1], self.h, self.d_k).transpose(1,2)
        k_prime = k_prime.view(k_prime.shape[0], k_prime.shape[1], self.h, self.d_k).transpose(1,2)
        v_prime = v_prime.view(v_prime.shape[0], v_prime.shape[1], self.h, self.d_k).transpose(1,2)
        
        
        attention_output, attention_score= MultiHeadAttention.calc_attention(q_prime, k_prime, v_prime, src_mask=mask, dropout_layer=self.dropout)
        
        attention_output = attention_output.transpose(1, 2)
        attention_output = attention_output.contiguous().view(attention_output.shape[0], attention_output.shape[1], self.embedding_dims)
        
        output = self.w_o(attention_output)
        return output, attention_score
    
class ResidualConnection(nn.Module):
    def __init__(self, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()
        return
    
    def forward(self, x: torch.Tensor, sub_layer: nn.Module) -> torch.Tensor:
        x = x + self.dropout(sub_layer(self.norm(x)))
        return x
    
        


"""
Encoder block:
1 counstructor (MultiHeadAttention, FeedForward, ResidualConnection)
Body: assign parm to self, create 2 residual blocks with dropout

2. forward method (x, src_mask)
body : feed the input x via residual connection to self attention layer, then feed the output to the second residual connection to the feed forward layer
"""

class EncoderBlock(nn.Module):
    def __init__(self, selfAttention: MultiHeadAttention, feedforward: FeedForward, dropout: float) -> None:
        super().__init__()
        self.selfAttention = selfAttention
        self.feedforward = feedforward
        self.residual_blocks = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])
        return
    
    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.residual_blocks[0](x, lambda x: self.selfAttention(x, x, x, src_mask)[0])
        x = self.residual_blocks[1](x, self.feedforward)
        return x
    
"""
Encoder: contains all the encoder blocks
1. constructor module list of encoder blocks
    Body : assign module list ti self, create norm layer
    
2. forward : x: tensor , src_mask :tensor
    Body : loop on over all blocks and feed x and srcmask , them feed x into norm layer
"""
class Encoder(nn.Module):
    def __init__(self, encoder_blocks: nn.Module) -> None:
        super().__init__()
        self.encoder_blocks = self.encoder_blocks
        self.norm = LayerNormalization()
    def forward(self, x:torch.tensor, src_mask: torch.Tensor) -> torch.Tensor:
        for block in self.encoder_blocks:
            x = block(x, src_mask)
        
        x = self.norm(x)
        return x
    
"""
DecoderBlock:
1. constructor:  MultiHeadAttention (target_mask, MultiHeadAttention(cross attention), FeedForward, float(dropout) )
    Body : assign all param to self, create 3 blocks of residual connection with dropout as input
    
2. forward : x (decoder input) with target mask (look ahead mask ), encoder output (with src mask)

"""

class DecoderBlock(nn.Module):
    def __init__(self, selfAttention: MultiHeadAttention, crossAttention: MultiHeadAttention, forward_block: FeedForward, dropout: float) -> None:
        super().__init__()
        self.selfAttention = selfAttention
        self.crossAttention = crossAttention
        self.forward_block = forward_block
        
        self.residual_blocks = nn.ModuleList([ResidualConnection(dropout) for _ in range (3)])
        
        return
        
    def forward (self, decoder_input: torch.Tensor, trgt_mask: torch.Tensor, encoder_output : torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.residual_blocks[0](decoder_input, lambda decoder_input: self.selfAttention(decoder_input, decoder_input, decoder_input, src_mask))
        x = self.residual_blocks[1](x,lambda x : self.crossAttention(x, encoder_output, encoder_output, src_mask) )
        x = self.residual_blocks[2](x, self.forward_block)
        return x 
    
    
"""
Decoder : container contain list of decoder block
1. constructor : list of decoder blocks
Body : assign decoder list to self, create norm layer

"""

class Decoder(nn.Module):
    def __init__(self, decoder_blocks: nn.ModuleList ) -> None:
        super().__init__()   
        self.decoder_blocks = decoder_blocks
        self.norm = LayerNormalization()
        return
    
    def forward(self, x : torch.tensor, trgt_mask: torch.Tensor, encoder_outputs: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        for block in self.decoder_blocks:
            x = block(x, trgt_mask, encoder_outputs, src_mask)
            
        x = self.norm(x)
        return x
"""
projction Layer :
transform decoder output from (seq_len , embedding_dim )* (embedding_dim, vocab_size) -> (seq_len, vocab_size)
1. constructor : embedding_dim as int, vocab_size as int
    Body : create linear layer
2. Forward : decoder_output
    Body : feed decoder output via linear then log softmax for math stablity
"""


class ProjctionLayer(nn.Module):
    def __init__ (self , embedding_dim: int,vocab_size : int ) -> None:
        super().__init__()
        self.layer = nn.Linear(embedding_dim, vocab_size)
        return
        
    def forward (self, decoder_output: torch.Tensor) -> torch.Tensor:
        x = self.layer(decoder_output)
        x = torch.log_softmax(x, dim = -1)
        return x
    
"""
2. encode : x : tensor, src_mask : tensor
    x-> src_embedding -> src_position_encoding -> encoder -> encoder_output
3. decode :  x: tensor, trgt_mask: tensor, encoder_output: tensor, src_mask: tensor
    x -> tgt_embedding -> tgt_position_encoding -> decoder -> decoder_output -> projection layer -> output
"""
class Transformer(nn.Module):
    def __init__(self, encoder : Encoder,decoder: Decoder, src_embedding : InputEmbedding,src_position: PositionalEncoding, tgt_embedding: InputEmbedding, tgt_position_encoding: PositionalEncoding, projection: ProjctionLayer ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embedding = src_embedding
        self.src_position = src_position
        self.tgt_embedding = tgt_embedding
        self.tgt_position_encoding = tgt_position_encoding
        self.projection = projection
        return
    def encode(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.src_embedding(x)
        x = self.src_position(x)
        x = self.encoder(x, src_mask)
        return x
    
    def decode(self, x: torch.Tensor, trgt_mask: torch.Tensor, encoder_output: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.tgt_embedding(x)
        x = self.tgt_position_encoding(x)
        x = self.decoder(x, trgt_mask, encoder_output, src_mask)
        return x
    def project (self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)
    


def build_transformer(src_vocab_size: int, tgt_vocab_size: int,src_seq_len: int, tgt_seq_len: int, embedding_dim: int = 512, layers : int = 6, h: int = 8, hidden_dims: int= 2048,  dropout: float= 0.1) -> Transformer:
    # create src and target Input embedding 
    src_embedding = InputEmbedding(src_vocab_size, embedding_dim)
    tgt_embedding = InputEmbedding(tgt_vocab_size, embedding_dim)

    # create encoder blocks
    encoder_blocks = []
    for i in range(layers):
        attention_block = MultiHeadAttention(embedding_dim, h, dropout)
        forward_block = FeedForward(embedding_dim, hidden_dims, dropout)
        encoder_block = EncoderBlock(attention_block, forward_block, dropout)
        encoder_blocks.append(encoder_block)
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    
    # create src and target positional encoding
    src_position_encoding = PositionalEncoding(src_seq_len, embedding_dim, dropout)
    tgt_position_encoding = PositionalEncoding(tgt_seq_len, embedding_dim, dropout)
    
    # create decoder blocks
    decoder_blocks = []
    for i in range(layers):
        attention_block = MultiHeadAttention(embedding_dim, h, dropout)
        cross_attention = MultiHeadAttention(embedding_dim, h, dropout)
        forward_block = FeedForward(embedding_dim, hidden_dims, dropout)
        decoder_block = DecoderBlock(attention_block, cross_attention, forward_block, dropout)
        decoder_blocks.append(decoder_block)
    decoder = Decoder(nn.ModuleList(decoder_blocks))
    
    # create projection layer
    projection_block = ProjctionLayer(embedding_dim, tgt_vocab_size)
    
    # create transformer
    transformer = Transformer(encoder, decoder, src_embedding, src_position_encoding, tgt_embedding, tgt_position_encoding, projection_block)

    # initialize weights
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return transformer


