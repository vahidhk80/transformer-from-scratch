import math
import torch
import torch.nn as nn

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )
    
    def forward(self, input_ids):
        embeddings = self.embedding(input_ids)
        return embeddings

class PositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class SelfAttention(nn.Module):

    def __init__(self, d_model):
        super().__init__()

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

    def forward(self, x):
    
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Divide by sqrt(d_k).
        # Here d_k is simply the size of the last dimension.
        scores = scores / math.sqrt(x.size(-1))

        attention = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention, V)

        return output
    

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0, (
            "d_model must be devisible by num_heads."
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)

        self.Wo = nn.Linear(d_model, d_model)
    
    def forward(self, x):

        batch_size = x.size(0)
        seq_len = x.size(1)

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q = Q.view(batch_size,
                   seq_len,
                   self.num_heads,
                   self.head_dim)

        K = K.view(batch_size,
                   seq_len,
                   self.num_heads,
                   self.head_dim)

        V = V.view(batch_size,
                   seq_len,
                   self.num_heads,
                   self.head_dim)
        
        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)

        scores = torch.matmul(Q, K.transpose(-2, -1))

        scores = scores / math.sqrt(self.head_dim)

        attention = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention, V)

        output = output.transpose(1, 2)

        output = output.contiguous().view(
            batch_size,
            seq_len,
            self.d_model
        )

        output = self.Wo(output)

        return output

class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):

        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)

        return x

class EncoderLayer(nn.Module):

    def __init__(
            self, 
            d_model, 
            num_heads, 
            d_ff,
            dropout,
    ):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, num_heads)

        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model, d_ff)

        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):

        # Multi-Head Attention
        attn_output = self.attention(x)

        # Residual Connection + Layer Normalization 
        x = self.norm1(
            x + self.dropout1(attn_output)
        )

        # Feed Forward
        ffn_output = self.ffn(x)

        # Residual Connection + Layer Normalization
        x = self.norm2(
            x + self.dropout2(ffn_output)
        )

        return x
    
class Encoder(nn.Module):

    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        d_ff,
        dropout,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):

        for layer in self.layers:
            x = layer(x)

        return x

class TransformerClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        max_len,
        num_heads,
        num_layers,
        d_ff,
        num_classes,
        dropout=0.1,
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(
            vocab_size,
            d_model
        )

        self.position = PositionalEncoding(
            max_len,
            d_model
        )

        self.encoder = Encoder(
            num_layers,
            d_model,
            num_heads,
            d_ff,
            dropout,
        )

        self.classifier = nn.Linear(
            d_model,
            num_classes
        )

        self.embedding_dropout = nn.Dropout(dropout)

    def forward(self, input_ids):

        x = self.embedding(input_ids)

        x = self.position(x)

        x = self.embedding_dropout(x)

        x = self.encoder(x)

        x = x.mean(dim=1)

        logits = self.classifier(x)

        return logits