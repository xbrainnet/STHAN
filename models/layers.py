import torch
import torch.nn as nn
import torch.nn.functional as F

class AddNorm(nn.Module):
    def __init__(self, embed_dim, dropout=0.0):
        super(AddNorm, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, sublayer_output):
        res = x + sublayer_output
        res = self.dropout(res)
        return self.norm(res)

class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout=0.0):
        super(FeedForward, self).__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ff_dim, embed_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TemporalMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(TemporalMultiHeadAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.query_linear = nn.Linear(embed_dim, embed_dim)
        self.key_linear = nn.Linear(embed_dim, embed_dim)
        self.value_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        Q = self.query_linear(x)
        K = self.key_linear(x)
        V = self.value_linear(x)
        attn_output, attn_output_weights = self.multihead_attn(Q, K, V)
        return attn_output, attn_output_weights

class TemporalTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super(TemporalTransformerEncoderLayer, self).__init__()
        self.attention = TemporalMultiHeadAttention(embed_dim, num_heads)
        self.add_norm1 = AddNorm(embed_dim, dropout=0.1)
        self.feed_forward = FeedForward(embed_dim, ff_dim, dropout=0.1)
        self.add_norm2 = AddNorm(embed_dim, dropout=0.1)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        attn_output, _ = self.attention(x)
        x = self.add_norm1(x, attn_output)
        ff_output = self.feed_forward(x)
        x = self.add_norm2(x, ff_output)
        return x

class SpatialMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(SpatialMultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.sqrt_d = torch.sqrt(torch.tensor(embed_dim, dtype=torch.float32))
        self.query_linear = nn.Linear(embed_dim, embed_dim)
        self.key_linear = nn.Linear(embed_dim, embed_dim)
        self.value_linear = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, node_features, edge_features):
        node_features = node_features.permute(2, 0, 1)
        Q = self.query_linear(node_features).permute(1, 0, 2) 
        K = self.key_linear(node_features).permute(1, 0, 2) 
        V = self.value_linear(node_features).permute(1, 0, 2) 
        attention_scores = torch.einsum('qij,qkj->qik', Q, K) / self.sqrt_d  
        attention_scores = attention_scores * edge_features  
        attention_weights = F.softmax(attention_scores, dim=-1)
        node_features_updated = torch.einsum('qij,qkj->qik', attention_weights, V)  
        return node_features_updated, attention_weights

class SpatialTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, device):
        super(SpatialTransformerEncoderLayer, self).__init__()
        self.device = device
        self.dropout = 0.2
        self.l1 = nn.Linear(200, 90)  
        self.output_dim = 90
        self.transformer = None
        self.SMA = SpatialMultiHeadAttention(embed_dim, num_heads)
        self.add_norm_node1 = AddNorm(embed_dim, dropout=self.dropout)
        self.feed_forward_node = FeedForward(embed_dim, ff_dim, self.dropout)
        self.add_norm_node2 = AddNorm(embed_dim, self.dropout)
        self.add_norm_edge1 = AddNorm(embed_dim, self.dropout)
        self.feed_forward_edge = FeedForward(embed_dim, ff_dim, self.dropout)
        self.add_norm_edge2 = AddNorm(embed_dim, self.dropout)

    def forward(self, node, edge):
        x = self.l1(node)
        batch_size, num_nodes, input_dim = edge.shape
        if self.transformer is None or self.transformer.in_features != input_dim:
            self.transformer = nn.Linear(input_dim, self.output_dim).to(self.device)
        y = self.transformer(edge)

        x_output, x_attn_weights = self.SMA(x, y)
        x = self.add_norm_node1(x, x_output)
        node_ff_output = self.feed_forward_node(x)
        x = self.add_norm_node2(x, node_ff_output)

        updated_edge = torch.einsum('qij,qkj->qik', y, x_attn_weights) 
        y = self.add_norm_edge1(y, updated_edge)
        edge_ff_output = self.feed_forward_edge(y)
        y = self.add_norm_edge2(y, edge_ff_output)
        return x, y
