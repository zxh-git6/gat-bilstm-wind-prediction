import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATModule(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=2):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads)
        self.gat2 = GATConv(hidden_dim*heads, out_dim, heads=1)

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x

class BiLSTMModule(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.bilstm = nn.LSTM(in_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim*2, out_dim)

    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(out)

class GATBiLSTM(nn.Module):
    def __init__(self, gat_in=5, gat_hid=16, gat_out=8, lstm_hid=32, pred_len=1):
        super().__init__()
        self.gat = GATModule(gat_in, gat_hid, gat_out)
        self.bilstm = BiLSTMModule(gat_out, lstm_hid, pred_len)

    def forward(self, x_seq, edge_index):
        B, T, N, F = x_seq.shape
        out_list = []
        for t in range(T):
            x_t = x_seq[:,t].reshape(-1, F)
            h_t = self.gat(x_t, edge_index)
            h_t = h_t.reshape(B, N, -1)
            out_list.append(h_t)
        seq_feat = torch.stack(out_list, dim=1).mean(dim=2)
        pred = self.bilstm(seq_feat)
        return pred

class OnlineAdapter:
    def __init__(self, model, lr=1e-3):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def step(self, pred, y):
        loss = F.mse_loss(pred, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()