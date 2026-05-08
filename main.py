import torch
from model import GATBiLSTM, OnlineAdapter
from metrics import calculate_metrics

batch_size, seq_len, num_nodes, feat_dim = 8, 24, 10, 5
x_seq = torch.randn(batch_size, seq_len, num_nodes, feat_dim)
edge_index = torch.randint(0, num_nodes, (2, 50))
y = torch.randn(batch_size, seq_len, 1)

model = GATBiLSTM()
adapter = OnlineAdapter(model)

pred = model(x_seq, edge_index)
loss = adapter.step(pred, y)

mae, rmse, mape = calculate_metrics(y.detach().numpy(), pred.detach().numpy())

print(✅ 论文模型运行成功！)
print(fLoss {loss.4f})
print(fMAE {mae.2f})
print(fRMSE {rmse.2f})
print(fMAPE {mape.2f}%)