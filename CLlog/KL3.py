import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from DataLoader import create_loaders, DiGCN
from Graph_Transformer_Networks import GraphTransformerNetwork

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载数据
data_name = 'BGL'  # 替换为你的实际数据集名称
train_loader, test_loader, num_features, train_dataset, test_dataset, dataset_raw = create_loaders(data_name,
                                                                                                   batch_size=64)

# 初始化模型1为DiGCN模型
model1 = DiGCN(nfeat=num_features, nhid=64, nlayer=2, dropout=0.5, out_dim=1).to(device)
optimizer1 = Adam(model1.parameters(), lr=0.001, weight_decay=5e-4)

# 初始化模型2为Graph Transformer Network模型
model2 = GraphTransformerNetwork(in_channels=num_features, hidden_channels=64, out_channels=1).to(device)
optimizer2 = Adam(model2.parameters(), lr=0.001, weight_decay=5e-4)


# 定义训练函数
def train(model, optimizer, loader, other_model):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data).view(-1)  # 将输出调整为标量
        loss = F.binary_cross_entropy_with_logits(output, data.y.float())

        # 获取另一个模型的输出
        other_output = other_model(data).view(-1)
        distillation_loss = F.kl_div(
            F.logsigmoid(output),  # 使用logsigmoid计算KL散度损失
            F.sigmoid(other_output),
            reduction='batchmean'
        )
        loss += distillation_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def test(model, loader):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data = data.to(device)
        output = torch.sigmoid(model(data)).view(-1)  # 使用sigmoid将输出调整为概率值
        pred = (output > 0.5).float()
        correct += pred.eq(data.y.float()).sum().item()
        total += len(data.y)
    return correct / total


# 训练循环
for epoch in range(1, 201):
    loss1 = train(model1, optimizer1, train_loader, model2)
    loss2 = train(model2, optimizer2, train_loader, model1)
    train_acc1 = test(model1, train_loader)
    test_acc1 = test(model1, test_loader)
    train_acc2 = test(model2, train_loader)
    test_acc2 = test(model2, test_loader)
    print(
        f'Epoch: {epoch:03d}, Model1 Loss: {loss1:.4f}, Model1 Train Acc: {train_acc1:.4f}, Model1 Test Acc: {test_acc1:.4f}')
    print(
        f'Epoch: {epoch:03d}, Model2 Loss: {loss2:.4f}, Model2 Train Acc: {train_acc2:.4f}, Model2 Test Acc: {test_acc2:.4f}')

# 最终验证阶段由3_run_model.py来进行验证
test_acc = test(model1, test_loader)
print(f'Model1 Final Test Acc: {test_acc:.4f}')

test_acc = test(model2, test_loader)
print(f'Model2 Final Test Acc: {test_acc:.4f}')
