import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from DataLoader import create_loaders, DiGCN
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

def calculate_metrics(model, loader):
    model.eval()
    y_true = []
    y_pred = []
    for data in loader:
        data = data.to(device)
        output = torch.sigmoid(model(data)).view(-1)
        pred = (output > 0.5).float()
        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred)
    return precision, recall, f1, ap, roc_auc

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
data_name = 'BGL'  # 替换为你的实际数据集名称
train_loader, test_loader, num_features, train_dataset, test_dataset, dataset_raw = create_loaders(data_name, batch_size=64)

model = DiGCN(nfeat=num_features, nhid=64, nlayer=2, dropout=0.5, out_dim=1).to(device)
optimizer = Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

def train(model, optimizer, loader):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data).view(-1)
        loss = F.binary_cross_entropy_with_logits(output, data.y.float())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def test(model, loader):
    model.eval()
    correct = 0
    total = 0
    y_true = []
    y_pred = []
    for data in loader:
        data = data.to(device)
        output = torch.sigmoid(model(data)).view(-1)
        pred = (output > 0.5).float()
        correct += pred.eq(data.y.float()).sum().item()
        total += len(data.y)
        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
    accuracy = correct / total
    precision, recall, f1, _, _ = calculate_metrics(model, loader)
    return accuracy, f1

best_acc = 0

with open('result_DiGCN.txt', 'w') as f:
    for epoch in range(1, 71):
        loss = train(model, optimizer, train_loader)

        train_acc, train_f1 = test(model, train_loader)
        test_acc, test_f1 = test(model, test_loader)

        # 写入结果到文件
        f.write(f'Epoch: {epoch:03d}\n')
        f.write(f'Train Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}\n')
        f.write(f'Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}\n')

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'model_best_DiGCN.pth')

        f.write(f'Best Model Test Acc: {best_acc:.4f}\n\n')

    # 输出最终测试结果
    final_test_acc, final_test_f1 = test(model, test_loader)
    f.write(f'Final Model Test Acc: {final_test_acc:.4f}, Final Model Test F1: {final_test_f1:.4f}\n')
