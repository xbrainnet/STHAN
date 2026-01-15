import torch
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score, confusion_matrix

def test(model, datasets_test, device, k, gama):
    eval_loss = 0
    eval_acc = 0
    pre_all = []
    labels_all = []
    pro_all = []
    model.eval()
    with torch.no_grad():
        for feature, dtw_features, label in datasets_test:
            feature, dtw_features, label = feature.to(device), dtw_features.to(device), label.to(device)
            feature = feature.float()
            dtw_features = dtw_features.float()
            label = label.long()
            
            out = model(feature, dtw_features, k)
            loss1 = F.nll_loss(out, label)
            L_BNM = -torch.norm(out, 'nuc')
            loss = loss1 + gama * L_BNM
            
            eval_loss += float(loss)
            _, pred = out.max(1)
            num_correct = (pred == label).sum()
            acc = int(num_correct) / feature.shape[0]
            eval_acc += acc
            
            pre_all.extend(pred.cpu().numpy())
            labels_all.extend(label.cpu().numpy())
            pro_all.extend(out[:, 1].cpu().numpy())

    tn, fp, fn, tp = confusion_matrix(labels_all, pre_all).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    eval_acc_epoch = accuracy_score(labels_all, pre_all)
    my_auc = roc_auc_score(labels_all, pro_all)
    precision = precision_score(labels_all, pre_all, zero_division=0)
    recall = recall_score(labels_all, pre_all, zero_division=0)
    f1 = f1_score(labels_all, pre_all, zero_division=0)

    return (eval_loss, eval_acc, eval_acc_epoch, specificity, sensitivity, 
            f1, my_auc, precision, recall, labels_all, pro_all)
