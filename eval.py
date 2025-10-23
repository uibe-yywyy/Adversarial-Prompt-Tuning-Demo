from tqdm import tqdm
import torch
from torchattacks import PGD, TPGD
# from attack_pgd import attack_pgd


def eval_ra(epoch, model, dataloader, epsilon=0.03, alpha=0.01, steps=10, clip=False):
    model.eval()
    correct = 0
    total = 0
    total_preds = []
    total_targets = []

    attack = PGD(model, eps=epsilon, alpha=alpha, steps=steps)

    for batch_idx, batch in enumerate(dataloader):
        inputs = batch["img"].cuda()
        targets = batch["label"].cuda()
        adv = attack(inputs, targets)
        if clip:
            with torch.no_grad():
                outputs = model(adv, return_sim=True)
            _, predicted = outputs.max(1)
        else:
            with torch.no_grad():
                outputs = model(adv)
            _, predicted = outputs.max(1)
        
        total += targets.size(0)
        correct += predicted.eq(targets).cpu().sum().item()
        total_preds.append(predicted)
        total_targets.append(targets)

    acc = 100. * correct / total
    total_preds = torch.cat(total_preds)
    total_targets = torch.cat(total_targets)

    # print("\n| Test Epoch #%d\t Robust Accuracy: %.2f\n" %(epoch, acc))
    return acc

# Test
def eval_sa(epoch, dataloader, model, clip=False):
    model.eval()
    correct = 0
    total = 0
    total_preds = []
    total_targets = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            inputs = batch["img"].cuda()
            targets = batch["label"].cuda()
            if clip:
                outputs = model(inputs, return_sim=True)
                _, predicted = outputs.max(1)
            else:
                outputs = model(inputs)
                _, predicted = outputs.max(1)

            total += targets.size(0)
            correct += predicted.eq(targets).cpu().sum().item()
            total_preds.append(predicted)
            total_targets.append(targets)

    acc = 100. * correct / total
    total_preds = torch.cat(total_preds)
    total_targets = torch.cat(total_targets)

    print("\n| Test Epoch #%d\t Standard Accuracy: %.2f\n" %(epoch, acc))
    return acc
