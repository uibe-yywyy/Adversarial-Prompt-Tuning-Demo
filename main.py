import torch
import os
from model import *
import argparse
import sys
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import pandas as pd
from torchvision.models import resnet50, resnet18, resnet34, wide_resnet50_2
from scipy.stats import wasserstein_distance
from PGD import attack_pgd,attack_pgd_trades, attack_pgd_feature_trades, attack_pgd_adpter, attack_pgd_l2
# 数据并行
from dassl.config import get_cfg_default
from yacs.config import CfgNode as CN
from datasets.caltech101 import *
from dassl.data import DataManager
from pprint import pprint
from tqdm import tqdm
from eval import eval_ra, eval_sa
from torch.utils.tensorboard import SummaryWriter
from torch.autograd import Variable
import swanlab


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cal_FIM(model, train_loader, attack=False):
    # 计算FIM
    model.eval()
    fims = []
    for batch_idx, batch in enumerate(tqdm(train_loader)):
        inputs = batch["img"].to(device)
        label = batch["label"].to(device)
        if attack:
            delta = attack_pgd(model, inputs, label.long(), train_trades=False)
            inputs_adv = inputs + delta
            pos_outputs = model(inputs_adv, label, return_sim=True)
            loss = torch.nn.CrossEntropyLoss(reduction='mean')(pos_outputs, label.long())
        else:
            outputs = model(inputs, label, return_sim=True)
            loss = torch.nn.CrossEntropyLoss(reduction='mean')(outputs, label)
        
        model.zero_grad()
        loss.backward()

        grads = []
        for name, param in model.tuner.named_parameters():
            if param.grad is not None:
                grads.append(param.grad.view(-1))  # 展平梯度
        grads = torch.cat(grads).reshape(12,-1)
        # print(grads.shape)
        fims_layer = []
        for i in range(grads.shape[0]):
            fim = torch.outer(grads[i], grads[i])  # 外积
            # print(torch.diag(fim).shape)
            fims_layer.append(torch.diag(fim))
        fims.append(torch.stack(fims_layer))
        # print(fims[0].shape)
    # print(torch.stack(fims).shape)
    F = torch.mean(torch.stack(fims), dim=0)  # 平均 FIM
    # print(F.shape)
    return F

def train(epoch, train_loader, model, optimizer, writer=None, swanlab=None):
    model.train()
    kl_div = torch.nn.KLDivLoss(reduction='none')
    ce_loss = torch.nn.CrossEntropyLoss(reduction='mean')

    losses = AverageMeter()
    correct = 0
    correct_a = 0
    total = 0

    for batch_idx, batch in enumerate(tqdm(train_loader)):
        inputs = batch["img"].to(device)
        label = batch["label"].to(device)
        # print(inputs)
        # print(label)
        pos_outputs, _, logit = model(inputs, label, return_feat=True)
        # print(pos_outputs)
        loss = ce_loss(pos_outputs, label) + ce_loss(logit, label)

        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.update(loss.item(), inputs.size(0))
        

        predicted = pos_outputs.argmax(dim=1)
        total += label.size(0)
        correct += predicted.eq(label).cpu().sum().item()
        correct_a += logit.argmax(dim=1).eq(label).cpu().sum().item()

    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)

    if swanlab:
        swanlab.log({"acc": 100.*correct/total, "loss": losses.avg, 'grad_norm':total_norm, 'acc_adapter': 100.*correct_a/total})

    print(f"\n Loss_ce {losses.avg}")
    print("\n| Train Epoch #%d\t Train Accuracy: %.2f\n" %(epoch, 100.*correct/total))

    return 0


def train_apt(epoch, train_loader, model, optimizer, writer=None, swanlab=None, lamb=0.1):
    model.train()
    kl_div = torch.nn.KLDivLoss(reduction='batchmean')
    ce_loss = torch.nn.CrossEntropyLoss(reduction='mean')

    losses = AverageMeter()
    losses_ce = AverageMeter()
    losses_kl = AverageMeter()

    correct = 0
    total = 0

    for batch_idx, batch in enumerate(tqdm(train_loader)):
        inputs = batch["img"].to(device)
        label = batch["label"].to(device)
        pos_outputs, feat, logit = model(inputs, label, return_feat=True)
        
        # delta = attack_pgd_adpter(model, inputs, label.long(), train_trades=False)
        # delta = attack_pgd_trades(model, inputs, label.long(), train_trades=False)
        delta = attack_pgd_l2(model, inputs, label.long(), train_trades=False, lamb=lamb)
        # delta = attack_pgd_feature_trades(model, inputs, label.long(), train_trades=True)
        inputs_adv = inputs + delta

        pos_outputs_adv, feat_adv, logit_adv = model(inputs_adv, label, return_feat=True)

        loss_ce = ce_loss(pos_outputs_adv, label.long())
        loss_kl = F.kl_div(F.log_softmax(pos_outputs_adv, dim=1), F.softmax(pos_outputs.detach(), dim=1), reduction='batchmean')
        # loss_kl = F.kl_div(F.log_softmax(feat_adv, dim=1), F.softmax(feat.detach(), dim=1), reduction='batchmean')
        loss = loss_ce #+ loss_kl
        
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()
        

        losses.update(loss.item(), inputs.size(0))
        losses_ce.update(loss_ce.item(), inputs.size(0))
        losses_kl.update(loss_kl.item(), inputs.size(0))

        predicted = pos_outputs.argmax(dim=1)
        total += label.size(0)
        correct += predicted.eq(label).cpu().sum().item()

    print(f"\n Loss_ce {losses.avg}")
    print("\n| Train Epoch #%d\t Train Accuracy: %.2f\n" %(epoch, 100.*correct/total))

    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)

    if swanlab:
        swanlab.log({"acc": 100.*correct/total, "loss": losses.avg, "loss_ce":losses_ce.avg,"loss_kl":losses_kl.avg,'grad_norm':total_norm})

    return 0


def main(args):
    cfg = get_cfg_default()

    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    
    # parameter for adversarial tuning
    cfg.AT = CN()
    cfg.AT.EPS = args.eps / 255.0
    cfg.AT.ALPHA = args.alpha / 255.0
    cfg.AT.STEPS = args.steps

    # parameter for finetune
    cfg.AT = CN()
    cfg.finetune = True
    
    # default value
    cfg.finetune = False
    cfg.bias_tuning = False
    cfg.bn_tuning = False  # only for resnet
    cfg.vpt_shallow = False
    cfg.vpt_deep = False
    cfg.vpt_len = 0
    cfg.adapter = False
    cfg.adapter_dim = 0
    cfg.lora = False
    cfg.lora_dim = 0
    cfg.ssf = False
    cfg.partial = None

    cfg.vpt_deep = True
    cfg.vpt_len = 20

    # for trainer
    cfg.N_CTX = 16
    cfg.CLASS_TOKEN_POSITION = "end"

    # parameter for dataset
    cfg.DATASET.NUM_SHOTS = args.shot

    if cfg.DATASET.NAME == 'Caltech101':
        cfg.num_class = 101
        cfg.class_names = [
            'Faces', 'Faces_easy', 'Leopards', 'Motorbikes', 'accordion',
            'airplanes', 'anchor', 'ant', 'barrel', 'bass', 'beaver',
            'binocular', 'bonsai', 'brain', 'brontosaurus', 'buddha',
            'butterfly', 'camera', 'cannon', 'car_side', 'ceiling_fan',
            'cellphone', 'chair', 'chandelier', 'cougar_body', 'cougar_face',
            'crab', 'crayfish', 'crocodile', 'crocodile_head', 'cup',
            'dalmatian', 'dollar_bill', 'dolphin', 'dragonfly',
            'electric_guitar', 'elephant', 'emu', 'euphonium', 'ewer', 'ferry',
            'flamingo', 'flamingo_head', 'garfield', 'gerenuk', 'gramophone',
            'grand_piano', 'hawksbill', 'headphone', 'hedgehog', 'helicopter',
            'ibis', 'inline_skate', 'joshua_tree', 'kangaroo', 'ketch', 'lamp',
            'laptop', 'llama', 'lobster', 'lotus', 'mandolin', 'mayfly',
            'menorah', 'metronome', 'minaret', 'nautilus', 'octopus', 'okapi',
            'pagoda', 'panda', 'pigeon', 'pizza', 'platypus', 'pyramid',
            'revolver', 'rhino', 'rooster', 'saxophone', 'schooner',
            'scissors', 'scorpion', 'sea_horse', 'snoopy', 'soccer_ball',
            'stapler', 'starfish', 'stegosaurus', 'stop_sign', 'strawberry',
            'sunflower', 'tick', 'trilobite', 'umbrella', 'watch',
            'water_lilly', 'wheelchair', 'wild_cat', 'windsor_chair', 'wrench', 'yin_yang']
    
    # parameter for model
    cfg.MODEL.BACKBONE.NAME = args.backbone


    # parameter for trainer
    cfg.TRAINER.COOP = CN()
    cfg.TRAINER.COOP.N_CTX = 16  # number of context vectors
    cfg.TRAINER.COOP.CSC = False  # class-specific context
    cfg.TRAINER.COOP.CTX_INIT = ""  # initialization words
    cfg.TRAINER.COOP.PREC = "fp16"  # fp16, fp32, amp
    cfg.TRAINER.COOP.CLASS_TOKEN_POSITION = "end"  # 'middle' or 'end' or 'front'

    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new

    cfg.OPTIM.NAME = 'sgd'
    cfg.OPTIM.LR = 0.035
    cfg.OPTIM.WEIGHT_DECAY = 5e-4
    cfg.OPTIM.MOMENTUM = 0.9

    cfg.freeze()
    # print(cfg)

    # load data by datamanager
    dm = DataManager(cfg)
    train_loader = dm.train_loader_x
    val_loader = dm.val_loader
    test_loader = dm.test_loader
    # print(len(train_loader))
    # print(len(test_loader))

    # load model
    model, optimizer = load_coapt(cfg)
    model = model.to(device)
    # print(optimizer)

    # 模型训练
    # writer = SummaryWriter(f'runs/exp_{cfg.DATASET.NAME}_layer_only_adv')
    writer = None
    
    swanlab.init(
    # 设置项目名
    project="CoAPT_feat",
    
    # 设置超参数
    config={
        "learning_rate": cfg.OPTIM.LR,
        "architecture": "CLIP",
        "dataset": args.dataset,
        "epochs": args.epoch,
        "shot": args.shot
    }
    )


    for epoch in range(args.epoch):
        train(epoch, train_loader, model, optimizer, writer, swanlab)
    # # F = cal_FIM(model, train_loader, attack=False)
    model.eval()
    test_acc = eval_sa(epoch, test_loader, model, clip=True)

    eps = 1./255
    alpha = 1./255
    steps = 3
    test_acc_adv_pgd3 = eval_ra(epoch, model, test_loader, epsilon=eps, alpha=alpha, steps=steps, clip=True)
    print("\n| Test Epoch #%d\t PGD3 Accuracy: %.2f\n" %(epoch, test_acc_adv_pgd3))

    for epoch in range(args.epoch):
        train_apt(epoch, train_loader, model, optimizer, writer, swanlab, lamb=args.lamb)
    # F = cal_FIM(model, train_loader, attack=True)
    # torch.save(F, 'FIM_robust.pt')
    # writer.close()

    # for evaluation
    model.eval()
    print("<========================================>")
    print("few-shot={}, lamb={}".format(args.shot, args.lamb))

    test_acc = eval_sa(epoch, test_loader, model, clip=True)

    eps = 1./255
    alpha = 1./255
    steps = 3
    test_acc_adv_pgd3 = eval_ra(epoch, model, test_loader, epsilon=eps, alpha=alpha, steps=steps, clip=True)
    print("\n| Test Epoch #%d\t PGD3 Accuracy: %.2f\n" %(epoch, test_acc_adv_pgd3))


    # eps = 1./255
    # alpha = 1./255
    # steps = 100        
    # test_acc_adv_pgd100 = eval_ra(1, model, test_loader, epsilon=eps, alpha=alpha, steps=steps, clip=True)
    # print("\n| Test Epoch #%d\t PGD100 Accuracy: %.2f\n" %(1, test_acc_adv_pgd100))

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument(
        "--seed", type=int, default=-1, help="only positive value enables a fixed seed"
    )
    parser.add_argument("--dataset", type=str, default="caltech101", help="name of dataset")
    parser.add_argument(
        "--config-file", type=str, default="./configs/trainer/vit.yaml", help="path to config file"
    )
    parser.add_argument(
        "--dataset-config-file",
        type=str,
        default="./configs/datasets/caltech101.yaml",
        help="path to config file for dataset setup",
    )
    parser.add_argument("--backbone", type=str, default="ViT-B/16", help="name of CNN backbone")
    parser.add_argument("--eps", type=float, default=1)
    parser.add_argument("--alpha", type=float, default=2.0/3)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--shot", type=int, default=8)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--lamb", type=float, default=0.1)
    args = parser.parse_args()
    main(args)