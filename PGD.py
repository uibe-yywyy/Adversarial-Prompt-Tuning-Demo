import torch.nn.functional as F
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.optim as optim
# from losses import partial_loss
from torch.autograd import Variable
# import torch.optim as optim
import random

lower_limit, upper_limit = 0, 1
def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)


def attack_pgd(model, X, target, prompter=None, add_prompter=None, alpha=1,
               attack_iters=2, epsilon=1, norm="l_inf",train_trades=False):
    
    alpha=alpha/255.
    epsilon=epsilon/255.
    
    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True
    
    for _ in range(attack_iters):
        _images = X + delta
        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images
        token_prompter = add_prompter() if add_prompter is not None else None
        
        if prompter is not None or token_prompter is not None:
            output, _ = model(prompted_images, token_prompter)
        else: 
            output = model(prompted_images)
        
        if train_trades:
            output_clean=model(X)
            loss=F.kl_div(F.log_softmax(output, dim=1), F.softmax(output_clean, dim=1), reduction='batchmean')
        else:    
            loss = F.cross_entropy(output, target.long())

        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()
        
    return delta


def attack_pgd_trades(model, X, target, alpha=1, attack_iters=2, epsilon=1, norm="l_inf", train_trades=False):
    alpha = alpha / 255.
    epsilon = epsilon / 255.

    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        norm_d = d_flat.norm(p=2, dim=1).view(-1, 1, 1, 1)
        rand = torch.zeros_like(norm_d).uniform_(0, 1)
        delta *= rand / (norm_d + 1e-10) * epsilon
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    for _ in range(attack_iters):
        _images = X + delta
        output_adv = model(_images)
        with torch.no_grad():
            output_clean = model(X)

        if train_trades:
            p_clean = F.softmax(output_clean, dim=1).clamp(min=1e-7, max=1.0)
            loss = F.kl_div(F.log_softmax(output_adv, dim=1), p_clean, reduction='batchmean')
        else:
            loss = F.cross_entropy(output_adv, target)

        loss.backward()
        grad = delta.grad.detach()

        if norm == "l_inf":
            delta.data = delta + alpha * torch.sign(grad)
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        elif norm == "l_2":
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            grad_norm = torch.clamp(grad_norm, min=1e-8)
            scaled_grad = grad / grad_norm
            delta.data = (delta + alpha * scaled_grad).view(delta.size(0), -1)
            delta.data = delta.data.renorm(p=2, dim=0, maxnorm=epsilon).view_as(delta)

        delta.data = clamp(delta.data, lower_limit - X, upper_limit - X)
        delta.grad.zero_()

    return delta.detach()


def attack_pgd_feature_trades(model, X, target, alpha=1, attack_iters=2, epsilon=1, norm="l_inf", train_trades=False):
    alpha = alpha / 255.
    epsilon = epsilon / 255.

    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        norm_d = d_flat.norm(p=2, dim=1).view(-1, 1, 1, 1)
        rand = torch.zeros_like(norm_d).uniform_(0, 1)
        delta *= rand / (norm_d + 1e-10) * epsilon
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    for _ in range(attack_iters):
        _images = X + delta
        output_adv, image_feat_adv = model(_images, return_feat=True)
        with torch.no_grad():
            output_clean, image_feat = model(X, return_feat=True)

        if train_trades:
            # p_clean = F.softmax(output_clean, dim=1).clamp(min=1e-7, max=1.0)
            loss = F.kl_div(F.log_softmax(image_feat_adv, dim=1), image_feat, reduction='batchmean')
        else:
            loss = F.cross_entropy(output_adv, target)

        loss.backward()
        grad = delta.grad.detach()

        if norm == "l_inf":
            delta.data = delta + alpha * torch.sign(grad)
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        elif norm == "l_2":
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            grad_norm = torch.clamp(grad_norm, min=1e-8)
            scaled_grad = grad / grad_norm
            delta.data = (delta + alpha * scaled_grad).view(delta.size(0), -1)
            delta.data = delta.data.renorm(p=2, dim=0, maxnorm=epsilon).view_as(delta)

        delta.data = clamp(delta.data, lower_limit - X, upper_limit - X)
        delta.grad.zero_()

    return delta.detach()


def attack_pgd_adpter(model, X, target, alpha=1, attack_iters=2, epsilon=1, norm="l_inf", train_trades=False):
    alpha = alpha / 255.
    epsilon = epsilon / 255.

    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        norm_d = d_flat.norm(p=2, dim=1).view(-1, 1, 1, 1)
        rand = torch.zeros_like(norm_d).uniform_(0, 1)
        delta *= rand / (norm_d + 1e-10) * epsilon
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    for _ in range(attack_iters):
        _images = X + delta
        output_adv, image_feat_adv, logit_adv = model(_images, return_feat=True)
        with torch.no_grad():
            output_clean, image_feat, logit = model(X, return_feat=True)

        if train_trades:
            # p_clean = F.softmax(output_clean, dim=1).clamp(min=1e-7, max=1.0)
            loss = F.kl_div(F.log_softmax(logit_adv, dim=1), F.softmax(logit, dim=1), reduction='batchmean')
        else:
            loss = F.cross_entropy(logit_adv, target)

        loss.backward()
        grad = delta.grad.detach()

        if norm == "l_inf":
            delta.data = delta + alpha * torch.sign(grad)
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        elif norm == "l_2":
            grad_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            grad_norm = torch.clamp(grad_norm, min=1e-8)
            scaled_grad = grad / grad_norm
            delta.data = (delta + alpha * scaled_grad).view(delta.size(0), -1)
            delta.data = delta.data.renorm(p=2, dim=0, maxnorm=epsilon).view_as(delta)

        delta.data = clamp(delta.data, lower_limit - X, upper_limit - X)
        delta.grad.zero_()

    return delta.detach()


def attack_pgd_l1(model, X, target, prompter=None, add_prompter=None, alpha=1,
               attack_iters=2, epsilon=1, norm="l_inf",train_trades=False):
    
    alpha=alpha/255.
    epsilon=epsilon/255.
    
    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True
    
    last_adv_image = X

    for _ in range(attack_iters):
        _images = X + delta

        # (\alpha)x^{'}_{t-1}+(1-\alpha)x^{'}_{t}
        images_clone = X.clone()
        samples = []
        loss_list = []
        for sa in range(5):
            samples.append(random.randint(1, 100))
        for sample in samples:
            adv_image = (sample/100)*last_adv_image + ((1-samples)/100)*adv_image
            model.zero_gard()
            with torch.enable_grad():
                loss_tmp = torch.tensor(0.0, dtype=torch.float32).to(device)

                loss_tmp = F.cross_entropy(output, target.long())

        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images
        token_prompter = add_prompter() if add_prompter is not None else None
        
        if prompter is not None or token_prompter is not None:
            output, _ = model(prompted_images, token_prompter)
        else: 
            output = model(prompted_images)
        
        if train_trades:
            output_clean=model(X)
            loss=F.kl_div(F.log_softmax(output, dim=1), F.softmax(output_clean, dim=1), reduction='batchmean')
        else:    
            loss = F.cross_entropy(output, target.long())

        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()
        
    return delta


def attack_pgd_l2(model, X, target, prompter=None, add_prompter=None, alpha=1,
               attack_iters=2, epsilon=1, norm="l_inf",train_trades=False, lamb=0):
    
    alpha=alpha/255.
    epsilon=epsilon/255.
    
    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True
    
    original_image = X

    for _ in range(attack_iters):
        _images = X + delta

        # (\lambda)x_{t-1}+(1-\lambda)x^{'}_{t}
        images_clone = X.clone()
        _images = lamb * original_image + (1-lamb)*_images

        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images
        token_prompter = add_prompter() if add_prompter is not None else None
        
        if prompter is not None or token_prompter is not None:
            output, _ = model(prompted_images, token_prompter)
        else: 
            output = model(prompted_images)
        
        if train_trades:
            output_clean=model(X)
            loss=F.kl_div(F.log_softmax(output, dim=1), F.softmax(output_clean, dim=1), reduction='batchmean')
        else:    
            loss = F.cross_entropy(output, target.long())

        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()
        
    return delta