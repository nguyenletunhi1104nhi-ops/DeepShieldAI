"""Small full-face fine-tune: frozen prefix through bn3, learn conv4 + classifier."""
import torch


def prefix_features(model, batch):
    x=model.fea_part1(batch)
    x=model.fea_part2(x)
    x=model.fea_part3(x)
    x=model.fea_part4(x)
    return model.relu(model.bn3(model.conv3(x)))


def tail_logits(model, features):
    return model.classifier(model.bn4(model.conv4(features)))


def configure_tail(model):
    model.requires_grad_(False).eval()
    model.conv4.requires_grad_(True)
    model.last_linear.requires_grad_(True)
    return [{'params':list(model.conv4.parameters()),'lr':1e-5},
            {'params':list(model.last_linear.parameters()),'lr':1e-4}]
