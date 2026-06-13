"""ResNet-18 multi-head attribute classifier (sleeve, neck, fabric).

This file defines the model and a fine-tuning loop; weights are not bundled.
Train on a small labeled subset (e.g. 300 labels per attribute) — the
architecture demonstrates production multi-task practice."""
from __future__ import annotations
import torch, torch.nn as nn
from torchvision import models

SLEEVE = ["sleeveless","cap","short","3/4 sleeve","full sleeve"]
NECK   = ["round neck","v neck","boat neck","square neck","collar","high neck"]
FABRIC = ["cotton","silk","georgette","chiffon","rayon","linen","velvet","net"]

class FashionMultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_f = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.sleeve = nn.Linear(in_f, len(SLEEVE))
        self.neck   = nn.Linear(in_f, len(NECK))
        self.fabric = nn.Linear(in_f, len(FABRIC))

    def forward(self, x):
        f = self.backbone(x)
        return {"sleeve": self.sleeve(f), "neck": self.neck(f), "fabric": self.fabric(f)}

def train_step(model, batch, optimizer, device):
    imgs = batch["image"].to(device)
    out = model(imgs)
    loss = sum(nn.functional.cross_entropy(out[k], batch[k].to(device)) for k in out)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return loss.item()
