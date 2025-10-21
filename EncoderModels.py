import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from Convolutions import MEfficientNet
from FormerLayers import FormerEncoder


class Gseqformer(nn.Module):
    def __init__(
            self,
            in_channels,
            labels_num=None,
            head_num=3,
            d_model=81,
            num_GeqEncoder=6,
            IRB_layers=3,
            expand=1.2,
            feature_dim=4,
            drop_connect_ratio=0.01,
            dropout=0.08,
            register_hook=False):

        super().__init__()
        self.d_model = d_model
        self.compressConv = MEfficientNet(
            in_channels,
            out_channels=d_model,
            layers=IRB_layers,
            expand=expand,
            drop_connect_rate=drop_connect_ratio)
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            # nn.Linear(512, 256),
            nn.PReLU(),
            nn.Dropout(p=0.01, inplace=True),
            nn.Linear(256, 4)
        )
        self.postionalEmb = nn.Parameter(
            nn.init.kaiming_normal_(torch.randn(1, in_channels, 502)), requires_grad=True)
        
        self.fc_proj = nn.Linear(2*d_model, d_model)

        self.gSeqEncoder = FormerEncoder(
            expand,
            head_num,
            d_model,
            pairDim=64,
            dropout=dropout,
            layers=num_GeqEncoder)
        self.word_embedding = nn.Embedding(13, 128)
        self.kraken_embedding = nn.Embedding(7, d_model)  # 0-5共6个类别
        self.mer3_embedding = nn.Embedding(66, 128)
        self.mer4_embedding = nn.Embedding(258, 128)
        self.gate_fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        # 256
        self.conv16_32 = nn.Conv1d(256, 320, kernel_size=3, stride=2, padding=1)
        # 320
        self.conv32_64 = nn.Conv1d(320, d_model, kernel_size=3, stride=2, padding=1)
        self.feature = nn.Linear(d_model, feature_dim)

        self.reg = register_hook
        if register_hook:
            self.gradient = None
            self.feature_cam = None
            self.outAtten = None
            self.handle = None

    def save_gradient(self, grad):
        self.gradient = grad.clone().detach().cpu()

    def get(self):
        self.feature_cam = self.feature_cam.clone().detach().cpu()
        if self.gradient is None:
            raise "The gradient is None."
        return self.feature_cam, self.gradient, self.outAtten.clone().detach().cpu()

    def forward_features(self, x, x_kraken, x3, x4):
        x3 = self.mer3_embedding(x3)
        x4 = self.mer4_embedding(x4)
        x = self.word_embedding(x)
        
        x = x.permute([0, 2, 1])  # B, C, L
        x3 = x3.permute([0, 2, 1])  # B, C, L
        x4 = x4.permute([0, 2, 1])  # B, C, L

        x = torch.cat([x, x3, x4], dim=1)  + self.postionalEmb

        


        x64, x32, x16 = self.compressConv(x)  # B, C, L

        eX64 = x64.permute([0, 2, 1])
        eX64 = self.gSeqEncoder(eX64)  # B,L,C
        eX64 = eX64.permute(dims=[0, 2, 1]).contiguous()  # B, C, L


        eX64 = torch.sum(eX64, dim=-1)

        kraken_emb = self.kraken_embedding(x_kraken)    # [B, 2, d_model]

        kraken_emb = kraken_emb.view(kraken_emb.size(0), -1)             # [B, 2*d_model]
        kraken_emb = self.fc_proj(kraken_emb)           # [B, d_model]



        # kraken_emb = torch.mean(kraken_emb, dim=1)     # [B, d_model]
        gate = self.gate_fc(kraken_emb)                # [B, d_model]
        eX64 = eX64 * gate          # [B, L, d_model]

      

        return self.feature(eX64)

    def forward(self, x, x_kraken, x3, x4):
        """
        :param x: [B, C, L] B: batch size,
        :return: [B, feature_num] 
        """
        rep = self.forward_features(x, x_kraken, x3, x4)  # [B, C, L]
        # rep = self.fc(rep)

        return rep
