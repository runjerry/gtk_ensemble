import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

""" LeNet5 Pytorch definition """
class LeNet(nn.Module):
    def __init__(self, num_classes, in_channels, padding, return_activations=False):
        super(LeNet, self).__init__()
        self.num_classes = num_classes
        self.return_activations = return_activations

        # self.conv1 = nn.Conv2d(in_channels, 6 * in_channels, (5, 5), padding=2)
        # self.conv2 = nn.Conv2d(6 * in_channels, 16 * in_channels, (5, 5))
        # self.linear1 = nn.Linear(16 * 5 * 5 * in_channels, 120 * in_channels)
        # self.linear2 = nn.Linear(120 * in_channels, 84 * in_channels)
        # self.linear3 = nn.Linear(84 * in_channels, num_classes)
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6 * in_channels, kernel_size=5, padding=padding),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(6 * in_channels, 16 * in_channels, kernel_size=5),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5 * in_channels, 120 * in_channels),
            nn.GELU(),
            nn.Linear(120 * in_channels, 84 * in_channels),
            nn.GELU(),
            nn.Linear(84 * in_channels, num_classes),
        )

        # self.activation_length = 6*28*28 + 16*10*10 + 120 + 84 + self.num_classes

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits

        # return self.forward_value(x)

    # def forward_value(self, x):
    #     x = F.gelu(self.conv1(x))
    #     x = F.max_pool2d(x, (2, 2))
    #     x = F.gelu(self.conv2(x))
    #     x = F.max_pool2d(x, (2, 2))
    #     # x = x.view(-1, 16*5*5)
    #     x = torch.flatten(x, 1)
    #     x = F.gelu(self.linear1(x))
    #     x = F.gelu(self.linear2(x))
    #     x = self.linear3(x)
    #
    #     return x
