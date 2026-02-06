import torch 
import torch.nn as nn 
from model_zoo.models.utils import *

class AlexNet(nn.Module):
    def __init__(self, input_channels, out_classes):
        super(AlexNet, self).__init__()
        structure = [64, 192, 384, 256, 256, 2048]
        
        self.features = nn.Sequential(
            Convolution2D(input_channels, structure[0], k_size=5, stride=1, padding=0, with_bn=False, with_relu=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            Convolution2D(structure[0], structure[1], k_size=5, stride=2, padding=1, with_bn=False, with_relu=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            Convolution2D(structure[1], structure[2], k_size=3, stride=1, padding=1, with_bn=False, with_relu=True),
            Convolution2D(structure[2], structure[3], k_size=3, stride=1, padding=1, with_bn=False, with_relu=True),
            Convolution2D(structure[3], structure[4], k_size=3, stride=1, padding=1, with_bn=False, with_relu=True),
            nn.MaxPool2d(kernel_size=3, stride=1, padding=0)

        )
        self.classifier = nn.Sequential(
            FullyConnected(structure[4], structure[5], with_relu=True),
            FullyConnected(structure[6], out_classes, with_relu=False)      
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
