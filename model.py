import torch
import torch.nn as nn

# define the model
class ClothingCNN(nn.Module):
    def __init__(self, num_classes=8): # initialize the model with the number of classes
        super().__init__()
        self.features = nn.Sequential(
            # 3 channels in the input image, 32 filters, kernel size 3, padding 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1), # first convolutional layer
            nn.BatchNorm2d(32), # batch normalization
            nn.ReLU(inplace=True), # rectified linear unit
            nn.MaxPool2d(2), # max pooling
            # 32 filters in the previous layer, 64 filters, kernel size 3, padding 1
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # second convolutional layer
            nn.BatchNorm2d(64), # batch normalization
            nn.ReLU(inplace=True), # rectified linear unit
            nn.MaxPool2d(2), # max pooling
            # 64 filters in the previous layer, 128 filters, kernel size 3, padding 1
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # third convolutional layer
            nn.BatchNorm2d(128), # batch normalization
            nn.ReLU(inplace=True), # rectified linear unit
            nn.MaxPool2d(2), # max pooling
            # 128 filters in the previous layer, 256 filters, kernel size 3, padding 1
            nn.Conv2d(128, 256, kernel_size=3, padding=1), # fourth convolutional layer
            nn.BatchNorm2d(256), # batch normalization
            nn.ReLU(inplace=True), # rectified linear unit
            nn.AdaptiveAvgPool2d(1), # adaptive average pooling
        )
        
        # 256 neurons in the first hidden layer, 128 neurons in the output layer
        self.classifier = nn.Sequential(
            nn.Flatten(), # flatten the output of the last convolutional layer
            nn.Linear(256, 128), # 256 neurons in the first hidden layer, 128 neurons in the output layer
            nn.ReLU(inplace=True), # rectified linear unit
            nn.Dropout(0.5), # dropout rate 50%
            nn.Linear(128, num_classes), # 128 neurons in the second hidden layer, num_classes neurons in the output layer
        )

    def forward(self, x): # forward pass
        x = self.features(x) # pass the input through the features
        x = self.classifier(x) # pass the output of the features through the classifier
        return x