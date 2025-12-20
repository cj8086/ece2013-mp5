# neuralnet.py
# ---------------
# Licensing Information:  You are free to use or extend this projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to the University of Illinois at Urbana-Champaign
#
# Created by Justin Lizama (jlizama2@illinois.edu) on 10/29/2019
# Modified by Mahir Morshed for the spring 2021 semester
# Modified by Joao Marques for the fall 2021 semester
# Modified by Kaiwen Hong for the Spring 2022 semester

"""
This is the main entry point for part 2. You should only modify code
within this file and neuralnet.py -- the unrevised staff files will be used for all other
files and classes when code is run, so be careful to not modify anything else.
"""

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim




class NeuralNet(nn.Module):
    def __init__(self, lrate, loss_fn, in_size, out_size):
        """
        Initializes the layers of your neural network.

        @param lrate: learning rate for the model
        @param loss_fn: A loss function defined as follows:
            @param x - an (N,D) tensor
            @param y - an (N,D) tensor
            @param l(x,y) an () tensor that is the mean loss
        @param in_size: input dimension
        @param out_size: output dimension

        CNN architecture for better accuracy while keeping parameters < 500,000
        Architecture: Conv3x3(32) -> BN -> ReLU -> MaxPool -> Conv3x3(64) -> BN -> ReLU -> MaxPool -> Conv3x3(64) -> BN -> ReLU -> MaxPool -> FC(128) -> BN -> ReLU -> FC(out_size)
        Total parameters: ~187,000
        """
        super(NeuralNet, self).__init__()
        self.loss_fn = loss_fn

        # Convolutional layers with batch normalization and max pooling
        self.conv_layers = nn.Sequential(
            # 1st conv block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # 2nd conv block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # 3rd conv block
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, out_size),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=lrate)

    def set_parameters(self, params):
        """Sets the parameters of your network.

        @param params: a list of tensors containing all parameters of the network
        """
        net_params = list(self.parameters())
        assert len(params) == len(net_params), "Number of parameters doesn't match"
        for param, net_param in zip(params, net_params):
            net_param.data = param.data

    def get_parameters(self):
        """Gets the parameters of your network.

        @return params: a list of tensors containing all parameters of the network
        """
        return list(self.parameters())

    def forward(self, x):
        """
        Performs a forward pass through your neural net (evaluates f(x)).

        @param x: an (N, in_size) Tensor (flattened 32x32x3 image)
        @return y: an (N, out_size) Tensor of output from the network
        """
        x = x.view(-1, 3, 32, 32)
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)

        return x

    def step(self, x, y):
        """
        Performs one gradient step through a batch of data x with labels y.

        @param x: an (N, in_size) Tensor
        @param y: an (N,) Tensor
        @return L: total empirical risk (mean of losses) at this timestep as a float
        """
        self.optimizer.zero_grad()
        yhat = self.forward(x)
        loss = self.loss_fn(yhat, y)
        loss.backward()
        self.optimizer.step()
        return loss.item()


def fit(train_set, train_labels, dev_set, n_iter, batch_size=100):
    """Fit a neural net. Use the full batch size.

    @param train_set: an (N, in_size) Tensor
    @param train_labels: an (N,) Tensor
    @param dev_set: an (M,) Tensor
    @param n_iter: an int, the number of epoches of training
    @param batch_size: size of each batch to train on. (default 100)

    NOTE: This method _must_ work for arbitrary M and N.

    @return losses: array of total loss at the beginning and after each iteration.
            Ensure that len(losses) == n_iter.
    @return yhats: an (M,) NumPy array of binary labels for dev_set
    @return net: a NeuralNet object
    """
    train_mean = train_set.mean(dim=0, keepdim=True)
    train_std = train_set.std(dim=0, keepdim=True)
    train_set_normalized = (train_set - train_mean) / train_std
    dev_set_normalized = (dev_set - train_mean) / train_std

    in_size = train_set.shape[1]
    out_size = 2
    lrate = 0.001
    loss_fn = nn.CrossEntropyLoss()
    net = NeuralNet(lrate, loss_fn, in_size, out_size)

    losses = []

    for i in range(n_iter):
        indices = torch.randperm(train_set.shape[0])
        selected_indices = indices[:batch_size]
        batch_x = train_set_normalized[selected_indices]
        batch_y = train_labels[selected_indices]
        batch_loss = net.step(batch_x, batch_y)
        losses.append(batch_loss)

    with torch.no_grad():
        dev_outputs = net.forward(dev_set_normalized)
        yhats = torch.argmax(dev_outputs, dim=1).numpy()

    return losses, yhats, net
