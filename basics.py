import torch
import numpy as np

if torch.cuda.is_available():
    dev = torch.device("cuda:0")

    X = torch.linspace(0, 1, 100).reshape(-1, 1)
    y = 3 * X + 2 + 0.1 * torch.randn(X.size())     # ??? 

    # Setup w and b with autograd
    w = torch.randn(1, requires_grad=True)
    b = torch.randn(1, requires_grad=True)

    # It represent my simple linear model 
    def forward(X):
        return w * X + b
    
    # Compute mean squared error
    def mse_loss(y_pred, y):
        return ((y_pred - y) ** 2).mean()
    
    learning_rate = 0.1
    for epoch in range(100):
        predictions = forward(X)
        loss = mse_loss(predictions, y)
        
        # Compute gradients using computational graph created by autograd
        loss.backward()

        # If autograd isn't available:
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            # Reset gradients to zero
            w.grad.zero_()
            b.grad.zero_()