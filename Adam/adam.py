import torch

class Adam():
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.params = [param for param in params if param.requires_grad]

        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]  
        self.t = 0

    def zero_grad(self):
        for param in self.params:
            param.grad = None

    def step(self):
        self.t += 1

        for i, param in enumerate(self.params):
            g = param.grad
            
            self.m[i]=(self.betas[0] * self.m[i] + (1 - self.betas[0]) * g)
            self.v[i]=(self.betas[1] * self.v[i] + (1 - self.betas[1]) * g**2)

            m_hat = self.m[i] / (1 - self.betas[0]**self.t)
            v_hat = self.v[i] / (1 - self.betas[1]**self.t)

            param.data -= self.lr * m_hat / (v_hat**0.5 + self.eps)     
