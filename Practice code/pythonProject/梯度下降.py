import numpy as np
import matplotlib.pyplot as plt

x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

w = 1.0

def forward(x):#y_hut
    return x * w

def cost(xs, ys):#损失
    cost = 0
    for x, y in zip(xs, ys):
        y_pred = forward(x)#y_hut
        cost += (y_pred - y) ** 2
        return cost / len(xs)

def gradient(xs, ys):#梯度
    grad = 0
    for x, y in zip(xs, ys):
        grad += 2 * x * (x * w - y)
    return grad / len(xs)

Epoch = []
Cost = []
Grad = []

#更新权重 = 权重 - 学习率 * (梯度)均方误差
for epoch in range(100):
    cost_val = cost(x_data, y_data)
    grad_val = gradient(x_data, y_data)
    w -= 0.01 * grad_val
    Cost.append(cost_val)
    Epoch.append(epoch)
    Grad.append(grad_val)
    print(f'Epoch:{epoch:.0f}\n', f'w = {w:.7f}',f'loss= {cost_val:.7f}',f'Gred ={grad_val:.7f}')

print('Predic (after training)', 4, forward(4))

plt.plot(Epoch, Cost)
plt.ylabel('Cost')
plt.xlabel('Epoch')
plt.show()

plt.plot(Epoch, Grad)
plt.ylabel('Grad')
plt.xlabel('Epoch')
plt.show()