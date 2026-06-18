import numpy as np
import matplotlib.pyplot as plt

x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

#计算预测值y_hut
def forward(x):
    return x * w

#计算损失值
def loss(x, y):
    y_pred = forward(x)
    return (y_pred - y) **2

w_list = []  #权重列表
mse_list = [] #均方误差列表

for w in np.arange(0.0, 4.1, 0.1):
    print(f'w =  {w:.1f}')
    l_sum = 0
    for x_val, y_val in zip(x_data, y_data):
        y_pred_val = forward(x_val)
        loss_val = loss(x_val, y_val)
        l_sum += loss_val #损失值总和
        print(f'\t{x_val:.1f}\t{y_val:.1f}\t{y_pred_val:.1f}\t{loss_val:.1f}')
    print(f'MSE =  {l_sum / len(x_data):.2f}') #均方误差
    print('-----------------------------')
    w_list.append(w)
    mse_list.append(l_sum/len(x_data))

plt.plot(w_list, mse_list)
plt.ylabel('Loss')
plt.xlabel('w')
plt.show()