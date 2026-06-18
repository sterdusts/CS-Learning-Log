import numpy as np
import matplotlib.pyplot as plt

# 数据
x_data = np.array([1.0, 2.0, 3.0])
y_data = np.array([2.0, 4.0, 6.0])

# 前向传播：ŷ = x * w + b
def forward(x, w, b):
    return x * w + b

# 计算某一组 w, b 的 MSE
def loss(w, b):
    loss_sum = 0

    for x_val, y_val in zip(x_data, y_data):
        y_pred = forward(x_val, w, b)
        loss_sum += (y_pred - y_val) ** 2

    return loss_sum / len(x_data)


# 生成 w 和 b 的取值范围
w_list = np.arange(0.0, 4.1, 0.1)
b_list = np.arange(-2.0, 2.1, 0.1)

# 生成网格：每一个 w 都和每一个 b 组合
W, B = np.meshgrid(w_list, b_list)

# 计算每一组 w, b 对应的 loss
MSE = loss(W, B)

# 找最低点
min_index = np.unravel_index(np.argmin(MSE), MSE.shape)
best_w = W[min_index]
best_b = B[min_index]
best_loss = MSE[min_index]

print(f"best w = {best_w:.2f}")
print(f"best b = {best_b:.2f}")
print(f"min loss = {best_loss:.6f}")

# 画 3D cost graph
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(W, B, MSE, cmap='coolwarm')

ax.set_xlabel('w')
ax.set_ylabel('b')
ax.set_zlabel('Cost / MSE')
ax.set_title('Cost Surface: y_hat = x * w + b')

plt.show()