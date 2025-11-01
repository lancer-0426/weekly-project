#act_demo.py
import torch, torch.nn as nn, matplotlib.pyplot as plt, os
x = torch.linspace(-2,2,100).view(1,1,-1)
y = nn.ReLU()(x)
print('shape:', x.shape)
os.makedirs('mini_demos/imgs',exist_ok=True)
plt.plot(x.squeeze(), y.squeeze(), lw=3)
plt.title('ReLU'); plt.xlabel('z'); plt.ylabel('f(z)')
plt.savefig('mini_demos/imgs/act_curve.png', dpi=150); plt.close()