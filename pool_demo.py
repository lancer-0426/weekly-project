#pool_demo.py
import torch, torch.nn as nn, torchvision.utils as vutils, os
x = torch.rand(1,3,32,32)
x_shift = torch.roll(x, shifts=(1,1), dims=(2,3))
pool = nn.MaxPool2d(4)
out1, out2 = pool(x), pool(x_shift)
print('orig:', out1.shape, 'shift:', out2.shape)
os.makedirs('mini_demos/imgs',exist_ok=True)
vutils.save_image(torch.cat([out1, out2], dim=-1),
                  'mini_demos/imgs/pool_diff.png', normalize=True)