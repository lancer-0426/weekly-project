#conv_demo.py
import torch, torch.nn as nn, torchvision.utils as vutils, os
x = torch.rand(1,3,8,8)
y = nn.Conv2d(3,4,3)(x)
print(y.shape)
os.makedirs('mini_demos/imgs',exist_ok=True)
vutils.save_image(vutils.make_grid(y,nrow=4,normalize=True),
                  'mini_demos/imgs/conv_out.png')