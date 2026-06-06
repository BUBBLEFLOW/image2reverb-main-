import numpy as np
import time
import torch
from PIL import Image
import torchvision.transforms as transforms

from image2reverb.model import Image2Reverb
from image2reverb.stft import STFT

# 记录开始时间
start_time = time.time()

checkpoint_path = "/home/cxw/image2IR/image2reverb-main/checkpoints_image2reverb/lightning_logs/version_0/checkpoints/image2reverb_epoch=0000.ckpt.ckpt"
encoder_path = "/home/cxw/image2IR/image2reverb-main/resnet50_places365.pth.tar"
depthmodel_path = "/home/cxw/image2IR/image2reverb-main/checkpoints/depth_anything_v2_metric_hypersim_vitl.pth"
constant_depth = None
latent_dimension = 512

model = Image2Reverb(
    encoder_path,
    depthmodel_path,
    constant_depth=constant_depth,
    spec="stft",
    depth_backend="depth_anything_v2_metric",
    depth_anything_max_depth=20.0,
)
m = torch.load(checkpoint_path, map_location=model.device,weights_only=False)
model.load_state_dict(m["state_dict"])

image_transforms = transforms.Compose([
    transforms.Resize([224, 224], transforms.functional.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

image_path = "/home/cxw/image2IR/image2reverb-main/datasets/image2reverb/val_A/188_0_label.jpg"

image = Image.open(image_path).convert("RGB")
label = image_transforms(image).unsqueeze(0)

with torch.no_grad():
    f, img = model.enc.forward(label)

    shape = (
        f.shape[0],
        (latent_dimension - f.shape[1]) if f.shape[1] < latent_dimension else f.shape[1],
        f.shape[2],
        f.shape[3]
    )
    z = torch.cat((f, torch.randn(shape, device=model.device)), 1)

    spec = model.g(z)

stft = STFT()
ir = stft.inverse(spec.squeeze())


# 记录结束时间
end_time = time.time()

# 计算并打印耗时
elapsed_time = end_time - start_time
print(f"Total generation time: {elapsed_time:.4f} seconds")

import soundfile as sf
sf.write("VIVOir.wav", ir, 22050)
