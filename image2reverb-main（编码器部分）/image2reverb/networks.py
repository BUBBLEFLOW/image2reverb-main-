import glob
import importlib.util
import math
import os
import re
import sys
import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torch.utils.model_zoo as model_zoo
from collections import OrderedDict

from tensorboard.plugins.projector import visualize_embeddings

from image2reverb.layers import PixelWiseNormLayer, MiniBatchAverageLayer, EqualizedLearningRateLayer, Conv3x3, ConvBlock, upsample
import matplotlib.pyplot as plt
import numpy as np


DEPTH_ANYTHING_V2_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def _is_monodepth2_dir(depth_model):
    return (
        depth_model
        and os.path.isdir(depth_model)
        and os.path.isfile(os.path.join(depth_model, "encoder.pth"))
        and os.path.isfile(os.path.join(depth_model, "depth.pth"))
    )


def _infer_depth_anything_encoder(checkpoint_path, requested_encoder="auto"):
    if requested_encoder != "auto":
        if requested_encoder not in DEPTH_ANYTHING_V2_CONFIGS:
            raise ValueError(
                "depth_anything_encoder must be one of %s or 'auto', got %r"
                % (sorted(DEPTH_ANYTHING_V2_CONFIGS), requested_encoder)
            )
        return requested_encoder

    name = os.path.basename(str(checkpoint_path)).lower()
    match = re.search(r"(?:^|[_\-.])(vits|vitb|vitl|vitg)(?:[_\-.]|$)", name)
    if match:
        return match.group(1)
    return "vitl"


def _candidate_depth_anything_roots(depth_model):
    roots = []

    def add(path):
        if path and path not in roots:
            roots.append(path)

    add(os.environ.get("DEPTH_ANYTHING_V2_METRIC_PATH"))
    add(os.environ.get("DEPTH_ANYTHING_V2_PATH"))

    if depth_model:
        depth_model = os.path.abspath(str(depth_model))
        start = depth_model if os.path.isdir(depth_model) else os.path.dirname(depth_model)
        while start and start != os.path.dirname(start):
            add(os.path.join(start, "metric_depth"))
            add(os.path.join(start, "Depth-Anything-V2", "metric_depth"))
            add(os.path.join(start, "depth-anything-v2", "metric_depth"))
            add(os.path.join(start, "Depth_Anything_V2", "metric_depth"))
            add(os.path.join(start, "third_party", "Depth-Anything-V2", "metric_depth"))
            add(os.path.join(start, "external", "Depth-Anything-V2", "metric_depth"))
            start = os.path.dirname(start)

    cwd = os.getcwd()
    add(os.path.join(cwd, "Depth-Anything-V2", "metric_depth"))
    add(os.path.join(cwd, "depth-anything-v2", "metric_depth"))
    add(os.path.join(cwd, "third_party", "Depth-Anything-V2", "metric_depth"))
    add(os.path.join(cwd, "external", "Depth-Anything-V2", "metric_depth"))
    return roots


def _ensure_depth_anything_importable(depth_model):
    for root in _candidate_depth_anything_roots(depth_model):
        package_dir = os.path.join(root, "depth_anything_v2")
        if os.path.isdir(package_dir) and root not in sys.path:
            sys.path.insert(0, root)
            return root
    return None

class SpeechEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super(SpeechEncoderBlock, self).__init__()
        if use_batchnorm:
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=15, stride=2, padding=7),
                nn.BatchNorm1d(out_channels, track_running_stats=True),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(out_channels, track_running_stats=True),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(out_channels, track_running_stats=True),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(out_channels, track_running_stats=True),
                nn.PReLU()
            )
            self.skip_conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=2, padding=0),
                nn.BatchNorm1d(out_channels, track_running_stats=True),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=15, stride=2, padding=7),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.PReLU(),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.PReLU()
            )
            self.skip_conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=2, padding=0),
            )

    def forward(self, x):
        out = self.conv(x)
        skip_out = self.skip_conv(x)
        skip_out = out + skip_out
        return skip_out

class SpeechEncoder(nn.Module):
    def __init__(self):
        super(SpeechEncoder, self).__init__()
        block_list = []
        channels = [1, 32, 32, 64, 64, 64, 128, 128, 128, 256, 256, 256, 512, 512, 512]

        for i in range(0, len(channels) - 1):
            if (i + 1) % 3 == 0:
                use_batchnorm = True
            else:
                use_batchnorm = False
            in_channels = channels[i]
            out_channels = channels[i + 1]
            curr_block = SpeechEncoderBlock(in_channels, out_channels, use_batchnorm)
            block_list.append(curr_block)

        self.encode = nn.Sequential(*block_list)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, 365)

    def forward(self, x):
        b, c, l = x.size()
        out = self.encode(x)
        out = self.pooling(out)
        out = out.view(b, -1)
        out = self.fc(out)
        return out.unsqueeze(-1).unsqueeze(-1)


class Encoder(nn.Module):
    def visualize_depth(self, d):
        depth_map = d[0,0,:,:].cpu().numpy()

        plt.imshow(depth_map, cmap='jet')
        plt.colorbar()
        plt.show()

    """Load encoder from pre-trained ResNet50 (places365 CNNs) model. Link: http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar"""
    def __init__(
        self,
        model_weights,
        depth_model,
        constant_depth=None,
        device="cuda",
        train_enc=True,
        depth_backend="auto",
        depth_anything_encoder="auto",
        depth_anything_input_size=518,
        depth_anything_max_depth=20.0,
    ):
        super().__init__()
        self.device = device
        self._constant_depth = constant_depth
        self._depth_backend = None
        self._depth_anything_input_size = int(depth_anything_input_size)
        self._depth_anything_max_depth = float(depth_anything_max_depth)
        self.model = models.resnet50(num_classes=365)

        if model_weights:
            c = torch.load(model_weights, map_location=self.device)
            state_dict = {k.replace("module.", ""): v for k, v in c["state_dict"].items()}
            self.model.load_state_dict(state_dict)
        
        self._has_depth = False
        if depth_model:
            f = self.model.conv1.weight
            self.model.conv1.weight = torch.nn.Parameter(torch.cat((f, torch.randn(64, 1, 7, 7)), 1))
            self.model.to(self.device)

            self._depth_backend = self._resolve_depth_backend(depth_model, depth_backend)
            if self._depth_backend == "monodepth2":
                self._load_monodepth2(depth_model)
            elif self._depth_backend == "depth_anything_v2_metric":
                self._load_depth_anything_v2_metric(depth_model, depth_anything_encoder)
            else:
                raise ValueError("Unsupported depth backend: %s" % self._depth_backend)

            self._has_depth = True
        
        if train_enc:
            self.model.train()

    def _resolve_depth_backend(self, depth_model, requested_backend):
        if requested_backend != "auto":
            return requested_backend
        if _is_monodepth2_dir(depth_model):
            return "monodepth2"
        return "depth_anything_v2_metric"

    def _load_monodepth2(self, depth_model):
        encoder_path = os.path.join(depth_model, "encoder.pth")
        depth_decoder_path = os.path.join(depth_model, "depth.pth")
        self.depth_encoder = ResnetEncoder(18, False)
        loaded_dict_enc = torch.load(encoder_path, map_location=self.device)

        self.feed_height = loaded_dict_enc["height"]
        self.feed_width = loaded_dict_enc["width"]
        filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in self.depth_encoder.state_dict()}
        self.depth_encoder.load_state_dict(filtered_dict_enc)
        self.depth_encoder.to(self.device)
        self.depth_encoder.eval()

        self.depth_decoder = DepthDecoder(num_ch_enc=self.depth_encoder.num_ch_enc, scales=range(4))
        loaded_dict = torch.load(depth_decoder_path, map_location=self.device)
        self.depth_decoder.load_state_dict(loaded_dict, strict=False)
        self.depth_decoder.to(self.device)
        self.depth_decoder.eval()

    def _resolve_depth_anything_checkpoint(self, depth_model, depth_anything_encoder):
        if os.path.isdir(depth_model):
            encoder_order = (
                [depth_anything_encoder]
                if depth_anything_encoder != "auto"
                else ["vitl", "vitb", "vits", "vitg"]
            )
            for encoder in encoder_order:
                candidates = glob.glob(
                    os.path.join(depth_model, "depth_anything_v2_metric_hypersim_%s.pth" % encoder)
                )
                if candidates:
                    return candidates[0]
            candidates = sorted(glob.glob(os.path.join(depth_model, "depth_anything_v2_metric_*.pth")))
            if candidates:
                return candidates[0]
            raise FileNotFoundError(
                "No Depth Anything V2 metric checkpoint found in %s. Expected e.g. "
                "depth_anything_v2_metric_hypersim_vitl.pth" % depth_model
            )
        return depth_model

    def _load_depth_anything_v2_metric(self, depth_model, depth_anything_encoder):
        metric_path = _ensure_depth_anything_importable(depth_model)
        if importlib.util.find_spec("depth_anything_v2.dpt") is None:
            raise ImportError(
                "Depth Anything V2 metric depth requires the official depth_anything_v2 package "
                "on PYTHONPATH. Clone/install Depth-Anything-V2 and expose its metric_depth package, "
                "or set DEPTH_ANYTHING_V2_METRIC_PATH to the repo's metric_depth directory."
            )
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Depth Anything V2 metric depth found the package, but a dependency is missing: %s. "
                "Install the metric_depth requirements in the active environment." % exc.name
            ) from exc

        checkpoint_path = self._resolve_depth_anything_checkpoint(depth_model, depth_anything_encoder)
        encoder = _infer_depth_anything_encoder(checkpoint_path, depth_anything_encoder)
        config = dict(DEPTH_ANYTHING_V2_CONFIGS[encoder])
        config["max_depth"] = self._depth_anything_max_depth

        try:
            self.depth_anything = DepthAnythingV2(**config)
        except TypeError as exc:
            raise TypeError(
                "The imported depth_anything_v2 package does not look like the metric_depth "
                "Depth Anything V2 implementation. Put Depth-Anything-V2/metric_depth on PYTHONPATH."
            ) from exc
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.depth_anything.load_state_dict(state_dict, strict=True)
        self.depth_anything.to(self.device)
        self.depth_anything.eval()
        self.depth_anything_metric_path = metric_path
        for parameter in self.depth_anything.parameters():
            parameter.requires_grad_(False)

        self.register_buffer(
            "_depth_anything_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_depth_anything_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _depth_anything_size(self, height, width):
        scale = self._depth_anything_input_size / min(height, width)
        target_height = int(math.ceil((height * scale) / 14.0) * 14)
        target_width = int(math.ceil((width * scale) / 14.0) * 14)
        return target_height, target_width

    def _predict_depth_anything_v2_metric(self, x):
        self.depth_anything.eval()
        height, width = x.shape[-2:]
        target_size = self._depth_anything_size(height, width)

        rgb = ((x[:, :3].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        rgb = F.interpolate(rgb, size=target_size, mode="bicubic", align_corners=False)
        rgb = (rgb - self._depth_anything_mean.to(rgb.device)) / self._depth_anything_std.to(rgb.device)

        with torch.no_grad():
            depth = self.depth_anything(rgb)

        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        elif depth.dim() == 4 and depth.shape[1] != 1:
            raise ValueError("Unexpected Depth Anything V2 depth shape: %s" % (tuple(depth.shape),))

        depth = F.interpolate(depth.float(), size=(height, width), mode="bilinear", align_corners=False)
        depth = depth.clamp(0.0, self._depth_anything_max_depth)
        return depth.to(device=x.device, dtype=x.dtype)

    def predict_depth(self, x):
        if not self._has_depth:
            raise RuntimeError("Depth model is disabled.")
        if self._constant_depth is not None:
            return torch.full(
                (x.shape[0], 1, x.shape[2], x.shape[3]),
                self._constant_depth,
                device=x.device,
                dtype=x.dtype,
            )

        if self._depth_backend == "monodepth2":
            self.depth_encoder.eval()
            self.depth_decoder.eval()
            depth = list(self.depth_decoder(self.depth_encoder(x)).values())[-1]
            if depth.shape[-2:] != x.shape[-2:]:
                depth = F.interpolate(depth, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return depth.to(dtype=x.dtype)

        if self._depth_backend == "depth_anything_v2_metric":
            return self._predict_depth_anything_v2_metric(x)

        raise ValueError("Unsupported depth backend: %s" % self._depth_backend)

    def forward(self, x):
        if self._has_depth:
            d = self.predict_depth(x)
            x = torch.cat((x, d), 1) #batch_size*4*224*224
            # self.visualize_depth(d)
        return self.model.forward(x).unsqueeze(-1).unsqueeze(-1), x #batch_size*365*1*1


class Generator(nn.Module):
    """Build non-progressive variant of GANSynth generator."""
    def __init__(self, latent_size=512, mel_spec=False): # Encoder output should contain 2048 values
        super().__init__()
        self.latent_size = latent_size
        self._mel_spec = mel_spec
        self.build_model()

    def forward(self, x):
        return self.model(x)

    def build_model(self):
        model = []
        # Input block
        if self._mel_spec:
            model.append(nn.Conv2d(self.latent_size, 256, kernel_size=(4, 2), stride=1, padding=2, bias=False))
        else:
            model.append(nn.Conv2d(self.latent_size, 256, kernel_size=8, stride=1, padding=7, bias=False)) # Modified to k=8, p=7 for our image dimensions (i.e. 512x512)
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Upsample(scale_factor=2, mode="nearest"))

        model.append(nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())
        model.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(PixelWiseNormLayer())

        model.append(nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.Tanh())
        self.model = nn.Sequential(*model)


class Discriminator(nn.Module):
    def __init__(self, label_size=365, mel_spec=False):
        super().__init__()
        self._label_size = 365
        self._mel_spec = mel_spec
        self.build_model()

    def forward(self, x, l):
        d = self.model(x)
        if self._mel_spec:
            s = list(l.squeeze().shape)
            s[-1] = 19
            z = torch.cat((l.squeeze(), torch.zeros(s).type_as(x)), -1).reshape(d.shape[0], -1, 2, 4)
        else:
            s = list(l.squeeze().shape)
            s[-1] = 512 - s[-1]
            z = torch.cat((l.squeeze(), torch.zeros(s).type_as(x)), -1).reshape(d.shape[0], -1, 8, 8)
        k = torch.cat((d, z), 1)
        return self.output(k)

    def build_model(self):
        model = []
        model.append(nn.Conv2d(1, 32, kernel_size=1, stride=1, padding=0, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=False, count_include_pad=False))

        model.append(MiniBatchAverageLayer())
        model.append(nn.Conv2d(257, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))
        model.append(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False))
        model.append(EqualizedLearningRateLayer(model[-1]))
        model.append(nn.LeakyReLU(negative_slope=0.2))

        output = [] # After the label concatenation
        if self._mel_spec:
            output.append(nn.Conv2d(304, 256, kernel_size=1, stride=1, padding=0, bias=False))
        else:
            output.append(nn.Conv2d(264, 256, kernel_size=1, stride=1, padding=0, bias=False))
            
        output.append(nn.Conv2d(256, 1, kernel_size=1, stride=1, padding=0, bias=False))

        # model.append(nn.Sigmoid()) # Output probability (in [0, 1])
        self.model = nn.Sequential(*model)
        self.output = nn.Sequential(*output)


class ResnetEncoder(nn.Module):
    """Pytorch module for a resnet encoder
    """
    def __init__(self, num_layers, pretrained, num_input_images=1):
        super(ResnetEncoder, self).__init__()

        self.num_ch_enc = numpy.array([64, 64, 128, 256, 512])

        resnets = {18: models.resnet18,
                   34: models.resnet34,
                   50: models.resnet50,
                   101: models.resnet101,
                   152: models.resnet152}

        if num_layers not in resnets:
            raise ValueError("{} is not a valid number of resnet layers".format(num_layers))

        if num_input_images > 1:
            self.encoder = resnet_multiimage_input(num_layers, pretrained, num_input_images)
        else:
            self.encoder = resnets[num_layers](pretrained)

        if num_layers > 34:
            self.num_ch_enc[1:] *= 4

    def forward(self, input_image):
        self.features = []
        x = (input_image - 0.45) / 0.225
        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        self.features.append(self.encoder.relu(x))
        self.features.append(self.encoder.layer1(self.encoder.maxpool(self.features[-1])))
        self.features.append(self.encoder.layer2(self.features[-1]))
        self.features.append(self.encoder.layer3(self.features[-1]))
        self.features.append(self.encoder.layer4(self.features[-1]))

        return self.features



class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super(DepthDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = "nearest"
        self.scales = scales

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = numpy.array([16, 32, 64, 128, 256])

        # decoder
        self.convs = OrderedDict()
        for i in range(4, -1, -1):
            # upconv_0
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            # self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)
            setattr(self, "upconv_{}_0".format(i), ConvBlock(num_ch_in, num_ch_out))

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            # self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)
            setattr(self, "upconv_{}_1".format(i), ConvBlock(num_ch_in, num_ch_out))

        for s in self.scales:
            # self.convs[("dispconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)
            setattr(self, "disp_{}".format(s), Conv3x3(self.num_ch_dec[s], self.num_output_channels))

        self.decoder = nn.ModuleList(
            [x for y in [[getattr(self, "upconv_{}_0".format(i)), getattr(self, "upconv_{}_1".format(i))] for i in range(4, -1, -1)] for x in y] +
            [getattr(self, "disp_{}".format(s)) for s in self.scales]
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        outputs = {}

        # decoder
        x = input_features[-1]
        for i in range(4, -1, -1):
            # x = self.convs[("upconv", i, 0)](x)
            x = getattr(self, "upconv_{}_0".format(i))(x)
            x = [upsample(x)]
            if self.use_skips and i > 0:
                x += [input_features[i - 1]]
            x = torch.cat(x, 1)
            # x = self.convs[("upconv", i, 1)](x)
            x = getattr(self, "upconv_{}_1".format(i))(x)
            if i in self.scales:
                outputs[("disp", i)] = self.sigmoid(getattr(self, "disp_{}".format(i))(x))
                # setattr(self, "outputs_disp_{}".format(i), self.sigmoid(getattr(self, "disp_{}".format(i))(x)))

        return outputs
