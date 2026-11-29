"""Reference baseline: convolutional autoencoder trained from scratch on normal images.

Encoder: five stride-2 blocks 256 -> 8 (channels 32, 64, 128, 256, 64) giving a 64x8x8 latent.
Decoder: mirrored transposed convolutions back to 3x256x256, sigmoid output.
Input and target are the same image in [0, 1] (no ImageNet normalisation: nothing pretrained).
Image score = mean per-pixel squared error. Anomaly map = per-pixel squared error averaged over
channels, smoothed with a 5x5 box filter (score_maps).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _down(cin, cout, last=False):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1)]
    if not last:
        layers += [nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True)]
    return nn.Sequential(*layers)


def _up(cin, cout, last=False):
    layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1)]
    layers += [nn.Sigmoid()] if last else [nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ConvAE(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256), latent=64):
        super().__init__()
        c = [3, *ch]
        self.encoder = nn.Sequential(*[_down(c[i], c[i + 1]) for i in range(len(ch))],
                                     _down(c[-1], latent, last=True))
        d = [latent, *reversed(ch)]
        self.decoder = nn.Sequential(*[_up(d[i], d[i + 1]) for i in range(len(ch))],
                                     _up(d[-1], 3, last=True))

    def forward(self, x):
        return self.decoder(self.encoder(x))


@torch.no_grad()
def score_maps(model, x, smooth=5):
    """Returns (image scores, anomaly maps). Map = channel-mean squared error, box-smoothed."""
    model.eval()
    err = (model(x) - x).pow(2).mean(1, keepdim=True)
    img_score = err.mean((1, 2, 3))
    maps = F.avg_pool2d(err, smooth, 1, smooth // 2)
    return img_score, maps[:, 0]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
