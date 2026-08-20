"""Speaker similarity: cosine similarity of speaker-verification embeddings.

Embeddings come from an ECAPA-TDNN head over WavLM-Large features, using
Microsoft UniSpeech's speaker-verification finetune (``wavlm_large_finetune.pth``,
https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class Res2Conv1dReluBn(nn.Module):
    def __init__(self, channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True, scale=4):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        self.width = channels // scale
        self.nums = scale if scale == 1 else scale - 1
        self.convs = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size, stride, padding, dilation, bias=bias)
            for _ in range(self.nums)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(self.width) for _ in range(self.nums)])

    def forward(self, x):
        out = []
        spx = torch.split(x, self.width, 1)
        sp = None
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](F.relu(self.convs[i](sp)))
            out.append(sp)
        if self.scale != 1:
            out.append(spx[self.nums])
        return torch.cat(out, dim=1)


class Conv1dReluBn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return self.bn(F.relu(self.conv(x)))


class SE_Connect(nn.Module):
    def __init__(self, channels, se_bottleneck_dim=128):
        super().__init__()
        self.linear1 = nn.Linear(channels, se_bottleneck_dim)
        self.linear2 = nn.Linear(se_bottleneck_dim, channels)

    def forward(self, x):
        out = x.mean(dim=2)
        out = F.relu(self.linear1(out))
        out = torch.sigmoid(self.linear2(out))
        return x * out.unsqueeze(2)


class SE_Res2Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, scale, se_bottleneck_dim):
        super().__init__()
        self.Conv1dReluBn1 = Conv1dReluBn(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.Res2Conv1dReluBn = Res2Conv1dReluBn(out_channels, kernel_size, stride, padding, dilation, scale=scale)
        self.Conv1dReluBn2 = Conv1dReluBn(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.SE_Connect = SE_Connect(out_channels, se_bottleneck_dim)
        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = self.shortcut(x) if self.shortcut else x
        x = self.Conv1dReluBn1(x)
        x = self.Res2Conv1dReluBn(x)
        x = self.Conv1dReluBn2(x)
        x = self.SE_Connect(x)
        return x + residual


class AttentiveStatsPool(nn.Module):
    def __init__(self, in_dim, attention_channels=128, global_context_att=False):
        super().__init__()
        self.global_context_att = global_context_att
        if global_context_att:
            self.linear1 = nn.Conv1d(in_dim * 3, attention_channels, kernel_size=1)
        else:
            self.linear1 = nn.Conv1d(in_dim, attention_channels, kernel_size=1)
        self.linear2 = nn.Conv1d(attention_channels, in_dim, kernel_size=1)

    def forward(self, x):
        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            context_std = torch.sqrt(torch.var(x, dim=-1, keepdim=True) + 1e-10).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x
        alpha = torch.tanh(self.linear1(x_in))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        residuals = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(residuals.clamp(min=1e-9))
        return torch.cat([mean, std], dim=1)


class ECAPA_TDNN(nn.Module):
    """ECAPA-TDNN over layer-weighted WavLM-Large hidden states."""

    def __init__(self, feat_dim=1024, channels=512, emb_dim=256, global_context_att=False,
                 sr=16000, feature_selection="hidden_states", wavlm_large_ckpt=None):
        super().__init__()
        self.feature_selection = feature_selection
        self.sr = sr

        if wavlm_large_ckpt:
            from s3prl.upstream.wavlm.hubconf import wavlm_local
            self.feature_extract = wavlm_local(ckpt=wavlm_large_ckpt)
        else:
            # Downloads the official s3prl wavlm_large.pt on first use.
            from s3prl.upstream.wavlm.hubconf import wavlm_large
            self.feature_extract = wavlm_large()
        if len(self.feature_extract.model.encoder.layers) == 24:
            for idx in (23, 11):
                layer = self.feature_extract.model.encoder.layers[idx]
                if hasattr(layer.self_attn, "fp32_attention"):
                    layer.self_attn.fp32_attention = False
        self.feat_num = self._get_feat_num()
        self.feature_weight = nn.Parameter(torch.zeros(self.feat_num))

        for param in self.feature_extract.parameters():
            param.requires_grad = False

        self.instance_norm = nn.InstanceNorm1d(feat_dim)
        self.channels = [channels] * 4 + [1536]
        self.layer1 = Conv1dReluBn(feat_dim, self.channels[0], kernel_size=5, padding=2)
        self.layer2 = SE_Res2Block(self.channels[0], self.channels[1], kernel_size=3, stride=1, padding=2, dilation=2, scale=8, se_bottleneck_dim=128)
        self.layer3 = SE_Res2Block(self.channels[1], self.channels[2], kernel_size=3, stride=1, padding=3, dilation=3, scale=8, se_bottleneck_dim=128)
        self.layer4 = SE_Res2Block(self.channels[2], self.channels[3], kernel_size=3, stride=1, padding=4, dilation=4, scale=8, se_bottleneck_dim=128)
        cat_channels = channels * 3
        self.conv = nn.Conv1d(cat_channels, self.channels[-1], kernel_size=1)
        self.pooling = AttentiveStatsPool(self.channels[-1], attention_channels=128, global_context_att=global_context_att)
        self.bn = nn.BatchNorm1d(self.channels[-1] * 2)
        self.linear = nn.Linear(self.channels[-1] * 2, emb_dim)

    def _get_feat_num(self):
        self.feature_extract.eval()
        wav = [torch.randn(self.sr).to(next(self.feature_extract.parameters()).device)]
        with torch.no_grad():
            features = self.feature_extract(wav)
        select_feature = features[self.feature_selection]
        return len(select_feature) if isinstance(select_feature, (list, tuple)) else 1

    def _get_feat(self, x):
        with torch.no_grad():
            x = self.feature_extract([sample for sample in x])

        x = x[self.feature_selection]
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)
        else:
            x = x.unsqueeze(0)
        norm_weights = F.softmax(self.feature_weight, dim=-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x = (norm_weights * x).sum(dim=0)
        x = torch.transpose(x, 1, 2) + 1e-6

        return self.instance_norm(x)

    def forward(self, x):
        x = self._get_feat(x)
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        out = torch.cat([out2, out3, out4], dim=1)
        out = F.relu(self.conv(out))
        out = self.bn(self.pooling(out))
        return self.linear(out)


class WavLMSpeakerVerifier:
    """WavLM-Large + ECAPA-TDNN speaker embedder (UniSpeech SV finetune)."""

    def __init__(self, finetune_ckpt: str, wavlm_large_ckpt: str | None = None,
                 device: str = "cuda"):
        self.model = ECAPA_TDNN(
            feat_dim=1024, channels=512, emb_dim=256,
            wavlm_large_ckpt=wavlm_large_ckpt,
        )
        state_dict = torch.load(finetune_ckpt, map_location=lambda storage, loc: storage)
        self.model.load_state_dict(state_dict['model'], strict=False)
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def get_embedding(self, audio: torch.Tensor) -> torch.Tensor:
        audio = audio.to(self.device)
        with torch.no_grad():
            return self.model(audio)


def calculate_similarity(wav1: str, wav2: str, model: WavLMSpeakerVerifier,
                         sampling_rate: int = 16000) -> float:
    """Cosine similarity between the speaker embeddings of two audio files."""
    audio1, sr1 = torchaudio.load(wav1)
    audio2, sr2 = torchaudio.load(wav2)

    if sr1 != sampling_rate:
        audio1 = torchaudio.transforms.Resample(sr1, sampling_rate)(audio1)
    if sr2 != sampling_rate:
        audio2 = torchaudio.transforms.Resample(sr2, sampling_rate)(audio2)

    if audio1.shape[0] != 1:
        audio1 = torch.mean(audio1, dim=0, keepdim=True)
    if audio2.shape[0] != 1:
        audio2 = torch.mean(audio2, dim=0, keepdim=True)

    emb1 = model.get_embedding(audio1)
    emb2 = model.get_embedding(audio2)
    sim = F.cosine_similarity(emb1, emb2)
    return sim.cpu().item()
