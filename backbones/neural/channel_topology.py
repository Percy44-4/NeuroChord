from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ...layers.common.norm import accumulation_dtype
from ...layers.common.validation import floating_tensor


EEG63_ACQUISITION_CHANNEL_NAMES = tuple((
    'Fp1 F3 F7 FT9 FC5 FC1 C3 T7 TP9 CP5 CP1 Pz P3 P7 O1 Oz O2 P4 P8 TP10 CP6 '
    'CP2 Cz C4 T8 FT10 FC6 FC2 F4 F8 Fp2 AF7 AF3 AFz F1 F5 FT7 FC3 FCz C1 C5 '
    'TP7 CP3 P1 P5 PO7 PO3 POz PO4 PO8 P6 P2 CPz CP4 TP8 C6 C2 FC4 FT8 F6 F2 AF4 AF8'
).split())
EEG17_CHANNEL_NAMES = tuple('P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2'.split())
MEG271_CHANNEL_NAMES = tuple(name + '-1609' for name in (
    'MLC11 MLC12 MLC13 MLC14 MLC15 MLC16 MLC17 MLC21 MLC22 MLC23 MLC24 MLC25 '
    'MLC31 MLC32 MLC41 MLC42 MLC51 MLC52 MLC53 MLC54 MLC55 MLC61 MLC62 MLC63 '
    'MLF11 MLF12 MLF13 MLF14 MLF21 MLF22 MLF23 MLF24 MLF31 MLF32 MLF33 MLF34 MLF35 '
    'MLF41 MLF42 MLF43 MLF44 MLF45 MLF46 MLF51 MLF52 MLF53 MLF54 MLF55 MLF56 '
    'MLF61 MLF62 MLF63 MLF64 MLF65 MLF66 MLF67 '
    'MLO11 MLO12 MLO13 MLO14 MLO21 MLO22 MLO23 MLO24 MLO31 MLO32 MLO33 MLO34 '
    'MLO41 MLO42 MLO43 MLO44 MLO51 MLO52 MLO53 '
    'MLP11 MLP12 MLP21 MLP22 MLP23 MLP31 MLP32 MLP33 MLP34 MLP35 '
    'MLP41 MLP42 MLP43 MLP44 MLP45 MLP51 MLP52 MLP53 MLP54 MLP55 MLP56 MLP57 '
    'MLT11 MLT12 MLT13 MLT14 MLT15 MLT16 MLT21 MLT22 MLT23 MLT24 MLT25 MLT26 MLT27 '
    'MLT31 MLT32 MLT33 MLT34 MLT35 MLT36 MLT37 MLT41 MLT42 MLT43 MLT44 MLT45 MLT46 MLT47 '
    'MLT51 MLT52 MLT53 MLT54 MLT55 MLT56 MLT57 '
    'MRC11 MRC12 MRC13 MRC14 MRC15 MRC16 MRC17 MRC21 MRC22 MRC23 MRC24 MRC25 '
    'MRC31 MRC32 MRC41 MRC42 MRC51 MRC52 MRC53 MRC54 MRC55 MRC61 MRC62 MRC63 '
    'MRF11 MRF12 MRF13 MRF14 MRF21 MRF22 MRF23 MRF24 MRF25 MRF31 MRF32 MRF33 MRF34 MRF35 '
    'MRF41 MRF42 MRF44 MRF45 MRF46 MRF51 MRF52 MRF53 MRF54 MRF55 MRF56 '
    'MRF61 MRF62 MRF63 MRF64 MRF65 MRF66 MRF67 '
    'MRO12 MRO14 MRO21 MRO22 MRO23 MRO24 MRO31 MRO32 MRO33 MRO34 MRO41 MRO42 MRO43 MRO44 '
    'MRO51 MRO52 MRO53 MRP11 MRP12 MRP21 MRP22 MRP23 MRP31 MRP32 MRP33 MRP34 MRP35 '
    'MRP41 MRP42 MRP43 MRP44 MRP45 MRP51 MRP52 MRP53 MRP54 MRP55 MRP56 MRP57 '
    'MRT11 MRT12 MRT13 MRT14 MRT15 MRT16 MRT21 MRT22 MRT23 MRT24 MRT25 MRT26 MRT27 '
    'MRT31 MRT32 MRT33 MRT34 MRT35 MRT36 MRT37 MRT41 MRT42 MRT43 MRT44 MRT45 MRT46 MRT47 '
    'MRT51 MRT52 MRT53 MRT54 MRT55 MRT56 MRT57 '
    'MZC01 MZC02 MZC03 MZC04 MZF01 MZF02 MZF03 MZO01 MZO02 MZO03 MZP01'
).split())


_EEG_LATERAL_BANDS = (
    'Fp1 Fp2', 'AF7 AF3 AFz AF4 AF8', 'F7 F5 F3 F1 F2 F4 F6 F8',
    'FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10', 'T7 C5 C3 C1 Cz C2 C4 C6 T8',
    'TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10', 'P7 P5 P3 P1 Pz P2 P4 P6 P8',
    'PO7 PO3 POz PO4 PO8', 'O1 Oz O2',
)
EEG63_CHANNEL_NAMES = tuple(name for band in _EEG_LATERAL_BANDS for name in band.split())
EEG63_ACQUISITION_TO_PAPER = tuple(EEG63_ACQUISITION_CHANNEL_NAMES.index(name) for name in EEG63_CHANNEL_NAMES)
EEG17_INDICES = tuple(EEG63_CHANNEL_NAMES.index(name) for name in EEG17_CHANNEL_NAMES)
EEG_REGION_NAMES = (
    'prefrontal', 'frontal', 'frontocentral', 'central', 'temporal', 'centroparietal',
    'parietal', 'parieto_occipital', 'occipital',
)
_EEG_PREFIX_REGION = {
    'Fp': 'prefrontal', 'AF': 'prefrontal', 'F': 'frontal', 'FC': 'frontocentral',
    'FT': 'temporal', 'C': 'central', 'T': 'temporal', 'TP': 'temporal',
    'CP': 'centroparietal', 'P': 'parietal', 'PO': 'parieto_occipital', 'O': 'occipital',
}
_CTF_PREFIX_REGION = {'C': 'central', 'F': 'frontal', 'O': 'occipital', 'P': 'parietal', 'T': 'temporal'}


def _eeg_naming_prior(names):
    prefixes = [name.rstrip('0123456789z') for name in names]
    regions = [_EEG_PREFIX_REGION[prefix] for prefix in prefixes]
    edges = []
    previous_band = {}
    for band in _EEG_LATERAL_BANDS:
        row = band.split()
        edges.extend(zip(row, row[1:]))
        current_band = {name[len(name.rstrip('0123456789z')):]: name for name in row}
        edges.extend((previous_band[side], current_band[side]) for side in previous_band.keys() & current_band.keys())
        previous_band = current_band
    return regions, edges


def _ctf_naming_prior(names):
    regions = [_CTF_PREFIX_REGION[name[2]] for name in names]
    edges = []
    for name in names:
        prefix, row, column = name[:3], int(name[3]), int(name[4])
        edges.extend(((name, f'{prefix}{row + 1}{column}-1609'), (name, f'{prefix}{row}{column + 1}-1609')))
    return regions, edges


class ChannelTopologyEmbedding(nn.Module):
    def __init__(self, modality, num_channels, embed_dim):
        super().__init__()
        if num_channels < 1 or embed_dim < 1:
            raise ValueError('num_channels and embed_dim must be positive')
        modality = modality.lower()
        if modality == 'eeg' and num_channels in (17, 63):
            names = EEG17_CHANNEL_NAMES if num_channels == 17 else EEG63_CHANNEL_NAMES
            regions, edges = _eeg_naming_prior(names)
        elif modality == 'meg' and num_channels == 271:
            names = MEG271_CHANNEL_NAMES
            regions, edges = _ctf_naming_prior(names)
        else:
            raise ValueError('supported montages are 17/63-channel EEG and 271-channel MEG')

        self.channel_names = names
        self.num_channels = num_channels
        self.region_names = EEG_REGION_NAMES if modality == 'eeg' else tuple(_CTF_PREFIX_REGION.values())
        region_mask = torch.tensor([[region == label for region in regions] for label in self.region_names])
        self.register_buffer('region_mask', region_mask, persistent=False)
        indices = {name: i for i, name in enumerate(names)}
        adjacency = torch.eye(num_channels)
        for first, second in edges:
            if first in indices and second in indices:
                i, j = indices[first], indices[second]
                adjacency[i, j] = adjacency[j, i] = 1
        self.register_buffer('adjacency', adjacency / adjacency.sum(-1, keepdim=True), persistent=False)

        self.channel_embedding = nn.Parameter(torch.empty(num_channels, embed_dim))
        self.region_embedding = nn.Parameter(torch.empty(len(self.region_names), embed_dim))
        nn.init.normal_(self.channel_embedding, std=0.02)
        nn.init.normal_(self.region_embedding, std=0.02)
        self.signal_projection = nn.Linear(4, embed_dim)
        self.score = nn.Linear(embed_dim, 1, bias=False)

    def channel_weights(self, signal: Tensor) -> Tensor:
        floating_tensor(signal, 'sensor signal', (None, self.num_channels, None))
        values = signal.to(accumulation_dtype(signal))
        statistics = torch.stack((values.mean(-1), values.abs().mean(-1)), dim=-1)
        neighborhood = self.adjacency.to(statistics) @ statistics
        descriptors = torch.cat((statistics, neighborhood), dim=-1).to(self.signal_projection.weight.dtype)
        features = self.signal_projection(descriptors)
        region = self.region_mask.T.to(self.region_embedding) @ self.region_embedding
        logits = self.score(torch.tanh(features + (self.channel_embedding + region).to(features)))
        return logits.squeeze(-1).to(accumulation_dtype(logits)).softmax(dim=-1)

    def align_channels(self, signal: Tensor, source_names: Sequence[str]) -> Tensor:
        floating_tensor(signal, 'source signal', (None, len(source_names), None))
        index = {name: i for i, name in enumerate(source_names)}
        if len(index) != len(source_names):
            raise ValueError('source channel names must be unique')
        missing = tuple(name for name in self.channel_names if name not in index)
        if missing:
            raise ValueError(f'missing sensors required by this montage: {missing}')
        if tuple(source_names) == self.channel_names:
            return signal
        order = torch.tensor([index[name] for name in self.channel_names], device=signal.device)
        return signal.index_select(1, order)

    def region_indices(self, name: str) -> Tensor:
        if name not in self.region_names:
            raise ValueError(f'unknown anatomical region: {name}')
        return self.region_mask[self.region_names.index(name)].nonzero(as_tuple=True)[0]

    def regional_saliency(self, channel_weights: Tensor) -> dict[str, Tensor]:
        floating_tensor(channel_weights, 'channel saliency', (None, self.num_channels))
        if channel_weights.device != self.region_mask.device:
            raise ValueError('saliency must be on the montage device')
        with torch.autocast(device_type=channel_weights.device.type, enabled=False):
            values = channel_weights.to(accumulation_dtype(channel_weights))
            totals = values @ self.region_mask.T.to(values.dtype)
        return dict(zip(self.region_names, totals.unbind(dim=-1)))

    def forward(self, signal: Tensor) -> Tensor:
        gain = self.channel_weights(signal).to(signal) * self.num_channels
        return signal * gain.unsqueeze(-1)
