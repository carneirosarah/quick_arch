"""
Espaço de busca e configuração de treinamento do NAS4All.

`SearchSpace` reúne os valores admissíveis para os parâmetros de cada tipo de
camada. Os valores padrão são os usados nos experimentos da dissertação; para
adaptar a busca a outro problema ou a outro hardware, basta criar um
`SearchSpace` com outros valores (ou carregar um JSON com `SearchSpace.from_json`)
e passá-lo ao `NAS4All`.

`TrainConfig` reúne os parâmetros do treinamento de baixa fidelidade usado para
avaliar cada candidato durante a busca.
"""
from dataclasses import dataclass, field, asdict, fields
import json


@dataclass
class SearchSpace:
    # Camadas convolucionais (Conv2d)
    conv_out_channels: list = field(default_factory=lambda: [16, 32, 64, 128])
    conv_kernel_sizes: list = field(default_factory=lambda: [1, 3, 5])          # inicialização e adição
    conv_kernel_sizes_modify: list = field(default_factory=lambda: [3, 5])      # alteração por mutação
    conv_strides: list = field(default_factory=lambda: [1, 2])

    # Blocos residuais (gerados apenas na inicialização)
    residual_out_channels: list = field(default_factory=lambda: [16, 32, 64, 128])
    residual_kernel_sizes: list = field(default_factory=lambda: [1, 3, 5])
    residual_strides: list = field(default_factory=lambda: [1, 2])

    # Max pooling
    maxpool_kernel_size: int = 2                                                # inicialização e adição
    maxpool_stride: int = 2
    maxpool_kernel_sizes_modify: list = field(default_factory=lambda: [2, 3])   # alteração por mutação
    maxpool_strides_modify: list = field(default_factory=lambda: [1, 2])

    # Tamanho espacial mínimo (altura/largura, em pixels) que uma camada de
    # redução (Conv2d, MaxPool2d, ResidualBlock) pode deixar depois de
    # aplicada -- camadas que reduziriam a imagem abaixo disso são
    # descartadas na criação inicial e no crossover (ver search_space.py do
    # backup para a motivação completa: abaixo de ~2px a convolução/pooling
    # já não captura estrutura espacial, e permitir ir a 1x1 deixa o resto
    # do extrator operando sobre um único "pixel").
    min_spatial_size: int = 2

    # Dropout: probabilidade sorteada uniformemente neste intervalo
    dropout_range: tuple = (0.2, 0.5)

    # Camadas totalmente conectadas ocultas (mesmo conjunto na inicialização e na mutação)
    linear_out_features: list = field(default_factory=lambda: [64, 128, 256, 512])

    # Profundidade apenas da população INICIAL (a evolução pode aumentá-la livremente)
    init_min_layers: int = 2
    init_max_layers: int = 8

    def __post_init__(self):
        self.dropout_range = tuple(self.dropout_range)
        self.validate()

    def validate(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, list) and not value:
                raise ValueError(f"SearchSpace.{f.name} não pode ser vazio.")
        lo, hi = self.dropout_range
        if not 0.0 <= lo <= hi < 1.0:
            raise ValueError("SearchSpace.dropout_range deve satisfazer 0 <= min <= max < 1.")
        if self.min_spatial_size < 1:
            raise ValueError("SearchSpace.min_spatial_size deve ser >= 1.")
        if not 2 <= self.init_min_layers <= self.init_max_layers - 2:
            raise ValueError("SearchSpace exige 2 <= init_min_layers <= init_max_layers - 2.")

    def to_dict(self):
        d = asdict(self)
        d["dropout_range"] = list(self.dropout_range)
        return d

    @classmethod
    def from_dict(cls, d):
        """Cria um SearchSpace; chaves ausentes mantêm o valor padrão."""
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Chaves desconhecidas no espaço de busca: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


@dataclass
class TrainConfig:
    """Treinamento de baixa fidelidade usado para avaliar cada candidato."""
    epochs: int = 12                # épocas para indivíduos novos e para o ajuste fino dos descendentes
                                    # (mesmo padrão de `quick-arch search --epochs`)
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    grad_clip: float = 5.0
    warmup_epochs: int = 2          # épocas antes da checagem de nível de chance
    chance_margin: float = 0.03     # interrompe se acurácia < 1/C + margem
    probe_batches: int = 8          # lotes de validação usados na checagem
    weight_inheritance: bool = False  # True: descendentes herdam os pesos dos progenitores
                                      # (variante avaliada na dissertação; prejudicou a busca)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)
