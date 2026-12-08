"""
QuickArch: biblioteca do NAS4All, algoritmo genético para a busca automática de
arquiteturas de redes neurais convolucionais para classificação de imagens,
projetado para ser executado em uma única GPU de uso doméstico.

    from quick_arch import NAS4All, retrain, image_folder, split_train_val

    dados = image_folder("minhas_imagens/train", image_size=64)
    treino, validacao = split_train_val(dados, val_fraction=0.2, seed=7)
    resultado = NAS4All(treino, validacao, max_execution_time=2 * 3600).run()
    modelo = resultado.build_model()
"""
from .search_space import SearchSpace, TrainConfig
from .individual import Individual
from .population import Population
from .nas4all import NAS4All, SearchResult, resolve_device
from .retrain import retrain
from .datasets import (DATASETS, register_dataset, get_dataset, get_transforms, image_folder,
                       split_train_val, subsample, TransformSubset)
from .layers import ResidualBlock

__version__ = "0.1.0"

__all__ = [
    "NAS4All", "SearchResult", "SearchSpace", "TrainConfig", "retrain",
    "image_folder", "split_train_val", "subsample", "TransformSubset",
    "DATASETS", "register_dataset", "get_dataset", "get_transforms",
    "Individual", "Population", "ResidualBlock", "resolve_device", "__version__",
]
