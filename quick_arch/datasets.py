"""
Conjuntos de dados do QuickArch.

- `get_dataset` / `get_transforms`: conjuntos registrados em `DATASETS` (CIFAR10,
  MNIST, MNISTRotB, Rectangles), com as transformações usadas na busca e no
  retreino final.
- `image_folder`: carrega um conjunto de imagens do próprio usuário, organizado
  em uma subpasta por classe.
- `split_train_val` / `subsample`: divisão e amostragem reproduzíveis.

Todos os datasets devolvem pares (tensor da imagem com formato (C, H, W), rótulo).
"""
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, random_split
from torchvision.datasets import MNIST, CIFAR10, ImageFolder
from torchvision.transforms import (Compose, ToTensor, Normalize, RandomCrop,
                                    RandomHorizontalFlip, RandomErasing, Resize, Grayscale)


# --------------------------------------------------------------------------- #
# Conjuntos de dados adicionais usados nos experimentos
# --------------------------------------------------------------------------- #
class MNISTRotB(Dataset):
    """MNIST com rotação e fundo de imagem (arquivos .pt pré-processados)."""

    def __init__(self, root, train=True):
        self.root = root
        self.train = train
        file = "mnist_rotb_train_valid.pt" if train else "mnist_rotb_test.pt"
        self.data, self.targets = torch.load(os.path.join(root, file))
        self.classes = [str(i) for i in range(10)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx].unsqueeze(0), self.targets[idx]   # [1, 28, 28]


class Rectangles(Dataset):
    """Rectangles (retângulos horizontais x verticais), arquivos .amat."""

    def __init__(self, root, train=True):
        self.root = root
        self.train = train
        file = "rectangles_train.amat" if train else "rectangles_test.amat"
        data_np = np.loadtxt(os.path.join(root, file))
        self.data = torch.tensor(data_np[:, :-1].reshape(-1, 1, 28, 28).astype("float32"))
        self.targets = torch.tensor(data_np[:, -1].astype("int64"))
        self.classes = ["horizontal", "vertical"]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class TransformSubset(Dataset):
    """
    Aplica uma transformação adicional sobre um dataset cujos itens já são
    tensores. Permite usar transformações diferentes para treino e validação
    (ex.: aumento de dados só no treino) a partir de um mesmo dataset base.
    """

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        return self.transform(image), label


# --------------------------------------------------------------------------- #
# Registro
# --------------------------------------------------------------------------- #
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _identity(x):
    return x


def _load_cifar10(root, train):
    return CIFAR10(root=root, train=train, transform=ToTensor(), download=True)


def _load_mnist(root, train):
    return MNIST(root=root, train=train, transform=ToTensor(), download=True)


def _load_mnist_rotb(root, train):
    return MNISTRotB(root=root, train=train)


def _load_rectangles(root, train):
    return Rectangles(root=root, train=train)


DATASETS = {
    "CIFAR10": {
        "loader": _load_cifar10,
        "root": "./data",
        "search_train": Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), Normalize(CIFAR_MEAN, CIFAR_STD)]),
        "eval": Normalize(CIFAR_MEAN, CIFAR_STD),
        "retrain_train": Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), Normalize(CIFAR_MEAN, CIFAR_STD)]),
        "default_random_erasing_p": 0.5,
    },
    "MNIST": {
        "loader": _load_mnist,
        "root": "./data",
        "search_train": _identity,
        "eval": _identity,
        "retrain_train": _identity,
        "default_random_erasing_p": 0.0,
    },
    "MNISTRotB": {
        "loader": _load_mnist_rotb,
        "root": "./data/mnist_rotb",
        "search_train": _identity,
        "eval": _identity,
        "retrain_train": _identity,
        "default_random_erasing_p": 0.0,
    },
    "Rectangles": {
        "loader": _load_rectangles,
        "root": "./data/rectangles",
        "search_train": _identity,
        "eval": _identity,
        "retrain_train": _identity,
        "default_random_erasing_p": 0.0,
    },
}


def register_dataset(name, loader, root=".", search_train=_identity, eval=_identity,
                     retrain_train=_identity, default_random_erasing_p=0.0):
    """
    Registra um novo conjunto de dados. `loader(root, train)` deve devolver um
    Dataset de pares (tensor (C, H, W), rótulo), de preferência com o atributo
    `classes`. As transformações operam sobre tensores.
    """
    DATASETS[name] = {
        "loader": loader, "root": root, "search_train": search_train, "eval": eval,
        "retrain_train": retrain_train, "default_random_erasing_p": default_random_erasing_p,
    }


def get_dataset(name, train=True, root=None):
    """Carrega a partição de treino (train=True) ou de teste (train=False)."""
    if name not in DATASETS:
        raise ValueError(f"Conjunto de dados '{name}' não registrado. Opções: {sorted(DATASETS)}")
    spec = DATASETS[name]
    return spec["loader"](root or spec["root"], train)


def get_transforms(name, stage, random_erasing_p=None):
    """(transform_treino, transform_avaliação) para stage = "search" ou "retrain"."""
    spec = DATASETS[name]
    eval_tf = spec["eval"]
    if stage == "search":
        return spec["search_train"], eval_tf
    if stage == "retrain":
        p = spec["default_random_erasing_p"] if random_erasing_p is None else random_erasing_p
        train_tf = spec["retrain_train"]
        if p > 0:
            train_tf = Compose([train_tf, RandomErasing(p=p)])
        return train_tf, eval_tf
    raise ValueError("stage deve ser 'search' ou 'retrain'")


# --------------------------------------------------------------------------- #
# Dados do próprio usuário
# --------------------------------------------------------------------------- #
def image_folder(root, image_size=None, grayscale=False):
    """
    Carrega imagens organizadas em uma subpasta por classe:

        root/gato/001.jpg, root/gato/002.jpg, ..., root/cachorro/001.jpg, ...

    `image_size` (int ou (altura, largura)) redimensiona todas as imagens --
    necessário se elas tiverem tamanhos diferentes. `grayscale=True` converte
    para um canal. O dataset devolvido tem o atributo `classes`.
    """
    ops = []
    if grayscale:
        ops.append(Grayscale(num_output_channels=1))
    if image_size is not None:
        ops.append(Resize(image_size))
    ops.append(ToTensor())
    return ImageFolder(root, transform=Compose(ops))


# --------------------------------------------------------------------------- #
# Divisão e amostragem reproduzíveis
# --------------------------------------------------------------------------- #
def split_train_val(dataset, val_fraction=0.2, seed=7):
    """Divide `dataset` em (treino, validação) de forma reproduzível."""
    train_size = int((1.0 - val_fraction) * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    return tuple(random_split(dataset, [train_size, val_size], generator=generator))


def subsample(dataset, fraction, seed=7):
    """Amostra aleatória (reproduzível) de uma fração de `dataset`."""
    if fraction >= 1.0:
        return dataset
    size = max(1, int(len(dataset) * fraction))
    indices = random.Random(seed).sample(range(len(dataset)), size)
    return Subset(dataset, indices)


def infer_num_classes(dataset):
    """Procura o atributo `classes` no dataset ou nos datasets que ele envolve."""
    current = dataset
    for _ in range(10):
        classes = getattr(current, "classes", None)
        if classes is not None:
            return len(classes)
        nxt = getattr(current, "dataset", None) or getattr(current, "subset", None)
        if nxt is None:
            break
        current = nxt
    return None
