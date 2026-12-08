"""
Converte os arquivos brutos do MNIST-RotBack (dígitos rotacionados + fundo)
para o formato .pt que `MNISTRotB` (em quick_arch/datasets.py) espera.

Fonte preferida (pacote original completo):
- Larochelle et al. (2007), http://www.iro.umontreal.ca/~lisa/icml2007data/
  mnist_rotation_back_image_new.zip -- dentro dele:
    mnist_all_background_images_rotation_normalized_train_valid.amat  (treino+validação já combinados)
    mnist_all_background_images_rotation_normalized_test.amat

Fonte alternativa (se não tiver o .amat de treino+validação combinado):
- treino e validação separados em CSV, do dataset usado no paper HBRKGA
  (Serqueira, Bezerra e González, 2020), hospedado em
  https://zenodo.org/records/4252922 -- arquivos:
    mnist_all_background_images_rotation_normalized_train.csv
    mnist_all_background_images_rotation_normalized_val.csv
  (nesse caso o .amat de teste ainda é necessário, da fonte original acima.)

Coloque os arquivos brutos (o .amat combinado OU os dois .csv, mais o .amat
de teste) na mesma pasta (por padrão data/mnist_rotb/), depois rode:

    python scripts/prepare_mnist_rotb.py --root data/mnist_rotb

Gera, nessa mesma pasta:
    mnist_rotb_train_valid.pt
    mnist_rotb_test.pt

O formato exato de cada arquivo (se tem cabeçalho, se o rótulo é a primeira
ou a última coluna) é detectado automaticamente; o script imprime o que
detectou em cada um -- confira antes de confiar no resultado.
"""
import argparse
import os

import numpy as np
import torch


def _is_number(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _split_pixels_label(data, path):
    """Identifica a coluna de rótulo (inteiros 0..9) -- primeira ou última -- e separa."""
    def looks_like_label(col):
        return np.all(col == np.round(col)) and col.min() >= 0 and col.max() <= 9

    if data.shape[1] != 785:
        raise ValueError(
            f"{path}: esperava 785 colunas (784 pixels + 1 rótulo), veio {data.shape[1]}."
        )

    if looks_like_label(data[:, -1]):
        pixels, labels = data[:, :-1], data[:, -1]
        label_pos = "última"
    elif looks_like_label(data[:, 0]):
        pixels, labels = data[:, 1:], data[:, 0]
        label_pos = "primeira"
    else:
        raise ValueError(
            f"{path}: não identifiquei a coluna de rótulo (nem a primeira, nem a última "
            f"coluna têm só inteiros 0..9)."
        )

    print(f"  {path}: {data.shape[0]} linhas -- rótulo na coluna {label_pos}, "
          f"classes presentes: {sorted(np.unique(labels).astype(int).tolist())}, "
          f"pixels min={pixels.min():.4f} max={pixels.max():.4f}")
    return pixels, labels.astype(np.int64)


def _load_csv_split(path):
    with open(path) as f:
        first_line = f.readline()
    has_header = any(not _is_number(tok) for tok in first_line.strip().split(","))
    data = np.loadtxt(path, delimiter=",", skiprows=1 if has_header else 0)
    print(f"  (cabeçalho detectado: {'sim' if has_header else 'não'})")
    return _split_pixels_label(data, path)


def _load_amat_split(path):
    data = np.loadtxt(path)
    return _split_pixels_label(data, path)


def _to_tensors(pixels, labels):
    pixels = pixels.astype(np.float32)
    if pixels.max() > 1.5:  # parece estar em 0..255, não normalizado
        print("  [!] pixels parecem estar em 0..255 -- normalizando para 0..1.")
        pixels = pixels / 255.0
    data = torch.from_numpy(np.ascontiguousarray(pixels.reshape(-1, 28, 28)))
    targets = torch.from_numpy(np.ascontiguousarray(labels))
    return data, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/mnist_rotb",
                         help="Pasta com os arquivos brutos e onde os .pt serão salvos.")
    args = parser.parse_args()

    train_valid_amat = os.path.join(args.root, "mnist_all_background_images_rotation_normalized_train_valid.amat")
    train_csv = os.path.join(args.root, "mnist_all_background_images_rotation_normalized_train.csv")
    val_csv = os.path.join(args.root, "mnist_all_background_images_rotation_normalized_val.csv")
    test_amat = os.path.join(args.root, "mnist_all_background_images_rotation_normalized_test.amat")

    if not os.path.exists(test_amat):
        raise FileNotFoundError(f"Não encontrei {test_amat} -- baixe/copie antes de rodar este script.")

    if os.path.exists(train_valid_amat):
        print("Lendo treino+validação (.amat já combinado)...")
        train_valid_pixels, train_valid_labels = _load_amat_split(train_valid_amat)
        n_train, n_val = None, None
    else:
        for f in (train_csv, val_csv):
            if not os.path.exists(f):
                raise FileNotFoundError(
                    f"Não encontrei {train_valid_amat} nem {f} -- baixe/copie um dos dois antes de rodar este script."
                )
        print("Lendo treino...")
        train_pixels, train_labels = _load_csv_split(train_csv)
        print("Lendo validação...")
        val_pixels, val_labels = _load_csv_split(val_csv)
        n_train, n_val = train_pixels.shape[0], val_pixels.shape[0]
        train_valid_pixels = np.concatenate([train_pixels, val_pixels], axis=0)
        train_valid_labels = np.concatenate([train_labels, val_labels], axis=0)

    print("Lendo teste...")
    test_pixels, test_labels = _load_amat_split(test_amat)

    train_valid_data, train_valid_targets = _to_tensors(train_valid_pixels, train_valid_labels)
    test_data, test_targets = _to_tensors(test_pixels, test_labels)

    out_train_valid = os.path.join(args.root, "mnist_rotb_train_valid.pt")
    out_test = os.path.join(args.root, "mnist_rotb_test.pt")
    torch.save((train_valid_data, train_valid_targets), out_train_valid)
    torch.save((test_data, test_targets), out_test)

    detalhe = f" ({n_train} treino + {n_val} validação)" if n_train is not None else ""
    print(f"\nOK:")
    print(f"  {out_train_valid}  ({train_valid_data.shape[0]} amostras{detalhe})")
    print(f"  {out_test}  ({test_data.shape[0]} amostras)")


if __name__ == "__main__":
    main()
