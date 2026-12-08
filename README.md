# QuickArch

Biblioteca do **NAS4All**, um algoritmo genético para a busca automática de
arquiteturas de redes neurais convolucionais (CNN) para classificação de imagens,
projetado para ser executado em uma única GPU de uso doméstico.

O NAS4All não utiliza células, redes base ou arquiteturas iniciais predefinidas:
as arquiteturas são construídas a partir de camadas elementares (convolução,
*max pooling*, normalização em lote, *dropout* e camadas totalmente conectadas) e
de um bloco residual, combinados livremente em ordem e quantidade, sem limite de
profundidade ao longo da evolução.

## Instalação

Requer Python 3.10 ou superior. Recomenda-se instalar antes a versão do
[PyTorch](https://pytorch.org/get-started/locally/) adequada à sua GPU.

```bash
pip install git+https://github.com/carneirosarah/quick_arch.git
```

ou, a partir de uma cópia local do repositório:

```bash
git clone https://github.com/carneirosarah/quick_arch.git
cd quick-arch
pip install -e .
```

## Uso pela linha de comando

```bash
# Busca no CIFAR-10 (download automático), seguida do retreino da melhor
# arquitetura e da avaliação no conjunto de teste
quick-arch search --dataset CIFAR10

# Três execuções independentes no MNIST
quick-arch search --dataset MNIST --n_runs 3

# Imagens próprias, organizadas em uma subpasta por classe, limitadas a 4 horas
quick-arch search --image-folder imagens/treino --test-folder imagens/teste \
                  --image-size 64 --max-time-hours 4

# Retreino isolado a partir do resultado de uma busca
quick-arch retrain --result output/CIFAR10/<execução>_result.json
```

Use `quick-arch search --help` e `quick-arch retrain --help` para ver todas as
opções. O comando também pode ser chamado como `python -m quick_arch`.

**Herança de pesos.** Por padrão, cada arquitetura gerada durante a busca é
treinada a partir de pesos aleatórios. A opção `--weight-inheritance` (ou
`TrainConfig(weight_inheritance=True)`, em Python) ativa a variante em que os
descendentes herdam os pesos dos progenitores e passam por um ajuste fino. Essa
variante foi avaliada na dissertação e produziu arquiteturas piores, pois a aptidão
passa a refletir o treinamento acumulado pela linhagem, e não apenas a arquitetura;
ela é mantida para fins de comparação.

## Uso como biblioteca

```python
from quick_arch import (NAS4All, SearchSpace, TrainConfig,
                        image_folder, split_train_val, retrain)

dados = image_folder("imagens/treino", image_size=64)
treino, validacao = split_train_val(dados, val_fraction=0.2, seed=7)

busca = NAS4All(treino, validacao,
                search_space=SearchSpace(conv_out_channels=[16, 32, 64]),
                train_config=TrainConfig(epochs=12, batch_size=64),
                max_execution_time=12 * 3600)
resultado = busca.run()
modelo = resultado.build_model()          # torch.nn.Module

teste = image_folder("imagens/teste", image_size=64)
resumo = retrain(resultado.best_layers, dados, teste, epochs=120, seeds=(1, 2, 3))
print(resumo["test_acc_mean"], resumo["test_acc_std"])
```

`SearchSpace` e `TrainConfig` são opcionais; seus valores padrão são os
utilizados na dissertação.

## Conjuntos de dados

### Conjuntos incluídos

| Nome | Obtenção |
|---|---|
| `CIFAR10`, `MNIST` | download automático pelo `torchvision` em `./data` |
| `MNISTRotB` | arquivos `.pt` em `./data/mnist_rotb`, gerados como descrito abaixo |
| `Rectangles` | arquivos `rectangles_train.amat` e `rectangles_test.amat` em `./data/rectangles` |

Os arquivos originais do MNIST-RotB e do Rectangles estão disponíveis em
<http://www.cs.toronto.edu/~larocheh/public/datasets/>.

#### Preparação do MNIST-RotB

1. Obtenha os arquivos brutos e coloque-os em `data/mnist_rotb/`:
   - **Fonte preferida:** `mnist_rotation_back_image_new.zip`, de Larochelle et al.
     (2007), disponível em <http://www.iro.umontreal.ca/~lisa/icml2007data/>. Dele são
     usados `mnist_all_background_images_rotation_normalized_train_valid.amat`
     (12.000 imagens de treino e validação) e
     `mnist_all_background_images_rotation_normalized_test.amat` (50.000 imagens de
     teste).
   - **Fonte alternativa:** se não tiver o `.amat` de treino e validação, use os
     arquivos `mnist_all_background_images_rotation_normalized_train.csv` e
     `mnist_all_background_images_rotation_normalized_val.csv`, disponibilizados por
     Serqueira, Bezerra e González (2020) em <https://zenodo.org/records/4252922>. O
     `.amat` de teste da fonte original continua necessário.
2. Converta-os para o formato lido pelo QuickArch:

   ```bash
   python scripts/prepare_mnist_rotb.py --root data/mnist_rotb
   ```

   O script detecta o formato de cada arquivo (cabeçalho, posição da coluna de
   rótulo, escala dos pixels) e imprime o que encontrou; confira essa saída. Ele
   gera, na mesma pasta, `mnist_rotb_train_valid.pt` e `mnist_rotb_test.pt`, cada um
   com a tupla `(data, targets)`: `data` é um tensor `float32` de forma `(N, 28, 28)`,
   com pixels em [0, 1], e `targets`, um tensor `int64` de forma `(N,)`.
3. Execute a busca com `quick-arch search --dataset MNISTRotB`.

### Conjunto de dados próprio

**Pela linha de comando.** Organize as imagens em uma subpasta por classe, com
pastas separadas para treino e teste:

```
minhas_imagens/
├── treino/
│   ├── gato/      001.jpg, 002.jpg, ...
│   └── cachorro/  001.jpg, 002.jpg, ...
└── teste/
    ├── gato/
    └── cachorro/
```

```bash
quick-arch search --image-folder minhas_imagens/treino \
                  --test-folder minhas_imagens/teste \
                  --image-size 64 --grayscale --max-time-hours 4
```

- `--image-size` redimensiona todas as imagens (um valor para imagens quadradas, ou
  altura e largura); é obrigatório se as imagens tiverem tamanhos diferentes.
  Imagens menores tornam a busca mais rápida.
- `--grayscale` converte as imagens para um canal (opcional).
- O número de classes é obtido das subpastas, e 20% das imagens de treino são
  reservadas para validação (`--val-fraction`).
- Sem `--test-folder`, a busca é executada, mas o retreino final e a avaliação no
  conjunto de teste não são realizados.
- Nas imagens próprias não se aplica aumento de dados.

**Em Python.** Para imagens em outro formato, use a biblioteca diretamente. A
classe `NAS4All` aceita qualquer `torch.utils.data.Dataset` que devolva pares
`(tensor (C, H, W), rótulo inteiro)`; o formato das imagens é inferido dos dados, e
o número de classes vem do atributo `classes` do dataset ou pode ser informado com
`num_classes=`. Diferentemente da linha de comando, a classe usa todo o conjunto de
treino recebido; para reproduzir a busca com 40% do treino (`--train-fraction`),
aplique `subsample`, como no exemplo. O retreino final é feito com a função `retrain`:

```python
from quick_arch import NAS4All, split_train_val, subsample, retrain

dados = MeuDataset("dados/treino")       # qualquer Dataset do PyTorch
teste = MeuDataset("dados/teste")
treino, validacao = split_train_val(dados, val_fraction=0.2, seed=7)
treino = subsample(treino, 0.4, seed=7)  # opcional: 40% do treino na busca, como na CLI

resultado = NAS4All(treino, validacao, num_classes=5).run()
resumo = retrain(resultado.best_layers, dados, teste, epochs=120, seeds=(1, 2, 3))
print(resumo["test_acc_mean"], resumo["test_acc_std"])
```

## Resultados de uma busca

- `output/<dataset>/<id>_result.json`: arquitetura escolhida, aptidões dos
  finalistas, parâmetros utilizados e critério de parada;
- histórico da busca (arquitetura e aptidão por indivíduo e geração) e pesos do
  melhor indivíduo;
- `output/<dataset>/<id>_retrain/`: retreino por semente e média ± desvio-padrão
  no conjunto de teste.

## Como citar

[REFERÊNCIA DA DISSERTAÇÃO]

## Licença

Distribuída sob a licença MIT. Veja o arquivo [LICENSE](LICENSE).
