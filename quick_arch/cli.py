"""
Linha de comando do QuickArch.

    quick-arch search  --dataset CIFAR10                 # busca + retreino final
    quick-arch search  --image-folder minhas_imagens/train --test-folder minhas_imagens/test --image-size 64
    quick-arch retrain --result output/CIFAR10/<run>_result.json

Também disponível como `python -m quick_arch ...`. Os scripts `Evolution.py` e
`retrain_best.py` do repositório são atalhos para `search` e `retrain`.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import traceback
from datetime import datetime

import torch
import torch.multiprocessing as mp

from .datasets import (DATASETS, TransformSubset, get_dataset, get_transforms, image_folder,
                       split_train_val, subsample, _identity)
from .nas4all import NAS4All, SearchResult, resolve_device
from .retrain import retrain
from .search_space import SearchSpace, TrainConfig

from torchvision.transforms import Compose, RandomErasing


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def _add_search_args(p):
    src = p.add_argument_group("dados")
    src.add_argument("-d", "--dataset", type=str, default=None, choices=sorted(DATASETS),
                     help="Conjunto de dados registrado (padrão: CIFAR10 se --image-folder não for usado).")
    src.add_argument("--image-folder", type=str, default=None,
                     help="Pasta com as imagens de TREINO do usuário, uma subpasta por classe.")
    src.add_argument("--test-folder", type=str, default=None,
                     help="Pasta com as imagens de TESTE (mesma organização); necessária para o retreino final.")
    src.add_argument("--image-size", type=int, nargs="+", default=None,
                     help="Redimensiona as imagens de --image-folder (um valor ou altura largura).")
    src.add_argument("--grayscale", action="store_true", help="Converte as imagens de --image-folder para um canal.")
    src.add_argument("--val-fraction", type=float, default=0.2,
                     help="Fração do treino reservada para validação (aptidão). Padrão: 0.2.")
    src.add_argument("--train-fraction", type=float, default=0.4,
                     help="Fração do treino usada para treinar os candidatos durante a busca "
                          "(1.0 = treino completo). O retreino final sempre usa o treino completo.")

    ga = p.add_argument_group("algoritmo genético")
    ga.add_argument("-s", "--seed", type=int, default=7,
                    help="Semente base: divisão e amostra dos dados; cada run usa seed + índice da run.")
    ga.add_argument("-r", "--n_runs", type=int, default=1, help="Número de execuções independentes.")
    ga.add_argument("--first-run", type=int, default=1,
                    help="Índice da primeira run (padrão: 1). A run i usa a semente seed + i - 1 e o nome run<i>. Para rodar execuções em processos separados (em paralelo), dê a cada processo um valor diferente (ex.: --first-run 1, --first-run 2, ...); sem isso, todos usam a mesma semente e repetem a mesma busca. A divisão e a amostra dos dados não mudam.")
    ga.add_argument("-p", "--population", type=int, default=16, help="Tamanho inicial da população.")
    ga.add_argument("--min-population", type=int, default=4, help="Tamanho mínimo da população.")
    ga.add_argument("-g", "--generations", type=int, default=20,
                     help="Número máximo de gerações; também define o ritmo do decaimento de "
                          "população/crossover/mutação. Default calculado a partir do tempo médio "
                          "por indivíduo medido em execução real (~185s), para encaixar o decaimento "
                          "completo (16 -> min-population) dentro de --max-time-hours com margem de "
                          "segurança -- ver NAS4All.__init__.")
    ga.add_argument("--elite-size", type=int, default=3,
                    help="Número de melhores indivíduos preservados entre gerações (elitismo) e "
                         "retreinados do zero na checagem a frio ao fim da busca.")
    ga.add_argument("--immigrant-fraction", type=float, default=0.3,
                    help="Fração da população substituída por indivíduos aleatórios a cada geração.")
    ga.add_argument("--max-time-hours", type=float, default=12.0, help="Limite de tempo por run, em horas.")
    ga.add_argument("--max-fitness", type=float, default=1.0,
                    help="Interrompe a run quando a aptidão do melhor indivíduo passa deste valor "
                         "(default 1 = desativado). A fitness de busca é um proxy de treino "
                         "abreviado, inflado pela herança de pesos acumulada entre gerações -- um "
                         "corte por limiar pode parar a busca por um motivo que não reflete "
                         "qualidade real de arquitetura, além de cortar o decaimento de "
                         "população/crossover/mutação antes de completar o ciclo em datasets mais "
                         "fáceis (ex.: MNIST). Ative só se quiser economizar tempo quando souber "
                         "que esse valor é difícil de ser superado por acaso.")
    ga.add_argument("--search-space", type=str, default=None,
                    help="JSON com valores do espaço de busca (chaves de quick_arch.SearchSpace); "
                         "chaves omitidas mantêm o padrão.")
    ga.add_argument("--epochs", type=int, default=12, help="Épocas de treino de cada candidato (e do ajuste fino).")
    ga.add_argument("--batch-size", type=int, default=64, help="Tamanho do lote durante a busca.")
    ga.add_argument("--weight-inheritance", action=argparse.BooleanOptionalAction, default=False,
                    help="Herança de pesos entre progenitores e descendentes (padrão: desativada; os "
                         "descendentes são treinados do zero). --weight-inheritance ativa a variante "
                         "com herança, avaliada na dissertação; os resultados vão para "
                         "<output-dir>/NAS4ALL_COM_HERANCA/<dataset>.")
    ga.add_argument("--device", type=str, default="auto", help="auto, cuda, mps ou cpu.")
    ga.add_argument("--output-dir", type=str, default="output", help="Diretório raiz dos resultados.")

    rt = p.add_argument_group("retreino final")
    rt.add_argument("--retrain-best", action=argparse.BooleanOptionalAction, default=True,
                    help="Ao final de cada run, retreina a melhor arquitetura e avalia no teste.")
    rt.add_argument("--retrain-epochs", type=int, default=120, help="Épocas do retreino final.")
    rt.add_argument("--retrain-seeds", type=int, nargs="+", default=[1, 2, 3],
                    help="Sementes do retreino final (reporta média ± desvio-padrão).")


def _image_size(value):
    if value is None:
        return None
    return value[0] if len(value) == 1 else tuple(value[:2])


def search_main(args):
    if args.dataset and args.image_folder:
        raise SystemExit("Use --dataset OU --image-folder, não ambos.")
    if not args.dataset and not args.image_folder:
        args.dataset = "CIFAR10"

    device = resolve_device(args.device)
    print(f"Device {device}\n")
    if device.type == "cuda":
        mp.set_start_method("spawn", force=True)

    base_seed = args.seed
    random.seed(base_seed)
    torch.manual_seed(base_seed)

    image_size = _image_size(args.image_size)
    if args.dataset:
        name = args.dataset
        dataset = get_dataset(name, train=True)
        train_tf, val_tf = get_transforms(name, stage="search")
    else:
        name = os.path.basename(os.path.normpath(args.image_folder))
        if name in ("train", "treino"):
            name = os.path.basename(os.path.dirname(os.path.abspath(args.image_folder)))
        dataset = image_folder(args.image_folder, image_size=image_size, grayscale=args.grayscale)
        train_tf, val_tf = _identity, _identity

    image, _ = dataset[0]
    num_classes = len(dataset.classes)

    # Divisão treino/validação e amostra de treino da busca: reproduzíveis e
    # iguais para todas as runs (que diferem só pela semente da evolução).
    train_data, val_data = split_train_val(dataset, val_fraction=args.val_fraction, seed=base_seed)
    train_data = TransformSubset(train_data, train_tf)
    val_data = TransformSubset(val_data, val_tf)

    if args.train_fraction < 1.0:
        full = len(train_data)
        train_data = subsample(train_data, args.train_fraction, seed=base_seed)
        print(f"Treino da busca reduzido para {args.train_fraction:.2f} do conjunto "
              f"({len(train_data)}/{full} imagens) -- use --train-fraction 1.0 para o treino completo.\n")

    search_space = SearchSpace.from_json(args.search_space) if args.search_space else SearchSpace()
    train_config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                               weight_inheritance=args.weight_inheritance)
    print(f"Herança de pesos: {'ATIVADA (variante com herança)' if args.weight_inheritance else 'desativada'}")
    metadata = {
        "dataset": args.dataset,
        "image_folder": os.path.abspath(args.image_folder) if args.image_folder else None,
        "test_folder": os.path.abspath(args.test_folder) if args.test_folder else None,
        "image_size": image_size,
        "grayscale": args.grayscale,
        "val_fraction": args.val_fraction,
        "train_fraction": args.train_fraction,
        "base_seed": base_seed,
    }

    today = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
    output_dir = (os.path.join(args.output_dir, "NAS4ALL_COM_HERANCA", name) if args.weight_inheritance
                  else os.path.join(args.output_dir, name))

    for run in range(args.n_runs):
        run_index = args.first_run + run
        print(f"\nRun {run + 1}/{args.n_runs} (run{run_index}, semente {base_seed + run_index - 1})\n")
        try:
            nas = NAS4All(
                train_data, val_data,
                num_classes=num_classes,
                input_shape=image.shape,
                search_space=search_space,
                train_config=train_config,
                device=device,
                seed=base_seed + run_index - 1,
                generations=args.generations,
                initial_population=args.population,
                min_population=min(args.min_population, args.population),
                immigrant_fraction=args.immigrant_fraction,
                elite_size=args.elite_size,
                max_execution_time=args.max_time_hours * 3600,
                max_fitness=args.max_fitness if args.max_fitness < 1 else None,
                output_dir=output_dir,
                run_id=f"{name}_{today}_run{run_index}",
                metadata=metadata,
            )
            result = nas.run()
            print(f"\nMelhor arquitetura ({result.best_fitness:.4f}): {result.best_layers}")
            print(f"Resultado salvo em {result.result_path}")
            del nas
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if args.retrain_best:
                if not args.dataset and not args.test_folder:
                    print("[retrain] Sem --test-folder: retreino final ignorado.")
                    continue
                print(f"\n[retrain] Run {run + 1}/{args.n_runs}: retreinando a melhor arquitetura "
                      f"(épocas={args.retrain_epochs}, sementes={args.retrain_seeds})...\n")
                # Processo separado: libera toda a memória da GPU usada pela busca.
                subprocess.run(
                    [sys.executable, "-m", "quick_arch", "retrain",
                     "--result", result.result_path,
                     "--epochs", str(args.retrain_epochs),
                     "--seeds", *[str(s) for s in args.retrain_seeds],
                     "--device", args.device,
                     "--output-dir", os.path.join(output_dir, f"{result.run_id}_retrain")],
                    check=True,
                )
        except Exception as e:
            print(f"Erro na execução {run + 1}/{args.n_runs}: {e}")
            traceback.print_exc()


# --------------------------------------------------------------------------- #
# retrain
# --------------------------------------------------------------------------- #
def _add_retrain_args(p):
    p.add_argument("--result", type=str, default=None,
                   help="Arquivo <run>_result.json gerado pela busca (recomendado).")
    p.add_argument("--json", type=str, default=None,
                   help="Histórico <run>.json da busca (alternativa a --result). "
                        "Sem nenhum dos dois, usa o histórico mais recente.")
    p.add_argument("--dataset", type=str, default=None, choices=sorted(DATASETS),
                   help="Dataset registrado. Padrão: lido do --result ou deduzido do caminho do --json.")
    p.add_argument("--image-folder", type=str, default=None, help="Treino do usuário (se não vier do --result).")
    p.add_argument("--test-folder", type=str, default=None, help="Teste do usuário (se não vier do --result).")
    p.add_argument("--image-size", type=int, nargs="+", default=None)
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam",
                   help="adam = AdamW (decaimento de pesos desacoplado); sgd = SGD com momento de Nesterov.")
    p.add_argument("--lr", type=float, default=None, help="Padrão: 0.001 (adam) ou 0.05 (sgd).")
    p.add_argument("--weight-decay", type=float, default=None, help="Padrão: 5e-4 (adam/AdamW e sgd).")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--random-erasing-p", type=float, default=None,
                   help="Random Erasing (0 desativa). Padrão: definido por dataset (0.5 no CIFAR-10, 0 nos demais).")
    p.add_argument("--val-split", type=float, default=0.0,
                   help="Fração do treino reservada só para monitorar a convergência.")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default=None, help="Padrão: retrain_output/<timestamp>")
    p.add_argument("--max-age-days", type=float, default=3,
                   help="Ao procurar o histórico mais recente, idade máxima em dias.")
    p.add_argument("--allow-stale-json", action="store_true")


def find_latest_output_json(search_root=".", max_age_days=3, allow_stale=False):
    """Histórico de busca (.json com "best_individual_layers") modificado mais recentemente."""
    candidates = []
    for path in glob.iglob(os.path.join(search_root, "**", "*.json"), recursive=True):
        if any(part in path for part in ("/.venv/", "/__pycache__/", "/.git/")):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, list) and data and "best_individual_layers" in data[-1]:
                candidates.append((os.path.getmtime(path), path))
        except Exception:
            continue
    if not candidates:
        raise FileNotFoundError("Nenhum histórico de busca encontrado; informe --result ou --json.")
    candidates.sort()
    mtime, path = candidates[-1]
    age_days = (datetime.now().timestamp() - mtime) / 86400
    if age_days > max_age_days and not allow_stale:
        raise FileNotFoundError(
            f"O histórico mais recente ('{path}') tem {age_days:.0f} dias (> {max_age_days}). "
            "Informe --result/--json ou use --allow-stale-json.")
    return path


def infer_dataset_name(json_path):
    """output/<dataset>/<dataset>_<data>_run<n>.json -> <dataset>."""
    candidates = [os.path.basename(os.path.dirname(os.path.abspath(json_path))),
                  os.path.basename(json_path).split("_")[0]]
    for name in candidates:
        if name in DATASETS:
            return name
    raise ValueError(f"Não foi possível deduzir o dataset de '{json_path}'. Informe --dataset "
                     f"(opções: {sorted(DATASETS)}) ou --image-folder/--test-folder.")


def retrain_main(args):
    meta = {}
    if args.result:
        result = SearchResult.from_json(args.result)
        layers, search_fitness, individual_id = result.best_layers, result.best_fitness, result.best_id
        meta = result.metadata or {}
        source = args.result
    else:
        source = args.json or find_latest_output_json(max_age_days=args.max_age_days,
                                                      allow_stale=args.allow_stale_json)
        with open(source) as f:
            last = json.load(f)[-1]
        layers, search_fitness = last["best_individual_layers"], last["best_individual_fitness"]
        individual_id = last.get("best_individual_id", "?")

    dataset = args.dataset or meta.get("dataset")
    train_folder = args.image_folder or meta.get("image_folder")
    test_folder = args.test_folder or meta.get("test_folder")
    image_size = _image_size(args.image_size) if args.image_size else meta.get("image_size")
    if isinstance(image_size, list):
        image_size = tuple(image_size)
    grayscale = args.grayscale or bool(meta.get("grayscale"))
    if not dataset and not train_folder:
        dataset = infer_dataset_name(source)

    if dataset:
        train_tf, eval_tf = get_transforms(dataset, stage="retrain", random_erasing_p=args.random_erasing_p)
        train_base = get_dataset(dataset, train=True, root=args.data_root)
        test_base = get_dataset(dataset, train=False, root=args.data_root)
        data_name = dataset
    else:
        if not test_folder:
            raise SystemExit("Informe --test-folder para o retreino com imagens próprias.")
        p = args.random_erasing_p or 0.0
        train_tf = Compose([RandomErasing(p=p)]) if p > 0 else _identity
        eval_tf = _identity
        train_base = image_folder(train_folder, image_size=image_size, grayscale=grayscale)
        test_base = image_folder(test_folder, image_size=image_size, grayscale=grayscale)
        data_name = os.path.basename(os.path.normpath(train_folder))

    if args.val_split > 0:
        g = torch.Generator().manual_seed(args.seeds[0])
        perm = torch.randperm(len(train_base), generator=g).tolist()
        n_val = int(round(len(train_base) * args.val_split))
        from torch.utils.data import Subset
        train_data = TransformSubset(Subset(train_base, perm[n_val:]), train_tf)
        val_data = TransformSubset(Subset(train_base, perm[:n_val]), eval_tf)
    else:
        train_data, val_data = TransformSubset(train_base, train_tf), None
    test_data = TransformSubset(test_base, eval_tf)

    output_dir = args.output_dir or os.path.join("retrain_output", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    print(f"Arquitetura carregada de: {source}")
    print(f"  ID: {individual_id}")
    print(f"  Aptidão na busca (validação, orçamento curto): {search_fitness:.4f}")
    print(f"  Camadas: {layers}")
    print(f"Dados: {data_name}  |  Sementes: {args.seeds}  |  Épocas: {args.epochs}  |  Saída: {output_dir}")

    retrain(layers, train_data, test_data, val_data=val_data,
            epochs=args.epochs, batch_size=args.batch_size, optimizer=args.optimizer,
            lr=args.lr, weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
            seeds=args.seeds, num_workers=args.num_workers, device=args.device, output_dir=output_dir,
            extra={"source": source, "individual_id": individual_id, "search_fitness": search_fitness,
                   "data": data_name, "random_erasing_p": args.random_erasing_p,
                   "val_split": args.val_split})


# --------------------------------------------------------------------------- #
def build_parser():
    parser = argparse.ArgumentParser(
        prog="quick-arch",
        description="QuickArch - NAS4All: busca evolutiva de arquiteturas de CNN para classificação de imagens.")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_search_args(sub.add_parser("search", help="Executa a busca (e, por padrão, o retreino final)."))
    _add_retrain_args(sub.add_parser("retrain", help="Retreina uma arquitetura e avalia no teste."))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "search":
        search_main(args)
    else:
        retrain_main(args)


if __name__ == "__main__":
    main()
