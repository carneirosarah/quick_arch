"""
Retreino final de uma arquitetura encontrada pelo NAS4All.

Protocolo (para evitar contaminação do teste):
  - treina do zero, com o orçamento completo (padrão: 120 épocas);
  - avalia o conjunto de TESTE uma única vez, com o modelo da última época -- o
    teste nunca é usado para escolher época, checkpoint ou hiperparâmetro;
  - repete para várias sementes e reporta média ± desvio-padrão.

    from quick_arch import retrain
    summary = retrain(result.best_layers, train_data, test_data, epochs=120, seeds=(1, 2, 3))
"""
import csv
import json
import os
import random
import statistics
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .individual import Individual
from .nas4all import resolve_device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predicted = model(images).argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    model.train()
    return correct / total


OPTIMIZER_NAMES = {"adam": "AdamW", "sgd": "SGD (Nesterov, momento 0.9)"}


def _build_optimizer(model, optimizer, lr, weight_decay):
    if optimizer == "sgd":
        lr = 0.05 if lr is None else lr
        wd = 5e-4 if weight_decay is None else weight_decay
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd), lr, wd
    if optimizer == "adam":
        lr = 0.001 if lr is None else lr
        # AdamW (não Adam): no Adam "clássico" o weight decay é somado ao
        # gradiente ANTES da normalização pela média móvel do quadrado do
        # gradiente -- o que faz a regularização efetiva variar por parâmetro
        # (e no fim ser mais fraca que o coeficiente nominal sugere). AdamW
        # desacopla o weight decay desse passo, aplicando-o direto sobre o
        # peso -- é o que torna o coeficiente comparável ao do SGD, e é a
        # prática recomendada hoje no lugar do Adam puro quando regularização
        # importa. Coeficiente default alinhado ao do SGD (era 1e-4, mais
        # fraco que o necessário com Adam puro).
        wd = 5e-4 if weight_decay is None else weight_decay
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd), lr, wd
    raise ValueError("optimizer deve ser 'adam' ou 'sgd'")


def retrain(layers, train_data, test_data, *, input_shape=None, val_data=None,
            epochs=120, batch_size=128, optimizer="adam", lr=None, weight_decay=None,
            label_smoothing=0.1, grad_clip=5.0, seeds=(1, 2, 3), num_workers=2,
            device="auto", output_dir=None, verbose=True, extra=None):
    """
    Retreina `layers` do zero e avalia uma única vez em `test_data`, para cada semente.

    train_data: treino (com o aumento de dados desejado já aplicado).
    test_data: teste oficial (sem aumento de dados).
    val_data: opcional, apenas para monitorar a convergência.
    output_dir: se informado, salva pesos e histórico por semente, results.csv e
        retrain_aggregate.json.
    extra: dicionário livre incluído no resumo (ex.: nome do dataset).

    Devolve um dicionário com a acurácia de teste por semente, média, desvio-padrão,
    número de parâmetros e tempo médio de treino.
    """
    device = resolve_device(device)
    input_shape = tuple(input_shape) if input_shape is not None else tuple(train_data[0][0].shape)
    pin = device.type == "cuda"
    common = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)

    def log(msg):
        if verbose:
            print(msg, flush=True)

    results = []
    lr_used = wd_used = None
    for seed in seeds:
        set_seed(seed)
        g_loader = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=g_loader, **common)
        val_loader = DataLoader(val_data, batch_size=256, shuffle=False, **common) if val_data is not None else None
        test_loader = DataLoader(test_data, batch_size=256, shuffle=False, **common)

        model = Individual.build_model_from_layers(layers, input_shape=input_shape).to(device)
        n_params = count_parameters(model)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        opt, lr_used, wd_used = _build_optimizer(model, optimizer, lr, weight_decay)
        scheduler = CosineAnnealingLR(opt, T_max=epochs)

        log(f"\n=== Semente {seed} | {n_params:,} parâmetros | {OPTIMIZER_NAMES[optimizer]} "
            f"lr={lr_used} weight_decay={wd_used} ===")

        history = []
        t0 = time.time()
        for epoch in range(epochs):
            model.train()
            running_loss, running_correct, seen = 0.0, 0, 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                opt.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                opt.step()
                running_loss += loss.item() * images.size(0)
                running_correct += (outputs.argmax(dim=1) == labels).sum().item()
                seen += images.size(0)

            current_lr = scheduler.get_last_lr()[0]
            scheduler.step()
            record = {"epoch": epoch + 1, "lr": current_lr,
                      "train_loss": running_loss / seen, "train_acc": running_correct / seen}
            msg = (f"Época {epoch + 1}/{epochs}  loss={record['train_loss']:.4f}  "
                   f"train_acc={record['train_acc']:.4f}  lr={current_lr:.6f}")
            if val_loader is not None:
                record["val_acc"] = evaluate(model, val_loader, device)
                msg += f"  val_acc={record['val_acc']:.4f}"
            log(msg + f"  [{(time.time() - t0) / 60:.1f} min]")
            history.append(record)

        train_time_s = time.time() - t0
        test_acc = evaluate(model, test_loader, device)   # avaliação ÚNICA no teste
        summary = {"seed": seed, "n_params": n_params, "train_time_s": train_time_s,
                   "test_acc": test_acc, "final_val_acc": history[-1].get("val_acc") if history else None,
                   "history": history, "finished_at": datetime.now().isoformat()}

        if output_dir:
            seed_dir = os.path.join(output_dir, f"seed_{seed}")
            os.makedirs(seed_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(seed_dir, "final_model.pth"))
            with open(os.path.join(seed_dir, "retrain_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)

        log(f"Semente {seed}: acurácia de TESTE = {test_acc:.4f}  (treino: {train_time_s / 3600:.2f} h)")
        results.append(summary)

    accs = [r["test_acc"] for r in results]
    times_h = [r["train_time_s"] / 3600 for r in results]
    aggregate = {
        "layers": layers,
        "input_shape": list(input_shape),
        "device": str(device),
        "protocol": {
            "epochs": epochs, "batch_size": batch_size, "optimizer": OPTIMIZER_NAMES[optimizer], "lr": lr_used,
            "weight_decay": wd_used, "label_smoothing": label_smoothing, "grad_clip": grad_clip,
            "val_monitoring": val_data is not None, "scheduler": "CosineAnnealingLR",
            "test_evaluation": "única, modelo da última época",
        },
        "seeds": list(seeds),
        "n_params": results[0]["n_params"] if results else None,
        "test_acc_per_seed": accs,
        "test_acc_mean": statistics.mean(accs) if accs else None,
        "test_acc_std": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        "train_time_h_mean": statistics.mean(times_h) if times_h else None,
        "finished_at": datetime.now().isoformat(),
    }
    if extra:
        aggregate.update(extra)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "results.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "test_acc", "n_params", "train_time_h", "final_val_acc"])
            for r in results:
                w.writerow([r["seed"], f"{r['test_acc']:.4f}", r["n_params"], f"{r['train_time_s'] / 3600:.3f}",
                            "" if r["final_val_acc"] is None else f"{r['final_val_acc']:.4f}"])
        with open(os.path.join(output_dir, "retrain_aggregate.json"), "w") as f:
            json.dump(aggregate, f, indent=2)

    if accs:
        log("\n" + "=" * 60)
        log(f"Acurácia de TESTE: {aggregate['test_acc_mean'] * 100:.2f} ± {aggregate['test_acc_std'] * 100:.2f}%  "
            f"({len(accs)} sementes: {', '.join(f'{a:.4f}' for a in accs)})")
        log(f"Parâmetros: {aggregate['n_params']:,}  |  Tempo médio de retreino: {aggregate['train_time_h_mean']:.2f} h")
    return aggregate
