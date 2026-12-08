"""
Indivíduo do NAS4All: uma arquitetura de CNN codificada como lista de camadas.

Cada gene é um dicionário com o tipo da camada e seus parâmetros, por exemplo
{"type": "Conv2d", "in_channels": 3, "out_channels": 32, "kernel_size": 3,
"stride": 1, "padding": 1}. A rede é obtida encadeando as camadas em ordem
(`build_model_from_layers`). Ao ser criado, o indivíduo é treinado (ou, se
herdou pesos, apenas avaliado) e sua aptidão é a acurácia de validação.
"""
import copy
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .layers import ResidualBlock
from .search_space import SearchSpace, TrainConfig


class Individual:

    def __init__(self, device, id, train_data, val_data, input_shape, layers=None,
                 inherited_weights=None, save_weights=True, search_space=None,
                 train_config=None, verbose=True):
        """
        device: dispositivo do PyTorch.
        id: identificador do indivíduo.
        train_data / val_data: datasets de treino e validação (itens já são tensores).
        input_shape: formato da imagem de entrada (C, H, W).
        layers: lista de camadas (cromossomo).
        inherited_weights: state_dict herdado dos progenitores (opcional).
        save_weights: mantém os pesos treinados em memória, para herança.
        search_space / train_config: ver `search_space.py`.
        """
        self.id = id
        self.device = device
        self.input_shape = tuple(input_shape)
        self.train_data = train_data
        self.val_data = val_data
        self.layers = layers if layers else []
        self.inherited_weights = inherited_weights
        self.save_weights = save_weights
        self.search_space = search_space or SearchSpace()
        self.train_config = train_config or TrainConfig()
        self.verbose = verbose
        self.model = self._build_model()
        self.fitness = self.compute_fitness_with_inheritance()

        self._log(f"ID {self.id} FITNESS {self.fitness:.4f}")
        self._log(f"{self.layers}\n")

    def _log(self, msg):
        if self.verbose:
            print(msg)

    # ------------------------------------------------------------------ #
    # Construção do modelo
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_weights_safely(model, state_dict):
        """
        Carrega os pesos compatíveis (mesma chave e forma); mantém os demais.

        Buffers de BatchNorm (running_mean/running_var/num_batches_tracked)
        nunca são herdados, mesmo quando chave e forma batem: eles foram
        calibrados para a distribuição de ativação do modelo de origem, que
        pode não existir mais depois de um crossover ou mutação (ex.: uma
        camada antes mudou) -- herdá-los errados satura a rede e pode
        colapsar a fitness pro nível de chance antes do treino. Mantendo o
        valor padrão (média 0, variância 1) do módulo recém-construído, as
        próprias épocas de treino/ajuste fino recalibram esses buffers
        normalmente (toda passada em modo `train()` já atualiza isso).
        """
        model_dict = model.state_dict()
        new_state_dict = {}
        for key in model_dict.keys():
            if (key in state_dict
                    and model_dict[key].shape == state_dict[key].shape
                    and not key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))):
                new_state_dict[key] = state_dict[key]
            else:
                new_state_dict[key] = model_dict[key]
        model.load_state_dict(new_state_dict)

    @staticmethod
    def _sequential_index_map(layers):
        """
        Devolve, para cada posição `i` de `layers`, o índice do módulo
        correspondente dentro do `nn.Sequential` real produzido por
        `build_model_from_layers` -- necessário porque Conv2d e Linear (exceto
        a última) inserem um módulo ReLU extra sem peso, deslocando o índice
        real de tudo que vem depois em relação ao índice na lista de camadas.
        Duplicado de `Population._sequential_index_map` (evita import
        circular entre individual.py e population.py).
        """
        indices = []
        seq_idx = 0
        n = len(layers)

        for i, layer in enumerate(layers):
            indices.append(seq_idx)

            if layer["type"] == "Conv2d":
                seq_idx += 2  # Conv2d + ReLU
            elif layer["type"] == "Linear":
                seq_idx += 1 if i == n - 1 else 2  # Linear [+ ReLU se não for a última]
            else:
                seq_idx += 1  # BatchNorm2d, Dropout, Flatten, MaxPool2d, ResidualBlock

        return indices

    @staticmethod
    def _copy_matching_weights(source_weights, source_idx, dest_weights, dest_idx):
        """
        Copia todas as entradas do state_dict do módulo na posição `source_idx`
        para a posição `dest_idx` -- por PREFIXO de chave, então cobre tanto
        camadas simples ("N.weight"/"N.bias") quanto ResidualBlock, cujos
        parâmetros são aninhados (ex. "N.conv1.weight", "N.bn1.weight", ...).
        Duplicado de `Population._copy_matching_weights`.
        """
        prefix = f"{source_idx}."

        for key, value in source_weights.items():
            if key.startswith(prefix):
                suffix = key[len(prefix):]
                dest_weights[f"{dest_idx}.{suffix}"] = value.clone()

    def _build_model(self):
        model = Individual.build_model_from_layers(self.layers, self.input_shape)
        if self.inherited_weights:
            try:
                Individual._load_weights_safely(model, self.inherited_weights)
            except Exception as e:
                self._log(f"Erro ao carregar pesos herdados: {e}")
        return model

    @staticmethod
    def build_model_from_layers(layers, input_shape):
        """
        Constrói um nn.Sequential a partir de uma lista de camadas (ex.: o
        `best_layers` de um `SearchResult`). Usado também no retreino final.
        """
        layers_list = []
        in_channels = input_shape[0]

        for idx, layer in enumerate(layers):

            if layer['type'] == 'Conv2d':
                layers_list.append(nn.Conv2d(in_channels, layer['out_channels'],
                                             kernel_size=layer['kernel_size'], stride=layer['stride'],
                                             padding=layer['padding']))
                layers_list.append(nn.ReLU())
                in_channels = layer['out_channels']

            elif layer['type'] == 'MaxPool2d':
                layers_list.append(nn.MaxPool2d(kernel_size=layer['kernel_size'], stride=layer['stride']))

            elif layer['type'] == 'BatchNorm2d':
                layers_list.append(nn.BatchNorm2d(layer['num_features']))

            elif layer['type'] == 'Dropout':
                layers_list.append(nn.Dropout(layer['p']))

            elif layer['type'] == 'Flatten':
                layers_list.append(nn.Flatten())

            elif layer['type'] == 'Linear':
                layers_list.append(nn.Linear(layer['in_features'], layer['out_features']))
                # Sem ReLU na camada de saída: ela produz os logits.
                if idx != len(layers) - 1:
                    layers_list.append(nn.ReLU())

            elif layer['type'] == 'ResidualBlock':
                layers_list.append(ResidualBlock(
                    in_channels=layer['in_channels'],
                    out_channels=layer['out_channels'],
                    stride=layer['stride'],
                    kernel_size=layer['kernel_size'],
                    padding=layer['padding']
                ))
                in_channels = layer['out_channels']

        return nn.Sequential(*layers_list)

    # ------------------------------------------------------------------ #
    # Treinamento e avaliação
    # ------------------------------------------------------------------ #
    def _evaluate(self, data, batch_size=None, max_batches=None):
        """Acurácia em `data`; com `max_batches`, avalia só uma amostra (checagem rápida)."""
        batch_size = batch_size or self.train_config.batch_size
        self.model.eval()
        correct = 0
        total = 0
        loader = DataLoader(data, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for i, (images, labels) in enumerate(loader):
                if max_batches is not None and i >= max_batches:
                    break
                images = images.view(images.size(0), *self.input_shape).to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels.to(self.device)).sum().item()

        self.model.train()
        return correct / total if total > 0 else 0.0

    def _train(self, epochs, learning_rate=None, stage="treino"):
        """
        Treinamento de baixa fidelidade, comum a indivíduos novos e ao ajuste
        fino de descendentes: Adam com decaimento de pesos, decaimento da taxa de
        aprendizado por cosseno, suavização de rótulos e limitação da norma do
        gradiente. Após `warmup_epochs`, se a acurácia numa amostra da validação
        ainda estiver próxima do nível de chance, o treinamento é interrompido.
        """
        cfg = self.train_config
        lr = cfg.learning_rate if learning_rate is None else learning_rate

        train_loader = DataLoader(self.train_data, batch_size=cfg.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        try:
            chance_level = 1.0 / self.layers[-1]["out_features"]
        except Exception:
            chance_level = None

        self.model.train()
        for epoch in range(epochs):
            for images, labels in train_loader:
                images = images.view(images.size(0), *self.input_shape).to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=cfg.grad_clip)
                optimizer.step()

            scheduler.step()

            if chance_level is not None and epoch == cfg.warmup_epochs - 1:
                probe_acc = self._evaluate(self.val_data, max_batches=cfg.probe_batches)
                if probe_acc < chance_level + cfg.chance_margin:
                    self._log(f"[EARLY STOP] {self.id}: acurácia {probe_acc:.4f} ~ nível de chance "
                              f"({chance_level:.4f}) após {epoch + 1} épocas de {stage} — abortando.")
                    break

        if self.save_weights:
            # Pesos mantidos em memória para herança pelos descendentes.
            self.inherited_weights = {
                key: value.detach().clone() for key, value in self.model.state_dict().items()
            }

    def compute_fitness_with_inheritance(self, epochs=None):
        """
        Indivíduos sem pesos herdados são treinados a partir de pesos aleatórios;
        descendentes (com pesos herdados) são apenas avaliados aqui -- o
        treinamento deles é o ajuste fino (`fine_tune`). A aptidão é a acurácia
        sobre o conjunto de validação completo.
        """
        self.model = self.model.to(self.device)
        if self.inherited_weights is None:
            self._train(self.train_config.epochs if epochs is None else epochs)
        return self._evaluate(self.val_data)

    @staticmethod
    def fine_tune(individual, epochs=None, learning_rate=None):
        """
        Ajuste fino de um descendente a partir dos pesos herdados. Usa por padrão
        o mesmo número de épocas de um indivíduo novo, para que a comparação
        entre eles não seja enviesada.
        """
        if not individual.inherited_weights:
            return
        epochs = individual.train_config.epochs if epochs is None else epochs
        individual._train(epochs, learning_rate=learning_rate, stage="ajuste fino")

    # ------------------------------------------------------------------ #
    # Mutação
    # ------------------------------------------------------------------ #
    def mutate(self, fine_tune_epochs=None):
        """Adição (0,4), remoção (0,3) ou alteração (0,3) de camada, seguida de ajuste fino."""
        mutated_individual = copy.deepcopy(self)
        mutation_type = random.choices(["add", "remove", "modify"], weights=[0.4, 0.3, 0.3])[0]

        # BUGFIX: `copy.deepcopy(self)` preserva `self.id` -- sem mudar isso, o
        # indivíduo mutado fica com o MESMO id do original, mesmo sendo uma
        # arquitetura diferente (e com fitness diferente). Como o id nunca muda
        # de novo depois disso, o MESMO par de pais pode produzir, em gerações
        # diferentes, vários objetos distintos com o id idêntico (visto em
        # execução real: um id apareceu com pelo menos 6 fitness diferentes ao
        # longo de uma run). Isso quebra qualquer deduplicação por id (ex.: o
        # elitismo top-N em `NAS4All.run`, que usa `{ind.id: ind for ind in
        # elite}`) -- um candidato bom pode ser silenciosamente substituído por
        # outro pior que por acaso "herdou" o mesmo id. Um sufixo aleatório
        # torna cada mutação única, sem precisar de um contador global.
        mutated_individual.id = f"{self.id}+mut-{mutation_type[:3]}{random.randint(0, 999999):06d}"

        if mutation_type == "add":
            mutated_individual._add_layer()
        elif mutation_type == "remove":
            mutated_individual._remove_layer()
        elif mutation_type == "modify":
            mutated_individual._modify_layer()

        mutated_individual._fix_layer_connections()

        if not self.train_config.weight_inheritance:
            # Ablação: descarta os pesos copiados do pai e treina do zero,
            # com o mesmo orçamento de um indivíduo novo.
            mutated_individual.inherited_weights = None
            mutated_individual.model = mutated_individual._build_model()
            mutated_individual.fitness = mutated_individual.compute_fitness_with_inheritance()
            return mutated_individual

        mutated_individual._adjust_weights()

        Individual.fine_tune(mutated_individual, fine_tune_epochs)
        mutated_individual.fitness = mutated_individual.compute_fitness_with_inheritance()

        return mutated_individual

    def _fix_layer_connections(self):
        """Recalcula canais, num_features e in_features para manter a rede funcional."""
        ss = self.search_space
        in_channels = self.input_shape[0]
        height, width = self.input_shape[1], self.input_shape[2]
        flatten_size = None

        # min_spatial_size: a mesma checagem já feita em `Population.crossover` e
        # `_create_random_individual` -- aqui fechando a lacuna que permitia uma
        # MUTAÇÃO ("add" inserindo MaxPool2d/Conv2d com stride, ou "modify"
        # tornando um kernel_size/stride existente mais agressivo) colapsar o
        # tamanho espacial para 1x1 ou menos sem ser bloqueada (só crossover e
        # criação inicial tinham o piso). Visto em execução real (MNIST): um
        # indivíduo assim passou pela mutação e só quebrou bem mais tarde, na
        # checagem a frio, com "Output size is too small". Levantar aqui a
        # mesma exceção que `Population.crossover` já trata (`except Exception`
        # em `NAS4All.run`, que descarta a mutação e mantém o indivíduo
        # anterior) fecha o buraco de uma vez.
        for i, layer in enumerate(self.layers):
            if layer["type"] in ("Conv2d", "ResidualBlock"):
                layer["in_channels"] = in_channels
                kernel_size = layer.get("kernel_size", 3)
                stride = layer.get("stride", 1)
                padding = layer.get("padding", 0)
                height = (height + 2 * padding - kernel_size) // stride + 1
                width = (width + 2 * padding - kernel_size) // stride + 1
                in_channels = layer["out_channels"]
                if height < ss.min_spatial_size or width < ss.min_spatial_size:
                    raise ValueError(
                        f"Mutação colapsaria o tamanho espacial para {height}x{width} "
                        f"(mínimo: {ss.min_spatial_size}x{ss.min_spatial_size})."
                    )
            elif layer["type"] == "MaxPool2d":
                height = (height - layer["kernel_size"]) // layer["stride"] + 1
                width = (width - layer["kernel_size"]) // layer["stride"] + 1
                if height < ss.min_spatial_size or width < ss.min_spatial_size:
                    raise ValueError(
                        f"Mutação colapsaria o tamanho espacial para {height}x{width} "
                        f"(mínimo: {ss.min_spatial_size}x{ss.min_spatial_size})."
                    )
            elif layer["type"] == "BatchNorm2d":
                layer["num_features"] = in_channels
            elif layer["type"] == "Flatten":
                flatten_size = in_channels * height * width
            elif layer["type"] == "Linear":
                if i == 0 or self.layers[i - 1]["type"] == "Flatten":
                    layer["in_features"] = flatten_size if flatten_size is not None else in_channels
                else:
                    layer["in_features"] = self.layers[i - 1]["out_features"]

    def _adjust_weights(self):
        """
        Mantém os pesos herdados compatíveis com a nova arquitetura; reinicializa
        os demais. Buffers de BatchNorm nunca são herdados (ver `_load_weights_safely`
        -- mesmo risco aqui: a mutação pode mudar uma camada antes de um
        BatchNorm2d existente, invalidando seu running_mean/running_var).
        """
        if self.inherited_weights:
            new_state_dict = {}
            model_dict = self._build_model().state_dict()
            for key in model_dict:
                if (key in self.inherited_weights
                        and model_dict[key].shape == self.inherited_weights[key].shape
                        and not key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))):
                    new_state_dict[key] = self.inherited_weights[key]
                else:
                    new_state_dict[key] = model_dict[key]
            self.inherited_weights = new_state_dict

    def _protected_indices(self):
        """Flatten e camada de saída nunca são removidas nem alteradas pela mutação."""
        protected = {i for i, layer in enumerate(self.layers) if layer["type"] == "Flatten"}
        if self.layers:
            protected.add(len(self.layers) - 1)
        return protected

    def _add_layer(self):
        """Insere uma nova camada no início da rede (recebe diretamente a imagem de entrada)."""
        ss = self.search_space
        in_channels = self.input_shape[0]
        layer_type = random.choice(["Conv2d", "MaxPool2d", "BatchNorm2d", "Dropout"])

        if layer_type == "Conv2d":
            kernel_size = random.choice(ss.conv_kernel_sizes)
            new_layer = {
                "type": "Conv2d",
                "in_channels": in_channels,
                "out_channels": random.choice(ss.conv_out_channels),
                "kernel_size": kernel_size,
                "stride": random.choice(ss.conv_strides),
                "padding": kernel_size // 2
            }
        elif layer_type == "MaxPool2d":
            new_layer = {"type": "MaxPool2d", "kernel_size": ss.maxpool_kernel_size, "stride": ss.maxpool_stride}
        elif layer_type == "BatchNorm2d":
            new_layer = {"type": "BatchNorm2d", "num_features": in_channels}
        else:
            new_layer = {"type": "Dropout", "p": random.uniform(*ss.dropout_range)}

        # BUGFIX (análogo ao bug de herança no crossover): inserir uma camada
        # no início desloca o índice REAL (no nn.Sequential) de TODAS as
        # camadas seguintes. Sem remapear `inherited_weights` por esse novo
        # índice, `_adjust_weights` casa cada camada com a entrada de peso na
        # posição ERRADA do state_dict -- na melhor das hipóteses só
        # reinicializa tudo (forma incompatível), na pior aplica, por
        # coincidência de forma, o peso de uma camada semanticamente
        # diferente, pior que uma inicialização aleatória.
        if self.inherited_weights:
            old_layers = list(self.layers)
            old_real_idx = Individual._sequential_index_map(old_layers)
            self.layers.insert(0, new_layer)
            new_real_idx = Individual._sequential_index_map(self.layers)
            remapped_weights = {}
            for i in range(len(old_layers)):
                Individual._copy_matching_weights(
                    self.inherited_weights, old_real_idx[i], remapped_weights, new_real_idx[i + 1]
                )
            self.inherited_weights = remapped_weights
        else:
            self.layers.insert(0, new_layer)

    def _remove_layer(self):
        """Remove uma camada sorteada, exceto Flatten e a camada de saída."""
        protected = self._protected_indices()
        candidates = [i for i in range(len(self.layers)) if i not in protected]
        if not candidates:
            return

        removed_idx = random.choice(candidates)

        # BUGFIX (mesmo motivo de _add_layer): remover uma camada desloca o
        # índice real de tudo que vem DEPOIS dela -- remapeia o que sobrou de
        # `inherited_weights` para o novo índice de cada camada remanescente.
        if self.inherited_weights:
            old_layers = list(self.layers)
            old_real_idx = Individual._sequential_index_map(old_layers)
            del self.layers[removed_idx]
            new_real_idx = Individual._sequential_index_map(self.layers)
            remapped_weights = {}
            for i in range(len(old_layers)):
                if i == removed_idx:
                    continue
                new_i = i if i < removed_idx else i - 1
                Individual._copy_matching_weights(
                    self.inherited_weights, old_real_idx[i], remapped_weights, new_real_idx[new_i]
                )
            self.inherited_weights = remapped_weights
        else:
            del self.layers[removed_idx]

    def _modify_layer(self):
        """Altera os parâmetros de uma camada sorteada, exceto Flatten e a camada de saída."""
        ss = self.search_space
        protected = self._protected_indices()
        candidates = [i for i in range(len(self.layers)) if i not in protected]
        if not candidates:
            return

        layer = self.layers[random.choice(candidates)]

        if layer["type"] == "Conv2d":
            layer["out_channels"] = random.choice(ss.conv_out_channels)
            layer["kernel_size"] = random.choice(ss.conv_kernel_sizes_modify)
            # O padding acompanha o novo kernel (padding = kernel // 2, como em
            # todas as camadas criadas); sem isso, passar de kernel 3 para 5 com
            # padding 1 encolheria a imagem em 2 pixels sem intenção.
            layer["padding"] = layer["kernel_size"] // 2
        elif layer["type"] == "MaxPool2d":
            layer["kernel_size"] = random.choice(ss.maxpool_kernel_sizes_modify)
            layer["stride"] = random.choice(ss.maxpool_strides_modify)
        elif layer["type"] == "Dropout":
            layer["p"] = random.uniform(*ss.dropout_range)
        elif layer["type"] == "Linear":
            layer["out_features"] = random.choice(ss.linear_out_features)
        # BatchNorm2d e ResidualBlock: sem parâmetros alteráveis pela mutação
        # (o num_features da BatchNorm2d é sempre derivado da camada anterior).
