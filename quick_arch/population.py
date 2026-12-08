"""População do NAS4All: inicialização aleatória, seleção por torneio e crossover."""
import copy
import random
from concurrent.futures import ProcessPoolExecutor

from .individual import Individual
from .search_space import SearchSpace, TrainConfig


class Population:
    def __init__(self, id, population_size=1, device=None, train_data=None, val_data=None,
                 input_shape=None, number_of_classes=10, individuals=None,
                 search_space=None, train_config=None, verbose=True):

        self.id = id
        self.population_size = population_size
        self.verbose = verbose

        if individuals:
            self.individuals = individuals
            first = individuals[0]
            self.device = first.device
            self.input_shape = first.input_shape
            self.train_data = first.train_data
            self.val_data = first.val_data
            self.number_of_classes = first.layers[-1]["out_features"]
            self.search_space = first.search_space
            self.train_config = first.train_config
        else:
            self.device = device
            self.input_shape = tuple(input_shape)
            self.train_data = train_data
            self.val_data = val_data
            self.number_of_classes = number_of_classes
            self.search_space = search_space or SearchSpace()
            self.train_config = train_config or TrainConfig()
            self.individuals = self._initialize_population()

    def _initialize_population(self):
        ids = list(range(self.population_size))

        # Em GPU única os indivíduos são treinados em sequência: processos
        # paralelos não dão ganho real (a GPU serializa o trabalho) e cada um
        # reservaria seu próprio contexto CUDA, esgotando a memória. Em CPU, os
        # processos usam núcleos de verdade.
        if self.device is not None and str(self.device) != "cpu":
            return [self._create_random_individual(i) for i in ids]

        if not ids:
            return []

        with ProcessPoolExecutor() as ex:
            return list(ex.map(self._create_random_individual, ids))

    def _create_random_individual(self, id, min_layers=None, max_layers=None):
        """
        Gera um indivíduo aleatório: de `min_layers` a `max_layers - 2` tentativas
        de camadas no extrator de características (camadas que reduziriam a imagem
        a menos de um pixel são descartadas), Flatten, de uma a
        `max_layers - n - 1` camadas Linear ocultas e a camada de saída.
        """
        ss = self.search_space
        min_layers = ss.init_min_layers if min_layers is None else min_layers
        max_layers = ss.init_max_layers if max_layers is None else max_layers

        layers = []
        in_channels = self.input_shape[0]
        height, width = self.input_shape[1], self.input_shape[2]

        num_layers = random.randint(min_layers, max_layers - 2)

        for _ in range(num_layers):
            layer_type = random.choice(["Conv2d", "MaxPool2d", "BatchNorm2d", "Dropout", "ResidualBlock"])

            if layer_type in ("Conv2d", "ResidualBlock"):
                if layer_type == "Conv2d":
                    out_channels = random.choice(ss.conv_out_channels)
                    kernel_size = random.choice(ss.conv_kernel_sizes)
                    stride = random.choice(ss.conv_strides)
                else:
                    out_channels = random.choice(ss.residual_out_channels)
                    kernel_size = random.choice(ss.residual_kernel_sizes)
                    stride = random.choice(ss.residual_strides)
                padding = kernel_size // 2

                new_height = (height - kernel_size + 2 * padding) // stride + 1
                new_width = (width - kernel_size + 2 * padding) // stride + 1

                if new_height >= ss.min_spatial_size and new_width >= ss.min_spatial_size:
                    layer = {
                        "type": layer_type,
                        "in_channels": in_channels,
                        "out_channels": out_channels,
                        "kernel_size": kernel_size,
                        "stride": stride,
                        "padding": padding
                    }
                    layers.append(layer)
                    in_channels = out_channels
                    height, width = new_height, new_width

            elif layer_type == "MaxPool2d":
                kernel_size = ss.maxpool_kernel_size
                stride = ss.maxpool_stride
                new_height = (height - kernel_size) // stride + 1
                new_width = (width - kernel_size) // stride + 1
                # BUGFIX: a checagem antes era sobre o tamanho ATUAL ("height > 2"),
                # não sobre o RESULTADO do pooling -- podia passar da checagem e
                # ainda reduzir abaixo de `min_spatial_size`. Agora é sobre o
                # resultado, igual às demais camadas de redução.
                if new_height >= ss.min_spatial_size and new_width >= ss.min_spatial_size:
                    layers.append({"type": "MaxPool2d", "kernel_size": kernel_size, "stride": stride})
                    height, width = new_height, new_width

            elif layer_type == "BatchNorm2d":
                layers.append({"type": "BatchNorm2d", "num_features": in_channels})

            else:
                layers.append({"type": "Dropout", "p": random.uniform(*ss.dropout_range)})

        layers.append({"type": "Flatten"})

        num_layers_fc = random.randint(1, max_layers - num_layers - 1)
        in_features = in_channels * height * width

        for _ in range(num_layers_fc):
            out_features = random.choice(ss.linear_out_features)
            layers.append({"type": "Linear", "in_features": in_features, "out_features": out_features})
            in_features = out_features

        layers.append({"type": "Linear", "in_features": in_features, "out_features": self.number_of_classes})

        return Individual(
            id=f"{self.id}_{id}",
            device=self.device,
            input_shape=self.input_shape,
            train_data=self.train_data,
            val_data=self.val_data,
            layers=layers,
            search_space=self.search_space,
            train_config=self.train_config,
            verbose=self.verbose,
        )

    def tournament_selection(self, tournament_size=3):
        """Sorteia `tournament_size` indivíduos e devolve o de maior aptidão."""
        tournament = random.sample(self.individuals, min(tournament_size, len(self.individuals)))
        return max(tournament, key=lambda ind: ind.fitness)

    @staticmethod
    def crossover(parent1, parent2, fine_tune_epochs=None):
        """
        O descendente é o extrator de características de `parent1` seguido de
        uma porção do `parent2` -- sorteada entre só a cabeça (classificador)
        e a arquitetura completa dele (extrator + classificador). As
        dimensões são recalculadas; camadas que reduziriam a imagem a menos de um
        pixel são descartadas. Cada camada retida herda os pesos da camada de
        origem e o descendente passa por ajuste fino.
        """
        ss = parent1.search_space
        parent1_aux = copy.deepcopy(parent1.layers)
        while parent1_aux and parent1_aux[-1]["type"] in ("Flatten", "Linear"):
            parent1_aux.pop()

        # Ponto de corte no parent2: sorteado entre 0 (arquitetura completa
        # dele, extrator + cabeça) e o início da cabeça (só o classificador,
        # comportamento anterior) -- combina o extrator do parent1 com uma
        # porção do extrator do parent2 também, não só a cabeça dele. Isso
        # era evitado antes porque emendar o extrator do parent2 -- com os
        # próprios BatchNorm2d dele -- depois do extrator do parent1 colapsava
        # a fitness do filho pro nível de chance (visto em runs reais: 100%
        # dos filhos de crossover avaliados em ~0,10, mesmo com pais fortes):
        # o running_mean/running_var desses BatchNorm, calibrados para a
        # distribuição de ativação original do parent2, ficava errado pro que
        # realmente chega ali depois da emenda, saturando a rede. Isso já tem
        # uma defesa geral (ver `_load_weights_safely`/`_adjust_weights`):
        # buffers de BatchNorm nunca são herdados em NENHUM ponto da rede, não
        # só perto do corte -- o que torna seguro soltar o corte livre.
        flatten_start = len(parent2.layers) - 1
        for i, layer in enumerate(parent2.layers):
            if layer["type"] in ("Flatten", "Linear"):
                flatten_start = i
                break
        head_start = random.randint(0, flatten_start)

        child_layers = copy.deepcopy(parent1_aux + parent2.layers[head_start:])

        in_channels = parent1.input_shape[0]
        height, width = parent1.input_shape[1], parent1.input_shape[2]

        adjusted_child_layers = []
        retained_flat_indices = []   # posição de origem (em child_layers) de cada camada retida

        for i, layer in enumerate(child_layers):

            if layer["type"] in ("Conv2d", "ResidualBlock"):
                kernel_size = layer.get("kernel_size", 3)
                stride = layer.get("stride", 1)
                padding = layer.get("padding", 0)
                # No ResidualBlock só a primeira convolução usa `stride`; a segunda
                # preserva o tamanho, então a redução é a mesma de uma Conv2d.
                new_height = (height + 2 * padding - kernel_size) // stride + 1
                new_width = (width + 2 * padding - kernel_size) // stride + 1
                if new_height >= ss.min_spatial_size and new_width >= ss.min_spatial_size:
                    layer["in_channels"] = in_channels
                    adjusted_child_layers.append(layer)
                    retained_flat_indices.append(i)
                    in_channels = layer["out_channels"]
                    height, width = new_height, new_width

            elif layer["type"] == "BatchNorm2d":
                layer["num_features"] = in_channels
                adjusted_child_layers.append(layer)
                retained_flat_indices.append(i)

            elif layer["type"] == "MaxPool2d":
                new_height = (height - layer["kernel_size"]) // layer["stride"] + 1
                new_width = (width - layer["kernel_size"]) // layer["stride"] + 1
                if new_height >= ss.min_spatial_size and new_width >= ss.min_spatial_size:
                    adjusted_child_layers.append(layer)
                    retained_flat_indices.append(i)
                    height, width = new_height, new_width

            elif layer["type"] == "Dropout":
                layer["p"] = min(max(layer["p"], 0.1), 0.5)
                adjusted_child_layers.append(layer)
                retained_flat_indices.append(i)

            elif layer["type"] == "Flatten":
                in_channels = in_channels * height * width
                adjusted_child_layers.append(layer)
                retained_flat_indices.append(i)

            elif layer["type"] == "Linear":
                layer["in_features"] = in_channels
                adjusted_child_layers.append(layer)
                retained_flat_indices.append(i)
                in_channels = layer["out_features"]

        # Herança de pesos: o índice de cada camada no nn.Sequential real difere
        # do índice na lista (Conv2d e Linear ocultas inserem uma ReLU), então os
        # índices reais são calculados para pais e filho, e os pesos são copiados
        # por prefixo de chave (cobre também os parâmetros aninhados do ResidualBlock).
        child_weights = {}
        parent1_real_idx = Population._sequential_index_map(parent1.layers)
        parent2_real_idx = Population._sequential_index_map(parent2.layers)
        child_real_idx = Population._sequential_index_map(adjusted_child_layers)
        num_parent1_layers = len(parent1_aux)

        for dst_idx, flat_i in zip(child_real_idx, retained_flat_indices):
            if flat_i < num_parent1_layers:
                source_weights = parent1.inherited_weights
                source_idx = parent1_real_idx[flat_i]
            else:
                source_weights = parent2.inherited_weights
                source_idx = parent2_real_idx[head_start + (flat_i - num_parent1_layers)]
            if source_weights:
                Population._copy_matching_weights(source_weights, source_idx, child_weights, dst_idx)

        inherit = parent1.train_config.weight_inheritance
        if not inherit:
            # Ablação: o filho não herda pesos; o construtor o treina do zero
            # e já calcula a aptidão.
            child_weights = None

        child = Individual(
            device=parent1.device,
            id=f"[{parent1.id}]_[{parent2.id}]",
            input_shape=parent1.input_shape,
            train_data=parent1.train_data,
            val_data=parent1.val_data,
            layers=adjusted_child_layers,
            inherited_weights=child_weights,
            search_space=parent1.search_space,
            train_config=parent1.train_config,
            verbose=parent1.verbose,
        )

        if not inherit:
            return child

        Individual.fine_tune(child, fine_tune_epochs)
        child.fitness = child.compute_fitness_with_inheritance()
        return child

    @staticmethod
    def _sequential_index_map(layers):
        """Índice, no nn.Sequential real, do módulo correspondente a cada camada da lista."""
        indices = []
        seq_idx = 0
        n = len(layers)
        for i, layer in enumerate(layers):
            indices.append(seq_idx)
            if layer["type"] == "Conv2d":
                seq_idx += 2                         # Conv2d + ReLU
            elif layer["type"] == "Linear":
                seq_idx += 1 if i == n - 1 else 2    # Linear [+ ReLU se não for a saída]
            else:
                seq_idx += 1
        return indices

    @staticmethod
    def _copy_matching_weights(source_weights, source_idx, dest_weights, dest_idx):
        """Copia todas as entradas "source_idx.*" do state_dict para "dest_idx.*"."""
        prefix = f"{source_idx}."
        for key, value in source_weights.items():
            if key.startswith(prefix):
                dest_weights[f"{dest_idx}.{key[len(prefix):]}"] = value.clone()
