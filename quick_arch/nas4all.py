"""
NAS4All: algoritmo genético para busca de arquiteturas de CNN.

Uso mínimo:

    from quick_arch import NAS4All
    result = NAS4All(train_data, val_data).run()
    model = result.build_model()

Ver `NAS4All.__init__` para os parâmetros e `SearchResult` para a saída.
"""
import json
import os
import random
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime

import pandas as pd
import torch

from .datasets import infer_num_classes
from .individual import Individual
from .population import Population
from .search_space import SearchSpace, TrainConfig


def resolve_device(device="auto"):
    """'auto' escolhe CUDA, depois MPS (Apple Silicon), depois CPU."""
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class SearchResult:
    """Resultado de uma execução do NAS4All."""
    run_id: str
    best_id: str
    best_fitness: float
    best_layers: list
    input_shape: tuple
    num_classes: int
    generations_completed: int
    elapsed_seconds: float
    stop_reason: str
    history_path: str = None        # histórico por indivíduo/geração (JSON)
    weights_path: str = None        # pesos do melhor indivíduo ao fim da busca
    result_path: str = None         # este resultado, em JSON
    search_space: dict = field(default_factory=dict)
    train_config: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    coldcheck_results: list = field(default_factory=list)  # ver NAS4All.run (checagem a frio)
    coldcheck_winner: str = None

    def build_model(self):
        """Reconstrói a melhor arquitetura (pesos aleatórios) como nn.Sequential."""
        return Individual.build_model_from_layers(self.best_layers, self.input_shape)

    def load_model(self, map_location="cpu"):
        """Reconstrói a melhor arquitetura com os pesos obtidos ao fim da busca."""
        model = self.build_model()
        if not self.weights_path or not os.path.exists(self.weights_path):
            raise FileNotFoundError("Pesos do melhor indivíduo não encontrados.")
        model.load_state_dict(torch.load(self.weights_path, map_location=map_location))
        return model

    def to_json(self, path):
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        with open(path, "w") as f:
            json.dump(d, f, indent=4)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        d["input_shape"] = tuple(d["input_shape"])
        return cls(**d)


class NAS4All:

    def __init__(self, train_data, val_data, *,
                 num_classes=None,
                 input_shape=None,
                 search_space=None,
                 train_config=None,
                 device="auto",
                 seed=7,
                 generations=20,
                 initial_population=16,
                 min_population=4,
                 initial_crossover=0.9,
                 min_crossover=0.1,
                 initial_mutation=0.5,
                 min_mutation=0.1,
                 immigrant_fraction=0.3,
                 elite_size=3,
                 tournament_size=3,
                 max_execution_time=12 * 3600,
                 max_fitness=None,
                 output_dir="output",
                 run_id=None,
                 metadata=None,
                 verbose=True):
        """
        train_data, val_data: datasets do PyTorch com pares (tensor (C, H, W), rótulo).
        num_classes: inferido do atributo `classes` do dataset, se omitido.
        input_shape: inferido da primeira imagem de `train_data`, se omitido.
        search_space: `SearchSpace` (valores admissíveis das camadas).
        train_config: `TrainConfig` (treinamento de baixa fidelidade de cada candidato).
        device: "auto", "cuda", "mps", "cpu" ou torch.device.
        seed: semente do processo evolutivo.
        generations: número máximo de gerações (G); também define o ritmo do
            decaimento linear do tamanho da população e das taxas de crossover
            e mutação (fração geração-atual/G). Um G muito maior do que o
            alcançável dentro de max_execution_time faz esse decaimento nunca
            avançar de verdade (visto em execução real: só 16 de 336 gerações
            configuradas alcançadas em 12h). O default (20) vem de medir o
            tempo médio por indivíduo numa execução real (~185s, com
            train_fraction=0.4) e simular o decaimento até esse custo somar
            ~10h, deixando ~2h de margem dentro de 12h para variação entre
            execuções, o possível excesso de uma geração (o limite de tempo só
            é checado no início de cada geração) e a checagem a frio no final.
        initial_/min_population, initial_/min_crossover, initial_/min_mutation:
            valores inicial e mínimo de cada parâmetro adaptativo.
        immigrant_fraction: fração da população substituída por indivíduos
            aleatórios ao fim de cada geração.
        elite_size: quantos dos melhores indivíduos já encontrados são
            preservados entre gerações (elitismo) e, ao fim da busca,
            retreinados do zero na checagem a frio (ver `run`).
        max_execution_time: limite de tempo da busca, em segundos.
        max_fitness: interrompe a busca quando a aptidão do melhor indivíduo
            ultrapassa este valor (None = sem esse critério).
        output_dir / run_id: onde e com que nome salvar histórico, resultado e pesos.
        metadata: dicionário livre salvo junto com o resultado (ex.: nome do dataset).
        """
        self.train_data = train_data
        self.val_data = val_data
        self.input_shape = tuple(input_shape) if input_shape is not None else tuple(train_data[0][0].shape)

        if num_classes is None:
            num_classes = infer_num_classes(train_data)
        if num_classes is None:
            raise ValueError("Não foi possível inferir o número de classes; informe num_classes.")
        self.num_classes = num_classes

        self.search_space = search_space or SearchSpace()
        self.train_config = train_config or TrainConfig()
        self.device = resolve_device(device)
        self.seed = seed

        self.generations = generations
        self.initial_population = initial_population
        self.min_population = min_population
        self.initial_crossover = initial_crossover
        self.min_crossover = min_crossover
        self.initial_mutation = initial_mutation
        self.min_mutation = min_mutation
        self.immigrant_fraction = immigrant_fraction
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.max_execution_time = max_execution_time
        self.max_fitness = max_fitness

        self.output_dir = output_dir
        self.run_id = run_id or f"nas4all_{datetime.now().strftime('%d-%m-%Y-%H-%M-%S')}"
        self.metadata = metadata or {}
        self.verbose = verbose

        if not 1 <= min_population <= initial_population:
            raise ValueError("É preciso 1 <= min_population <= initial_population.")
        if generations < 1:
            raise ValueError("generations deve ser >= 1.")
        if elite_size < 1:
            raise ValueError("elite_size deve ser >= 1.")

        self.population = None

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def _parameters(self):
        keys = ["seed", "generations", "initial_population", "min_population", "initial_crossover",
                "min_crossover", "initial_mutation", "min_mutation", "immigrant_fraction", "elite_size",
                "tournament_size", "max_execution_time", "max_fitness"]
        d = {k: getattr(self, k) for k in keys}
        d["device"] = str(self.device)
        return d

    def update_parameters(self, initial_value, min_value, generation):
        """Decaimento linear: max(v_min, floor(v_0 - (v_0 - v_min) * g / G))."""
        reduction = (initial_value - min_value) * (generation / self.generations)
        return max(min_value, int(initial_value - reduction))

    def run(self):
        """Executa a busca e devolve um `SearchResult`."""
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

        os.makedirs(self.output_dir, exist_ok=True)
        history_path = os.path.join(self.output_dir, f"{self.run_id}.json")
        weights_path = os.path.join(self.output_dir, f"{self.run_id}_best_model.pth")
        result_path = os.path.join(self.output_dir, f"{self.run_id}_result.json")

        start_time = time.time()

        # A população inicial é treinada aqui; seu tempo conta para o limite.
        self.population = Population(
            id=self.run_id,
            population_size=self.initial_population,
            device=self.device,
            train_data=self.train_data,
            val_data=self.val_data,
            input_shape=self.input_shape,
            number_of_classes=self.num_classes,
            search_space=self.search_space,
            train_config=self.train_config,
            verbose=self.verbose,
        )

        best = max(self.population.individuals, key=lambda ind: ind.fitness, default=None)
        self._save_weights(best, weights_path)

        # ELITE (top-`elite_size`): generaliza o elitismo de um único indivíduo
        # para os `elite_size` melhores já encontrados. Com elitismo de um só,
        # aquele indivíduo volta à população toda geração em que sair dela e
        # passa a vencer a seleção por torneio repetidamente, virando pai de
        # crossover/mutação com frequência desproporcional -- o que amplifica
        # a própria vantagem de herança de pesos acumulada (quanto mais ele é
        # pai, mais descendentes partem de um "warm start" dele, inflando a
        # fitness de proxy deles também). Espalhar entre `elite_size` linhagens
        # reduz essa compounding em um único ancestral.
        elite = [best] if best is not None else []
        output = []
        execution_time = time.time() - start_time
        generations_completed = 0
        stop_reason = "max_generations"

        for generation in range(self.generations):

            if execution_time > self.max_execution_time:
                self._log(f"\nExceed max execution time {self.max_execution_time} seconds.")
                stop_reason = "max_execution_time"
                break

            if best is not None and self.max_fitness is not None and best.fitness > self.max_fitness:
                self._log(f"\nExceed max fitness {self.max_fitness}.")
                stop_reason = "max_fitness"
                break

            pop_size = self.update_parameters(self.initial_population, self.min_population, generation)
            crossover_rate = self.update_parameters(self.initial_crossover * 10, self.min_crossover * 10, generation) / 10
            mutation_rate = self.update_parameters(self.initial_mutation * 10, self.min_mutation * 10, generation) / 10

            self._log(f"Geração {generation + 1}: População = {pop_size}, "
                      f"Crossover = {crossover_rate:.4f}, Mutation = {mutation_rate:.4f}")

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            updated_population = []

            for _ in range(pop_size):

                # Descendentes são aceitos incondicionalmente; a pressão seletiva
                # vem do torneio da geração seguinte e o elitismo preserva o melhor.
                if random.random() < crossover_rate:
                    parent1 = parent2 = None
                    try:
                        parent1 = self.population.tournament_selection(self.tournament_size)
                        parent2 = self.population.tournament_selection(self.tournament_size)
                        # Evita autocruzamento (até 5 novos sorteios).
                        for _ in range(5):
                            if parent2.id != parent1.id:
                                break
                            parent2 = self.population.tournament_selection(self.tournament_size)

                        # `parent1` doa o corpo (extrator de características) e `parent2`
                        # só a cabeça -- o corpo carrega a maior parte dos pesos herdados,
                        # então quem tem a MAIOR fitness deve sempre doar o corpo, não
                        # ficar ao acaso da ordem de sorteio do torneio.
                        if parent2.fitness > parent1.fitness:
                            parent1, parent2 = parent2, parent1

                        individual = Population.crossover(parent1, parent2)
                        self._log(f"Crossover Parent {parent1.id} = {parent1.fitness:.4f}, "
                                  f"Parent {parent2.id} = {parent2.fitness:.4f}, "
                                  f"Child {individual.id} = {individual.fitness:.4f}")
                    except Exception as e:
                        self._log(f"[WARN] Falha no crossover entre "
                                  f"{getattr(parent1, 'id', '?')} e {getattr(parent2, 'id', '?')}: {e}")
                        individual = self.population.tournament_selection(self.tournament_size)
                else:
                    individual = self.population.tournament_selection(self.tournament_size)

                if random.random() < mutation_rate:
                    try:
                        individual = individual.mutate()
                        self._log(f"Mutation -> {individual.id} {individual.fitness:.4f}")
                    except Exception as e:
                        self._log(f"[WARN] Falha na mutação do indivíduo {individual.id}: {e}")

                updated_population.append(individual)

                if best is None or individual.fitness > best.fitness:
                    best = individual
                    self._save_weights(best, weights_path)

                self._log(f"BEST FITNESS {best.id} {best.fitness:.4f}")
                execution_time = time.time() - start_time
                self._log(f"Tempo de execução: {execution_time:.6f} segundos")

                output.append({
                    "generation": generation + 1,
                    "population_size": pop_size,
                    "crossover_rate": crossover_rate,
                    "mutation_rate": mutation_rate,
                    "time": execution_time,
                    "individual_fitness": individual.fitness,
                    "individual_id": individual.id,
                    "individual_layers": individual.layers,
                    "best_individual_fitness": best.fitness,
                    "best_individual_id": best.id,
                    "best_individual_layers": best.layers
                })

            # Imigrantes aleatórios: substituem uma fração sorteada da população.
            num_immigrants = max(1, round(len(updated_population) * self.immigrant_fraction))
            if len(updated_population) > 1:
                replace_idx = random.sample(range(len(updated_population)),
                                            min(num_immigrants, len(updated_population)))
                for i, idx in enumerate(replace_idx):
                    updated_population[idx] = self.population._create_random_individual(f"imm-g{generation + 1}-{i}")

            unique_architectures = len({json.dumps(ind.layers, sort_keys=True) for ind in updated_population})
            self._log(f"Diversidade: {unique_architectures}/{len(updated_population)} arquiteturas únicas na população")

            # Elitismo (top-`elite_size`): mantém os `elite_size` melhores
            # indivíduos já encontrados na execução (não só nesta geração).
            # `elite` acumula candidatos (elite anterior + população desta
            # geração), deduplica por id e mantém só os `elite_size` com maior
            # fitness; qualquer um deles ausente de `updated_population` por
            # acaso da amostragem volta a ela.
            candidates = {ind.id: ind for ind in elite}
            candidates.update({ind.id: ind for ind in updated_population})
            elite = sorted(candidates.values(), key=lambda ind: ind.fitness, reverse=True)[:self.elite_size]

            present_ids = {ind.id for ind in updated_population}
            missing_elite = [ind for ind in elite if ind.id not in present_ids]
            for i, ind in enumerate(missing_elite[:len(updated_population)]):
                updated_population[-(i + 1)] = ind

            self.population.individuals = updated_population
            generations_completed = generation + 1

            # Checkpoint a cada geração.
            pd.DataFrame(output).to_json(history_path, orient="records", indent=4)
            execution_time = time.time() - start_time

        pd.DataFrame(output).to_json(history_path, orient="records", indent=4)

        # CHECAGEM A FRIO: antes de escolher o indivíduo final que vai para o
        # retreino completo (caro: muitas épocas x várias sementes), retreina
        # do ZERO (sem herança de pesos, `inherited_weights=None`) cada um dos
        # `elite_size` finalistas pelo mesmo orçamento curto usado para um
        # indivíduo novo durante a busca (`compute_fitness_with_inheritance`,
        # mesmo `train_config`). A fitness de busca mistura qualidade de
        # arquitetura com quantas gerações de ajuste fino herdado aquela
        # linhagem acumulou -- um indivíduo com linhagem profunda de
        # crossover/mutação pode ter fitness de busca inflada só por isso, não
        # porque a arquitetura em si é melhor (é exatamente o que o retreino
        # completo mede, e por isso o retreino às vezes "piora" em relação à
        # fitness de busca). Treinar cada finalista do zero isola a qualidade
        # real da arquitetura dessa vantagem acumulada antes de gastar o
        # orçamento caro do retreino completo -- análogo a validações usadas
        # em NAS por compartilhamento de pesos.
        self._log(f"\n=== Checagem a frio: retreinando do zero os {len(elite)} finalistas ===")
        coldcheck_results = []
        cold_winner = None
        for finalist in elite:
            try:
                cold_individual = Individual(
                    self.device, f"coldcheck-{finalist.id}", self.train_data, self.val_data,
                    self.input_shape, layers=finalist.layers, inherited_weights=None, save_weights=False,
                    search_space=self.search_space, train_config=self.train_config, verbose=self.verbose,
                )
            except Exception as e:
                self._log(f"[WARN] Falha na checagem a frio de {finalist.id}: {e}")
                continue

            coldcheck_results.append({
                "id": finalist.id,
                "search_fitness": finalist.fitness,
                "cold_fitness": cold_individual.fitness,
                "layers": finalist.layers,
            })
            self._log(f"Checagem a frio {finalist.id}: fitness de busca={finalist.fitness:.4f}  "
                      f"fitness a frio={cold_individual.fitness:.4f}")

            if cold_winner is None or cold_individual.fitness > cold_winner.fitness:
                cold_winner = cold_individual

        coldcheck_winner_id = None
        if cold_winner is not None:
            self._log(f"Vencedor da checagem a frio: {cold_winner.id} (fitness a frio={cold_winner.fitness:.4f})")
            best = cold_winner
            coldcheck_winner_id = best.id
            self._save_weights(best, weights_path)
            if output:
                output[-1]["best_individual_fitness"] = best.fitness
                output[-1]["best_individual_id"] = best.id
                output[-1]["best_individual_layers"] = best.layers
                output[-1]["coldcheck_results"] = coldcheck_results
                output[-1]["coldcheck_winner"] = coldcheck_winner_id
                pd.DataFrame(output).to_json(history_path, orient="records", indent=4)

        result = SearchResult(
            run_id=self.run_id,
            best_id=best.id,
            best_fitness=best.fitness,
            best_layers=best.layers,
            input_shape=self.input_shape,
            num_classes=self.num_classes,
            generations_completed=generations_completed,
            elapsed_seconds=time.time() - start_time,
            stop_reason=stop_reason,
            history_path=history_path,
            weights_path=weights_path,
            result_path=result_path,
            search_space=self.search_space.to_dict(),
            train_config=self.train_config.to_dict(),
            parameters=self._parameters(),
            metadata=self.metadata,
            coldcheck_results=coldcheck_results,
            coldcheck_winner=coldcheck_winner_id,
        )
        result.to_json(result_path)
        return result

    def _save_weights(self, individual, path):
        """Um único arquivo por execução, sobrescrito a cada melhora."""
        if individual is None:
            return
        try:
            torch.save(individual.model.state_dict(), path)
        except Exception as e:
            self._log(f"[WARN] Falha ao salvar pesos do melhor indivíduo: {e}")
