"""BBScore benchmarks for the battery (29 entries, sets.BENCHMARKS): the task sets scored on all 574 analysed networks
(127 main-zoo networks at 803 layers, 447 controlled-zoo networks at 4 layers each).

    python run.py --model alexnet_trained --layer features.3 --benchmark Battery_aircraft
    python run.py --model gokce__resnet50_ecoset_300_seed-0__final --layer battery --benchmark Battery_isik

--layer battery = every layer the battery scored for that network. The readouts are fixed (the ones behind the stored
scores; see runner.py), so --metric is recorded but does not change the readout, and --batch-size is not used (the
stored runs used batch 16; $BBS_BATTERY_BATCH changes it). The result is the long table of the stored runs
(model, layer, name, set, task, metric, value, n), written to <battery data>/runs/<model>/results_<benchmark>.csv;
run() returns, per layer, {'metrics': {'<task>/<metric>': value, ...}, 'table': that csv, 'n_rows': n}.
"""
from benchmarks import BENCHMARK_REGISTRY

from . import runner
from . import sets as S


class BatteryBenchmark:
    BENCH = None  # key of sets.BENCHMARKS, set on each registered subclass

    def __init__(self, model_identifier, layer_name, batch_size=16, debug=False):
        self.model_identifier = model_identifier
        layers = layer_name if isinstance(
            layer_name, (list, tuple)) else [layer_name]
        if list(layers) == ['battery']:
            layers = [l for l, _ in S.stored_layers(model_identifier)]
            if not layers:
                raise ValueError(f'{model_identifier}: no stored battery layers (not one of the 574 networks); '
                                 'name the layers instead')
        self.layers = list(layers)
        self.single = not isinstance(
            layer_name, (list, tuple)) and layer_name != 'battery'
        self.debug = debug
        self.metrics = []

    def add_metric(self, name):
        self.metrics.append(name)

    def run(self):
        if self.debug:
            print(f'[battery] {self.BENCH}: {S.BENCHMARKS[self.BENCH]} model {self.model_identifier} '
                  f'layers {self.layers}', flush=True)
        rows, table = runner.run(
            self.BENCH, self.model_identifier, self.layers)
        res = {}
        for l in self.layers:
            r = [x for x in rows if x['layer'] == l]
            res[l] = dict(metrics={f"{x['task']}/{x['metric']}": float(x['value']) for x in r}, table=table,
                          n_rows=len(r))
        return res[self.layers[0]] if self.single else res


for _name in S.BENCHMARKS:
    BENCHMARK_REGISTRY[_name] = type(
        _name, (BatteryBenchmark,), {'BENCH': _name})
