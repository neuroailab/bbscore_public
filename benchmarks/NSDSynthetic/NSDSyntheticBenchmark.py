from benchmarks.BBS import BenchmarkScore
from data.NSDShared import NSDStimulusSet
from data.NSDSynthetic import (
    NSDSyntheticStimulusSet,
    NSDSyntheticAssemblyV1,
    NSDSyntheticAssemblyV2,
    NSDSyntheticAssemblyV3,
    NSDSyntheticAssemblyV4,
    NSDSyntheticAssemblyVentral,
    NSDSyntheticAssemblyLateral,
    NSDSyntheticAssemblyParietal,
)
from benchmarks import BENCHMARK_REGISTRY


def _make_nsd_synthetic_benchmark(name, assembly_class):
    """Factory for NSD-Synthetic OOD benchmarks.

    Train stimulus: NSD shared natural images (existing NSDStimulusSet).
    Test stimulus: 284 synthetic images (NSDSyntheticStimulusSet).
    Assembly: NSD betas for train, synthetic betas for test.
    """
    class Cls(BenchmarkScore):
        def __init__(self, model_identifier, layer_name,
                     debug: bool = False, batch_size: int = 4):
            super().__init__(
                stimulus_train_class=NSDStimulusSet,
                model_identifier=model_identifier,
                layer_name=layer_name,
                stimulus_test_class=NSDSyntheticStimulusSet,
                assembly_class=assembly_class,
                assembly_train_kwargs={'train': True},
                assembly_test_kwargs={'train': False},
                batch_size=batch_size,
                num_workers=0,
                debug=debug,
            )

    Cls.__name__ = name
    Cls.__qualname__ = name
    return Cls


# Register all region variants
_REGIONS = {
    'NSDSyntheticV1':      NSDSyntheticAssemblyV1,
    'NSDSyntheticV2':      NSDSyntheticAssemblyV2,
    'NSDSyntheticV3':      NSDSyntheticAssemblyV3,
    'NSDSyntheticV4':      NSDSyntheticAssemblyV4,
    'NSDSyntheticVentral': NSDSyntheticAssemblyVentral,
    'NSDSyntheticLateral': NSDSyntheticAssemblyLateral,
    'NSDSyntheticParietal': NSDSyntheticAssemblyParietal,
}

for _name, _assembly in _REGIONS.items():
    _cls = _make_nsd_synthetic_benchmark(_name, _assembly)
    globals()[_name] = _cls
    BENCHMARK_REGISTRY[_name] = _cls
