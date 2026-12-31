from benchmarks.BBS import AssemblyBenchmarkScorer
from benchmarks import BENCHMARK_REGISTRY
from data.TVSD_temporal import TVSDSingleTimebinAssembly

# -----------------------------------------------------------------------------
# Base Class for Neural Time Mapping
# -----------------------------------------------------------------------------


class TVSDNeuralTimeMap(AssemblyBenchmarkScorer):
    """
    Base Benchmark Class for mapping between two specific neural states.
    Uses dynamic subclasses to bake in the required arguments, preventing
    instantiation errors in BBS.py.
    """

    def __init__(
        self,
        source_monkey: str,
        source_region: str,
        source_time: int,
        target_monkey: str,
        target_region: str,
        target_time: int,
        debug: bool = False
    ):
        # Create a dynamic subclass for the Source assembly
        # This binds the specific parameters to the class __init__
        class SourceAssembly(TVSDSingleTimebinAssembly):
            def __init__(self, **kwargs):
                super().__init__(
                    monkey=source_monkey,
                    region=source_region,
                    timepoint=source_time,
                    **kwargs
                )

        # Create a dynamic subclass for the Target assembly
        class TargetAssembly(TVSDSingleTimebinAssembly):
            def __init__(self, **kwargs):
                super().__init__(
                    monkey=target_monkey,
                    region=target_region,
                    timepoint=target_time,
                    **kwargs
                )

        super().__init__(
            source_assembly_class=SourceAssembly,
            target_assembly_class=TargetAssembly,
            # We explicitly set train kwarg, which will be passed to __init__
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            debug=debug
        )


# -----------------------------------------------------------------------------
# Dynamic Registration of All Combinations
# -----------------------------------------------------------------------------
# Ranges:
# Timebins: 25ms to 195ms (step 10ms)
# Constraint: Source Time < Target Time
# Combinations: All Monkeys (F, N) x All Regions (V1, V4, IT)

monkeys = ['monkeyF', 'monkeyN']
regions = ['V1', 'V4', 'IT']
timebins = list(range(25, 200, 10))  # [25, 35, ..., 195]


def register_benchmarks():
    """
    Generates and registers benchmarks for every valid combination of:
    - Source Monkey, Source Region, Source Time
    - Target Monkey, Target Region, Target Time
    Where Source Time < Target Time.
    """
    for src_m in monkeys:
        for tgt_m in monkeys:
            for src_r in regions:
                for tgt_r in regions:
                    # Iterate over all time combinations
                    for src_t in timebins:
                        for tgt_t in timebins:
                            # Only map to the future
                            if src_t >= tgt_t:
                                continue

                            # Construct Unique Name
                            # Format: TVSD_{SrcM}_{SrcR}_{SrcT}ms_to_{TgtM}_{TgtR}_{TgtT}ms
                            # Example: TVSD_MonkeyF_V1_25ms_to_MonkeyN_V4_35ms
                            benchmark_name = (
                                f"TVSD_{src_m}_{src_r}_{src_t}ms_to_"
                                f"{tgt_m}_{tgt_r}_{tgt_t}ms"
                            )

                            # Create dynamic class
                            # We use a closure (factory) to bind the loop variables correctly
                            def make_benchmark_class(sm, sr, st, tm, tr, tt):
                                class DynamicNeuralBench(TVSDNeuralTimeMap):
                                    def __init__(self, debug=False):
                                        super().__init__(
                                            source_monkey=sm,
                                            source_region=sr,
                                            source_time=st,
                                            target_monkey=tm,
                                            target_region=tr,
                                            target_time=tt,
                                            debug=debug
                                        )
                                return DynamicNeuralBench

                            # Instantiate the class factory
                            BenchClass = make_benchmark_class(
                                src_m, src_r, src_t, tgt_m, tgt_r, tgt_t
                            )

                            # Set class name for cleaner debugging/introspection
                            BenchClass.__name__ = benchmark_name

                            # Register
                            BENCHMARK_REGISTRY[benchmark_name] = BenchClass


# Execute registration
register_benchmarks()
