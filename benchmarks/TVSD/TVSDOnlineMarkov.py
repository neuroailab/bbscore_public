from benchmarks.BBS_online import OnlineAssemblyBenchmarkScorer
from benchmarks import BENCHMARK_REGISTRY

from data.TVSD_markov import (
    TVSDPooledHistoryAssembly,
    TVSDPooledMarkovAssembly,
    TVSDPooledLag2Assembly,
    TVSDPooledLag3Assembly,
    TVSDPooledLag4Assembly,
    TVSDPooledLag5Assembly,
    TVSDPooledLag6Assembly,
    TVSDPooledLag7Assembly,
    TVSDPooledLag8Assembly,
    TVSDPooledLag9Assembly,
    TVSDPooledLag10Assembly
)

# --- Pooled Cumulative History (Global) ---


class TVSD_Online_PooledBase(OnlineAssemblyBenchmarkScorer):
    """
    Base class that handles argument parsing.
    Changed to make model_identifier and layer_name OPTIONAL to support
    run.py calling convention when model='None'.
    """

    def __init__(self, model_identifier=None, layer_name=None, batch_size=256, debug=False,
                 source_monkey=None, target_monkey=None, source_cls=None, target_cls=None):

        # Handle batch_size if it comes in as a list
        if isinstance(batch_size, list):
            if len(batch_size) > 0:
                self.batch_size = batch_size[0]
            else:
                self.batch_size = 256
        else:
            self.batch_size = batch_size

        def source_factory():
            return source_cls(
                monkey=source_monkey,
                role='source',
                mapping_procedure='split_half'
            )

        def target_factory():
            return target_cls(
                monkey=target_monkey,
                role='target',
                mapping_procedure='split_half'
            )

        super().__init__(
            source_assembly_class=source_factory,
            target_assembly_class=target_factory,
            source_assembly_train_kwargs={'train': True},
            source_assembly_test_kwargs={'train': False},
            target_assembly_train_kwargs={'train': True},
            target_assembly_test_kwargs={'train': False},
            batch_size=self.batch_size,
            metrics=[],
            debug=debug
        )

# -----------------------------------------------------------------------------
# 4. Auto-Registration
# -----------------------------------------------------------------------------


monkeys = ['monkeyF', 'monkeyN']

lag_config = {
    2: TVSDPooledLag2Assembly,
    3: TVSDPooledLag3Assembly,
    4: TVSDPooledLag4Assembly,
    5: TVSDPooledLag5Assembly,
    6: TVSDPooledLag6Assembly,
    7: TVSDPooledLag7Assembly,
    8: TVSDPooledLag8Assembly,
    9: TVSDPooledLag9Assembly,
    10: TVSDPooledLag10Assembly
}


def register_online_temporal_benchmarks():

    # === A. Pooled History (Cumulative) ===
    for src_m in monkeys:
        for tgt_m in monkeys:
            def make_hist_class(sm, tm):
                class DynaHist(TVSD_Online_PooledBase):
                    # Make args optional here too
                    def __init__(self, model_identifier=None, layer_name=None, batch_size=256, debug=False):
                        if isinstance(batch_size, list):
                            batch_size = batch_size[0]

                        def src_fac():
                            return TVSDPooledHistoryAssembly(
                                monkey=sm, max_history_bins=17, mapping_procedure='split_half')

                        def tgt_fac():
                            return TVSDPooledMarkovAssembly(
                                monkey=tm, role='target', mapping_procedure='split_half')

                        OnlineTemporalAssemblyScorer.__init__(
                            self,
                            source_assembly_class=src_fac,
                            target_assembly_class=tgt_fac,
                            source_assembly_train_kwargs={'train': True},
                            source_assembly_test_kwargs={'train': False},
                            target_assembly_train_kwargs={'train': True},
                            target_assembly_test_kwargs={'train': False},
                            batch_size=batch_size,
                            metrics=[],
                            debug=debug
                        )
                return DynaHist

            BenchClass = make_hist_class(src_m, tgt_m)
            if src_m == tgt_m:
                name = f"TVSD_Online_PooledHistory_{src_m}_Full"
            else:
                name = f"TVSD_Online_PooledHistory_{src_m}_to_{tgt_m}_Full"

            BenchClass.__name__ = name
            BENCHMARK_REGISTRY[name] = BenchClass

    # === B. Fixed Lags (2-10) ===
    for src_m in monkeys:
        for tgt_m in monkeys:
            for lag_k, lag_cls in lag_config.items():

                def make_lag_class(sm, tm, l_cls):
                    class DynaLag(TVSD_Online_PooledBase):
                        # Make args optional
                        def __init__(self, model_identifier=None, layer_name=None, batch_size=256, debug=False):
                            super().__init__(
                                model_identifier, layer_name, batch_size, debug,
                                source_monkey=sm, target_monkey=tm,
                                source_cls=l_cls, target_cls=l_cls
                            )
                    return DynaLag

                BenchClass = make_lag_class(src_m, tgt_m, lag_cls)

                if src_m == tgt_m:
                    name = f"TVSD_Online_PooledLag{lag_k}_{src_m}_Full"
                else:
                    name = f"TVSD_Online_PooledLag{lag_k}_{src_m}_to_{tgt_m}_Full"

                BenchClass.__name__ = name
                BENCHMARK_REGISTRY[name] = BenchClass


# Run Registration
register_online_temporal_benchmarks()
