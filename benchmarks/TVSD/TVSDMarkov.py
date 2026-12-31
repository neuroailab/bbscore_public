from benchmarks.BBS import AssemblyBenchmarkScorer
from benchmarks import BENCHMARK_REGISTRY
from data.TVSD_temporal import TVSDSingleTimebinAssembly
from data.TVSD_markov import (
    TVSDHistoryAssembly,
    TVSDPooledMarkovAssembly,
    TVSDPooledHistoryAssembly,
    TVSDPooledLag1Assembly,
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

# --- 1. Markov State (Per-Timepoint) ---


class TVSDMarkovStateMap(AssemblyBenchmarkScorer):
    def __init__(self, monkey: str, current_time: int, target_time: int, debug: bool = False):
        class SourceMarkov(TVSDSingleTimebinAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=monkey, region='Full', timepoint=current_time, **kwargs)

        class TargetMarkov(TVSDSingleTimebinAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=monkey, region='Full', timepoint=target_time, **kwargs)
        super().__init__(source_assembly_class=SourceMarkov, target_assembly_class=TargetMarkov,
                         source_assembly_train_kwargs={'train': True}, source_assembly_test_kwargs={'train': False},
                         target_assembly_train_kwargs={'train': True}, target_assembly_test_kwargs={'train': False}, debug=debug)

# --- 2. Cumulative History (Per-Timepoint) ---


class TVSDCumulativeHistoryMap(AssemblyBenchmarkScorer):
    def __init__(self, monkey: str, target_time: int, debug: bool = False):
        class SourceHistory(TVSDHistoryAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=monkey, region='Full',
                                 target_timepoint=target_time, max_history_bins=17, **kwargs)

        class TargetState(TVSDSingleTimebinAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=monkey, region='Full', timepoint=target_time, **kwargs)
        super().__init__(source_assembly_class=SourceHistory, target_assembly_class=TargetState,
                         source_assembly_train_kwargs={'train': True}, source_assembly_test_kwargs={'train': False},
                         target_assembly_train_kwargs={'train': True}, target_assembly_test_kwargs={'train': False}, debug=debug)

# --- 3. Pooled Markov (Global) ---


class TVSDPooledMarkovMap(AssemblyBenchmarkScorer):
    def __init__(self, source_monkey: str, target_monkey: str, debug: bool = False):
        class SourcePooled(TVSDPooledMarkovAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=source_monkey, role='source', **kwargs)

        class TargetPooled(TVSDPooledMarkovAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=target_monkey, role='target', **kwargs)
        super().__init__(source_assembly_class=SourcePooled, target_assembly_class=TargetPooled,
                         source_assembly_train_kwargs={'train': True}, source_assembly_test_kwargs={'train': False},
                         target_assembly_train_kwargs={'train': True}, target_assembly_test_kwargs={'train': False}, debug=debug)

# --- 4. Pooled Cumulative History (Global) ---


class TVSDPooledCumulativeHistoryMap(AssemblyBenchmarkScorer):
    def __init__(self, source_monkey: str, target_monkey: str, debug: bool = False):
        class SourcePooledHist(TVSDPooledHistoryAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=source_monkey, **kwargs)

        # Target for history is still a Markov assembly
        class TargetPooled(TVSDPooledMarkovAssembly):
            def __init__(self, **kwargs):
                super().__init__(monkey=target_monkey, role='target', **kwargs)
        super().__init__(source_assembly_class=SourcePooledHist, target_assembly_class=TargetPooled,
                         source_assembly_train_kwargs={'train': True}, source_assembly_test_kwargs={'train': False},
                         target_assembly_train_kwargs={'train': True}, target_assembly_test_kwargs={'train': False}, debug=debug)

# --- 5. Pooled Fixed History (Lag k) ---


class TVSDPooledLagMap(AssemblyBenchmarkScorer):
    """
    Generic Scorer for Fixed History (Lag 2, 3, 4).
    Dynamically uses the specific lag_class provided.
    """

    def __init__(self, source_monkey: str, target_monkey: str, lag_class, debug: bool = False):
        class SourceLag(lag_class):
            def __init__(self, **kwargs):
                super().__init__(monkey=source_monkey, role='source', **kwargs)

        class TargetLag(lag_class):
            def __init__(self, **kwargs):
                super().__init__(monkey=target_monkey, role='target', **kwargs)

        super().__init__(source_assembly_class=SourceLag, target_assembly_class=TargetLag,
                         source_assembly_train_kwargs={'train': True}, source_assembly_test_kwargs={'train': False},
                         target_assembly_train_kwargs={'train': True}, target_assembly_test_kwargs={'train': False}, debug=debug)


# --- Registration ---
monkeys = ['monkeyF', 'monkeyN']
timebins = list(range(25, 200, 10))

# Updated configuration for Lags 2 through 10
lag_config = {
    1: TVSDPooledLag1Assembly,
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


def register_temporal_benchmarks():
    # --- Within-Monkey Benchmarks ---
    for m in monkeys:
        # 1. Pooled Markov
        def make_pooled_markov_within(mo):
            class DynaPM(TVSDPooledMarkovMap):
                def __init__(self, debug=False):
                    super().__init__(source_monkey=mo, target_monkey=mo, debug=debug)
            return DynaPM
        PM_within = make_pooled_markov_within(m)
        PM_within.__name__ = f"TVSD_PooledMarkov_{m}_Full"
        BENCHMARK_REGISTRY[PM_within.__name__] = PM_within

        # 2. Pooled History (Cumulative)
        def make_pooled_hist_within(mo):
            class DynaPH(TVSDPooledCumulativeHistoryMap):
                def __init__(self, debug=False):
                    super().__init__(source_monkey=mo, target_monkey=mo, debug=debug)
            return DynaPH
        PH_within = make_pooled_hist_within(m)
        PH_within.__name__ = f"TVSD_PooledHistory_{m}_Full"
        BENCHMARK_REGISTRY[PH_within.__name__] = PH_within

        # 3. Pooled Fixed History (Lags 2 through 10)
        for lag_k, lag_cls in lag_config.items():
            def make_pooled_lag_within(mo, cls):
                class DynaLag(TVSDPooledLagMap):
                    def __init__(self, debug=False):
                        super().__init__(source_monkey=mo, target_monkey=mo, lag_class=cls, debug=debug)
                return DynaLag

            Lag_within = make_pooled_lag_within(m, lag_cls)
            Lag_within.__name__ = f"TVSD_PooledLag{lag_k}_{m}_Full"
            BENCHMARK_REGISTRY[Lag_within.__name__] = Lag_within

        # 4. Per-Timepoint (Markov & History)
        for i in range(len(timebins) - 1):
            t_cur, t_nxt = timebins[i], timebins[i+1]

            def make_markov(mo, tc, tn):
                class DynaM(TVSDMarkovStateMap):
                    def __init__(self, debug=False):
                        super().__init__(mo, tc, tn, debug)
                return DynaM
            M = make_markov(m, t_cur, t_nxt)
            M.__name__ = f"TVSD_Markov_{m}_Full_{t_cur}ms_to_{t_nxt}ms"
            BENCHMARK_REGISTRY[M.__name__] = M

            def make_hist(mo, tn):
                class DynaH(TVSDCumulativeHistoryMap):
                    def __init__(self, debug=False):
                        super().__init__(mo, tn, debug)
                return DynaH
            H = make_hist(m, t_nxt)
            H.__name__ = f"TVSD_History_{m}_Full_to_{t_nxt}ms"
            BENCHMARK_REGISTRY[H.__name__] = H

    # --- Cross-Monkey Pooled Benchmarks ---

    # F to N
    def make_pooled_markov_f_to_n():
        class DynaPM_FN(TVSDPooledMarkovMap):
            def __init__(self, debug=False):
                super().__init__(source_monkey='monkeyF', target_monkey='monkeyN', debug=debug)
        return DynaPM_FN
    PM_FN = make_pooled_markov_f_to_n()
    PM_FN.__name__ = f"TVSD_PooledMarkov_monkeyF_to_monkeyN_Full"
    BENCHMARK_REGISTRY[PM_FN.__name__] = PM_FN

    def make_pooled_hist_f_to_n():
        class DynaPH_FN(TVSDPooledCumulativeHistoryMap):
            def __init__(self, debug=False):
                super().__init__(source_monkey='monkeyF', target_monkey='monkeyN', debug=debug)
        return DynaPH_FN
    PH_FN = make_pooled_hist_f_to_n()
    PH_FN.__name__ = f"TVSD_PooledHistory_monkeyF_to_monkeyN_Full"
    BENCHMARK_REGISTRY[PH_FN.__name__] = PH_FN

    # F to N Lags (2 through 10)
    for lag_k, lag_cls in lag_config.items():
        def make_pooled_lag_f_to_n(cls):
            class DynaLagFN(TVSDPooledLagMap):
                def __init__(self, debug=False):
                    super().__init__(source_monkey='monkeyF',
                                     target_monkey='monkeyN', lag_class=cls, debug=debug)
            return DynaLagFN

        Lag_FN = make_pooled_lag_f_to_n(lag_cls)
        Lag_FN.__name__ = f"TVSD_PooledLag{lag_k}_monkeyF_to_monkeyN_Full"
        BENCHMARK_REGISTRY[Lag_FN.__name__] = Lag_FN

    # N to F
    def make_pooled_markov_n_to_f():
        class DynaPM_NF(TVSDPooledMarkovMap):
            def __init__(self, debug=False):
                super().__init__(source_monkey='monkeyN', target_monkey='monkeyF', debug=debug)
        return DynaPM_NF
    PM_NF = make_pooled_markov_n_to_f()
    PM_NF.__name__ = f"TVSD_PooledMarkov_monkeyN_to_monkeyF_Full"
    BENCHMARK_REGISTRY[PM_NF.__name__] = PM_NF

    def make_pooled_hist_n_to_f():
        class DynaPH_NF(TVSDPooledCumulativeHistoryMap):
            def __init__(self, debug=False):
                super().__init__(source_monkey='monkeyN', target_monkey='monkeyF', debug=debug)
        return DynaPH_NF
    PH_NF = make_pooled_hist_n_to_f()
    PH_NF.__name__ = f"TVSD_PooledHistory_monkeyN_to_monkeyF_Full"
    BENCHMARK_REGISTRY[PH_NF.__name__] = PH_NF

    # N to F Lags (2 through 10)
    for lag_k, lag_cls in lag_config.items():
        def make_pooled_lag_n_to_f(cls):
            class DynaLagNF(TVSDPooledLagMap):
                def __init__(self, debug=False):
                    super().__init__(source_monkey='monkeyN',
                                     target_monkey='monkeyF', lag_class=cls, debug=debug)
            return DynaLagNF

        Lag_NF = make_pooled_lag_n_to_f(lag_cls)
        Lag_NF.__name__ = f"TVSD_PooledLag{lag_k}_monkeyN_to_monkeyF_Full"
        BENCHMARK_REGISTRY[Lag_NF.__name__] = Lag_NF


register_temporal_benchmarks()
