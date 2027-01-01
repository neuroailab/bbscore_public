import importlib

BENCHMARK_REGISTRY = {}

# Import Benchmark to trigger registrations
# Optional imports are wrapped in try/except so that a missing optional
# dependency (e.g. decord on Apple Silicon) only disables the affected
# benchmarks rather than crashing the entire registry.
from benchmarks.NSD import NSDSharedBenchmark
from benchmarks.TVSD import TVSDBenchmark

_OPTIONAL_BENCHMARK_MODULES = [
    "benchmarks.BMD.BMDBenchmark",
    "benchmarks.FreemanZiemba2013.FreemanZiemba2013Benchmark",
    "benchmarks.MajajHong2015.MajajHong2015Benchmark",
    "benchmarks.TVSD.TVSDMonkeyTemporal",
    "benchmarks.TVSD.TVSDMarkov",
    "benchmarks.TVSD.TVSDOnlineMarkov",
    "benchmarks.Physion.PhysionContact",
    "benchmarks.Physion.PhysionPlacement",
    "benchmarks.ImageNet2012.ImageNet2012",
    "benchmarks.SSV2.SSV2Benchmark",
    "benchmarks.V1SineGratings.V1SineGratingsBenchmark",
    "benchmarks.LeBel2023.LeBel2023Benchmark",
    "benchmarks.Vinken2025.Vinken2025Benchmark",
    "benchmarks.Alljoined1.Alljoined1Benchmark",
    "benchmarks.NSDSynthetic.NSDSyntheticBenchmark",
    "benchmarks.NOD.NODBenchmark",
    "benchmarks.THINGSfMRI.THINGSfMRIBenchmark",
    "benchmarks.LAIONfMRI.LAIONfMRIBenchmark",
    "benchmarks.TripleN.TripleNBenchmark",
    "benchmarks.IntPhys2.IntPhys2",
    "benchmarks.GRASP.GRASP",
    "benchmarks.McMahon2023SocialActions.McMahon2023SocialActions",
    "benchmarks.HMDB51.HMDB51",
    "benchmarks.UCF101.UCF101",
    "benchmarks.Diving48.Diving48",
    "benchmarks.SSV2Classification.SSV2Classification",
    "benchmarks.VTAB.VTAB",
    "benchmarks.CIFAR10H.CIFAR10H",
    "benchmarks.FGVCAircraft.FGVCAircraft",
    "benchmarks.SVRT.SVRT",
    "benchmarks.FMD.FMD",
    "benchmarks.Cheng2023Numerosity.Cheng2023Numerosity",
    "benchmarks.THINGSOddOneOut.THINGSOddOneOut",
    "benchmarks.Pathfinder.Pathfinder",
    "benchmarks.LaMem.LaMem",
    "benchmarks.IRAVEN.IRAVEN",
    "benchmarks.ObjectNet.ObjectNet",
    "benchmarks.ModelVsHuman.ModelVsHuman",
]

for _module in _OPTIONAL_BENCHMARK_MODULES:
    try:
        importlib.import_module(_module)
    except ImportError as _e:
        print(f"[Warning] Failed to import benchmark module: {_module}\n{_e}")

# If you have other benchmark folders, add them to the list above.
