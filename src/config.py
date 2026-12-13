"""Central configuration of the study design.

Every experimental constant lives here so that all stages share one definition.
Paths can be redirected with the EEGXAI_DATA_DIR, EEGXAI_RESULTS_DIR and
EEGXAI_FIGURES_DIR environment variables. Setting EEGXAI_SMOKE_TEST=1 shrinks
training and evaluation budgets for a fast end-to-end functional check; smoke-test
outputs are not valid results and default to separate directories.

Model checkpoints are stored inside the results directory, so resumable steps never
pick up weights produced by a different run.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE_TEST = os.environ.get("EEGXAI_SMOKE_TEST", "0") == "1"
_SUFFIX = "_smoke" if SMOKE_TEST else ""

DATA_DIR = Path(os.environ.get("EEGXAI_DATA_DIR", ROOT / "data"))
CACHE_DIR = DATA_DIR / "preprocessed"
EXCLUSION_DIR = DATA_DIR / "exclusions"
RESULTS_DIR = Path(os.environ.get("EEGXAI_RESULTS_DIR", ROOT / f"results{_SUFFIX}"))
FIGURES_DIR = Path(os.environ.get("EEGXAI_FIGURES_DIR", ROOT / f"figures{_SUFFIX}"))
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

# Datasets, task and architectures
DATASETS = ["BCI2a", "OpenBMI", "Physionet"]
MODELS = ["eegnet", "shallowfbcspnet", "eegconformer"]
N_CLASSES = 2
CLASS_EVENTS = {"left_hand": 0, "right_hand": 1}

# Common representation
HARMONIZED_CHANNELS = [
    "Fz", "FC3", "FC1", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
N_CHANNELS = len(HARMONIZED_CHANNELS)
SAMPLING_RATE = 160.0
FILTER_L_FREQ = 4.0
FILTER_H_FREQ = 40.0
EPOCH_TMIN = 0.0
EPOCH_TMAX = 3.0
BASELINE_TMIN = -1.0
N_TIMES = int(round((EPOCH_TMAX - EPOCH_TMIN) * SAMPLING_RATE))
N_BASELINE_TIMES = int(round((0.0 - BASELINE_TMIN) * SAMPLING_RATE))
EPSILON = 1e-8

# Objective trial-level quality control (peak-to-peak, volts)
QC_MAX_PTP = 1000e-6
QC_MIN_PTP = 1e-6
CACHE_VERSION = 2

# Training
SEEDS = [42, 123, 456, 789, 1024]
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 30
LEARNING_RATE = 1e-3
VALIDATION_FRACTION = 0.2
CLASS_IMBALANCE_THRESHOLD = 1.5
USE_AMP = True
DETERMINISTIC = True
SPLIT_SEED = 42
N_SOURCE_FOLDS = len(SEEDS)

# Functional-transfer gate and uncertainty
CHANCE_LEVEL = 0.5
BOOTSTRAP_RESAMPLES = 2000
ALPHA = 0.05

# Sensitivity analysis of step 5: source replicates whose held-out balanced accuracy
# does not exceed this value are excluded and all statistics are recomputed.
REPLICATE_EXCLUSION_BACC = 0.55

# Subject-level permutation tests of step 5
N_PERMUTATIONS = 10000
# Correlations whose confidence interval lies within +/- this value are reported as
# negligible (Cohen's small effect)
NEGLIGIBLE_CORRELATION = 0.1
# Random splits of each subject's trials for the split-half reliability of ERD maps
ERD_SPLIT_HALVES = 100

# Analyses: strict zero-shot primary analysis and a target-normalized sensitivity analysis
PRIMARY_ANALYSIS = "primary"
SENSITIVITY_ANALYSIS = "target_norm"
ANALYSES = [PRIMARY_ANALYSIS, SENSITIVITY_ANALYSIS]

# Explainers
EXPLAINERS = ["saliency", "gradient_input", "integrated_gradients", "smoothgrad"]
RANDOM_EXPLAINER = "random"
# Integrated Gradients steps are chosen per trial by the completeness check (Sundararajan et al.,
# 2017): every trial starts with the first entry of the schedule and is recomputed with the next
# entry while |sum(A) - (F(x) - F(0))| exceeds IG_COMPLETENESS_TOLERANCE x |F(x) - F(0)|.
IG_STEP_SCHEDULE = [50, 100, 300, 1000, 2000, 4000]
IG_COMPLETENESS_TOLERANCE = 0.05
IG_METHOD = "gausslegendre"
SMOOTHGRAD_SAMPLES = 25
# Noise SD relative to the trial SD. 1.3 equals 13-15% of the median trial range in all three
# datasets, within the 10-20% of the input range recommended by Smilkov et al. (2017).
SMOOTHGRAD_NOISE_RATIO = 1.3

# Trials entering XAI evaluation: "all" keeps incorrect trials for the secondary analyses
XAI_TRIAL_SELECTION = "all"
XAI_MAX_TRIALS_PER_SUBJECT = None
HIGH_CONFIDENCE_THRESHOLD = 0.8
XAI_BATCH_SIZE = 64
ATTRIBUTION_INTERNAL_BATCH = 2048
PERTURBATION_FORWARD_BATCH = 2048

# Structured-perturbation faithfulness
BLOCK_TIME_MS = 100
BLOCK_TIME_SAMPLES = int(round(SAMPLING_RATE * BLOCK_TIME_MS / 1000.0))
PERTURBATION_FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
N_RANDOM_PERTURBATION_REPEATS = 20
PERTURBATION_OPERATORS = ["P1", "P2"]
P2_NOISE_MODEL = "source_spectrum"

# Cascading parameter randomization
RANDOMIZATION_TRIALS_PER_CLASS = 10
NULL_MAP_TRIALS_PER_CLASS = 20

# Neurophysiological concordance
ERD_MU_BAND = (8.0, 13.0)
ERD_BETA_BAND = (13.0, 30.0)
WELCH_SEGMENT_SECONDS = 0.5
ROI_LEFT_SENSORIMOTOR = ["FC3", "C3", "CP3"]
ROI_RIGHT_SENSORIMOTOR = ["FC4", "C4", "CP4"]

if SMOKE_TEST:
    SEEDS = SEEDS[:2]
    N_SOURCE_FOLDS = len(SEEDS)
    XAI_MAX_TRIALS_PER_SUBJECT = 6
    MAX_EPOCHS = 2
    PATIENCE = 1
    BOOTSTRAP_RESAMPLES = 50
    N_PERMUTATIONS = 200
    ERD_SPLIT_HALVES = 5
    IG_STEP_SCHEDULE = [8, 32]
    SMOOTHGRAD_SAMPLES = 4
    N_RANDOM_PERTURBATION_REPEATS = 3
    RANDOMIZATION_TRIALS_PER_CLASS = 2
    NULL_MAP_TRIALS_PER_CLASS = 2
