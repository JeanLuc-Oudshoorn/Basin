"""Edit the settings below, then run this file directly or with IPython %run."""

import sys
from pathlib import Path

# User settings (one fresh structural causal model per table).
NUM_TABLES = 3_500_000
SEED = 7  # Use None for a fresh random seed each execution.
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "01_generated"
MIN_ROWS = 112
MAX_ROWS = 2056  # Inclusive.
# Real series are usually longer than the model's context, so the model sees
# exactly the context length. Give that length a point mass instead of leaving
# it one value among ~2000; the rest stay uniform between MIN_ROWS and MAX_ROWS.
FULL_LENGTH_PROBABILITY = 0.5
# Lengths of the other tables: (low, high, weight) ranges, None for uniform.
# Blind-spot trials #23b to #23d moved them towards the real collection's
# lengths (a table's length sets the time scale its coarse view sees); none
# helped on balance, so they stay uniform.
ROW_RANGES = None
# Among full-length tables: simulate this many EARLIER rows and discard them, so
# the table is the tail of a longer history (mid-life trends, running cycles).
PREHISTORY_PROBABILITY = 0.5
MAX_PREHISTORY_ROWS = 2048  # Uniform 64..this; costs generation time, not disk.
MIN_COVARIATES = (
    3  # Includes a binary event source; other nodes are compound processes.
)

MAX_COVARIATES = 6
MAX_LAG = 512  # Maximum outcome-history lag.
MAX_LAG_COUNT = 4  # Internal SCM dependencies only; no lag columns are exported.
SEASONAL_LAG_PROBABILITY = (
    0.6  # If selected: 1/2/3 seasonal anchors with weights 80/16/4%.
)
LONG_LAG_PROBABILITY = (
    0.035  # One additional unstructured lag, subject to MAX_LAG_COUNT.
)
MAX_COVARIATE_LAG = (
    96  # Maximum delay for covariate edges, including events and switches.
)
INSTANTANEOUS_PROBABILITY = 0.02  # Otherwise there is at least one timestep of delay.
COVARIATE_DELAY_SCALE = 0.75  # Exponential scale; positive lag = 1 + floor(draw).
# Additional outcome lags in 2..7: zero/one/two with probabilities 15/75/10%.
VARIANCE_DYNAMICS_PROBABILITY = 0.35  # Noise envelope can change even with a flat mean.
VISIBLE_COVARIATE_LAMBDA = 1.3  # Poisson count, capped at available covariates.
EDGE_PROBABILITY = 0.1  # Extra edges beyond randomly selected causal scaffolds.
DIRECT_OUTCOME_PROBABILITY = 0.65  # At least two process parents when available.
OUTCOME_FEEDBACK_PROBABILITY = 0.15  # Historical outcome -> covariate edge probability.
DRIFT_PROBABILITY = (
    0.5  # Covariate drift within trending profiles, not a second outcome-trend draw.
)
RANDOM_WALK_PROBABILITY = 0.08
NOISE_FREE_COVARIATE_PROBABILITY = (
    0.35  # Per process covariate; deterministic given its parents.
)
TREND_FREE_FRACTION = (
    0.7  # Proposal share; incidental moderate trends are accepted as trending.
)
# Trending proposals qualify by linear or trend-shape R-squared > 0.15.
# They include rising/falling, accelerating/decelerating, and permanent shock breaks.
RESIDUAL_HISTORY_PROBABILITY = (
    0.05  # Per selected outcome lag; residuals supplement full values.
)
MULTIPLICATIVE_TREND_PROBABILITY = 0.15  # Among trending proposals
MULTIPLICATIVE_CONSTANT_NOISE_PROBABILITY = (
    0.05  # Among multiplicative trends; fixed direct noise scale.
)
MULTIPLICATIVE_CONSTANT_SEASONALITY_PROBABILITY = (
    0.05  # Independent rare draw; no seasonal growth.
)
SWITCHING_PROBABILITY = 0.14  # Binary shutdown/restart or ramp-reset node.
PROCESS_EPISODE_PROBABILITY = 0.05  # One sustained run with idle start/end and gradual startup/release (was 0.025).
PROCESS_MULTILEVEL_PROBABILITY = 0.55  # Among episodes: extra operating setpoints.
PROCESS_PRIMING_PROBABILITY = 0.30  # Small deterministic jitters before startup.
FORMULA_COVARIATE_PROBABILITY = (
    0.08  # Eligible extra slots: clock formulas plus optional noise.
)
DISCRETE_COVARIATE_PROBABILITY = (
    0.25  # Additional source slots after the first continuous process.
)
SENSOR_BOUNDS_PROBABILITY = 0.12  # Hard physical bounds, per continuous covariate and outcome; measured units (was 0.05).
DISCRETE_WEIGHTS = {
    "bernoulli": 0.35,
    "binary_markov": 0.35,
    "categorical_markov": 0.30,
}
SWITCH_PROFILE_WEIGHTS = {"alternating": 0.4, "long_dwell": 0.5, "single_episode": 0.1}
MAX_EFFECT_COMPONENTS = 6  # Expression DAG size per edge; increase for more complexity.
COMPOSITE_EFFECT_PROBABILITY = 0.25  # Otherwise one operator per edge.
ANGLE_COVARIATE_PROBABILITY = (
    0.05  # Wrapped radians; sine/cosine/tangent maps require angular parents.
)
# Relative weights, not percentages. Unlisted operators retain tier defaults:
# often=8, sometimes=2, rare=0.15. Set a weight to zero to disable an operator.
# Static and temporal operators share this prior. See effect_mechanisms.py.
# second_order (settling with overshoot/ringing around the new level) is opt-in.
EFFECT_WEIGHTS = {"second_order": 2.0}  # Example: {"affine": 16, "tangent": 0}.
PARENT_COMBINATION_WEIGHTS = {}  # Override sum/product/ratio/min/max/soft_min/gate/etc.
NODE_LINK_WEIGHTS = {}  # identity/saturation/softplus/exponential/sigmoid/logarithm.
PAIRWISE_INTERACTION_PROBABILITY = 0.85  # Most selected interactions use a random pair.
ADDITIVE_INTERACTION_PROBABILITY = (
    0.25  # Product-like maps may supplement the sum instead of replacing a group.
)
JOINT_NUMERIC_LIMIT = 1e6  # Overflow guard, independent of physical saturation links.
FOURIER_PROBABILITY = 0.7  # Per seasonal component, for covariates AND outcome.
MAX_FOURIER_HARMONICS = 16  # Also capped by period and maximum clock speed.
SEASONAL_SHAPE_DRIFT_PROBABILITY = 0.15  # Smoothly evolve between two sampled shapes.
# Relative shape weights; use zero to disable a family. Unlisted families keep
# defaults. Existing amplitude, cyclic timing and alternating peaks still apply.
FOURIER_WEIGHTS = {
    "sine": 1,
    "pulse": 8,  # Was 2: pulse-shaped cycles look most like real ones.
    "sawtooth": 1,
    "triangle": 1,
    "full_rectified": 1,
    "half_rectified": 1,
    "parabolic": 1,
    "multi_peak": 2,
    "random_spectrum": 2,
}
# Relative family weights, applied to outcome noise AND covariate innovations.
# Unlisted families (including brown/red noise) keep weight 1.
# Defaults give Perlin, Student-t, and pink noise 16% each.
# Covariates without incoming edges can thus start from either process.
# Tilted by evidence (blind-spot report #12); unlisted families keep weight 1.
NOISE_WEIGHTS = {
    "perlin": 2.0,
    "student_t": 4.0,
    "pink": 4.0,
    "normal": 1.16,
    "weibull": 1.12,
    "skewed": 1.1,
    "brown": 0.88,
    "uniform": 0.91,
}
# Optional overrides of OperationalSCMGenerator.DEFAULT_PRIORS. These ranges
# control the distributions of model parameters, not per-observation resampling.
PRIOR_RANGES = {
    "student_df": (2.1, 35.0),
    "edge_strength": (0.005, 3.0),  # Signed, log-uniform magnitude.
    "drift_magnitude": (0.0005, 0.06),
    "mixture_separation": (0.5, 3.5),
    "perlin_frequency": (0.005, 0.2),  # Lattice units per time step.
    "perlin_octaves": (1, 6),
    "perlin_persistence": (0.25, 0.8),  # Amplitude multiplier between octaves.
    "perlin_lacunarity": (1.5, 3.0),  # Frequency multiplier between octaves.
    "pink_exponent": (0.8, 1.2),  # Power spectrum ~ 1/f**exponent; 1 is pink.
    "pink_filter_length": (
        256,
        2048,
    ),  # Finite memory; longer retains slower variation.
    "inverse_square_floor": (0.01, 0.3),  # Avoid the singularity in 1/x² effects.
    "brown_step_scale": (
        0.01,
        0.15,
    ),  # Brown/red noise: Gaussian random-walk step size.
    "damping_rate": (0.05, 2.0),  # Exponential decay per unit of edge input.
    "oscillation_frequency": (0.3, 4.0),  # Radians per unit of edge input.
    "ringing_decay": (0.002, 0.1),  # Event-response exponential decay per time step.
    "ringing_period": (6.0, 128.0),  # Event-response oscillation period in samples.
    "multiplicative_log_change": (
        0.7,
        2.5,
    ),  # Total |log(end/start)|; mostly growth, sometimes decay.
    "relative_noise_scale": (
        0.025,
        0.10,
    ),  # Multiplicative series: initial noise SD relative to level.
    "relative_seasonal_amplitude": (0.04, 0.18),
    "variance_growth_factor": (1.5, 5.0),  # End/start SD factor, not variance factor.
    "recent_lag_decay": (
        0.5,
        1.2,
    ),  # Exponential falloff in recent-lag selection probability.
    "effect_tau": (1.0, 200.0),  # Edge lag time constants, log-uniform (was 1..30).
    # Cycle lengths of the causal model's clock seasons, log-uniform (was
    # 6..512). With SEASON_CYCLES below, a full-length table can hold a cycle
    # of 1,000 points twice.
    "seasonal_period": (6.0, 1000.0),
}

# --- Realism settings (all default to OFF inside OperationalSCMGenerator, so
# --- older seeds and saved SCMs replay unchanged; set a value to 0 to disable).
# Seasonality. Share of tables whose outcome has clock-driven cycles at all. In
# the others the outcome has no seasonal term or seasonal AR anchor, and each
# covariate keeps its cycles only with the second probability below.
SEASONAL_TABLE_PROBABILITY = 0.3  # Was 0.4.
NONSEASONAL_COVARIATE_SEASON_PROBABILITY = 0.15
FORCED_SEASON_PROBABILITY = 0.85  # Seasonal tables: add a cycle if none was drawn.
CALENDAR_GATE_PROBABILITY = 0.15  # Per season: reduced "rest day" cycles (5+2 etc.).
# Slow mean-reverting wander of the outcome itself (time constant 8-600 samples).
# It is what a cycle-free signal mostly consists of; cycles can ride on it too.
NONSEASONAL_WANDER_PROBABILITY = 0.7
SEASONAL_WANDER_PROBABILITY = 0.25
# Noise budget per table. clean: no white floor, innovations x0.003-0.03;
# low: floor 0.004-0.05; moderate: the previous fixed floor 0.15-0.45;
# noisy: floor 0.6-2 (a sensor that is mostly noise). None restores the old floor.
# exact: nothing random in the values but when an on/off or multi-level source
# changes state. No innovations, impulses, wander or sensor artifacts, no unit
# or pattern on top, and every repetition of a cycle is the same.
# Real records are either nearly noise-free or clearly noisy; "clean" and
# "exact" tables were often too smooth to pass as real (blind-spot report #7).
NOISE_PROFILE_WEIGHTS = {
    "exact": 0.03,
    "clean": 0.22,
    "low": 0.23,
    "moderate": 0.29,
    "noisy": 0.23,
}
# A clock cycle of the causal model repeats at least this often in a table
# (was 3: a table of 2,056 rows could not hold a cycle longer than 685).
SEASON_CYCLES = 2.0
# Time scales and settling.
SLOW_DYNAMICS_PROBABILITY = 0.25  # Per process covariate: time constant 20-400.
TRANSPORT_DELAY_PROBABILITY = 0.10  # Per edge: dead time 4..MAX_COVARIATE_LAG.
STEP_RESPONSE_PROBABILITY = 0.5  # Edges from switches/levels: clean lag/overshoot.
STARTUP_TRANSIENT_PROBABILITY = 0.6  # Shutdown tables: coast-down and inrush.
# Trends. Among trending tables: wear, onset, commissioning, maintenance sawtooth
# and level-shift curves instead of the linear/broken/multiplicative kinds.
LIFECYCLE_TREND_PROBABILITY = 0.5
# Among the other trending tables (not lifecycle, not multiplicative): the
# shares of trend kinds (were 0.3, 0.15, 0.15, 0.4; blind-spot report #11).
TREND_KIND_WEIGHTS = {
    "linear": 0.2,
    "accelerating": 0.1,
    "decelerating": 0.15,
    "broken": 0.55,
}
# Closed-loop units, among trend-free tables. The classic outcome becomes the
# unit's demand; the recorded outcome is its level/pressure/controller output.
# Budget influential covariate sources; weak secondary drivers remain possible.
MAX_DOMINANT_DRIVERS = 2  # None disables the excitation budget.
PERSISTENT_HIDDEN_PROBABILITY = 0.8
SHARED_STATE_PROBABILITY = 0.2  # One categorical mode drives multiple channels.
PLANT_PROBABILITY = 0.85
# A totalizer (running total of a flow) only counts up, so it is drawn for
# TRENDING tables instead, with probability PLANT_PROBABILITY x its weight share.
# The broad families: closed-loop units and patterns of operational data,
# each a wide prior. BROAD_FACTOR scales them all, to make room for the
# real-like families below (blind-spot report, trial #5).
BROAD_FACTOR = 1.0
# Tilted by evidence (blind-spot report, trial #8): the mean density ratio
# of each family's tables, real against generated; was before the tilt.
BROAD_WEIGHTS = {
    "relay": 0.351,
    "pid": 0.492,  # 0.25
    "batch": 0.184,
    "step_response": 0.085,  # 0.15
    "totalizer": 0.148,  # 0.1
    "stick_slip": 0.042,  # 0.08
    "interlock": 0.1,  # 0.08
    "coupled_storage": 0.139,  # 0.10
    "rotating_machine": 0.034,  # 0.10
    # Patterns of recorded operational data (operational_patterns.py). They
    # take the place of a unit: the SCM outcome is their demand.
    "held_value": 1.6,  # 1.0
    "daily_load": 0.6,  # 1.2
    "daylight": 0.137,  # 0.3
    "duty_cycle": 0.458,  # 0.4
    "random_walk": 0.157,  # 0.4
    "smooth_drift": 1.089,  # 0.7
    "counts": 0.977,  # 0.5
    "staircase": 0.715,  # 0.4
    "oscillation": 0.108,  # 0.2
    "resource_use": 0.877,  # 0.5
}
PLANT_WEIGHTS = {
    **{family: weight * BROAD_FACTOR for family, weight in BROAD_WEIGHTS.items()},
    # A machine's operating program, repeated cycle after cycle (often exactly).
    "program_cycle": 0.8,
    "cycle_counter": 0.35,
    # A cell on a cycler (CC-CV protocol): its current or its voltage.
    "battery_cycler": 0.15,
    # A compressed-air receiver on a pressure switch (compressor rigs).
    "pressure_switch": 0.25,
    # A vibration sensor on a rotating machine (bearing rigs): resonances,
    # shaft tones and fault impacts, with no slow part.
    "vibration": 0.5,
    "seasonal_meter": 1.2,
    # A setpoint: a level line, one change that never goes back, a straight
    # ramp, or a few changes with long holds; 60% without any noise.
    "setpoint_schedule": 0.25,
    # Real-like families, each tuned against a kind of real record before it
    # entered (src/13_dataset_similarity/family_check.py).
    # A building's or feeder's load as a meter records it (15-minute days).
    "metered_load": 1.4,
    # A slowly varying quantity read by a coarse instrument (few levels).
    "coarse_reading": 0.0,
    # The output of a solar plant: arcs by day, nights at exactly zero.
    "solar_power": 0.6,
    # A test rig or press running one fixed program, noisy, with spikes.
    "rig_cycle": 0.0,
    # A new series from the statistical description of a real record (its
    # cycle, drift, noise law, floor and resolution, jittered): the empirical
    # parameter bank, built by src/13_dataset_similarity/empirical_bank.py.
    "empirical_profile": 2.0,
}
# Recording layer, applied after simulation (see measurement_layer.py).
REDUNDANT_SENSOR_PROBABILITY = 0.12  # Per table: 1-2 extra sensors on a signal.
MEASUREMENT_PROBABILITY = 0.2  # 20% per continuous column: 1-3 sensor artifacts.
# noise/quantize/clip/deadband/hold/stuck/spikes/dropout/...; tilted by evidence
# (blind-spot report #12): defaults recalibration 1, clip 2, dropout 1, deadband 1.5.
ARTIFACT_WEIGHTS = {
    "recalibration": 1.4,
    "clip": 2.4,
    "dropout": 1.15,
    "deadband": 1.35,
}
MISSINGNESS_PROBABILITY = (
    0.06  # Per table: one missing-value mechanism (NaN); was 0.15.
)
# mcar: independent of all values. mar: depends on an observed column, the clock
# or the previous reading. structural: periodic gaps, slower sampling, late
# start, early end, whole-logger outage, out-of-range values not reported.
MISSINGNESS_WEIGHTS = {"mcar": 0.35, "mar": 0.25, "structural": 0.40}
ROW_GAP_PROBABILITY = 0.03  # Rows absent from the file: the series jumps (was 0.04).
# Stored resolution, per continuous column: a fixed number of distinct levels over the signal's range (measurement_layer.RESOLUTION_LEVELS).
RESOLUTION_PROBABILITY = 0.75  # Was 0.85: a quarter of real tables lie on no grid.
# Levels of that stored resolution over a column's span, log-uniform. Real
# records mostly hold 20 to 1,000 levels (median about 160); full float
# precision gave generated tables away at once.
RESOLUTION_LEVELS = (6, 20000)  # Was (6, 5000): finer grids, as in the smaller sources.
# Among the columns with a stored resolution: the share stored on a decimal
# step aligned to zero (1, 2, 2.5 or 5 x 10^m in recorded units), as most
# historians do, instead of an arbitrary step and offset.
DECIMAL_STEP_PROBABILITY = 0.5
# Among those columns: the share stored with only 2 to 40 levels over the signal's
# span (measurement_layer.COARSE_RESOLUTION_LEVELS), and the share whose
# instrument adds noise of about one stored step before rounding, so that a
# reading near a level boundary flickers between neighbouring levels.
COARSE_RESOLUTION_PROBABILITY = 0.22  # Was 0.3.
RESOLUTION_DITHER_PROBABILITY = 0.4
# Among those columns: the share whose export stores the mean of 2 to 100
# faster readings per row, each rounded by the instrument (a 100 Hz rig
# logged at 10 Hz, ten-minute SCADA means): values on a step k times finer.
# 0.2 was not kept (blind-spot report, R3-9); 0 draws no random number.
BLOCK_MEAN_PROBABILITY = 0.0
# Per continuous column: the historian kept only some readings (at irregular
# moments, or when the value had moved enough) and the export joined them
# with straight lines (measurement_layer, artifact "interpolated").
INTERPOLATED_RECORDING_PROBABILITY = 0.06
# Per continuous column: the reading follows the process with a response time of 0.7 to 15 points (a damped transmitter, or a logger that stores interval means).
DAMPING_PROBABILITY = 0.3
# Among the nodes whose noise changes size: the share in which calm and busy stretches come and go (the others grow, cycle or change once).
VOLATILITY_BURST_SHARE = 0.5
# Among the tables with a trend: the share in which an operational pattern rides on the trend (a growing load, a drifting setpoint).
TRENDING_PATTERN_PROBABILITY = 0.5
# Cycle lengths of the causal model's outcome follow the calendar at common
# sampling rates (a day of 24, 48, 96, 144 or 288 points most often, a week of
# 7 or 168), instead of six lengths with equal chances.
CALENDAR_PERIODS = True
# Per cycle of a season of the causal model: every repetition gets its own size (lognormal, spread 0.05 to 0.6).
CYCLE_JITTER_PROBABILITY = 0.5
# A guide that predicts, from a drawn causal model's parameters alone, how
# real its table will look, and redraws unpromising models before they are
# simulated (parameter_guide.py; trained by src/13_dataset_similarity/
# guide_train.py). Chance to keep = clip(exp(strength x (prediction -
# centre)), floor, 1). None draws every model as it comes.
PARAMETER_GUIDE = Path(__file__).resolve().parent / "parameter_guide" / "guide.txt"
GUIDE_STRENGTH = 4.0  # Round 3: the guide predicts minus the distance to real tables.
GUIDE_CENTRE = -0.97  # The 90th percentile of its predictions (trial R3-5).
GUIDE_FLOOR = 0.1
# Resample tables whose outcome never moves (or moves by less than float32 can
# hold). Flat STRETCHES inside a table (shutdown, stuck sensor, clipping) stay.
REJECT_CONSTANT_OUTCOME = True
BURN_IN = 128  # Unrecorded history for warm-up and valid initial lag columns.
SAVE_SCM = False
SAVE_PLOT = False
SAVE_DAG = False  # Causal structure with hidden nodes and explicit history proxies.
PLOT_COVARIATES = False  # False plots only the outcome.
RENDER_WORKERS = (
    None  # Automatically use up to four plot processes; 1 renders serially.
)
# None picks half the logical processors (at most eight): six on this machine.
# All twelve measured 105 instead of 76 tables/s, with identical tables; use
# None to keep the machine responsive. 1 keeps the old serial RNG stream.
GENERATION_WORKERS = 10
GENERATION_BATCH_SIZE = 16  # Tables per task; bounded queues avoid large memory spikes.
PROGRESS_INTERVAL = 1.0  # Seconds between elapsed/rate/ETA console updates.
COARSE_COPY_PROBABILITY = 0.03  # Extra thinned copy, only for originals with >512 rows.
AGGREGATE_COPY_PROBABILITY = (
    0.03  # One causal min/max/mean copy; windows 2-5, >512 rows.
)
SIGN_INVERSION_PROBABILITY = (
    0.02  # Extra copy negating all values except time_index; was 0.05.
)
# Tables of the simplest shapes, a fixed number per run on top of NUM_TABLES
# (basic_shapes.py). Each holds one exact shape, without noise or covariates.
# 0 writes none. The causal model now makes these shapes itself, in tables
# with covariates: the patterns setpoint_schedule (level lines, single steps,
# straight ramps) and program_cycle (cycles repeated exactly) above.
BASIC_FLAT_TABLES = 0  # A level line (was 200).
BASIC_SLOPE_TABLES = 0  # A straight line at a slope (was 800).
BASIC_STEP_TABLES = 0  # A level line with one jump (was 2,000).
BASIC_CYCLE_TABLES = 0  # One shape repeated exactly (was 20,000).


sys.path.insert(0, str(Path(__file__).resolve().parent))
from basic_shapes import write_run_tables
from operational_patterns import EMPIRICAL_BANK, empirical_available
from scm_generator import OperationalSCMGenerator
from seasonal_meter import BANK as SEASONAL_METER_BANK


def plant_weights():
    """PLANT_WEIGHTS, without empirical_profile where its bank is missing."""
    weights = dict(PLANT_WEIGHTS)
    if not SEASONAL_METER_BANK.is_file():
        weights["seasonal_meter"] = 0.0
    if weights.get("empirical_profile") and not empirical_available():
        print(
            f"No empirical bank at {EMPIRICAL_BANK} (build it with "
            "src/13_dataset_similarity/empirical_bank.py): "
            "empirical_profile is left out.",
            file=sys.stderr,
        )
        weights["empirical_profile"] = 0.0
    return weights


def basic_table_counts():
    """How many tables of each basic shape a run writes."""
    return {
        "flat": BASIC_FLAT_TABLES,
        "slope": BASIC_SLOPE_TABLES,
        "step": BASIC_STEP_TABLES,
        "cycle": BASIC_CYCLE_TABLES,
    }


def generator_settings():
    """The settings above as OperationalSCMGenerator keyword arguments.

    Other tools (the annealing-set builder) use this to draw tables from
    exactly the distribution the training corpus was generated with.
    """
    return dict(
        seed=SEED,
        min_rows=MIN_ROWS,
        max_rows=MAX_ROWS,
        min_covariates=MIN_COVARIATES,
        max_covariates=MAX_COVARIATES,
        max_lag=MAX_LAG,
        max_lag_count=MAX_LAG_COUNT,
        visible_covariate_lambda=VISIBLE_COVARIATE_LAMBDA,
        edge_probability=EDGE_PROBABILITY,
        burn_in=BURN_IN,
        direct_probability=DIRECT_OUTCOME_PROBABILITY,
        delayed_probability=OUTCOME_FEEDBACK_PROBABILITY,
        drift_probability=DRIFT_PROBABILITY,
        walk_probability=RANDOM_WALK_PROBABILITY,
        noise_free_covariate_probability=NOISE_FREE_COVARIATE_PROBABILITY,
        trend_free_fraction=TREND_FREE_FRACTION,
        residual_history_probability=RESIDUAL_HISTORY_PROBABILITY,
        multiplicative_trend_probability=MULTIPLICATIVE_TREND_PROBABILITY,
        multiplicative_constant_noise_probability=MULTIPLICATIVE_CONSTANT_NOISE_PROBABILITY,
        multiplicative_constant_seasonality_probability=MULTIPLICATIVE_CONSTANT_SEASONALITY_PROBABILITY,
        variance_dynamics_probability=VARIANCE_DYNAMICS_PROBABILITY,
        seasonal_lag_probability=SEASONAL_LAG_PROBABILITY,
        long_lag_probability=LONG_LAG_PROBABILITY,
        instantaneous_probability=INSTANTANEOUS_PROBABILITY,
        covariate_delay_scale=COVARIATE_DELAY_SCALE,
        max_covariate_lag=MAX_COVARIATE_LAG,
        switching_probability=SWITCHING_PROBABILITY,
        process_episode_probability=PROCESS_EPISODE_PROBABILITY,
        process_multilevel_probability=PROCESS_MULTILEVEL_PROBABILITY,
        process_priming_probability=PROCESS_PRIMING_PROBABILITY,
        formula_covariate_probability=FORMULA_COVARIATE_PROBABILITY,
        discrete_covariate_probability=DISCRETE_COVARIATE_PROBABILITY,
        sensor_bounds_probability=SENSOR_BOUNDS_PROBABILITY,
        discrete_weights=DISCRETE_WEIGHTS,
        switch_profile_weights=SWITCH_PROFILE_WEIGHTS,
        max_effect_components=MAX_EFFECT_COMPONENTS,
        composite_effect_probability=COMPOSITE_EFFECT_PROBABILITY,
        angle_covariate_probability=ANGLE_COVARIATE_PROBABILITY,
        effect_weights=EFFECT_WEIGHTS,
        parent_combination_weights=PARENT_COMBINATION_WEIGHTS,
        node_link_weights=NODE_LINK_WEIGHTS,
        pairwise_interaction_probability=PAIRWISE_INTERACTION_PROBABILITY,
        additive_interaction_probability=ADDITIVE_INTERACTION_PROBABILITY,
        joint_numeric_limit=JOINT_NUMERIC_LIMIT,
        prior_ranges=PRIOR_RANGES,
        fourier_probability=FOURIER_PROBABILITY,
        max_fourier_harmonics=MAX_FOURIER_HARMONICS,
        seasonal_shape_drift_probability=SEASONAL_SHAPE_DRIFT_PROBABILITY,
        fourier_weights=FOURIER_WEIGHTS,
        noise_weights=NOISE_WEIGHTS,
        save_scm=SAVE_SCM,
        save_plot=SAVE_PLOT,
        plot_covariates=PLOT_COVARIATES,
        save_dag=SAVE_DAG,
        render_workers=RENDER_WORKERS,
        generation_workers=GENERATION_WORKERS,
        generation_batch_size=GENERATION_BATCH_SIZE,
        progress_interval=PROGRESS_INTERVAL,
        coarse_copy_probability=COARSE_COPY_PROBABILITY,
        aggregate_copy_probability=AGGREGATE_COPY_PROBABILITY,
        sign_inversion_probability=SIGN_INVERSION_PROBABILITY,
        full_length_probability=FULL_LENGTH_PROBABILITY,
        row_ranges=ROW_RANGES,
        prehistory_probability=PREHISTORY_PROBABILITY,
        max_prehistory_rows=MAX_PREHISTORY_ROWS,
        row_gap_probability=ROW_GAP_PROBABILITY,
        seasonal_table_probability=SEASONAL_TABLE_PROBABILITY,
        nonseasonal_covariate_season_probability=NONSEASONAL_COVARIATE_SEASON_PROBABILITY,
        forced_season_probability=FORCED_SEASON_PROBABILITY,
        noise_profile_weights=NOISE_PROFILE_WEIGHTS,
        slow_dynamics_probability=SLOW_DYNAMICS_PROBABILITY,
        transport_delay_probability=TRANSPORT_DELAY_PROBABILITY,
        step_response_probability=STEP_RESPONSE_PROBABILITY,
        lifecycle_trend_probability=LIFECYCLE_TREND_PROBABILITY,
        calendar_gate_probability=CALENDAR_GATE_PROBABILITY,
        plant_probability=PLANT_PROBABILITY,
        plant_weights=plant_weights(),
        max_dominant_drivers=MAX_DOMINANT_DRIVERS,
        persistent_hidden_probability=PERSISTENT_HIDDEN_PROBABILITY,
        shared_state_probability=SHARED_STATE_PROBABILITY,
        startup_transient_probability=STARTUP_TRANSIENT_PROBABILITY,
        redundant_sensor_probability=REDUNDANT_SENSOR_PROBABILITY,
        measurement_probability=MEASUREMENT_PROBABILITY,
        artifact_weights=ARTIFACT_WEIGHTS,
        missingness_probability=MISSINGNESS_PROBABILITY,
        missingness_weights=MISSINGNESS_WEIGHTS,
        nonseasonal_wander_probability=NONSEASONAL_WANDER_PROBABILITY,
        seasonal_wander_probability=SEASONAL_WANDER_PROBABILITY,
        resolution_probability=RESOLUTION_PROBABILITY,
        resolution_levels=RESOLUTION_LEVELS,
        decimal_step_probability=DECIMAL_STEP_PROBABILITY,
        trend_kind_weights=TREND_KIND_WEIGHTS,
        parameter_guide=PARAMETER_GUIDE,
        guide_strength=GUIDE_STRENGTH,
        guide_centre=GUIDE_CENTRE,
        guide_floor=GUIDE_FLOOR,
        coarse_resolution_probability=COARSE_RESOLUTION_PROBABILITY,
        resolution_dither_probability=RESOLUTION_DITHER_PROBABILITY,
        block_mean_probability=BLOCK_MEAN_PROBABILITY,
        interpolated_recording_probability=INTERPOLATED_RECORDING_PROBABILITY,
        damping_probability=DAMPING_PROBABILITY,
        volatility_burst_share=VOLATILITY_BURST_SHARE,
        trending_pattern_probability=TRENDING_PATTERN_PROBABILITY,
        calendar_periods=CALENDAR_PERIODS,
        cycle_jitter_probability=CYCLE_JITTER_PROBABILITY,
        reject_constant_outcome=REJECT_CONSTANT_OUTCOME,
        season_cycles=SEASON_CYCLES,
    )


def main():
    generator = OperationalSCMGenerator(OUTPUT_DIR, **generator_settings())
    paths = generator.generate(NUM_TABLES)
    print(f"Saved {len(paths)} tables under {paths[0].parent}")
    # Next to the run's other tables, under the run's own name.
    run_id = paths[0].name.split("_")[1]
    basic = write_run_tables(paths[0].parent, basic_table_counts(), SEED, run_id)
    print(f"Saved {len(basic)} tables of basic shapes under {paths[0].parent}")


if __name__ == "__main__":
    main()
