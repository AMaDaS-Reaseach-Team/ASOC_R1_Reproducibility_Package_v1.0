# From locked notebook; source cells preserved. Optional external validation omitted.
# Notebook code cell 1
# Imports and settings
# Use a separate run ID when changing a setting.

import os
import sys
import time
import json
import hashlib
import platform
import gc
import random
import shutil
import inspect
import threading
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import (
    fetch_openml,
    fetch_covtype,
    load_wine,
    load_breast_cancer,
)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, KFold, GroupKFold
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, __version__ as xgb_version
from threadpoolctl import threadpool_limits
import psutil
import matplotlib.pyplot as plt
from IPython.display import display

SEED = 42
JOBS = 2
MAIN_CAP = 20000
OUTER_FOLDS = 5
INNER_FOLDS = 3
CF_FOLDS = 3
ANCHORS = 32
BLOCK = 128
SHRINK = 0.05
MODELS = ('SVM', 'kNN', 'RF', 'XGB')
OUTER_MODE = os.environ.get('FBCRM_OUTER_MODE', 'iid')
STRICT_HISTORICAL_MATCH = True
GLOBAL_CONTROL = True
RUN_SCALABILITY = True
SCALE_SIZES = (500, 1000, 2000, 5000, 10000, 20000)
NOISE_LEVELS = (0.0, 0.05, 0.10)
ROBUST_MODELS = ('SVM', 'kNN')
GRID = [
    dict(id='a', k=15, beta=0.5, rho=0.0, lam=0.5),
    dict(id='b', k=50, beta=0.5, rho=0.5, lam=1.0),
    dict(id='c', k=15, beta=0.8, rho=0.5, lam=1.0),
    dict(id='d', k=50, beta=0.3, rho=0.0, lam=0.5),
]
random.seed(SEED)
np.random.seed(SEED)
assert OUTER_MODE in ('iid', 'grouped')
ROOT = Path(
    os.environ.get(
        'FBCRM_OUT',
        '/content/FBCRM_LCB12_local' if Path('/content').is_dir() else 'FBCRM_LCB12_local',
    )
)
RUN = ROOT / os.environ.get('FBCRM_RUN_ID', 'lcb12_tn04_' + OUTER_MODE)
RUN.mkdir(parents=True, exist_ok=True)
for p in ('checkpoints', 'figures', 'sessions'):
    (RUN / p).mkdir(exist_ok=True)
SESSION = time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid())
CONFIG = {
    k: globals()[k]
    for k in (
        'SEED',
        'JOBS',
        'MAIN_CAP',
        'OUTER_FOLDS',
        'INNER_FOLDS',
        'CF_FOLDS',
        'ANCHORS',
        'BLOCK',
        'SHRINK',
        'MODELS',
        'OUTER_MODE',
        'STRICT_HISTORICAL_MATCH',
        'GLOBAL_CONTROL',
        'RUN_SCALABILITY',
        'SCALE_SIZES',
        'NOISE_LEVELS',
        'ROBUST_MODELS',
        'GRID',
    )
}
CONFIG.update(
    release_fingerprint='dff9398bb24ed6d9b2e9adcf4857120e791381593a873e7feae4dc34b6080bb5',
    schema='lcb-v2-original12-tn04',
    dataset_scope='Original12 (11 original benchmarks and mnist_784)',
    primary_metric='macro_f1',
    primary_group='Original12',
    primary_arm='H_local vs X',
    selection='inner mean macro-F1; deterministic grid order ties; gate separately',
    classifier='SVM RBF C=1 fixed gamma from X per training partition; kNN k=5; RF/XGB 100 trees',
    crossfit='label-independent KFold or GroupKFold; preprocess/anchors fitted on refs only',
    sampling='same constrained stratified quota as original',
    status='exploratory post-benchmark model development',
)
ENV = dict(
    python=sys.version,
    platform=platform.platform(),
    ram=psutil.virtual_memory().total,
    cpu=os.cpu_count(),
    versions={
        p: version(p)
        for p in (
            'numpy',
            'pandas',
            'scipy',
            'scikit-learn',
            'psutil',
            'matplotlib',
            'threadpoolctl',
        )
    },
)
ENV['versions']['xgboost'] = xgb_version


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix + '.tmp')
    t.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding='utf-8')
    t.replace(path)


def write_csv(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(t, index=False)
    t.replace(path)


def canonical(x):
    return json.loads(json.dumps(x, default=str))


def verify_record(path, obj):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != canonical(obj):
        raise ValueError(f'Incompatible checkpoint: {path}; use a new RUN_ID')
    if not path.exists():
        write_json(path, obj)


verify_record(RUN / 'config.json', CONFIG)
if (RUN / 'environment.json').exists():
    old = json.loads((RUN / 'environment.json').read_text())
    if old['versions'] != ENV['versions'] or old['python'].split()[0] != ENV['python'].split()[0]:
        raise ValueError('Software changed; use original environment or new run ID')
else:
    write_json(RUN / 'environment.json', ENV)
write_json(RUN / 'sessions' / (SESSION + '.json'), ENV)
(RUN / 'completion.json').unlink(missing_ok=True)


def backup_checkpoints(download=False):
    path = shutil.make_archive(
        str(ROOT / (RUN.name + '_' + time.strftime('%Y%m%d_%H%M%S'))),
        'zip',
        root_dir=ROOT,
        base_dir=RUN.name,
    )
    print(path)
    if download:
        from google.colab import files

        files.download(path)
    return path


print('RUN:', RUN, 'RAM GiB:', round(psutil.virtual_memory().available / 2**30, 2))
print('Results are stored locally. Back up the run before closing the session.')


# Notebook code cell 2
# Benchmark datasets

ORIGINAL12 = [
    'wine',
    'heart-statlog',
    'breast',
    'vehicle',
    'segment',
    'page-blocks',
    'magic',
    'adult',
    'bank',
    'shuttle',
    'covertype',
    'mnist_784',
]

SPECS = {
    'wine': {
        'n': 178,
        'd': 13,
        'classes': 3,
        'openml_id': None,
        'openml_version': None,
        'source_md5': None,
        'categorical_columns': [],
        'numerical_columns': [
            'alcohol',
            'malic_acid',
            'ash',
            'alcalinity_of_ash',
            'magnesium',
            'total_phenols',
            'flavanoids',
            'nonflavanoid_phenols',
            'proanthocyanins',
            'color_intensity',
            'hue',
            'od280/od315_of_diluted_wines',
            'proline',
        ],
        'label_values': ['0', '1', '2'],
        'source': {'provider': 'sklearn', 'identifier': 'load_wine', 'requested_version': None},
    },
    'heart-statlog': {
        'n': 270,
        'd': 13,
        'classes': 2,
        'openml_id': '53',
        'openml_version': '1',
        'source_md5': '65dd57335c2c0e458cf83b22af8db16b',
        'categorical_columns': [],
        'numerical_columns': [
            'age',
            'sex',
            'chest',
            'resting_blood_pressure',
            'serum_cholestoral',
            'fasting_blood_sugar',
            'resting_electrocardiographic_results',
            'maximum_heart_rate_achieved',
            'exercise_induced_angina',
            'oldpeak',
            'slope',
            'number_of_major_vessels',
            'thal',
        ],
        'label_values': ['absent', 'present'],
        'source': {'provider': 'openml', 'identifier': 'heart-statlog', 'requested_version': 1},
    },
    'breast': {
        'n': 569,
        'd': 30,
        'classes': 2,
        'openml_id': None,
        'openml_version': None,
        'source_md5': None,
        'categorical_columns': [],
        'numerical_columns': [
            'mean radius',
            'mean texture',
            'mean perimeter',
            'mean area',
            'mean smoothness',
            'mean compactness',
            'mean concavity',
            'mean concave points',
            'mean symmetry',
            'mean fractal dimension',
            'radius error',
            'texture error',
            'perimeter error',
            'area error',
            'smoothness error',
            'compactness error',
            'concavity error',
            'concave points error',
            'symmetry error',
            'fractal dimension error',
            'worst radius',
            'worst texture',
            'worst perimeter',
            'worst area',
            'worst smoothness',
            'worst compactness',
            'worst concavity',
            'worst concave points',
            'worst symmetry',
            'worst fractal dimension',
        ],
        'label_values': ['0', '1'],
        'source': {
            'provider': 'sklearn',
            'identifier': 'load_breast_cancer',
            'requested_version': None,
        },
    },
    'vehicle': {
        'n': 846,
        'd': 18,
        'classes': 4,
        'openml_id': '54',
        'openml_version': '1',
        'source_md5': 'fbba18157b188f309d772f9ca4e578f5',
        'categorical_columns': [],
        'numerical_columns': [
            'COMPACTNESS',
            'CIRCULARITY',
            'DISTANCE_CIRCULARITY',
            'RADIUS_RATIO',
            'PR.AXIS_ASPECT_RATIO',
            'MAX.LENGTH_ASPECT_RATIO',
            'SCATTER_RATIO',
            'ELONGATEDNESS',
            'PR.AXIS_RECTANGULARITY',
            'MAX.LENGTH_RECTANGULARITY',
            'SCALED_VARIANCE_MAJOR',
            'SCALED_VARIANCE_MINOR',
            'SCALED_RADIUS_OF_GYRATION',
            'SKEWNESS_ABOUT_MAJOR',
            'SKEWNESS_ABOUT_MINOR',
            'KURTOSIS_ABOUT_MAJOR',
            'KURTOSIS_ABOUT_MINOR',
            'HOLLOWS_RATIO',
        ],
        'label_values': ['bus', 'opel', 'saab', 'van'],
        'source': {'provider': 'openml', 'identifier': 'vehicle', 'requested_version': 1},
    },
    'segment': {
        'n': 2310,
        'd': 19,
        'classes': 7,
        'openml_id': '36',
        'openml_version': '1',
        'source_md5': '037621812203bfd85c8dab1d7f16ebc6',
        'categorical_columns': [],
        'numerical_columns': [
            'region-centroid-col',
            'region-centroid-row',
            'region-pixel-count',
            'short-line-density-5',
            'short-line-density-2',
            'vedge-mean',
            'vegde-sd',
            'hedge-mean',
            'hedge-sd',
            'intensity-mean',
            'rawred-mean',
            'rawblue-mean',
            'rawgreen-mean',
            'exred-mean',
            'exblue-mean',
            'exgreen-mean',
            'value-mean',
            'saturation-mean',
            'hue-mean',
        ],
        'label_values': ['brickface', 'cement', 'foliage', 'grass', 'path', 'sky', 'window'],
        'source': {'provider': 'openml', 'identifier': 'segment', 'requested_version': 1},
    },
    'page-blocks': {
        'n': 5473,
        'd': 10,
        'classes': 5,
        'openml_id': '30',
        'openml_version': '1',
        'source_md5': '7883524a483cd354918d3e20c0b5842d',
        'categorical_columns': [],
        'numerical_columns': [
            'height',
            'lenght',
            'area',
            'eccen',
            'p_black',
            'p_and',
            'mean_tr',
            'blackpix',
            'blackand',
            'wb_trans',
        ],
        'label_values': ['1', '2', '3', '4', '5'],
        'source': {'provider': 'openml', 'identifier': 'page-blocks', 'requested_version': 1},
    },
    'magic': {
        'n': 19020,
        'd': 10,
        'classes': 2,
        'openml_id': '1120',
        'openml_version': '1',
        'source_md5': 'f6dee76810bd7211716fee7b2b0317cb',
        'categorical_columns': [],
        'numerical_columns': [
            'fLength:',
            'fWidth:',
            'fSize:',
            'fConc:',
            'fConc1:',
            'fAsym:',
            'fM3Long:',
            'fM3Trans:',
            'fAlpha:',
            'fDist:',
        ],
        'label_values': ['g', 'h'],
        'source': {'provider': 'openml', 'identifier': 'MagicTelescope', 'requested_version': 1},
    },
    'adult': {
        'n': 48842,
        'd': 14,
        'classes': 2,
        'openml_id': '179',
        'openml_version': '1',
        'source_md5': '19637eed23a4df49437a143b0f38c0b8',
        'categorical_columns': [
            'age',
            'workclass',
            'education',
            'marital-status',
            'occupation',
            'relationship',
            'race',
            'sex',
            'capitalgain',
            'capitalloss',
            'hoursperweek',
            'native-country',
        ],
        'numerical_columns': ['fnlwgt', 'education-num'],
        'label_values': ['<=50K', '>50K'],
        'source': {'provider': 'openml', 'identifier': 'adult', 'requested_version': 1},
    },
    'bank': {
        'n': 45211,
        'd': 16,
        'classes': 2,
        'openml_id': '1461',
        'openml_version': '1',
        'source_md5': 'b29d2eb78e508569fd41172c97bda00e',
        'categorical_columns': ['V2', 'V3', 'V4', 'V5', 'V7', 'V8', 'V9', 'V11', 'V16'],
        'numerical_columns': ['V1', 'V6', 'V10', 'V12', 'V13', 'V14', 'V15'],
        'label_values': ['1', '2'],
        'source': {'provider': 'openml', 'identifier': 'bank-marketing', 'requested_version': 1},
    },
    'shuttle': {
        'n': 58000,
        'd': 9,
        'classes': 7,
        'openml_id': '40685',
        'openml_version': '1',
        'source_md5': '898301c06eebd6e4bbb893bf65d0ae92',
        'categorical_columns': [],
        'numerical_columns': ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9'],
        'label_values': ['1', '2', '3', '4', '5', '6', '7'],
        'source': {'provider': 'openml', 'identifier': 'shuttle', 'requested_version': 1},
    },
    'covertype': {
        'n': 581012,
        'd': 54,
        'classes': 7,
        'openml_id': None,
        'openml_version': None,
        'source_md5': None,
        'categorical_columns': [],
        'numerical_columns': [
            'Elevation',
            'Aspect',
            'Slope',
            'Horizontal_Distance_To_Hydrology',
            'Vertical_Distance_To_Hydrology',
            'Horizontal_Distance_To_Roadways',
            'Hillshade_9am',
            'Hillshade_Noon',
            'Hillshade_3pm',
            'Horizontal_Distance_To_Fire_Points',
            'Wilderness_Area_0',
            'Wilderness_Area_1',
            'Wilderness_Area_2',
            'Wilderness_Area_3',
            'Soil_Type_0',
            'Soil_Type_1',
            'Soil_Type_2',
            'Soil_Type_3',
            'Soil_Type_4',
            'Soil_Type_5',
            'Soil_Type_6',
            'Soil_Type_7',
            'Soil_Type_8',
            'Soil_Type_9',
            'Soil_Type_10',
            'Soil_Type_11',
            'Soil_Type_12',
            'Soil_Type_13',
            'Soil_Type_14',
            'Soil_Type_15',
            'Soil_Type_16',
            'Soil_Type_17',
            'Soil_Type_18',
            'Soil_Type_19',
            'Soil_Type_20',
            'Soil_Type_21',
            'Soil_Type_22',
            'Soil_Type_23',
            'Soil_Type_24',
            'Soil_Type_25',
            'Soil_Type_26',
            'Soil_Type_27',
            'Soil_Type_28',
            'Soil_Type_29',
            'Soil_Type_30',
            'Soil_Type_31',
            'Soil_Type_32',
            'Soil_Type_33',
            'Soil_Type_34',
            'Soil_Type_35',
            'Soil_Type_36',
            'Soil_Type_37',
            'Soil_Type_38',
            'Soil_Type_39',
        ],
        'label_values': ['1', '2', '3', '4', '5', '6', '7'],
        'source': {'provider': 'sklearn', 'identifier': 'fetch_covtype', 'requested_version': None},
    },
}

SPECS['mnist_784'] = {
    'n': 70000,
    'd': 784,
    'classes': 10,
    'openml_id': '554',
    'openml_version': '1',
    'source_md5': '0298d579eb1b86163de7723944c7e495',
    'categorical_columns': [],
    'numerical_columns': [f'pixel{i}' for i in range(1, 785)],
    'label_values': [str(i) for i in range(10)],
    'source': {'provider': 'openml', 'identifier': 'mnist_784', 'requested_version': 1},
}

# Only the 11 datasets with historical fingerprints are listed here.
# MNIST uses a fresh sample and fold manifest in this run.
PRIOR = {
    'wine': {
        'n': 178,
        'folds': 5,
        'assignment_sha256': 'f47a3557103b6c6c208369c61bcbb7163627d294fa4537b432e1569838b4f750',
        'sample_data_sha256': 'daad345da5e1bd19ba63d808a9048f8538f6325273706fc4a9a7de9605fad713',
    },
    'heart-statlog': {
        'n': 270,
        'folds': 5,
        'assignment_sha256': '2405d9c305ebbf5a70b8797a322e2cb4a622a5bcec74863189a89f810dd396ca',
        'sample_data_sha256': '3121f763a5a10a545418e765726a45c20731256abe5e40f55847234cad3255f1',
    },
    'breast': {
        'n': 569,
        'folds': 5,
        'assignment_sha256': 'cd72fa6ce9984f16563f581b4e547edf1fb4bf7420ef973e10509f182ca9277a',
        'sample_data_sha256': '34ccc70df48bf2d448542242057a8ffe5182eeee345628c8f6f11c913d5b45e4',
    },
    'vehicle': {
        'n': 846,
        'folds': 5,
        'assignment_sha256': '7debac6de4d7f1344dd84688cece83a9f5c5fc79200a10657dc6bb3db0e20035',
        'sample_data_sha256': '69148f3db44d5bd456b49331f3cd1850c2d752961d1f23637cd4fb7fa4f54283',
    },
    'segment': {
        'n': 2310,
        'folds': 5,
        'assignment_sha256': 'a33198bd433c68c535d33c9ffa851a9786227a633c4c88f3793fc817621da8cd',
        'sample_data_sha256': 'a44a815611a7a04133c00db7f65b775e4866498a442f27a1132051e044fd968d',
    },
    'page-blocks': {
        'n': 5473,
        'folds': 5,
        'assignment_sha256': '05982a5a22ebbe9c3b94f913afd416f170641c6eee513b32843b4cacac7edf3f',
        'sample_data_sha256': 'edbfafc5ca9131af9b3753b3e13888cafeaf5a39981d3306d16514b5f742be8e',
    },
    'magic': {
        'n': 19020,
        'folds': 5,
        'assignment_sha256': 'ea1106208fef5ad09cfee9ba3aa08fbe3541258f93be872bc04cf46cf43221de',
        'sample_data_sha256': 'bfd7218bf166592502a3cdd5611fb79f70c81f64af22e989194f953dcf334d4f',
    },
    'adult': {
        'n': 20000,
        'folds': 5,
        'assignment_sha256': 'a74857ad0f18dfd359403170f31ced60722b2878307477e74352e15ee89bbbe3',
        'sample_data_sha256': 'c42771e42e1052997a87aa304e21b4b1ad3b26073131c3fa59e37d715d11935a',
    },
    'bank': {
        'n': 20000,
        'folds': 5,
        'assignment_sha256': 'cab5864ce18dbeb254bcb541ece6f4e3ba26133b8ea7606307228b986e0196da',
        'sample_data_sha256': 'e078cdde00381303ce6172266515f17e6f2437b26cf1ca7fae0f7b14c5c27e79',
    },
    'shuttle': {
        'n': 20000,
        'folds': 5,
        'assignment_sha256': 'c688a9feae0ff3ab3e72bd7c37ecc71a4e6121bf364943227e5fe2b4ccadb01f',
        'sample_data_sha256': '6c68def7e9dd078d389e4abfb141a529a258e5c4ee009d49045867994302124f',
    },
    'covertype': {
        'n': 20000,
        'folds': 5,
        'assignment_sha256': 'b6b13b0d65f65586ceeef794421069deb3503295ae2fa5863e57b6eb169ac162',
        'sample_data_sha256': 'beb46bd0e717de76b76f1f978c3932c471fdfde5a78e6b27de0b6c9414d36eb2',
    },
}

assert len(ORIGINAL12) == 12 and len(set(ORIGINAL12)) == 12
assert set(SPECS) == set(ORIGINAL12)
assert set(PRIOR) == set(ORIGINAL12) - {'mnist_784'}
GROUPS = {'Original12': ORIGINAL12}
verify_record(RUN / 'benchmark_groups.json', GROUPS)
print('Datasets:', ', '.join(ORIGINAL12))


# Notebook code cell 3
# Load and sample data


def stratified_ids(y, cap, seed):
    y = np.asarray(y)
    n = len(y)
    cap = min(int(cap), n)
    if cap == n:
        return np.arange(n, dtype=int)
    labels, counts = np.unique(y, return_counts=True)
    if counts.min() < 2 or cap < 2 * len(labels):
        raise ValueError('Cannot retain at least two per class')
    rest = counts - 2
    target = (cap - 2 * len(labels)) * rest / rest.sum()
    q = 2 + np.floor(target).astype(int)
    remain = cap - int(q.sum())
    for j in np.argsort(-(target - np.floor(target)), kind='stable'):
        if remain and q[j] < counts[j]:
            q[j] += 1
            remain -= 1
    assert remain == 0 and q.sum() == cap and np.all(q <= counts)
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [rng.choice(np.flatnonzero(y == c), int(a), replace=False) for c, a in zip(labels, q)]
        )
    )


DATA = {}
META = []
audit = []


def table_hash(X, y):
    return hashlib.sha256(
        pd.util.hash_pandas_object(X, index=False).to_numpy(dtype='<u8').tobytes()
        + pd.util.hash_pandas_object(pd.Series(y), index=False).to_numpy(dtype='<u8').tobytes()
    ).hexdigest()


def register(name, X, y, cat, meta):
    y = np.asarray(y).astype(str)
    X = X.reset_index(drop=True)
    ids = stratified_ids(y, MAIN_CAP, SEED)
    sx = X.iloc[ids].reset_index(drop=True).copy()
    sy = y[ids]
    h = table_hash(sx, sy)
    match = h == PRIOR[name]['sample_data_sha256'] if name in PRIOR else None
    if match is False and STRICT_HISTORICAL_MATCH:
        raise ValueError(
            f'{name}: historical sampled table hash differs. Check versions, loader and dtype; do not merge.'
        )
    groups = pd.util.hash_pandas_object(sx, index=False).to_numpy(dtype=np.uint64)
    DATA[name] = dict(X=sx, y=sy, cat=cat, ids=ids, groups=groups)
    META.append(
        dict(
            dataset=name,
            n_raw=len(y),
            n_sample=len(ids),
            d=sx.shape[1],
            classes=len(set(sy)),
            categorical=cat,
            sample_hash=h,
            historical_data_match=match,
            source=meta,
        )
    )
    missing = int(sx.isna().sum().sum())
    duplicate = int(sx.duplicated().sum())
    for label, count in zip(*np.unique(y, return_counts=True)):
        audit.append(
            dict(
                dataset=name,
                label=label,
                before=int(count),
                after=int((sy == label).sum()),
                missing_cells_sample=missing,
                duplicate_rows_sample=duplicate,
            )
        )
    print('[DATA]', name, len(ids), 'historical hash', match, flush=True)


for name in ORIGINAL12:
    s = SPECS[name]
    oid = s['openml_id']
    src = s['source']
    if oid is None:
        b = globals()[src['identifier']](as_frame=True)
    else:
        b = fetch_openml(data_id=int(oid), as_frame=True)
    details = getattr(b, 'details', {}) or {}
    if oid is not None:
        if int(details['id']) != int(oid) or int(details['version']) != int(s['openml_version']):
            raise ValueError(f'{name}: source version mismatch')
        if s['source_md5'] and details.get('md5_checksum') != s['source_md5']:
            raise ValueError(f'{name}: source checksum mismatch')
    X = (
        b.data.reset_index(drop=True)
        if isinstance(b.data, pd.DataFrame)
        else pd.DataFrame(b.data, columns=b.feature_names)
    )
    X.columns = X.columns.map(str)
    y0 = pd.Series(np.asarray(b.target).ravel())
    if y0.isna().any():
        raise ValueError(f'{name}: missing labels')
    y = y0.astype(str).to_numpy()
    actual = (len(X), X.shape[1], len(set(y)))
    if actual != (s['n'], s['d'], s['classes']) or sorted(set(y)) != s['label_values']:
        raise ValueError(f'{name}: unexpected shape/labels {actual}')
    cat = s['categorical_columns']
    expected_cols = set(cat + s['numerical_columns'])
    if X.columns.duplicated().any() or set(X.columns) != expected_cols:
        raise ValueError(f'{name}: schema mismatch')
    for c in cat:
        X[c] = X[c].astype(object).replace('?', np.nan)
    register(name, X, y, cat, src)
    del b, X, y0, y
    gc.collect()
assert list(DATA) == ORIGINAL12
verify_record(RUN / 'dataset_metadata.json', META)
write_csv(RUN / 'dataset_audit.csv', pd.DataFrame(audit))
display(
    pd.DataFrame(META)[['dataset', 'n_raw', 'n_sample', 'd', 'classes', 'historical_data_match']]
)


# Notebook code cell 4
# Cross-validation folds
# The same outer and inner splits are used for every method.
# Grouped mode keeps duplicate feature rows in the same fold.


def strat_splits(y, groups, n, seed, grouped=False):
    y = np.asarray(y)
    classes = set(y)
    maxk = min(n, int(pd.Series(y).value_counts().min()))
    for k in range(maxk, 1, -1):
        splitter = (
            StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            if grouped
            else StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        )
        fs = list(splitter.split(np.zeros(len(y)), y, groups if grouped else None))
        if all(
            set(y[a]) == classes
            and set(y[b]) == classes
            and (not grouped or not np.intersect1d(groups[a], groups[b]).size)
            for a, b in fs
        ):
            return fs
    raise ValueError(
        'Cannot form at least 2 folds with all classes in train/validation; no silent class deletion'
    )


PLAN = {}
rows = []
checks = []
for name, d in DATA.items():
    fs = strat_splits(d['y'], d['groups'], OUTER_FOLDS, SEED, OUTER_MODE == 'grouped')
    PLAN[name] = fs
    assign = np.full(len(d['y']), -1)
    for i, (tr, te) in enumerate(fs):
        assign[te] = i
        assert not np.intersect1d(tr, te).size
        checks.append(
            dict(
                dataset=name,
                fold=i,
                n_train=len(tr),
                n_test=len(te),
                duplicate_test_rows=int(np.isin(d['groups'][te], d['groups'][tr]).sum()),
            )
        )
    assert (assign >= 0).all()
    digest = hashlib.sha256(np.column_stack([d['ids'], assign]).astype('<i8').tobytes()).hexdigest()
    same = (
        digest == PRIOR[name]['assignment_sha256']
        if name in PRIOR and OUTER_MODE == 'iid'
        else None
    )
    if same is False and STRICT_HISTORICAL_MATCH:
        raise ValueError(f'{name}: historical split differs')
    for rid, f in zip(d['ids'], assign):
        rows.append(dict(dataset=name, row_id=int(rid), test_fold=int(f)))
    print(name, len(fs), 'historical split match', same)
    verify_record(
        RUN / 'checkpoints' / name / 'split.json',
        dict(assignment_sha256=digest, historical_match=same),
    )
write_csv(RUN / 'fold_assignments.csv', pd.DataFrame(rows))
write_csv(RUN / 'duplicate_audit.csv', pd.DataFrame(checks))
INNER = {}
innerrows = []
for name, fs in PLAN.items():
    d = DATA[name]
    for f, (tr, te) in enumerate(fs):
        vv = strat_splits(
            d['y'][tr], d['groups'][tr], INNER_FOLDS, SEED + 100 + f, OUTER_MODE == 'grouped'
        )
        INNER[name, f] = [(tr[a], tr[b]) for a, b in vv]
        for j, (a, b) in enumerate(INNER[name, f]):
            assert not np.intersect1d(te, np.r_[a, b]).size
            for rid in d['ids'][b]:
                innerrows.append(dict(dataset=name, outer_fold=f, inner_fold=j, row_id=int(rid)))
write_csv(RUN / 'inner_assignments.csv', pd.DataFrame(innerrows))
display(pd.DataFrame(checks).groupby('dataset').duplicate_test_rows.sum().to_frame())


# Notebook code cell 5
# Preprocessing
# Imputation, one-hot encoding and scaling are fitted on the reference rows.


class FoldPreprocessor:
    def fit(self, X, cat):
        self.cat = list(cat)
        self.num = [c for c in X if c not in self.cat]
        a = self.numeric(X)
        self.nkeep = np.any(np.isfinite(a), axis=0)
        a = a[:, self.nkeep]
        self.imp = SimpleImputer(strategy='median') if a.shape[1] else None
        a = self.imp.fit_transform(a) if self.imp else a
        self.nvar = np.ptp(a, axis=0) > 1e-12 if a.shape[1] else np.zeros(0, bool)
        a = a[:, self.nvar]
        self.n_num = a.shape[1]
        self.scaler = MinMaxScaler(clip=True).fit(a) if self.n_num else None
        self.enc = (
            OneHotEncoder(
                handle_unknown='ignore',
                dtype=np.float32,
                **(
                    {'sparse_output': False}
                    if 'sparse_output' in inspect.signature(OneHotEncoder).parameters
                    else {'sparse': False}
                )
            )
            if self.cat
            else None
        )
        b = self.enc.fit_transform(self.categorical(X)) if self.enc else np.empty((len(X), 0))
        self.cvar = np.ptp(b, axis=0) > 0 if b.shape[1] else np.zeros(0, bool)
        if self.n_num + int(self.cvar.sum()) == 0:
            raise ValueError('All training features constant/empty')
        return self

    def numeric(self, X):
        a = X[self.num].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        a[~np.isfinite(a)] = np.nan
        return a

    def categorical(self, X):
        return (
            np.column_stack(
                [
                    X[c].map(lambda v: 'M:' if pd.isna(v) else 'V:' + str(v)).to_numpy()
                    for c in self.cat
                ]
            )
            if self.cat
            else np.empty((len(X), 0), object)
        )

    def transform(self, X):
        a = self.numeric(X)[:, self.nkeep]
        a = self.imp.transform(a) if self.imp else a
        a = a[:, self.nvar]
        b = (
            self.enc.transform(self.categorical(X))[:, self.cvar]
            if self.enc
            else np.empty((len(X), 0))
        )
        scaled = self.scaler.transform(a) if self.scaler else a
        return np.ascontiguousarray(np.hstack([scaled, b]), dtype=np.float32)


def partition(d, ref, q):
    p = FoldPreprocessor().fit(d['X'].iloc[ref], d['cat'])
    A = p.transform(d['X'].iloc[ref])
    B = p.transform(d['X'].iloc[q])
    return p, A, B


# Notebook code cell 6
# Anchor-based fuzzy covering
# Normalize Gaussian memberships by their maximum for each object.
# The closest anchor therefore has membership 1.


class CoverGamma:
    def fit(self, A):
        k = min(ANCHORS, len(A))
        km = MiniBatchKMeans(
            n_clusters=k,
            random_state=SEED,
            n_init=3,
            batch_size=min(1024, max(k, len(A))),
            max_iter=100,
        )
        with threadpool_limits(limits=JOBS):
            km.fit(A)
        self.anchors = km.cluster_centers_.astype(np.float64)
        D = euclidean_distances(self.anchors, squared=False)
        np.fill_diagonal(D, np.inf)
        D[D <= 1e-12] = np.inf
        nearest = D.min(axis=1)
        finite = nearest[np.isfinite(nearest)]
        self.s = max(float(np.median(finite)) if len(finite) else 1.0, 1e-6)
        return self

    def transform(self, A):
        D = euclidean_distances(A.astype(np.float64), self.anchors, squared=True)
        D -= D.min(axis=1, keepdims=True)
        return np.exp(-D / (2 * self.s**2)).astype(np.float32)


# Notebook code cell 7
# Nearest reference points
# Search in blocks to limit the size of the distance matrix.
# Equal distances are resolved by reference-row order.


def nearest(A, B, k):
    k = min(k, len(A))
    ai = np.asarray(A, dtype=np.float64)
    bi = np.asarray(B, dtype=np.float64)
    idx = np.empty((len(B), k), np.int64)
    dist = np.empty((len(B), k), np.float64)
    with threadpool_limits(limits=JOBS):
        for start in range(0, len(B), BLOCK):
            end = min(start + BLOCK, len(B))
            D = euclidean_distances(bi[start:end], ai, squared=True)
            D = np.round(np.maximum(D, 0.0), 12)
            kth = np.partition(D, k - 1, axis=1)[:, k - 1]
            for j, row in enumerate(D):
                lo = np.flatnonzero(row < kth[j])
                eq = np.flatnonzero(row == kth[j])
                sel = np.r_[lo, eq[: k - len(lo)]]
                sel = sel[np.lexsort((sel, row[sel]))]
                idx[start + j] = sel
                dist[start + j] = row[sel]
    return idx, dist


def cover_local(Q, G, idx, beta):
    assert 0 < beta <= 1
    out = np.zeros(idx.shape, np.float32)
    for v in range(Q.shape[1]):
        eligible = Q[:, v] >= beta
        if eligible.any():
            out[eligible] = np.maximum(
                out[eligible], np.minimum(Q[eligible, v, None], G[idx[eligible], v])
            )
    return out


# Notebook code cell 8
# Class support
# N_beta(q, r) = max_{v: Gamma(q,v) >= beta} min(Gamma(q,v), Gamma(r,v)).
# On the k nearest rows, multiply N_beta by a Gaussian distance weight.
# Divide class support by n_c**rho, normalize and shrink towards uniform.
# If all covering weights vanish, use the distance weights.


def normalized_support(weights, labels, counts, rho, shrink=SHRINK):
    weights = np.asarray(weights, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    counts = np.asarray(counts, dtype=float)
    k = len(counts)
    n = len(weights)
    z = np.zeros((n, k), float)
    for c in range(k):
        z[:, c] = np.sum(weights * (labels == c), axis=1) / (max(counts[c], 1.0) ** rho)
    sums = z.sum(axis=1)
    ok = sums > 1e-30
    z[ok] /= sums[ok, None]
    z[~ok] = 1 / k
    return ((1 - shrink) * z + shrink / k).astype(np.float32)


def local_support(idx, D, Q, G, y, kclasses, cfg, kind='local'):
    k = min(cfg['k'], idx.shape[1])
    ids = idx[:, :k]
    d = D[:, :k]
    sig = np.maximum(d[:, -1:], 1e-12)
    kernel = np.exp(-d / (2 * sig))
    w = kernel.copy()
    zero = np.zeros(len(w), bool)
    if kind in ('local', 'no_beta'):
        if kind == 'local':
            cover = cover_local(Q, G, ids, cfg['beta'])
        else:  # same max-min aggregation, but all covering elements eligible
            cover = np.zeros(ids.shape, np.float32)
            for v in range(Q.shape[1]):
                cover = np.maximum(cover, np.minimum(Q[:, v, None], G[ids, v]))
        w *= cover
        zero = w.sum(axis=1) <= 1e-30
        w[zero] = kernel[zero]  # explicit distance-only fallback
    elif kind != 'distance':
        raise ValueError(kind)
    counts = np.bincount(y, minlength=kclasses)
    z = normalized_support(w, y[ids], counts, cfg['rho'])
    effective = w.sum(axis=1) ** 2 / np.maximum((w * w).sum(axis=1), 1e-60)
    return z, dict(fallback=int(zero.sum()), effective_n=float(effective.mean()), n_query=len(z))


def global_support(Q, G, y, kclasses, beta=0.5):
    out = np.empty((len(Q), kclasses), np.float32)
    counts = np.bincount(y, minlength=kclasses)
    Y = np.eye(kclasses)[y]
    with threadpool_limits(limits=JOBS):
        for i in range(0, len(Q), BLOCK):
            q = Q[i : i + BLOCK]
            W = np.zeros((len(q), len(G)), np.float32)
            for v in range(q.shape[1]):
                j = np.flatnonzero(q[:, v] >= beta)
                if len(j):
                    W[j] = np.maximum(W[j], np.minimum(q[j, v, None], G[None, :, v]))
            z = W.astype(np.float64) @ Y
            s = z.sum(1)
            ok = s > 1e-30
            z[ok] /= s[ok, None]
            z[~ok] = counts / counts.sum()
            out[i : i + len(q)] = z
    return out


# Notebook code cell 9
# Candidate representations
# The distance comparator uses the same k, rho, lambda and candidate budget.


def bank_specs(full=False):
    out = {}
    for c in GRID:
        out['L_' + c['id']] = (c, 'local')
        out['D_' + c['id']] = (c, 'distance')
        if full:
            out['NB_' + c['id']] = (c, 'no_beta')
            out['NC_' + c['id']] = (dict(c, rho=0.0), 'local')
    return out


def query_bank(A, B, y, kclasses, specs, global_control=False):
    model = CoverGamma().fit(A)
    G = model.transform(A)
    Q = model.transform(B)
    idx, D = nearest(A, B, max(c['k'] for c, _ in specs.values()))
    out = {}
    diag = {}
    for key, (c, kind) in specs.items():
        out[key], diag[key] = local_support(idx, D, Q, G, y, kclasses, c, kind)
    if global_control:
        out['G_fixed'] = global_support(Q, G, y, kclasses)
    return out, diag


def fold_labels(d, ref):
    le = LabelEncoder().fit(d['y'][ref])
    return le, le.transform(d['y'][ref])


def label_independent_cf(d, ref, seed):
    n = min(CF_FOLDS, len(ref))
    if OUTER_MODE == 'grouped':
        groups = d['groups'][ref]
        n = min(n, len(np.unique(groups)))
        fs = list(GroupKFold(n_splits=n).split(np.zeros(len(ref)), groups=groups))
    else:
        fs = list(KFold(n_splits=n, shuffle=True, random_state=seed).split(ref))
    return fs


# Notebook code cell 10
# Cross-fitting
# Refit preprocessing and anchors for each cross-fit reference subset.
# A training row's support uses no labels from its own cross-fit fold.


def crossfit_bank(d, ref, le, specs, seed, global_control=False):
    y = le.transform(d['y'][ref])
    k = len(le.classes_)
    keys = list(specs) + (['G_fixed'] if global_control else [])
    out = {key: np.empty((len(ref), k), np.float32) for key in keys}
    seen = np.zeros(len(ref), int)
    for r, q in label_independent_cf(d, ref, seed):
        assert not np.intersect1d(r, q).size
        if OUTER_MODE == 'grouped':
            assert not np.intersect1d(d['groups'][ref[r]], d['groups'][ref[q]]).size
        _, A, B = partition(d, ref[r], ref[q])
        sub, _ = query_bank(A, B, y[r], k, specs, global_control)
        for key in keys:
            out[key][q] = sub[key]
        seen[q] += 1
        del A, B, sub
    assert np.all(seen == 1)
    return out


def build_partition(d, ref, q, specs, seed, global_control=False):
    le, y = fold_labels(d, ref)
    p, A, B = partition(d, ref, q)
    ztr = crossfit_bank(d, ref, le, specs, seed, global_control)
    zq, diag = query_bank(A, B, y, len(le.classes_), specs, global_control)
    return dict(A=A, B=B, y=y, le=le, p=p, ztr=ztr, zq=zq, diag=diag)


def hybrid(A, Z, lam):
    return np.ascontiguousarray(np.hstack([A, lam * Z]), dtype=np.float32)


def fixed_gamma(A):
    var = float(A.var(dtype=np.float64))
    return 1 / (A.shape[1] * var) if var > 0 else 1.0


# Notebook code cell 11
# Numerical checks

tests = []


def check(name, cond):
    assert cond, name
    tests.append(name)
    print('[PASS]', name)


Q = np.array([[1, 0.4], [0.7, 1], [0.3, 1]], np.float32)
I = np.tile(np.arange(3), (3, 1))
W = cover_local(Q, Q, I, 0.3)
V = cover_local(Q, Q, I, 0.8)
check('reflexivity and beta antitonicity', np.allclose(np.diag(W), 1) and np.all(V <= W))
oracle = np.array([[max(min(x[v], y[v]) for v in range(2) if x[v] >= 0.8) for y in Q] for x in Q])
check('independent cover oracle', np.allclose(V, oracle))
a = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], np.float32)
b = np.array([[0.5, 0.5], [0.0, 0.0]], np.float32)
ii, dd = nearest(a, b, 2)
i1, d1 = nearest(a, b[:1], 2)
check(
    'nearest deterministic tie and query-batch invariance',
    np.array_equal(ii[:1], i1) and np.array_equal(i1, [[0, 1]]) and np.allclose(dd[:1], d1),
)
cc = GRID[0]
y = np.array([0, 1, 0, 1])
z, di = local_support(ii, dd, np.ones((2, 1)), np.ones((4, 1)), y, 2, cc)
check('simplex', np.all(z >= 0) and np.allclose(z.sum(1), 1))
zz = normalized_support(np.ones((1, 2)), np.array([[0, 1]]), np.array([10, 1]), 1.0, 0.0)
check('class correction', np.allclose(zz, [[1 / 11, 10 / 11]]))
z0, di0 = local_support(ii, dd, np.ones((2, 1)), np.zeros((4, 1)), y, 2, cc)
zd, _ = local_support(ii, dd, np.ones((2, 1)), np.zeros((4, 1)), y, 2, cc, 'distance')
check('zero-cover fallback', di0['fallback'] == 2 and np.allclose(z0, zd))
d = dict(
    X=pd.DataFrame(np.random.default_rng(4).normal(size=(30, 3))),
    y=np.array(['0', '1'] * 15),
    cat=[],
    groups=np.arange(30),
)
ref = np.arange(30)
le = LabelEncoder().fit(d['y'])
spec = {'L_a': (cc, 'local')}
z1 = crossfit_bank(d, ref, le, spec, 42)['L_a']
d2 = dict(d, y=d['y'].copy())
d2['y'][0] = '1'
z2 = crossfit_bank(d2, ref, le, spec, 42)['L_a']
check('own-label perturbation invariant in crossfit', np.allclose(z1[0], z2[0], atol=1e-7))
_, A, B = partition(d, np.arange(20), np.arange(20, 30))
lab = le.transform(d['y'][:20])
q1, _ = query_bank(A, B, lab, 2, spec)
q2, _ = query_bank(A, B[:1], lab, 2, spec)
check('query batch invariant', np.allclose(q1['L_a'][0], q2['L_a'][0], atol=1e-6))
check(
    'no query label argument',
    list(inspect.signature(query_bank).parameters)
    == ['A', 'B', 'y', 'kclasses', 'specs', 'global_control'],
)
write_json(RUN / 'unit_tests.json', dict(passed=tests, n=len(tests)))


# Notebook code cell 12
# Classifiers and checkpoints
# Gamma for SVM is calculated from X, not from the augmented representation.

METRICS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'roc_auc']


def classifier(name, k, A):
    if name == 'SVM':
        return SVC(kernel='rbf', C=1.0, gamma=fixed_gamma(A), cache_size=256)
    if name == 'kNN':
        return KNeighborsClassifier(n_neighbors=min(5, len(A)), n_jobs=JOBS)
    trees = 100
    if name == 'RF':
        return RandomForestClassifier(n_estimators=trees, random_state=SEED, n_jobs=JOBS)
    if name == 'XGB':
        return XGBClassifier(
            n_estimators=trees,
            max_depth=6,
            learning_rate=0.3,
            tree_method='hist',
            random_state=SEED,
            n_jobs=JOBS,
            eval_metric='logloss' if k == 2 else 'mlogloss',
            objective='binary:logistic' if k == 2 else 'multi:softprob',
            **({} if k == 2 else {'num_class': k}),
        )
    raise ValueError(name)


def fit_score(clf, A, X, T, y, t, labels):
    m = classifier(clf, len(labels), A)
    t0 = time.perf_counter()
    with threadpool_limits(limits=JOBS):
        m.fit(X, y)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = m.predict(T)
        auc = None
        if len(labels) == 2:
            scores = (
                m.decision_function(T)
                if hasattr(m, 'decision_function')
                else m.predict_proba(T)[:, 1]
            )
            predict_s = time.perf_counter() - t0
            auc = float(roc_auc_score(t, scores))
        else:
            predict_s = time.perf_counter() - t0
    rec = recall_score(t, p, labels=np.arange(len(labels)), average=None, zero_division=0)
    return dict(
        accuracy=float(accuracy_score(t, p)),
        balanced_accuracy=float(balanced_accuracy_score(t, p)),
        macro_f1=float(
            f1_score(t, p, labels=np.arange(len(labels)), average='macro', zero_division=0)
        ),
        roc_auc=auc,
        class_recall=dict(zip(map(str, labels), map(float, rec))),
        fit_s=fit_s,
        predict_s=predict_s,
        n_train=len(y),
        n_test=len(t),
        dimension=X.shape[1],
    )


def cached(path, identity, fn):
    path = Path(path)
    if path.exists():
        v = json.loads(path.read_text())
        if v['identity'] != canonical(identity):
            raise ValueError(f'Checkpoint identity mismatch {path}')
        if not all(0 <= v['result'][m] <= 1 for m in METRICS[:3]):
            raise ValueError(f'Invalid checkpoint {path}')
        return v['result']
    v = fn()
    write_json(path, dict(identity=identity, result=v))
    print('[SAVED]', path.parent.name, path.name, flush=True)
    return v


def folder(name, i):
    return RUN / 'checkpoints' / name / f'outer_{i}'


def ids_hash(d, ref, q):
    return hashlib.sha256(
        np.r_[d['ids'][ref], [-1], d['ids'][q]].astype('<i8').tobytes()
    ).hexdigest()


def evaluate_cached(path, d, ref, q, clf, arm, P, X, T):
    ident = dict(split=ids_hash(d, ref, q), classifier=clf, arm=arm, dimension=X.shape[1])
    labels = P['le'].classes_
    target = P['le'].transform(d['y'][q])
    return cached(path, ident, lambda: fit_score(clf, P['A'], X, T, P['y'], target, labels))


# Notebook code cell 13
# Inner validation
# Select candidates by mean inner-fold macro-F1.


def candidate_matrices(P, key):
    if key == 'X':
        return P['A'], P['B']
    cfg = next(c for c in GRID if c['id'] == key.split('_')[1])
    return hybrid(P['A'], P['ztr'][key], cfg['lam']), hybrid(P['B'], P['zq'][key], cfg['lam'])


def inner_search(name, i):
    d = DATA[name]
    root = folder(name, i)
    scores = []
    spec = bank_specs()
    arms = ['X'] + list(spec)
    for j, (ref, q) in enumerate(INNER[name, i]):
        fp = root / f'inner_{j}.json'
        if fp.exists():
            data = json.loads(fp.read_text())
            assert data['split'] == ids_hash(d, ref, q)
            rows = data['rows']
            assert {(r['classifier'], r['arm']) for r in rows} == {
                (c, a) for c in MODELS for a in arms
            } and len(rows) == len(MODELS) * len(arms)
            assert all(
                r['n_train'] == len(ref)
                and r['n_test'] == len(q)
                and all(0 <= r[m] <= 1 for m in METRICS[:3])
                for r in rows
            )
        else:
            P = build_partition(d, ref, q, spec, SEED + 1000 + i * 10 + j)
            rows = []
            for clf in MODELS:
                for key in arms:
                    X, T = candidate_matrices(P, key)
                    r = evaluate_cached(
                        root / 'inner_tasks' / f'{j}_{clf}_{key}.json', d, ref, q, clf, key, P, X, T
                    )
                    rows.append(dict(classifier=clf, arm=key, **r))
                    del X, T
            write_json(fp, dict(split=ids_hash(d, ref, q), rows=rows))
            del P
            gc.collect()
        scores.extend(dict(dataset=name, outer_fold=i, inner_fold=j, **r) for r in rows)
    return scores


# Notebook code cell 14
# Select hyperparameters
# In a tie, retain the first candidate in GRID. The gate favors X.


def choose(scores):
    tab = pd.DataFrame(scores).groupby(['classifier', 'arm']).macro_f1.mean()
    out = {}
    for c in MODELS:

        def best(prefix):
            return max([prefix + x['id'] for x in GRID], key=lambda a: float(tab[c, a]))

        l = best('L_')
        d = best('D_')
        x = float(tab[c, 'X'])
        v = float(tab[c, l])
        out[c] = dict(
            local=l,
            distance=d,
            gate=l if v > x + 1e-12 else 'X',
            inner_X=x,
            inner_local=v,
            inner_distance=float(tab[c, d]),
        )
    return out


# Notebook code cell 15
# Outer-fold evaluation
# All outer arms use the settings selected in the inner folds.
# Noise is added to numeric test coordinates only.


def outer_arms(clf):
    a = ['X', 'H_local', 'H_distance', 'H_gate', 'Z_local', 'H_fixed']
    if clf in ('SVM', 'kNN'):
        a += ['H_no_beta', 'H_no_balance', 'H_distance_matched']
        if GLOBAL_CONTROL:
            a += ['H_global_fixed']
    return a


def noise_bank(P, specs, noise, seed):
    B = P['B'].copy()
    num = P['p'].n_num
    if num:
        B[:, :num] = np.clip(
            B[:, :num] + np.random.default_rng(seed).normal(0, noise, (len(B), num)), 0, 1
        )
    z, _ = query_bank(P['A'], B, P['y'], len(P['le'].classes_), specs)
    return B, z


def run_outer(name, i, tr, te):
    d = DATA[name]
    root = folder(name, i)
    fp = root / 'outer_complete.json'
    split = ids_hash(d, tr, te)
    expected = {(c, a) for c in MODELS for a in outer_arms(c)}
    if fp.exists():
        v = json.loads(fp.read_text())
        assert v['split'] == split
        assert {(r['classifier'], r['arm']) for r in v['rows']} == expected and len(
            v['rows']
        ) == len(expected)
        assert {(r['classifier'], r['arm'], r['noise']) for r in v['noise_rows']} == {
            (c, a, n) for c in ROBUST_MODELS for a in ['X', 'H_local'] for n in NOISE_LEVELS
        }
        assert len(v['noise_rows']) == len(ROBUST_MODELS) * 2 * len(NOISE_LEVELS)
        assert all(
            r['n_train'] == len(tr)
            and r['n_test'] == len(te)
            and all(0 <= r[m] <= 1 for m in METRICS[:3])
            for r in v['rows'] + v['noise_rows']
        )
        print('[RESTORED]', name, i + 1)
        return v
    print('[INNER]', name, i + 1, flush=True)
    scores = inner_search(name, i)
    selected = choose(scores)
    write_json(root / 'selection.json', selected)
    print('[OUTER]', name, i + 1, selected, flush=True)
    P = build_partition(d, tr, te, bank_specs(True), SEED + 2000 + i, GLOBAL_CONTROL)
    rows = []
    noise_rows = []
    cfg = {c['id']: c for c in GRID}
    for clf in MODELS:
        info = selected[clf]
        l = info['local']
        dist = info['distance']
        ident = l.split('_')[1]
        lam = cfg[ident]['lam']
        pairs = {
            'X': ('X', 0.0),
            'H_local': (l, lam),
            'H_distance': (dist, cfg[dist.split('_')[1]]['lam']),
            'H_gate': (info['gate'], 0.0 if info['gate'] == 'X' else lam),
            'Z_local': (l, None),
            'H_fixed': ('L_' + GRID[0]['id'], GRID[0]['lam']),
            'H_no_beta': ('NB_' + ident, lam),
            'H_no_balance': ('NC_' + ident, lam),
            'H_distance_matched': ('D_' + ident, lam),
            'H_global_fixed': ('G_fixed', 1.0),
        }
        memo = {}
        for arm in outer_arms(clf):
            key, w = pairs[arm]
            signature = (key, w)
            if key.startswith('NC_') and cfg[ident]['rho'] == 0:
                signature = (l, w)
            if signature in memo:
                first, r = memo[signature]
                rows.append(
                    dict(
                        dataset=name,
                        fold=i,
                        classifier=clf,
                        arm=arm,
                        chosen=key,
                        lam=w,
                        reused_from=first,
                        **r,
                    )
                )
                continue
            if key == 'X':
                X, T = P['A'], P['B']
            elif w is None:
                X, T = P['ztr'][key], P['zq'][key]
            else:
                X, T = hybrid(P['A'], P['ztr'][key], w), hybrid(P['B'], P['zq'][key], w)
            r = evaluate_cached(
                root / 'outer_tasks' / f'{clf}_{arm}.json', d, tr, te, clf, arm + '_' + key, P, X, T
            )
            memo[signature] = (arm, r)
            rows.append(
                dict(
                    dataset=name,
                    fold=i,
                    classifier=clf,
                    arm=arm,
                    chosen=key,
                    lam=w,
                    reused_from=None,
                    **r,
                )
            )
            del X, T
        print('  [SAVED]', clf, flush=True)
    for noise in NOISE_LEVELS:
        if noise == 0:
            for r in rows:
                if r['classifier'] in ROBUST_MODELS and r['arm'] in ('X', 'H_local'):
                    noise_rows.append(dict(r, noise=noise))
            continue
        keys = {selected[c]['local'] for c in ROBUST_MODELS}
        spec = {k: bank_specs()[k] for k in keys}
        B, z = noise_bank(P, spec, noise, SEED + 3000 + i)
        for clf in ROBUST_MODELS:
            key = selected[clf]['local']
            lam = cfg[key.split('_')[1]]['lam']
            for arm, X, T in [
                ('X', P['A'], B),
                ('H_local', hybrid(P['A'], P['ztr'][key], lam), hybrid(B, z[key], lam)),
            ]:
                r = evaluate_cached(
                    root / 'noise_tasks' / f'{clf}_{arm}_{noise}.json',
                    d,
                    tr,
                    te,
                    clf,
                    arm + '_' + str(noise) + '_' + (key if arm == 'H_local' else 'X'),
                    P,
                    X,
                    T,
                )
                noise_rows.append(
                    dict(
                        dataset=name,
                        fold=i,
                        classifier=clf,
                        arm=arm,
                        noise=noise,
                        chosen=key if arm == 'H_local' else 'X',
                        lam=lam if arm == 'H_local' else 0.0,
                        **r,
                    )
                )
        del B, z
    v = dict(
        split=split,
        rows=rows,
        noise_rows=noise_rows,
        inner=scores,
        selection=selected,
        diagnostics=P['diag'],
    )
    write_json(fp, v)
    del P
    gc.collect()
    return v


print('Outer arms:', {c: outer_arms(c) for c in MODELS})


# Notebook code cell 16
# Run the experiments

mainrows = []
allinner = []
noiserows = []
choices = []
diagnostics = []
for name, fs in PLAN.items():
    for i, (tr, te) in enumerate(fs):
        v = run_outer(name, i, tr, te)
        mainrows.extend(v['rows'])
        allinner.extend(v['inner'])
        noiserows.extend(v['noise_rows'])
        choices.extend(
            dict(dataset=name, fold=i, classifier=c, **s) for c, s in v['selection'].items()
        )
        diagnostics.extend(
            dict(dataset=name, fold=i, arm=a, **s) for a, s in v['diagnostics'].items()
        )
    write_csv(RUN / 'main_partial.csv', pd.DataFrame(mainrows))
    print('[DATASET COMPLETE]', name, flush=True)
MAIN = pd.DataFrame(mainrows)
INNER_RESULTS = pd.DataFrame(allinner)
NOISE = pd.DataFrame(noiserows)
CHOICES = pd.DataFrame(choices)
DIAG = pd.DataFrame(diagnostics)
for df, keys in [
    (MAIN, ['dataset', 'fold', 'classifier', 'arm']),
    (INNER_RESULTS, ['dataset', 'outer_fold', 'inner_fold', 'classifier', 'arm']),
    (NOISE, ['dataset', 'fold', 'classifier', 'arm', 'noise']),
]:
    assert (
        not df.duplicated(keys).any()
        and df[METRICS[:3]].apply(lambda x: x.between(0, 1).all()).all()
    )
assert set(MAIN.dataset) == set(ORIGINAL12)
assert len(MAIN) == sum(map(len, PLAN.values())) * sum(len(outer_arms(c)) for c in MODELS)
for fn, df in [
    ('main.csv', MAIN),
    ('inner_scores.csv', INNER_RESULTS),
    ('noise.csv', NOISE),
    ('selections.csv', CHOICES),
    ('relation_diagnostics.csv', DIAG),
]:
    write_csv(RUN / fn, df)
for _, r in MAIN[MAIN.arm == 'H_gate'].iterrows():
    a = 'X' if r.chosen == 'X' else 'H_local'
    v = MAIN[
        (MAIN.dataset == r.dataset)
        & (MAIN.fold == r.fold)
        & (MAIN.classifier == r.classifier)
        & (MAIN.arm == a)
    ].iloc[0]
    assert all(abs(float(r[m]) - float(v[m])) <= 1e-12 for m in METRICS[:3])
print('Completed outer records:', len(MAIN))


# Notebook code cell 17
# Results by dataset and group
# Average folds within each dataset before aggregating across datasets.

DMEAN = MAIN.groupby(['dataset', 'classifier', 'arm'])[METRICS].mean().reset_index()
DSD = MAIN.groupby(['dataset', 'classifier', 'arm'])[METRICS].std(ddof=1).reset_index()
write_csv(RUN / 'dataset_means.csv', DMEAN)
write_csv(RUN / 'dataset_sd.csv', DSD)
summary = []
deltas = []
for group, names in GROUPS.items():
    for clf in MODELS:
        s = DMEAN[(DMEAN.dataset.isin(names)) & (DMEAN.classifier == clf)]
        for metric in METRICS:
            tab = s.pivot(index='dataset', columns='arm', values=metric)
            for arm in tab.columns:
                pair = tab[['X', arm]].dropna() if arm != 'X' else tab[['X']].dropna()
                if len(pair) == 0:
                    continue
                delta = pair[arm] - pair['X'] if arm != 'X' else pair['X'] * 0
                summary.append(
                    dict(
                        group=group,
                        classifier=clf,
                        arm=arm,
                        metric=metric,
                        n=len(delta),
                        mean=float(pair[arm].mean()),
                        baseline=float(pair['X'].mean()),
                        delta=float(delta.mean()),
                        wins=int((delta > 1e-12).sum()),
                        ties=int((delta.abs() <= 1e-12).sum()),
                        losses=int((delta < -1e-12).sum()),
                    )
                )
                deltas.extend(
                    dict(
                        group=group,
                        dataset=n,
                        classifier=clf,
                        arm=arm,
                        metric=metric,
                        delta=float(v),
                    )
                    for n, v in delta.items()
                )
SUMMARY = pd.DataFrame(summary)
DELTAS = pd.DataFrame(deltas)
write_csv(RUN / 'group_summary.csv', SUMMARY)
write_csv(RUN / 'paired_deltas.csv', DELTAS)
display(SUMMARY.query("metric=='macro_f1' and arm in ['H_local','H_distance','H_gate']").round(5))


# Notebook code cell 18
# Ablation and noise experiments
# The global fixed comparator is not a single-component ablation.

SEL = (
    CHOICES.assign(gated_to_X=CHOICES.gate.eq('X'))
    .groupby(['dataset', 'classifier'])
    .gated_to_X.mean()
    .reset_index()
)
write_csv(RUN / 'gate_frequency.csv', SEL)
NOISE_MEAN = (
    NOISE.groupby(['dataset', 'classifier', 'arm', 'noise'])[METRICS[:3]].mean().reset_index()
)
nr = []
for group, names in GROUPS.items():
    x = (
        NOISE_MEAN[NOISE_MEAN.dataset.isin(names)]
        .groupby(['classifier', 'arm', 'noise'])[METRICS[:3]]
        .mean()
        .reset_index()
    )
    x['group'] = group
    nr.append(x)
write_csv(RUN / 'noise_group_summary.csv', pd.concat(nr, ignore_index=True))
abl = []
for group, names in GROUPS.items():
    for clf in ('SVM', 'kNN'):
        for metric in METRICS[:3]:
            t = DMEAN[(DMEAN.dataset.isin(names)) & (DMEAN.classifier == clf)].pivot(
                index='dataset', columns='arm', values=metric
            )
            for a in [
                'H_no_beta',
                'H_no_balance',
                'H_distance_matched',
                'H_global_fixed',
                'H_distance',
            ]:
                if a in t:
                    abl.append(
                        dict(
                            group=group,
                            classifier=clf,
                            metric=metric,
                            control=a,
                            mean_delta=float((t.H_local - t[a]).mean()),
                            n=len(t),
                        )
                    )
write_csv(RUN / 'ablation_deltas.csv', pd.DataFrame(abl))
display(pd.DataFrame(abl).query("metric=='macro_f1'").round(5))


# Notebook code cell 19
# Statistical tests
# Primary family: H_local vs X for four classifiers on Original12, macro-F1.
# The other tests and intervals are exploratory.


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adj


def paired(v):
    v = np.array(v, dtype=float, copy=True)
    v[np.abs(v) <= 1e-12] = 0.0
    nz = v[v != 0]
    n = len(v)
    if not len(nz):
        w, p, rb = 0.0, 1.0, 0.0
    else:
        w, p = stats.wilcoxon(v, zero_method='wilcox', alternative='two-sided', method='auto')
        ranks = stats.rankdata(abs(nz))
        rb = float((ranks * np.sign(nz)).sum() / ranks.sum())
    rng = np.random.default_rng(SEED)
    boot = v[rng.integers(0, n, size=(2000, n))].mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=n,
        n_nonzero=len(nz),
        statistic=float(w),
        p=float(p),
        rank_biserial=rb,
        mean_delta=float(v.mean()),
        mean_delta_ci_lo=float(lo),
        mean_delta_ci_hi=float(hi),
    )


rows = []
fr = []
for group, names in GROUPS.items():
    for metric in METRICS[:3]:
        family = []
        for clf in MODELS:
            t = DMEAN[(DMEAN.dataset.isin(names)) & (DMEAN.classifier == clf)].pivot(
                index='dataset', columns='arm', values=metric
            )
            assert set(t.index) == set(names), f'Incomplete benchmark: {clf}, {metric}'
            assert t[['X', 'H_local', 'H_distance', 'H_gate', 'H_fixed']].notna().all().all()
            r = paired(t.H_local - t.X)
            family.append(
                dict(group=group, metric=metric, classifier=clf, comparison='H_local-X', **r)
            )
            for arm in ['H_distance', 'H_gate']:
                r = paired(t.H_local - t[arm])
                rows.append(
                    dict(
                        group=group,
                        metric=metric,
                        classifier=clf,
                        comparison='H_local-' + arm,
                        family='secondary_8',
                        **r,
                    )
                )
            a = ['X', 'H_local', 'H_distance', 'H_gate', 'H_fixed']
            if len(t) >= 2:
                if np.all(np.ptp(t[a].to_numpy(), axis=1) <= 1e-12):
                    stat, p = 0.0, 1.0
                else:
                    stat, p = stats.friedmanchisquare(*(t[x] for x in a))
                ranks = t[a].rank(axis=1, ascending=False, method='average').mean()
                fr.append(
                    dict(
                        group=group,
                        metric=metric,
                        classifier=clf,
                        n=len(t),
                        statistic=stat,
                        p=p,
                        **{f'rank_{k}': v for k, v in ranks.items()},
                    )
                )
        for r in family:
            r['family'] = (
                'primary_4' if group == 'Original12' and metric == 'macro_f1' else 'exploratory_4'
            )
            rows.append(r)
PAIR = pd.DataFrame(rows)
if not PAIR.empty:
    PAIR['p_holm'] = PAIR.groupby(['group', 'metric', 'family']).p.transform(
        lambda s: holm(s.to_numpy())
    )
write_csv(RUN / 'paired_tests.csv', PAIR)
write_csv(RUN / 'friedman_descriptive.csv', pd.DataFrame(fr))
display(PAIR.round(5))


# Notebook code cell 20
# Historical results and runtime
# Historical H used a different representation and SVM gamma.
# Runtime comparison uses fixed beta=0.5, lambda=1 and matched samples.

HISTORICAL_COLUMNS = [
    'dataset',
    'classifier',
    'method',
    'accuracy',
    'balanced_accuracy',
    'macro_f1',
]
HISTORICAL = [
    ('adult', 'RF', 'H', 0.8323499999999999, 0.7122918041508721, 0.7372204130668303),
    ('adult', 'RF', 'X', 0.8320000000000001, 0.7473665639895236, 0.7583465349582548),
    ('adult', 'SVM', 'H', 0.85395, 0.7597897629720463, 0.7810748727572253),
    ('adult', 'SVM', 'X', 0.85405, 0.7599988692651213, 0.7812566105364881),
    ('adult', 'XGB', 'H', 0.84405, 0.7574316838408086, 0.7723923524168486),
    ('adult', 'XGB', 'X', 0.84855, 0.7676232262948846, 0.7809780617186044),
    ('adult', 'kNN', 'H', 0.82445, 0.7313736331846561, 0.7443231061167086),
    ('adult', 'kNN', 'X', 0.8240999999999999, 0.7313579886246485, 0.7440693404701031),
    ('bank', 'RF', 'H', 0.9019999999999999, 0.6573340602009281, 0.6961951774949959),
    ('bank', 'RF', 'X', 0.9032500000000001, 0.6682345017508353, 0.7063981964947803),
    ('bank', 'SVM', 'H', 0.89445, 0.5928462649443904, 0.624465048456393),
    ('bank', 'SVM', 'X', 0.8940999999999999, 0.59283296795777, 0.6242417503697804),
    ('bank', 'XGB', 'H', 0.9045, 0.714889582395641, 0.7401730801184432),
    ('bank', 'XGB', 'X', 0.906, 0.7225899835088969, 0.7467740574047158),
    ('bank', 'kNN', 'H', 0.8895500000000001, 0.6015525425098651, 0.6314152165593352),
    ('bank', 'kNN', 'X', 0.8895, 0.60133886729619, 0.6311380212199044),
    ('breast', 'RF', 'H', 0.9613724576929048, 0.9577382902063544, 0.9585279631863564),
    ('breast', 'RF', 'X', 0.9560937742586555, 0.9526707402034947, 0.9528924697936147),
    ('breast', 'SVM', 'H', 0.9789318428815401, 0.9736699915253796, 0.9771655991258928),
    ('breast', 'SVM', 'X', 0.9754230709517155, 0.9709084611025325, 0.9734802354595908),
    ('breast', 'XGB', 'H', 0.968390001552554, 0.9662537888831698, 0.9662851914341429),
    ('breast', 'XGB', 'X', 0.9630957925787922, 0.9591825500808469, 0.9603819559328872),
    ('breast', 'kNN', 'H', 0.9631113181183046, 0.9572375467273929, 0.960107613576783),
    ('breast', 'kNN', 'X', 0.9630957925787922, 0.9572375467273929, 0.9600663595764253),
    ('covertype', 'RF', 'H', 0.77245, 0.5491954819693432, 0.5921333786915989),
    ('covertype', 'RF', 'X', 0.8328, 0.6646294511858447, 0.7126961594137149),
    ('covertype', 'SVM', 'H', 0.72915, 0.4611195052980179, 0.46383285377324857),
    ('covertype', 'SVM', 'X', 0.72965, 0.4610857017975546, 0.46373964149550595),
    ('covertype', 'XGB', 'H', 0.74995, 0.5611171264031617, 0.5930082429276766),
    ('covertype', 'XGB', 'X', 0.81565, 0.693490088471744, 0.7290594916945375),
    ('covertype', 'kNN', 'H', 0.78095, 0.6059403277072445, 0.6384104956761348),
    ('covertype', 'kNN', 'X', 0.781, 0.6057364807996939, 0.6382100837525648),
    ('heart-statlog', 'RF', 'H', 0.8148148148148149, 0.8091666666666667, 0.810595279618649),
    ('heart-statlog', 'RF', 'X', 0.8037037037037038, 0.7983333333333333, 0.8003464696223317),
    ('heart-statlog', 'SVM', 'H', 0.8111111111111111, 0.8066666666666666, 0.8075720016186118),
    ('heart-statlog', 'SVM', 'X', 0.8111111111111111, 0.8066666666666666, 0.8075720016186118),
    ('heart-statlog', 'XGB', 'H', 0.7851851851851851, 0.7808333333333334, 0.7806660421894116),
    ('heart-statlog', 'XGB', 'X', 0.8, 0.7941666666666667, 0.7944673964941614),
    ('heart-statlog', 'kNN', 'H', 0.788888888888889, 0.7841666666666667, 0.784736068266181),
    ('heart-statlog', 'kNN', 'X', 0.7925925925925925, 0.7875, 0.7882543232669942),
    ('magic', 'RF', 'H', 0.8772344900105151, 0.8506166429108504, 0.860941299285766),
    ('magic', 'RF', 'X', 0.8801261829652998, 0.8543863500906422, 0.864420935843422),
    ('magic', 'SVM', 'H', 0.8580967402733964, 0.8178256774477252, 0.8343716171549284),
    ('magic', 'SVM', 'X', 0.8593059936908517, 0.8196819249413277, 0.8360222396965502),
    ('magic', 'XGB', 'H', 0.8825446898002103, 0.857482431555125, 0.8673001612803313),
    ('magic', 'XGB', 'X', 0.8802313354363827, 0.8562797737961416, 0.8651061567408679),
    ('magic', 'kNN', 'H', 0.8328075709779179, 0.7927802672525889, 0.8062660750219692),
    ('magic', 'kNN', 'X', 0.8346477392218716, 0.7945075874035611, 0.8082546955003209),
    ('page-blocks', 'RF', 'H', 0.972959187932517, 0.7938018159076768, 0.8288143902630928),
    ('page-blocks', 'RF', 'X', 0.973506632274006, 0.8522133508970491, 0.8554048380496196),
    ('page-blocks', 'SVM', 'H', 0.9347706460310702, 0.5207675698833467, 0.5839157808190876),
    ('page-blocks', 'SVM', 'X', 0.9455504077867655, 0.5757618868385199, 0.6442154688442271),
    ('page-blocks', 'XGB', 'H', 0.9729603566151612, 0.8325556719326006, 0.8508032773785766),
    ('page-blocks', 'XGB', 'X', 0.9738727638509763, 0.8570251108504972, 0.8649197248941831),
    ('page-blocks', 'kNN', 'H', 0.9572455819622181, 0.7029168319618818, 0.7625845088778929),
    ('page-blocks', 'kNN', 'X', 0.958341806282504, 0.7143700476762229, 0.7696014707118636),
    ('segment', 'RF', 'H', 0.9744588744588745, 0.9744588744588745, 0.974423371477436),
    ('segment', 'RF', 'X', 0.9787878787878789, 0.9787878787878788, 0.9787674487802229),
    ('segment', 'SVM', 'H', 0.9359307359307358, 0.9359307359307361, 0.9350611214078632),
    ('segment', 'SVM', 'X', 0.9354978354978355, 0.9354978354978355, 0.9345230483046361),
    ('segment', 'XGB', 'H', 0.9805194805194806, 0.9805194805194806, 0.9805358702941055),
    ('segment', 'XGB', 'X', 0.983982683982684, 0.983982683982684, 0.9840021999483433),
    ('segment', 'kNN', 'H', 0.9445887445887446, 0.9445887445887446, 0.9444588406467169),
    ('segment', 'kNN', 'X', 0.9489177489177489, 0.9489177489177489, 0.948770656037588),
    ('shuttle', 'RF', 'H', 0.999, 0.7879126302010785, 0.801010100420761),
    ('shuttle', 'RF', 'X', 0.9994500000000001, 0.8333333333333334, 0.8410109460194903),
    ('shuttle', 'SVM', 'H', 0.97915, 0.4227791822906313, 0.4176941628286242),
    ('shuttle', 'SVM', 'X', 0.9896499999999999, 0.45165313339243307, 0.4673609017467265),
    ('shuttle', 'XGB', 'H', 0.999, 0.8852469099942823, 0.8941732222472167),
    ('shuttle', 'XGB', 'X', 0.9995, 0.9070316067152866, 0.9091111374777139),
    ('shuttle', 'kNN', 'H', 0.99755, 0.6353683288163762, 0.6775018048815931),
    ('shuttle', 'kNN', 'X', 0.9978, 0.6425668126196283, 0.6834731006952728),
    ('vehicle', 'RF', 'H', 0.7435085276714236, 0.7463078007264055, 0.735776491414479),
    ('vehicle', 'RF', 'X', 0.7364148973198746, 0.7390444245676804, 0.7301494021001144),
    ('vehicle', 'SVM', 'H', 0.7541454925165333, 0.756690073492399, 0.7447838695756428),
    ('vehicle', 'SVM', 'X', 0.7541454925165333, 0.7567165005537099, 0.7450752890298),
    ('vehicle', 'XGB', 'H', 0.7423181343543335, 0.7446121901354459, 0.7407270528790711),
    ('vehicle', 'XGB', 'X', 0.7505882352941177, 0.7529998005870099, 0.7492158917712691),
    ('vehicle', 'kNN', 'H', 0.6962547859380439, 0.6978258853549552, 0.6904575425135839),
    ('vehicle', 'kNN', 'X', 0.6938948833971459, 0.6954420385815735, 0.6872687211966617),
    ('wine', 'RF', 'H', 0.9719047619047618, 0.9723809523809525, 0.9712007654463795),
    ('wine', 'RF', 'X', 0.9774603174603176, 0.9801587301587302, 0.9783950617283951),
    ('wine', 'SVM', 'H', 0.9831746031746033, 0.9838095238095239, 0.9834128360492546),
    ('wine', 'SVM', 'X', 0.9888888888888889, 0.9885714285714287, 0.9885486385183905),
    ('wine', 'XGB', 'H', 0.9661904761904762, 0.9668253968253968, 0.9660326742782883),
    ('wine', 'XGB', 'X', 0.9606349206349206, 0.9631746031746033, 0.9608088498218169),
    ('wine', 'kNN', 'H', 0.9719047619047618, 0.9761904761904763, 0.9720831423287564),
    ('wine', 'kNN', 'X', 0.9607936507936508, 0.9647619047619049, 0.9611625074081214),
]
old = pd.DataFrame(HISTORICAL, columns=HISTORICAL_COLUMNS).rename(
    columns={'method': 'historical_method', **{m: 'old_' + m for m in METRICS[:3]}}
)
x = DMEAN[DMEAN.arm.isin(['X', 'H_local'])].copy()
x['historical_method'] = x.arm.map({'X': 'X', 'H_local': 'H'})
x = x.merge(
    old,
    on=['dataset', 'classifier', 'historical_method'],
    how='left',
    validate='one_to_one',
    indicator=True,
)
x['historical_available'] = x['_merge'].eq('both')
if not x.loc[x.dataset.isin(PRIOR), 'historical_available'].all():
    raise ValueError('Missing historical result for at least one original dataset/classifier/arm')
x = x.drop(columns='_merge')
matches = {m['dataset']: m['historical_data_match'] for m in META}
x['same_historical_data'] = x.dataset.map(matches)
x['same_historical_iid_split'] = x.dataset.map(
    lambda n: json.loads((RUN / 'checkpoints' / n / 'split.json').read_text())['historical_match']
)
for m in METRICS[:3]:
    x['change_' + m] = x[m] - x['old_' + m]
write_csv(RUN / 'historical_comparison.csv', x)
# Exclude MNIST (no historical values) and any unmatched old data/split from the change summary.
matched = x[
    x.historical_available & x.same_historical_data.eq(True) & x.same_historical_iid_split.eq(True)
]
if len(matched):
    display(
        matched.groupby(['classifier', 'arm'])[['change_accuracy', 'change_macro_f1']]
        .mean()
        .round(5)
    )
else:
    print('No historical IID comparison with verified matching data and splits.')


class RSSWatch:
    def __enter__(self):
        self.proc = psutil.Process()
        self.start = self.proc.memory_info().rss
        self.peak = self.start
        self.stop = threading.Event()

        def poll():
            while not self.stop.wait(0.02):
                self.peak = max(self.peak, self.proc.memory_info().rss)

        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.stop.set()
        self.thread.join()


def global_only_bank(A, B, y, kclasses):
    m = CoverGamma().fit(A)
    return global_support(m.transform(B), m.transform(A), y, kclasses, 0.5)


def scale_features(d, ref, q, arm):
    le, y = fold_labels(d, ref)
    k = len(le.classes_)
    _, A, B = partition(d, ref, q)
    ztr = np.empty((len(ref), k), np.float32)
    c = dict(k=15, beta=0.5, rho=0.0, lam=1.0, id='scale')

    def z(a, b, l):
        if arm == 'global':
            return global_only_bank(a, b, l, k)
        v, _ = query_bank(a, b, l, k, {'local': (c, 'local')})
        return v['local']

    for r, v in label_independent_cf(d, ref, SEED + 7100):
        _, a, b = partition(d, ref[r], ref[v])
        ztr[v] = z(a, b, y[r])
        del a, b
    zq = z(A, B, y)
    return A, B, y, le, ztr, zq


if RUN_SCALABILITY:
    scale_name = 'adult'
    d = DATA[scale_name]
    sc = []
    for size in SCALE_SIZES:
        if size > len(d['y']):
            raise ValueError('Scalability sample exceeds available main sample')
        ids = stratified_ids(d['y'], size, SEED + 7000)
        tr, te = strat_splits(
            d['y'][ids], d['groups'][ids], min(5, OUTER_FOLDS), SEED + 7001, OUTER_MODE == 'grouped'
        )[0]
        ref, q = ids[tr], ids[te]
        sp = RUN / 'checkpoints' / 'scalability' / f'{size}.json'
        ident = ids_hash(d, ref, q)
        if sp.exists():
            old = json.loads(sp.read_text())
            assert old['split'] == ident and len(old['rows']) == 2
            rr = old['rows']
        else:
            rr = []
            for arm in ('local', 'global'):
                gc.collect()
                start = time.perf_counter()
                with RSSWatch() as watch:
                    A, B, y, le, ztr, zq = scale_features(d, ref, q, arm)
                    repr_s = time.perf_counter() - start
                    r = fit_score(
                        'SVM',
                        A,
                        hybrid(A, ztr, 1.0),
                        hybrid(B, zq, 1.0),
                        y,
                        le.transform(d['y'][q]),
                        le.classes_,
                    )
                rr.append(
                    dict(
                        dataset=scale_name,
                        n=size,
                        arm=arm,
                        representation_s=repr_s,
                        wall_s=time.perf_counter() - start,
                        rss_start_mib=watch.start / 2**20,
                        rss_peak_sampled_mib=watch.peak / 2**20,
                        rss_increment_mib=(watch.peak - watch.start) / 2**20,
                        session=SESSION,
                        **r,
                    )
                )
                del A, B, y, le, ztr, zq
                gc.collect()
            write_json(sp, dict(split=ident, rows=rr))
        sc.extend(rr)
        print('[SCALABILITY]', scale_name, size, flush=True)
    SCALE = pd.DataFrame(sc)
    write_csv(RUN / 'scalability.csv', SCALE)
    display(
        SCALE[['dataset', 'n', 'arm', 'representation_s', 'wall_s', 'rss_peak_sampled_mib']].round(
            4
        )
    )
else:
    print('Optional scalability disabled by configuration.')


# Notebook code cell 21
# Export results

for group in GROUPS:
    d = SUMMARY[
        (SUMMARY.group == group)
        & (SUMMARY.metric == 'macro_f1')
        & SUMMARY.arm.isin(['H_local', 'H_distance', 'H_gate'])
    ]
    if len(d):
        ax = (
            d.pivot(index='classifier', columns='arm', values='delta')
            .mul(100)
            .plot.bar(figsize=(8, 4))
        )
        ax.axhline(0, color='black', lw=0.8)
        ax.set_ylabel('Macro-F1 difference vs X (pp)')
        ax.set_title(group + ' (exploratory)')
        ax.figure.tight_layout()
        ax.figure.savefig(RUN / 'figures' / f'{group}_macro_f1.png', dpi=150)
        plt.close(ax.figure)
README = """LCB-FBCRM: Original12 benchmark (exploratory development).
This run evaluates 12 unique datasets: the 11 original benchmarks and MNIST
(OpenML 554, version 1; 70,000 images with 784 pixel features and 10 classes).
The same 20,000-row stratified cap is applied to every dataset. Thus MNIST is
evaluated on a reproducible 20,000-image subset, not on its official test split.

The primary comparison is H_local versus X, using dataset-mean macro-F1 for
four classifiers. All primary tests are recomputed using the 12 datasets.
Historical results, data hashes and IID split hashes are available for the
11 original benchmarks only. MNIST has fresh sample and split manifests;
historical changes are unavailable for MNIST and are excluded from the old
versus new change summary. The old H and new H also differ in representation
and SVM gamma, so that comparison is descriptive.

Nested CV selects augmentation on inner macro-F1. Each reference partition
fits its own preprocessing and anchors. Cross-fitted training support excludes
the whole query fold. Outer test labels are used for stratification and
evaluation, not fitting or selection. Grouped mode is a separate sensitivity
analysis for duplicate feature rows. Benchmark-level prior adaptation remains
a limitation.

The classifiers use fixed settings, including 100 trees for RF and XGB.
SVM gamma is calculated from the corresponding scaled X training partition.
ROC-AUC is reported for binary tasks. Class recalls are saved for every fold.
Noise tests perturb numeric test features with fixed seeds. Scalability is
measured on Adult at fixed settings, using sampled RSS (20 ms), not allocator
peak. Exact nearest-reference search remains quadratic in row count; MNIST
can be expensive because of its feature dimension. Checkpoints support
resumption but do not guarantee a RAM limit. Timing depends on hardware
and software.

Report gains and losses; treat all tests as exploratory until independently
validated on untouched data or held-out samples.
"""
(RUN / 'README.txt').write_text(README, encoding='utf-8')
assert (MAIN.loc[MAIN.arm == 'H_gate', 'lam'] >= 0).all()
write_json(
    RUN / 'completion.json',
    dict(
        complete=True,
        datasets=list(DATA),
        outer_records=len(MAIN),
        inner_records=len(INNER_RESULTS),
        noise_records=len(NOISE),
        groups=GROUPS,
    ),
)
manifest = {
    str(p.relative_to(RUN)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(RUN.rglob('*'))
    if p.is_file() and p.name != 'sha256_manifest.json' and not p.name.endswith('.tmp')
}
write_json(RUN / 'sha256_manifest.json', manifest)
print('COMPLETE', RUN)
print('Download using backup_checkpoints(download=True)')
backup_checkpoints(download=False)

