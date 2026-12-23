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
OUTER_MODE = 'iid'
STRICT_HISTORICAL_MATCH = True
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
        '/content/LCB_supp_original12' if Path('/content').is_dir() else 'LCB_supp_original12',
    )
)
RUN = ROOT / os.environ.get('FBCRM_RUN_ID', 'supp_original12_tn04')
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
        'GRID',
    )
}
CONFIG.update(
    release_fingerprint='4e0f65f1eda153b81ec39ac22e4e467124c00e21e6b00999e678f939c8cb422c',
    schema='lcb-supp-original12-tn04',
    dataset_scope='Original12 (11 original benchmarks and mnist_784)',
    primary_metric='macro_f1',
    primary_group='Original12',
    primary_arm='H_matched_local vs H_matched_global',
    selection='frozen LCB grid; Fuzzy-kNN and GraphDiffusion k=15/50 x lambda=0.5/1',
    classifier='SVM RBF C=1 fixed gamma from X per training partition; kNN k=5; RF/XGB 100 trees',
    crossfit='label-independent KFold or GroupKFold; preprocess/anchors fitted on refs only',
    sampling='same constrained stratified quota as original',
    status='exploratory supplements; external validation optional',
    matched_config='B (second GRID entry)',
    group_targets=['page-blocks', 'segment'],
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

GROUP_TARGETS = ['page-blocks', 'segment']

# Archived IID results: 11 datasets, 5 folds, 4 classifiers, 3 arms.
HIST_CONFIG = {
    'SEED': 42,
    'JOBS': 2,
    'MAIN_CAP': 20000,
    'OUTER_FOLDS': 5,
    'INNER_FOLDS': 3,
    'CF_FOLDS': 3,
    'ANCHORS': 32,
    'BLOCK': 128,
    'SHRINK': 0.05,
    'MODELS': ['SVM', 'kNN', 'RF', 'XGB'],
    'GRID': [
        {'id': 'a', 'k': 15, 'beta': 0.5, 'rho': 0.0, 'lam': 0.5},
        {'id': 'b', 'k': 50, 'beta': 0.5, 'rho': 0.5, 'lam': 1.0},
        {'id': 'c', 'k': 15, 'beta': 0.8, 'rho': 0.5, 'lam': 1.0},
        {'id': 'd', 'k': 50, 'beta': 0.3, 'rho': 0.0, 'lam': 0.5},
    ],
}
HIST_ENV = {
    'python': '3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]',
    'platform': 'Linux-6.6.159+-x86_64-with-glibc2.39',
    'ram': 13605818368,
    'cpu': 2,
    'versions': {
        'numpy': '2.4.6',
        'pandas': '2.2.3',
        'scipy': '1.16.3',
        'scikit-learn': '1.6.1',
        'xgboost': '3.4.1',
        'psutil': '5.9.5',
        'matplotlib': '3.10.0',
        'threadpoolctl': '3.8.0',
    },
}
HIST_INNER_HASH = {
    'wine': '04cc6b83a573a73861b0444ffceba82cca7410e64cb3c82c83eea0d71a08af9b',
    'heart-statlog': 'bddf680d79395f946c2bd891106d3320e9d1e4081d72d7dc1265f1d3e7f4236b',
    'breast': 'a7f24b90a13def52933417518dd08b15219879ccd01b1bdc4e8f9615f8e175ca',
    'vehicle': '0ec4a1cee1236c662c36952846e435877309648e5fa6eac09829803095326d13',
    'segment': 'b3ec4889e109454f2d65e276090fa2111e741c771e88e3c4c48ed45b4f264e56',
    'page-blocks': '6b52bc7e1127b80560838ecdf3da6b65aec088f93ecc4f3816904acb8fcc9535',
    'magic': '12cccd72775e74a2825ce776d721fa8a6749f6b312d15ee635dd18e9ed6dd969',
    'adult': 'f4cf8a9e7f2ea43c8832ddf7018110a2c3c0bcf41c0972ccf40929209757feae',
    'bank': 'c4097fa89d42adeaf397a8d91b3766439e1c37fcac24b28c193af8572b8b83b0',
    'shuttle': '007862bf1165dd79461a7be4921bc3010ab1098631e0637b0e1521e35c051532',
    'covertype': 'd14cf8ae4700c751fdc93e037b69983d9af2ff72443d34efab1e6fc0cb8ff458',
}
HIST_COLUMNS = [
    'dataset',
    'fold',
    'classifier',
    'arm',
    'chosen',
    'lam',
    'accuracy',
    'balanced_accuracy',
    'macro_f1',
    'roc_auc',
    'n_train',
    'n_test',
    'dimension',
    'class_recall',
    'fit_s',
    'predict_s',
]

HIST_VALUES = [
    ('wine', 0, 'SVM', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.0051533809999, 0.005688229000043),
    ('wine', 0, 'SVM', 'H_local', 'L_b', 1.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.006857331999981, 0.005703906999997),
    ('wine', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.006449108999959, 0.005185955000115),
    ('wine', 0, 'kNN', 'X', 'X', 0.0, 0.944444444444444, 0.952380952380952, 0.945152625152625, None, 142, 36, 13, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.00757626099994, 0.025667138000017),
    ('wine', 0, 'kNN', 'H_local', 'L_d', 0.5, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.008081921999974, 0.010611217999894),
    ('wine', 0, 'kNN', 'H_distance', 'D_c', 1.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.008113082000136, 0.010220847000028),
    ('wine', 0, 'RF', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.258203806999973, 0.03966464899986),
    ('wine', 0, 'RF', 'H_local', 'L_a', 0.5, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.251955209000016, 0.040231346999917),
    ('wine', 0, 'RF', 'H_distance', 'D_a', 0.5, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.237451087999943, 0.042073821000031),
    ('wine', 0, 'XGB', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.05307361600012, 0.008858309000061),
    ('wine', 0, 'XGB', 'H_local', 'L_c', 1.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.042216747000111, 0.007910382999853),
    ('wine', 0, 'XGB', 'H_distance', 'D_a', 0.5, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.040247670999861, 0.007431937000092),
    ('wine', 1, 'SVM', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 142, 36, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.005516786000044, 0.005585586000052),
    ('wine', 1, 'SVM', 'H_local', 'L_d', 0.5, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.007828151000012, 0.007213232999902),
    ('wine', 1, 'SVM', 'H_distance', 'D_b', 1.0, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.006327104000093, 0.005356206999977),
    ('wine', 1, 'kNN', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.974320987654321, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.010490068000081, 0.019999075999976),
    ('wine', 1, 'kNN', 'H_local', 'L_a', 0.5, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.005458967999857, 0.006836149000037),
    ('wine', 1, 'kNN', 'H_distance', 'D_c', 1.0, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.006518527000026, 0.006859995000013),
    ('wine', 1, 'RF', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 142, 36, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.25907972899995, 0.041668973000014),
    ('wine', 1, 'RF', 'H_local', 'L_a', 0.5, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.252714365000202, 0.042438414999879),
    ('wine', 1, 'RF', 'H_distance', 'D_a', 0.5, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.252038961999915, 0.03976231699994),
    ('wine', 1, 'XGB', 'X', 'X', 0.0, 0.944444444444444, 0.942857142857143, 0.94531328320802, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 0.9}", 0.043510199000138, 0.007746967999992),
    ('wine', 1, 'XGB', 'H_local', 'L_b', 1.0, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.043825494999964, 0.007467214999906),
    ('wine', 1, 'XGB', 'H_distance', 'D_b', 1.0, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.042283984999813, 0.007444032999956),
    ('wine', 2, 'SVM', 'X', 'X', 0.0, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 13, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.005211291999785, 0.005288258999826),
    ('wine', 2, 'SVM', 'H_local', 'L_a', 0.5, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.006996524999977, 0.006672015000276),
    ('wine', 2, 'SVM', 'H_distance', 'D_a', 0.5, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.0076855289999, 0.006586302999949),
    ('wine', 2, 'kNN', 'X', 'X', 0.0, 0.944444444444444, 0.942857142857143, 0.942857142857143, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 0.9}", 0.006176998000228, 0.020895716000268),
    ('wine', 2, 'kNN', 'H_local', 'L_c', 1.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.005963617999896, 0.005788676000066),
    ('wine', 2, 'kNN', 'H_distance', 'D_a', 0.5, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.005782757999896, 0.005955856000128),
    ('wine', 2, 'RF', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.294373448999977, 0.040164749000269),
    ('wine', 2, 'RF', 'H_local', 'L_a', 0.5, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.256332834999739, 0.040452627999912),
    ('wine', 2, 'RF', 'H_distance', 'D_a', 0.5, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.258781931000158, 0.040180515999964),
    ('wine', 2, 'XGB', 'X', 'X', 0.0, 0.972222222222222, 0.976190476190476, 0.971781305114638, None, 142, 36, 13, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.05059201999984, 0.007443118000083),
    ('wine', 2, 'XGB', 'H_local', 'L_a', 0.5, 0.972222222222222, 0.966666666666667, 0.970961887477314, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 0.9}", 0.046994742000152, 0.008242337999945),
    ('wine', 2, 'XGB', 'H_distance', 'D_b', 1.0, 1.0, 1.0, 1.0, None, 142, 36, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.045165664000251, 0.007610718999786),
    ('wine', 3, 'SVM', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 143, 35, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.005244205000054, 0.005270197999835),
    ('wine', 3, 'SVM', 'H_local', 'L_a', 0.5, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.007004191000306, 0.006717204999859),
    ('wine', 3, 'SVM', 'H_distance', 'D_c', 1.0, 0.971428571428571, 0.976190476190476, 0.974320987654321, None, 143, 35, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.007908617999874, 0.007445914999607),
    ('wine', 3, 'kNN', 'X', 'X', 0.0, 0.942857142857143, 0.952380952380952, 0.943481781376518, None, 143, 35, 13, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.006928503999916, 0.019822990000193),
    ('wine', 3, 'kNN', 'H_local', 'L_a', 0.5, 0.942857142857143, 0.952380952380952, 0.943481781376518, None, 143, 35, 16, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.00607765299992, 0.006975052000143),
    ('wine', 3, 'kNN', 'H_distance', 'D_a', 0.5, 0.942857142857143, 0.952380952380952, 0.943481781376518, None, 143, 35, 16, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.005785299000308, 0.006076824000047),
    ('wine', 3, 'RF', 'X', 'X', 0.0, 0.942857142857143, 0.948412698412698, 0.948412698412698, None, 143, 35, 13, "{'0': 0.9166666666666666, '1': 0.9285714285714286, '2': 1.0}", 0.248443944999963, 0.041281886999968),
    ('wine', 3, 'RF', 'H_local', 'L_a', 0.5, 0.942857142857143, 0.952380952380952, 0.943481781376518, None, 143, 35, 16, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.269004771000254, 0.041590331999942),
    ('wine', 3, 'RF', 'H_distance', 'D_a', 0.5, 0.971428571428571, 0.976190476190476, 0.974320987654321, None, 143, 35, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.249251114000344, 0.041032893000192),
    ('wine', 3, 'XGB', 'X', 'X', 0.0, 0.914285714285714, 0.920634920634921, 0.915168355671788, None, 143, 35, 13, "{'0': 0.8333333333333334, '1': 0.9285714285714286, '2': 1.0}", 0.045384745999854, 0.007506026000101),
    ('wine', 3, 'XGB', 'H_local', 'L_b', 1.0, 0.942857142857143, 0.952380952380952, 0.943481781376518, None, 143, 35, 16, "{'0': 1.0, '1': 0.8571428571428571, '2': 1.0}", 0.044115521000094, 0.008038183999815),
    ('wine', 3, 'XGB', 'H_distance', 'D_a', 0.5, 0.971428571428571, 0.976190476190476, 0.974320987654321, None, 143, 35, 16, "{'0': 1.0, '1': 0.9285714285714286, '2': 1.0}", 0.040632858000208, 0.007631014000253),
    ('wine', 4, 'SVM', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 143, 35, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.005065010999715, 0.005265439000141),
    ('wine', 4, 'SVM', 'H_local', 'L_d', 0.5, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.00713295200012, 0.006518886999856),
    ('wine', 4, 'SVM', 'H_distance', 'D_b', 1.0, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.008272850000139, 0.006766999999854),
    ('wine', 4, 'kNN', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 143, 35, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.006213506000222, 0.019569151000269),
    ('wine', 4, 'kNN', 'H_local', 'L_c', 1.0, 0.971428571428571, 0.977777777777778, 0.970961887477314, None, 143, 35, 16, "{'0': 1.0, '1': 0.9333333333333333, '2': 1.0}", 0.007610257000124, 0.009209496999574),
    ('wine', 4, 'kNN', 'H_distance', 'D_c', 1.0, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.007848332000321, 0.009116831000028),
    ('wine', 4, 'RF', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 143, 35, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.248821663999934, 0.041368128999693),
    ('wine', 4, 'RF', 'H_local', 'L_b', 1.0, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.284426816999712, 0.055492594000043),
    ('wine', 4, 'RF', 'H_distance', 'D_a', 0.5, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.395348710000235, 0.051229382000201),
    ('wine', 4, 'XGB', 'X', 'X', 0.0, 1.0, 1.0, 1.0, None, 143, 35, 13, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.667629503000171, 0.009336759999769),
    ('wine', 4, 'XGB', 'H_local', 'L_b', 1.0, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.095366273000309, 0.008863216000009),
    ('wine', 4, 'XGB', 'H_distance', 'D_d', 0.5, 1.0, 1.0, 1.0, None, 143, 35, 16, "{'0': 1.0, '1': 1.0, '2': 1.0}", 0.861942549000105, 0.013144969000223),
    ('heart-statlog', 0, 'SVM', 'X', 'X', 0.0, 0.851851851851852, 0.845833333333333, 0.848527349228612, 0.947222222222222, 216, 54, 13, "{'absent': 0.9, 'present': 0.7916666666666666}", 0.00623989099995, 0.008691940000062),
    ('heart-statlog', 0, 'SVM', 'H_local', 'L_d', 0.5, 0.851851851851852, 0.845833333333333, 0.848527349228612, 0.951388888888889, 216, 54, 15, "{'absent': 0.9, 'present': 0.7916666666666666}", 0.008737064999877, 0.007850837000206),
    ('heart-statlog', 0, 'SVM', 'H_distance', 'D_a', 0.5, 0.851851851851852, 0.845833333333333, 0.848527349228612, 0.952777777777778, 216, 54, 15, "{'absent': 0.9, 'present': 0.7916666666666666}", 0.008135128000049, 0.009216885000114),
    ('heart-statlog', 0, 'kNN', 'X', 'X', 0.0, 0.851851851851852, 0.854166666666667, 0.851034482758621, 0.91875, 216, 54, 13, "{'absent': 0.8333333333333334, 'present': 0.875}", 0.007533563999914, 0.035575391999828),
    ('heart-statlog', 0, 'kNN', 'H_local', 'L_c', 1.0, 0.851851851851852, 0.854166666666667, 0.851034482758621, 0.911111111111111, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.875}", 0.005818998999985, 0.036523025999941),
    ('heart-statlog', 0, 'kNN', 'H_distance', 'D_d', 0.5, 0.851851851851852, 0.854166666666667, 0.851034482758621, 0.91875, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.875}", 0.006455424000251, 0.035730113000227),
    ('heart-statlog', 0, 'RF', 'X', 'X', 0.0, 0.777777777777778, 0.775, 0.775, 0.902083333333334, 216, 54, 13, "{'absent': 0.8, 'present': 0.75}", 0.254730536999887, 0.077638675999879),
    ('heart-statlog', 0, 'RF', 'H_local', 'L_c', 1.0, 0.87037037037037, 0.870833333333333, 0.869249394673124, 0.934027777777778, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.875}", 0.251309383000262, 0.077954511000371),
    ('heart-statlog', 0, 'RF', 'H_distance', 'D_a', 0.5, 0.796296296296296, 0.791666666666667, 0.792814788978026, 0.921527777777778, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.75}", 0.269651982999676, 0.076915503000237),
    ('heart-statlog', 0, 'XGB', 'X', 'X', 0.0, 0.796296296296296, 0.791666666666667, 0.792814788978026, 0.875, 216, 54, 13, "{'absent': 0.8333333333333334, 'present': 0.75}", 0.034497622999879, 0.010822732999713),
    ('heart-statlog', 0, 'XGB', 'H_local', 'L_c', 1.0, 0.833333333333333, 0.833333333333333, 0.831892078865444, 0.894444444444444, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.8333333333333334}", 0.039327034000053, 0.011224891999973),
    ('heart-statlog', 0, 'XGB', 'H_distance', 'D_a', 0.5, 0.814814814814815, 0.8125, 0.8125, 0.886111111111111, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.7916666666666666}", 0.037456339000073, 0.010446103000049),
    ('heart-statlog', 1, 'SVM', 'X', 'X', 0.0, 0.87037037037037, 0.866666666666667, 0.868154865713289, 0.9125, 216, 54, 13, "{'absent': 0.9, 'present': 0.8333333333333334}", 0.007015530999979, 0.009130501000072),
    ('heart-statlog', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.888888888888889, 0.883333333333333, 0.886395511921459, 0.911111111111111, 216, 54, 15, "{'absent': 0.9333333333333333, 'present': 0.8333333333333334}", 0.0096853189998, 0.010116211999957),
    ('heart-statlog', 1, 'SVM', 'H_distance', 'D_a', 0.5, 0.87037037037037, 0.866666666666667, 0.868154865713289, 0.913888888888889, 216, 54, 15, "{'absent': 0.9, 'present': 0.8333333333333334}", 0.007810972000243, 0.009191329000259),
    ('heart-statlog', 1, 'kNN', 'X', 'X', 0.0, 0.814814814814815, 0.808333333333333, 0.810659186535764, 0.902083333333333, 216, 54, 13, "{'absent': 0.8666666666666667, 'present': 0.75}", 0.007323051000185, 0.035585983000146),
    ('heart-statlog', 1, 'kNN', 'H_local', 'L_c', 1.0, 0.814814814814815, 0.808333333333333, 0.810659186535764, 0.875694444444444, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.75}", 0.005777753000075, 0.035636276000332),
    ('heart-statlog', 1, 'kNN', 'H_distance', 'D_c', 1.0, 0.833333333333333, 0.829166666666667, 0.830484827345657, 0.886805555555556, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.7916666666666666}", 0.006063147000077, 0.035821296999984),
    ('heart-statlog', 1, 'RF', 'X', 'X', 0.0, 0.907407407407408, 0.9, 0.904761904761905, 0.902083333333333, 216, 54, 13, "{'absent': 0.9666666666666667, 'present': 0.8333333333333334}", 0.285878006000075, 0.077041093999924),
    ('heart-statlog', 1, 'RF', 'H_local', 'L_d', 0.5, 0.888888888888889, 0.883333333333333, 0.886395511921459, 0.9, 216, 54, 15, "{'absent': 0.9333333333333333, 'present': 0.8333333333333334}", 0.267096786000366, 0.077003619000152),
    ('heart-statlog', 1, 'RF', 'H_distance', 'D_d', 0.5, 0.907407407407408, 0.904166666666667, 0.905824904080921, 0.901388888888889, 216, 54, 15, "{'absent': 0.9333333333333333, 'present': 0.875}", 0.264074641000207, 0.077444879000268),
    ('heart-statlog', 1, 'XGB', 'X', 'X', 0.0, 0.888888888888889, 0.8875, 0.8875, 0.844444444444444, 216, 54, 13, "{'absent': 0.9, 'present': 0.875}", 0.039075455999864, 0.012211027000376),
    ('heart-statlog', 1, 'XGB', 'H_local', 'L_a', 0.5, 0.833333333333333, 0.825, 0.828571428571428, 0.844444444444444, 216, 54, 15, "{'absent': 0.9, 'present': 0.75}", 0.038181050000276, 0.01048025),
    ('heart-statlog', 1, 'XGB', 'H_distance', 'D_b', 1.0, 0.851851851851852, 0.845833333333333, 0.848527349228612, 0.866666666666667, 216, 54, 15, "{'absent': 0.9, 'present': 0.7916666666666666}", 0.040890906000186, 0.012732999000036),
    ('heart-statlog', 2, 'SVM', 'X', 'X', 0.0, 0.777777777777778, 0.775, 0.775, 0.844444444444444, 216, 54, 13, "{'absent': 0.8, 'present': 0.75}", 0.006164713000089, 0.008017165999718),
    ('heart-statlog', 2, 'SVM', 'H_local', 'L_d', 0.5, 0.777777777777778, 0.775, 0.775, 0.843055555555556, 216, 54, 15, "{'absent': 0.8, 'present': 0.75}", 0.008376128999771, 0.00944934600011),
    ('heart-statlog', 2, 'SVM', 'H_distance', 'D_d', 0.5, 0.777777777777778, 0.775, 0.775, 0.841666666666667, 216, 54, 15, "{'absent': 0.8, 'present': 0.75}", 0.006472257000041, 0.007904340000095),
    ('heart-statlog', 2, 'kNN', 'X', 'X', 0.0, 0.796296296296296, 0.783333333333333, 0.787477638640429, 0.818055555555556, 216, 54, 13, "{'absent': 0.9, 'present': 0.6666666666666666}", 0.005931417999818, 0.0361385719998),
    ('heart-statlog', 2, 'kNN', 'H_local', 'L_c', 1.0, 0.777777777777778, 0.766666666666667, 0.769886363636364, 0.813888888888889, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.6666666666666666}", 0.005668200999935, 0.035419199999978),
    ('heart-statlog', 2, 'kNN', 'H_distance', 'D_c', 1.0, 0.777777777777778, 0.766666666666667, 0.769886363636364, 0.80625, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.6666666666666666}", 0.006299616999968, 0.035464029000195),
    ('heart-statlog', 2, 'RF', 'X', 'X', 0.0, 0.666666666666667, 0.666666666666667, 0.664827586206897, 0.784722222222222, 216, 54, 13, "{'absent': 0.6666666666666666, 'present': 0.6666666666666666}", 0.298754862999886, 0.080962645999989),
    ('heart-statlog', 2, 'RF', 'H_local', 'L_b', 1.0, 0.796296296296296, 0.7875, 0.79047619047619, 0.846527777777778, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.7083333333333334}", 0.322900795000351, 0.059285029999955),
    ('heart-statlog', 2, 'RF', 'H_distance', 'D_d', 0.5, 0.777777777777778, 0.775, 0.775, 0.827777777777778, 216, 54, 15, "{'absent': 0.8, 'present': 0.75}", 0.307847643999594, 0.056700150999859),
    ('heart-statlog', 2, 'XGB', 'X', 'X', 0.0, 0.703703703703704, 0.708333333333333, 0.703296703296703, 0.805555555555556, 216, 54, 13, "{'absent': 0.6666666666666666, 'present': 0.75}", 0.604428136000024, 0.017664930999672),
    ('heart-statlog', 2, 'XGB', 'H_local', 'L_d', 0.5, 0.722222222222222, 0.725, 0.721362229102167, 0.791666666666667, 216, 54, 15, "{'absent': 0.7, 'present': 0.75}", 0.079969730999892, 0.019426415999988),
    ('heart-statlog', 2, 'XGB', 'H_distance', 'D_d', 0.5, 0.703703703703704, 0.7125, 0.703703703703704, 0.804166666666667, 216, 54, 15, "{'absent': 0.6333333333333333, 'present': 0.7916666666666666}", 0.086651697999969, 0.019174009999915),
    ('heart-statlog', 3, 'SVM', 'X', 'X', 0.0, 0.722222222222222, 0.7125, 0.714285714285714, 0.848611111111111, 216, 54, 13, "{'absent': 0.8, 'present': 0.625}", 0.006018882999797, 0.008162842999809),
    ('heart-statlog', 3, 'SVM', 'H_local', 'L_a', 0.5, 0.722222222222222, 0.7125, 0.714285714285714, 0.841666666666667, 216, 54, 15, "{'absent': 0.8, 'present': 0.625}", 0.007118387999981, 0.008549965999919),
    ('heart-statlog', 3, 'SVM', 'H_distance', 'D_c', 1.0, 0.722222222222222, 0.7125, 0.714285714285714, 0.808333333333333, 216, 54, 15, "{'absent': 0.8, 'present': 0.625}", 0.0065319119999, 0.007919966999907),
    ('heart-statlog', 3, 'kNN', 'X', 'X', 0.0, 0.740740740740741, 0.733333333333333, 0.73492286115007, 0.759722222222222, 216, 54, 13, "{'absent': 0.8, 'present': 0.6666666666666666}", 0.007819065999683, 0.037491368999781),
    ('heart-statlog', 3, 'kNN', 'H_local', 'L_a', 0.5, 0.722222222222222, 0.716666666666667, 0.717474712242762, 0.759027777777778, 216, 54, 15, "{'absent': 0.7666666666666667, 'present': 0.6666666666666666}", 0.007296418999886, 0.037870669999847),
    ('heart-statlog', 3, 'kNN', 'H_distance', 'D_a', 0.5, 0.722222222222222, 0.716666666666667, 0.717474712242762, 0.759027777777778, 216, 54, 15, "{'absent': 0.7666666666666667, 'present': 0.6666666666666666}", 0.010554578999745, 0.037707183000293),
    ('heart-statlog', 3, 'RF', 'X', 'X', 0.0, 0.759259259259259, 0.75, 0.752380952380952, 0.864583333333333, 216, 54, 13, "{'absent': 0.8333333333333334, 'present': 0.6666666666666666}", 0.259637655000006, 0.075517708000007),
    ('heart-statlog', 3, 'RF', 'H_local', 'L_c', 1.0, 0.722222222222222, 0.7125, 0.714285714285714, 0.8625, 216, 54, 15, "{'absent': 0.8, 'present': 0.625}", 0.253765770999962, 0.075706791999892),
    ('heart-statlog', 3, 'RF', 'H_distance', 'D_a', 0.5, 0.722222222222222, 0.7125, 0.714285714285714, 0.865277777777778, 216, 54, 15, "{'absent': 0.8, 'present': 0.625}", 0.269079292000242, 0.075836698999865),
    ('heart-statlog', 3, 'XGB', 'X', 'X', 0.0, 0.740740740740741, 0.720833333333333, 0.722058823529412, 0.826388888888889, 216, 54, 13, "{'absent': 0.9, 'present': 0.5416666666666666}", 0.032086631999846, 0.010386587999619),
    ('heart-statlog', 3, 'XGB', 'H_local', 'L_c', 1.0, 0.740740740740741, 0.729166666666667, 0.731534090909091, 0.827777777777778, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.625}", 0.062565043000177, 0.010236939000151),
    ('heart-statlog', 3, 'XGB', 'H_distance', 'D_a', 0.5, 0.722222222222222, 0.7125, 0.714285714285714, 0.833333333333333, 216, 54, 15, "{'absent': 0.8, 'present': 0.625}", 0.037793624999722, 0.009647567000229),
    ('heart-statlog', 4, 'SVM', 'X', 'X', 0.0, 0.833333333333333, 0.833333333333333, 0.831892078865444, 0.919444444444444, 216, 54, 13, "{'absent': 0.8333333333333334, 'present': 0.8333333333333334}", 0.006324410999696, 0.008169596000243),
    ('heart-statlog', 4, 'SVM', 'H_local', 'L_c', 1.0, 0.833333333333333, 0.833333333333333, 0.831892078865444, 0.916666666666667, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.8333333333333334}", 0.009041588999935, 0.010728354000094),
    ('heart-statlog', 4, 'SVM', 'H_distance', 'D_a', 0.5, 0.833333333333333, 0.833333333333333, 0.831892078865444, 0.919444444444444, 216, 54, 15, "{'absent': 0.8333333333333334, 'present': 0.8333333333333334}", 0.008614314000169, 0.009957253999801),
    ('heart-statlog', 4, 'kNN', 'X', 'X', 0.0, 0.759259259259259, 0.758333333333333, 0.757177447250086, 0.86875, 216, 54, 13, "{'absent': 0.7666666666666667, 'present': 0.75}", 0.007334553999954, 0.036127318000126),
    ('heart-statlog', 4, 'kNN', 'H_local', 'L_b', 1.0, 0.777777777777778, 0.775, 0.775, 0.885416666666667, 216, 54, 15, "{'absent': 0.8, 'present': 0.75}", 0.006769095999971, 0.036169157999666),
    ('heart-statlog', 4, 'kNN', 'H_distance', 'D_b', 1.0, 0.759259259259259, 0.758333333333333, 0.757177447250086, 0.899305555555556, 216, 54, 15, "{'absent': 0.7666666666666667, 'present': 0.75}", 0.00694231899979, 0.035610740000266),
    ('heart-statlog', 4, 'RF', 'X', 'X', 0.0, 0.907407407407408, 0.9, 0.904761904761905, 0.927083333333333, 216, 54, 13, "{'absent': 0.9666666666666667, 'present': 0.8333333333333334}", 0.255149069000254, 0.077312693000294),
    ('heart-statlog', 4, 'RF', 'H_local', 'L_a', 0.5, 0.814814814814815, 0.808333333333333, 0.810659186535764, 0.911805555555556, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.75}", 0.272725635999905, 0.078091531999689),
    ('heart-statlog', 4, 'RF', 'H_distance', 'D_c', 1.0, 0.851851851851852, 0.85, 0.85, 0.923611111111111, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.8333333333333334}", 0.27569352799992, 0.080331656999988),
    ('heart-statlog', 4, 'XGB', 'X', 'X', 0.0, 0.87037037037037, 0.8625, 0.866666666666667, 0.940277777777778, 216, 54, 13, "{'absent': 0.9333333333333333, 'present': 0.7916666666666666}", 0.044504002999929, 0.012245765999978),
    ('heart-statlog', 4, 'XGB', 'H_local', 'L_b', 1.0, 0.87037037037037, 0.870833333333333, 0.869249394673124, 0.930555555555556, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.875}", 0.073513743000149, 0.014525132000017),
    ('heart-statlog', 4, 'XGB', 'H_distance', 'D_b', 1.0, 0.851851851851852, 0.85, 0.85, 0.934722222222222, 216, 54, 15, "{'absent': 0.8666666666666667, 'present': 0.8333333333333334}", 0.044142145000023, 0.011479407000024),
    ('breast', 0, 'SVM', 'X', 'X', 0.0, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.999344906649198, 455, 114, 30, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.024284481999984, 0.015366514000107),
    ('breast', 0, 'SVM', 'H_local', 'L_d', 0.5, 0.973684210526316, 0.974287585981002, 0.972120322817315, 0.998689813298395, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.971830985915493}", 0.016436344999875, 0.019862164000187),
    ('breast', 0, 'SVM', 'H_distance', 'D_d', 0.5, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.998689813298395, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.013978171999952, 0.013956641999812),
    ('breast', 0, 'kNN', 'X', 'X', 0.0, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.998034719947592, 455, 114, 30, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.00693456099998, 0.013576984999872),
    ('breast', 0, 'kNN', 'H_local', 'L_a', 0.5, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.998526039960694, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.006372780999754, 0.013010178000059),
    ('breast', 0, 'kNN', 'H_distance', 'D_a', 0.5, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.998526039960694, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.006852400000298, 0.013057963999927),
    ('breast', 0, 'RF', 'X', 'X', 0.0, 0.964912280701754, 0.967245332459876, 0.962987012987013, 0.998362266622994, 455, 114, 30, "{'0': 0.9767441860465116, '1': 0.9577464788732394}", 0.471838041999945, 0.078823037000348),
    ('breast', 0, 'RF', 'H_local', 'L_c', 1.0, 0.991228070175439, 0.992957746478873, 0.990706774272438, 0.999344906649198, 455, 114, 32, "{'0': 1.0, '1': 0.9859154929577465}", 0.473820125999737, 0.069400712000061),
    ('breast', 0, 'RF', 'H_distance', 'D_a', 0.5, 0.991228070175439, 0.992957746478873, 0.990706774272438, 1.0, 455, 114, 32, "{'0': 1.0, '1': 0.9859154929577465}", 0.465052345000004, 0.069521827000244),
    ('breast', 0, 'XGB', 'X', 'X', 0.0, 0.973684210526316, 0.974287585981002, 0.972120322817315, 0.998689813298395, 455, 114, 30, "{'0': 0.9767441860465116, '1': 0.971830985915493}", 0.084140402999765, 0.011229342999741),
    ('breast', 0, 'XGB', 'H_local', 'L_d', 0.5, 0.973684210526316, 0.974287585981002, 0.972120322817315, 0.999344906649198, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.971830985915493}", 0.084601327999735, 0.011253722999754),
    ('breast', 0, 'XGB', 'H_distance', 'D_d', 0.5, 0.982456140350877, 0.981329839502129, 0.981329839502129, 0.999672453324599, 455, 114, 32, "{'0': 0.9767441860465116, '1': 0.9859154929577465}", 0.090448504000051, 0.01014106599996),
    ('breast', 1, 'SVM', 'X', 'X', 0.0, 0.93859649122807, 0.927775958074026, 0.933693394266722, 0.993776613167376, 455, 114, 30, "{'0': 0.8837209302325582, '1': 0.971830985915493}", 0.011630584999693, 0.013080014999559),
    ('breast', 1, 'SVM', 'H_local', 'L_d', 0.5, 0.956140350877193, 0.946446118571896, 0.952638138761944, 0.993776613167376, 455, 114, 32, "{'0': 0.9069767441860465, '1': 0.9859154929577465}", 0.011520425000072, 0.012083657999938),
    ('breast', 1, 'SVM', 'H_distance', 'D_a', 0.5, 0.93859649122807, 0.927775958074026, 0.933693394266722, 0.991811333114969, 455, 114, 32, "{'0': 0.8837209302325582, '1': 0.971830985915493}", 0.011087274999682, 0.011983320000127),
    ('breast', 1, 'kNN', 'X', 'X', 0.0, 0.956140350877193, 0.941860465116279, 0.952128999748047, 0.974287585981002, 455, 114, 30, "{'0': 0.8837209302325582, '1': 1.0}", 0.006785828999909, 0.013071345000299),
    ('breast', 1, 'kNN', 'H_local', 'L_a', 0.5, 0.973684210526316, 0.965116279069767, 0.971582883257167, 0.975270226007206, 455, 114, 32, "{'0': 0.9302325581395349, '1': 1.0}", 0.006009650000124, 0.009533408999687),
    ('breast', 1, 'kNN', 'H_distance', 'D_a', 0.5, 0.973684210526316, 0.965116279069767, 0.971582883257167, 0.975270226007206, 455, 114, 32, "{'0': 0.9302325581395349, '1': 1.0}", 0.005961019000097, 0.009529592000035),
    ('breast', 1, 'RF', 'X', 'X', 0.0, 0.93859649122807, 0.923190304618408, 0.932980599647266, 0.978545692761218, 455, 114, 30, "{'0': 0.8604651162790697, '1': 0.9859154929577465}", 0.318131858000015, 0.080377740000131),
    ('breast', 1, 'RF', 'H_local', 'L_b', 1.0, 0.956140350877193, 0.946446118571896, 0.952638138761944, 0.992630199803472, 455, 114, 32, "{'0': 0.9069767441860465, '1': 0.9859154929577465}", 0.327547807999963, 0.077528918000098),
    ('breast', 1, 'RF', 'H_distance', 'D_d', 0.5, 0.964912280701754, 0.953488372093023, 0.961911125960575, 0.990992466426466, 455, 114, 32, "{'0': 0.9069767441860465, '1': 1.0}", 0.312154009000096, 0.078874136000195),
    ('breast', 1, 'XGB', 'X', 'X', 0.0, 0.947368421052632, 0.934818211595152, 0.942866688940862, 0.989190959711759, 455, 114, 30, "{'0': 0.8837209302325582, '1': 0.9859154929577465}", 0.092707198000426, 0.010951495999961),
    ('breast', 1, 'XGB', 'H_local', 'L_c', 1.0, 0.964912280701754, 0.958074025548641, 0.962301587301587, 0.993776613167376, 455, 114, 32, "{'0': 0.9302325581395349, '1': 0.9859154929577465}", 0.087747401999877, 0.011281580999821),
    ('breast', 1, 'XGB', 'H_distance', 'D_c', 1.0, 0.956140350877193, 0.946446118571896, 0.952638138761944, 0.993449066491975, 455, 114, 32, "{'0': 0.9069767441860465, '1': 0.9859154929577465}", 0.081704743000046, 0.009960629000034),
    ('breast', 2, 'SVM', 'X', 'X', 0.0, 0.973684210526316, 0.964285714285714, 0.971277399848828, 0.982473544973545, 455, 114, 30, "{'0': 0.9285714285714286, '1': 1.0}", 0.024341296999864, 0.014501423000183),
    ('breast', 2, 'SVM', 'H_local', 'L_d', 0.5, 0.964912280701754, 0.95734126984127, 0.961911125960575, 0.979828042328042, 455, 114, 32, "{'0': 0.9285714285714286, '1': 0.9861111111111112}", 0.012374980000004, 0.011923410000236),
    ('breast', 2, 'SVM', 'H_distance', 'D_d', 0.5, 0.964912280701754, 0.95734126984127, 0.961911125960575, 0.98015873015873, 455, 114, 32, "{'0': 0.9285714285714286, '1': 0.9861111111111112}", 0.015610766999998, 0.008598318000168),
    ('breast', 2, 'kNN', 'X', 'X', 0.0, 0.929824561403509, 0.919642857142857, 0.923822251921149, 0.961640211640212, 455, 114, 30, "{'0': 0.8809523809523809, '1': 0.9583333333333334}", 0.00709340100002, 0.009795123999993),
    ('breast', 2, 'kNN', 'H_local', 'L_a', 0.5, 0.921052631578947, 0.912698412698413, 0.9147486497715, 0.96031746031746, 455, 114, 32, "{'0': 0.8809523809523809, '1': 0.9444444444444444}", 0.005523007000192, 0.012463557000046),
    ('breast', 2, 'kNN', 'H_distance', 'D_d', 0.5, 0.929824561403509, 0.919642857142857, 0.923822251921149, 0.961640211640212, 455, 114, 32, "{'0': 0.8809523809523809, '1': 0.9583333333333334}", 0.00581315799991, 0.009115859999838),
    ('breast', 2, 'RF', 'X', 'X', 0.0, 0.956140350877193, 0.945436507936508, 0.952128999748047, 0.979001322751323, 455, 114, 30, "{'0': 0.9047619047619048, '1': 0.9861111111111112}", 0.316240541000298, 0.077080643000045),
    ('breast', 2, 'RF', 'H_local', 'L_a', 0.5, 0.956140350877193, 0.945436507936508, 0.952128999748047, 0.989087301587302, 455, 114, 32, "{'0': 0.9047619047619048, '1': 0.9861111111111112}", 0.314895540999714, 0.076531134000106),
    ('breast', 2, 'RF', 'H_distance', 'D_a', 0.5, 0.956140350877193, 0.945436507936508, 0.952128999748047, 0.990079365079365, 455, 114, 32, "{'0': 0.9047619047619048, '1': 0.9861111111111112}", 0.293109631999869, 0.077489216000231),
    ('breast', 2, 'XGB', 'X', 'X', 0.0, 0.973684210526316, 0.964285714285714, 0.971277399848828, 0.985119047619048, 455, 114, 30, "{'0': 0.9285714285714286, '1': 1.0}", 0.075749578999876, 0.010569430000032),
    ('breast', 2, 'XGB', 'H_local', 'L_a', 0.5, 0.947368421052632, 0.933531746031746, 0.94222972972973, 0.979497354497354, 455, 114, 32, "{'0': 0.8809523809523809, '1': 0.9861111111111112}", 0.072206557999834, 0.01008143099989),
    ('breast', 2, 'XGB', 'H_distance', 'D_a', 0.5, 0.947368421052632, 0.933531746031746, 0.94222972972973, 0.977513227513228, 455, 114, 32, "{'0': 0.8809523809523809, '1': 0.9861111111111112}", 0.098309796000194, 0.010261317000186),
    ('breast', 3, 'SVM', 'X', 'X', 0.0, 0.991228070175439, 0.993055555555556, 0.99062114356232, 0.999669312169312, 455, 114, 30, "{'0': 1.0, '1': 0.9861111111111112}", 0.011584944000333, 0.013073691000045),
    ('breast', 3, 'SVM', 'H_local', 'L_d', 0.5, 0.982456140350877, 0.986111111111111, 0.981329839502129, 0.999669312169312, 455, 114, 32, "{'0': 1.0, '1': 0.9722222222222222}", 0.011416284000006, 0.011916123999981),
    ('breast', 3, 'SVM', 'H_distance', 'D_d', 0.5, 0.982456140350877, 0.986111111111111, 0.981329839502129, 0.999669312169312, 455, 114, 32, "{'0': 1.0, '1': 0.9722222222222222}", 0.01258662400005, 0.014590332999887),
    ('breast', 3, 'kNN', 'X', 'X', 0.0, 0.982456140350877, 0.986111111111111, 0.981329839502129, 0.999007936507936, 455, 114, 30, "{'0': 1.0, '1': 0.9722222222222222}", 0.006937512999684, 0.009852873999989),
    ('breast', 3, 'kNN', 'H_local', 'L_b', 1.0, 0.964912280701754, 0.967261904761905, 0.962659679004258, 0.997685185185185, 455, 114, 32, "{'0': 0.9761904761904762, '1': 0.9583333333333334}", 0.005587753000327, 0.009296843999891),
    ('breast', 3, 'kNN', 'H_distance', 'D_c', 1.0, 0.991228070175439, 0.993055555555556, 0.99062114356232, 0.999669312169312, 455, 114, 32, "{'0': 1.0, '1': 0.9861111111111112}", 0.005759621999914, 0.009519248999822),
    ('breast', 3, 'RF', 'X', 'X', 0.0, 0.947368421052632, 0.958333333333333, 0.944927536231884, 0.994543650793651, 455, 114, 30, "{'0': 1.0, '1': 0.9166666666666666}", 0.31054519700001, 0.077039934999902),
    ('breast', 3, 'RF', 'H_local', 'L_c', 1.0, 0.973684210526316, 0.979166666666667, 0.972120322817315, 0.999007936507936, 455, 114, 32, "{'0': 1.0, '1': 0.9583333333333334}", 0.298752807000255, 0.076738178000141),
    ('breast', 3, 'RF', 'H_distance', 'D_c', 1.0, 0.973684210526316, 0.979166666666667, 0.972120322817315, 0.999338624338624, 455, 114, 32, "{'0': 1.0, '1': 0.9583333333333334}", 0.30101705800007, 0.077730086999964),
    ('breast', 3, 'XGB', 'X', 'X', 0.0, 0.956140350877193, 0.965277777777778, 0.953924500848759, 0.998015873015873, 455, 114, 30, "{'0': 1.0, '1': 0.9305555555555556}", 0.080436836999979, 0.010290618999988),
    ('breast', 3, 'XGB', 'H_local', 'L_c', 1.0, 0.982456140350877, 0.986111111111111, 0.981329839502129, 0.999669312169312, 455, 114, 32, "{'0': 1.0, '1': 0.9722222222222222}", 0.081965715000024, 0.011808015000042),
    ('breast', 3, 'XGB', 'H_distance', 'D_a', 0.5, 0.982456140350877, 0.986111111111111, 0.981329839502129, 0.999338624338624, 455, 114, 32, "{'0': 1.0, '1': 0.9722222222222222}", 0.080150091000178, 0.009834499000135),
    ('breast', 4, 'SVM', 'X', 'X', 0.0, 0.991150442477876, 0.988095238095238, 0.990479400117954, 0.99832327297116, 456, 113, 30, "{'0': 0.9761904761904762, '1': 1.0}", 0.011911131000033, 0.013055912000254),
    ('breast', 4, 'SVM', 'H_local', 'L_b', 1.0, 0.991150442477876, 0.988095238095238, 0.990479400117954, 0.999664654594232, 456, 113, 32, "{'0': 0.9761904761904762, '1': 1.0}", 0.012841273000049, 0.012061299999914),
    ('breast', 4, 'SVM', 'H_distance', 'D_d', 0.5, 0.991150442477876, 0.988095238095238, 0.990479400117954, 0.998658618376928, 456, 113, 32, "{'0': 0.9761904761904762, '1': 1.0}", 0.011954594000144, 0.011933969999973),
    ('breast', 4, 'kNN', 'X', 'X', 0.0, 0.964601769911504, 0.957243460764588, 0.961720867208672, 0.997149564050972, 456, 113, 30, "{'0': 0.9285714285714286, '1': 0.9859154929577465}", 0.008273006000309, 0.009590849999768),
    ('breast', 4, 'kNN', 'H_local', 'L_b', 1.0, 0.982300884955752, 0.976190476190476, 0.980860433604336, 0.998658618376928, 456, 113, 32, "{'0': 0.9523809523809523, '1': 1.0}", 0.006169198999942, 0.009851903999788),
    ('breast', 4, 'kNN', 'H_distance', 'D_a', 0.5, 0.982300884955752, 0.976190476190476, 0.980860433604336, 0.998658618376928, 456, 113, 32, "{'0': 0.9523809523809523, '1': 1.0}", 0.006524779999836, 0.009516343000087),
    ('breast', 4, 'RF', 'X', 'X', 0.0, 0.973451327433628, 0.969148222669349, 0.971438200353863, 0.992454728370221, 456, 113, 30, "{'0': 0.9523809523809523, '1': 0.9859154929577465}", 0.300705978999758, 0.07727372699992),
    ('breast', 4, 'RF', 'H_local', 'L_b', 1.0, 0.982300884955752, 0.976190476190476, 0.980860433604336, 0.995808182427901, 456, 113, 32, "{'0': 0.9523809523809523, '1': 1.0}", 0.2923423860002, 0.075861173999783),
    ('breast', 4, 'RF', 'H_distance', 'D_c', 1.0, 0.982300884955752, 0.976190476190476, 0.980860433604336, 0.991281019450034, 456, 113, 32, "{'0': 0.9523809523809523, '1': 1.0}", 0.312907064000228, 0.076368145999822),
    ('breast', 4, 'XGB', 'X', 'X', 0.0, 0.964601769911504, 0.957243460764588, 0.961720867208672, 0.994634473507713, 456, 113, 30, "{'0': 0.9285714285714286, '1': 0.9859154929577465}", 0.087435077999999, 0.010042557000361),
    ('breast', 4, 'XGB', 'H_local', 'L_b', 1.0, 0.991150442477876, 0.988095238095238, 0.990479400117954, 0.996981891348088, 456, 113, 32, "{'0': 0.9761904761904762, '1': 1.0}", 0.079173617999913, 0.00982121900006),
    ('breast', 4, 'XGB', 'H_distance', 'D_c', 1.0, 0.982300884955752, 0.981052984574111, 0.981052984574111, 0.99195171026157, 456, 113, 32, "{'0': 0.9761904761904762, '1': 0.9859154929577465}", 0.093823207999776, 0.010984990999987),
    ('vehicle', 0, 'SVM', 'X', 'X', 0.0, 0.747058823529412, 0.749973572938689, 0.741536788885675, None, 676, 170, 18, "{'bus': 0.9534883720930233, 'opel': 0.4418604651162791, 'saab': 0.7045454545454546, 'van': 0.9}", 0.023412773000018, 0.011258517999977),
    ('vehicle', 0, 'SVM', 'H_local', 'L_a', 0.5, 0.752941176470588, 0.754082980972516, 0.74972099149468, None, 676, 170, 22, "{'bus': 0.9534883720930233, 'opel': 0.46511627906976744, 'saab': 0.7727272727272727, 'van': 0.825}", 0.023325981999733, 0.011177339999904),
    ('vehicle', 0, 'SVM', 'H_distance', 'D_a', 0.5, 0.752941176470588, 0.754082980972516, 0.74972099149468, None, 676, 170, 22, "{'bus': 0.9534883720930233, 'opel': 0.46511627906976744, 'saab': 0.7727272727272727, 'van': 0.825}", 0.021952753999812, 0.010587039999791),
    ('vehicle', 0, 'kNN', 'X', 'X', 0.0, 0.658823529411765, 0.661945031712474, 0.655442241838853, None, 676, 170, 18, "{'bus': 0.9302325581395349, 'opel': 0.37209302325581395, 'saab': 0.5454545454545454, 'van': 0.8}", 0.007441192999977, 0.010608059000333),
    ('vehicle', 0, 'kNN', 'H_local', 'L_d', 0.5, 0.676470588235294, 0.680126849894292, 0.670732031807301, None, 676, 170, 22, "{'bus': 0.9302325581395349, 'opel': 0.37209302325581395, 'saab': 0.5681818181818182, 'van': 0.85}", 0.006046132999927, 0.006875532999857),
    ('vehicle', 0, 'kNN', 'H_distance', 'D_c', 1.0, 0.694117647058824, 0.698572938689218, 0.68850986411962, None, 676, 170, 22, "{'bus': 0.9534883720930233, 'opel': 0.3953488372093023, 'saab': 0.5454545454545454, 'van': 0.9}", 0.0058144730001, 0.007211964999897),
    ('vehicle', 0, 'RF', 'X', 'X', 0.0, 0.729411764705882, 0.734368393234672, 0.722465874874696, None, 676, 170, 18, "{'bus': 0.9302325581395349, 'opel': 0.4186046511627907, 'saab': 0.6136363636363636, 'van': 0.975}", 0.35927572699984, 0.055140192000181),
    ('vehicle', 0, 'RF', 'H_local', 'L_c', 1.0, 0.752941176470588, 0.756355708245243, 0.748900151123382, None, 676, 170, 22, "{'bus': 0.9534883720930233, 'opel': 0.46511627906976744, 'saab': 0.6818181818181818, 'van': 0.925}", 0.360214184000142, 0.053738150999834),
    ('vehicle', 0, 'RF', 'H_distance', 'D_a', 0.5, 0.735294117647059, 0.737869978858351, 0.735232686192262, None, 676, 170, 22, "{'bus': 0.9534883720930233, 'opel': 0.5116279069767442, 'saab': 0.6363636363636364, 'van': 0.85}", 0.338986140000088, 0.051536049999868),
    ('vehicle', 0, 'XGB', 'X', 'X', 0.0, 0.752941176470588, 0.756619978858351, 0.750707625707626, None, 676, 170, 18, "{'bus': 0.9302325581395349, 'opel': 0.5348837209302325, 'saab': 0.6363636363636364, 'van': 0.925}", 0.214048034999905, 0.009486416999607),
    ('vehicle', 0, 'XGB', 'H_local', 'L_d', 0.5, 0.758823529411765, 0.761693974630021, 0.758089714246081, None, 676, 170, 22, "{'bus': 0.9767441860465116, 'opel': 0.5813953488372093, 'saab': 0.6136363636363636, 'van': 0.875}", 0.333183210999778, 0.009832820000156),
    ('vehicle', 0, 'XGB', 'H_distance', 'D_a', 0.5, 0.776470588235294, 0.779135835095137, 0.776691401134876, None, 676, 170, 22, "{'bus': 0.9767441860465116, 'opel': 0.6511627906976745, 'saab': 0.6136363636363636, 'van': 0.875}", 0.293097611999656, 0.009986481999931),
    ('vehicle', 1, 'SVM', 'X', 'X', 0.0, 0.751479289940828, 0.75302652773583, 0.739469226425748, None, 677, 169, 18, "{'bus': 0.9318181818181818, 'opel': 0.4523809523809524, 'saab': 0.627906976744186, 'van': 1.0}", 0.035529158999907, 0.020409167999787),
    ('vehicle', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.727810650887574, 0.729154711567502, 0.717552717835271, None, 677, 169, 22, "{'bus': 0.9318181818181818, 'opel': 0.5714285714285714, 'saab': 0.4883720930232558, 'van': 0.925}", 0.021776011999918, 0.011491730000216),
    ('vehicle', 1, 'SVM', 'H_distance', 'D_a', 0.5, 0.727810650887574, 0.728462574247458, 0.716871729802764, None, 677, 169, 22, "{'bus': 0.9318181818181818, 'opel': 0.4523809523809524, 'saab': 0.6046511627906976, 'van': 0.925}", 0.02316057500002, 0.012478529999953),
    ('vehicle', 1, 'kNN', 'X', 'X', 0.0, 0.650887573964497, 0.650707238497936, 0.636794871794872, None, 677, 169, 18, "{'bus': 0.9545454545454546, 'opel': 0.47619047619047616, 'saab': 0.37209302325581395, 'van': 0.8}", 0.009737535000113, 0.011874079000336),
    ('vehicle', 1, 'kNN', 'H_local', 'L_c', 1.0, 0.715976331360947, 0.716958622772576, 0.703066886165478, None, 677, 169, 22, "{'bus': 0.9545454545454546, 'opel': 0.5714285714285714, 'saab': 0.4418604651162791, 'van': 0.9}", 0.008897394000087, 0.010483936000128),
    ('vehicle', 1, 'kNN', 'H_distance', 'D_a', 0.5, 0.715976331360947, 0.715948102285312, 0.706676535438671, None, 677, 169, 22, "{'bus': 0.9545454545454546, 'opel': 0.5476190476190477, 'saab': 0.5116279069767442, 'van': 0.85}", 0.006486428999778, 0.008388528999603),
    ('vehicle', 1, 'RF', 'X', 'X', 0.0, 0.739644970414201, 0.741140642303433, 0.732596819128732, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.47619047619047616, 'saab': 0.4883720930232558, 'van': 1.0}", 0.367037836000236, 0.053243657000166),
    ('vehicle', 1, 'RF', 'H_local', 'L_d', 0.5, 0.775147928994083, 0.7767039162388, 0.767340337565057, None, 677, 169, 22, "{'bus': 0.9545454545454546, 'opel': 0.5476190476190477, 'saab': 0.6046511627906976, 'van': 1.0}", 0.397621943000104, 0.050949882000168),
    ('vehicle', 1, 'RF', 'H_distance', 'D_c', 1.0, 0.763313609467456, 0.763939645625692, 0.754647764123571, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5476190476190477, 'saab': 0.5581395348837209, 'van': 0.95}", 0.395432598999832, 0.05095203000019),
    ('vehicle', 1, 'XGB', 'X', 'X', 0.0, 0.78698224852071, 0.788482834994463, 0.782145513270011, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.6190476190476191, 'saab': 0.5348837209302325, 'van': 1.0}", 0.217467125999974, 0.011310877999676),
    ('vehicle', 1, 'XGB', 'H_local', 'L_c', 1.0, 0.751479289940828, 0.753150483237693, 0.746873303372677, None, 677, 169, 22, "{'bus': 0.9545454545454546, 'opel': 0.5714285714285714, 'saab': 0.5116279069767442, 'van': 0.975}", 0.297103487000186, 0.010606960000132),
    ('vehicle', 1, 'XGB', 'H_distance', 'D_a', 0.5, 0.769230769230769, 0.769594407530454, 0.763763725322865, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5952380952380952, 'saab': 0.5581395348837209, 'van': 0.925}", 0.286546248999912, 0.01184404300011),
    ('vehicle', 2, 'SVM', 'X', 'X', 0.0, 0.72189349112426, 0.722272978959025, 0.706560932081974, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.38095238095238093, 'saab': 0.5581395348837209, 'van': 0.95}", 0.033681763000004, 0.016395180000018),
    ('vehicle', 2, 'SVM', 'H_local', 'L_a', 0.5, 0.727810650887574, 0.727789313399779, 0.715379514585812, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.40476190476190477, 'saab': 0.5813953488372093, 'van': 0.925}", 0.028880856000342, 0.013067271999716),
    ('vehicle', 2, 'SVM', 'H_distance', 'D_a', 0.5, 0.72189349112426, 0.721836932447398, 0.708439466054926, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.38095238095238093, 'saab': 0.5813953488372093, 'van': 0.925}", 0.022576559999834, 0.010914291000063),
    ('vehicle', 2, 'kNN', 'X', 'X', 0.0, 0.692307692307692, 0.691735880398671, 0.683055087507352, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.42857142857142855, 'saab': 0.4883720930232558, 'van': 0.85}", 0.01060398699974, 0.009233067000423),
    ('vehicle', 2, 'kNN', 'H_local', 'L_c', 1.0, 0.727810650887574, 0.727173311184939, 0.718125343847423, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5238095238095238, 'saab': 0.5348837209302325, 'van': 0.85}", 0.005760078999629, 0.007001331000083),
    ('vehicle', 2, 'kNN', 'H_distance', 'D_c', 1.0, 0.72189349112426, 0.721656976744186, 0.711475057658572, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5, 'saab': 0.5116279069767442, 'van': 0.875}", 0.006248747999962, 0.007186093999735),
    ('vehicle', 2, 'RF', 'X', 'X', 0.0, 0.70414201183432, 0.705544019933555, 0.691006066234851, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.42857142857142855, 'saab': 0.4186046511627907, 'van': 0.975}", 0.348840803999792, 0.051438184999824),
    ('vehicle', 2, 'RF', 'H_local', 'L_a', 0.5, 0.70414201183432, 0.704671926910299, 0.694968006676867, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.42857142857142855, 'saab': 0.46511627906976744, 'van': 0.925}", 0.361451934999877, 0.051417132999632),
    ('vehicle', 2, 'RF', 'H_distance', 'D_c', 1.0, 0.727810650887574, 0.727768549280177, 0.719543201896143, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.47619047619047616, 'saab': 0.5348837209302325, 'van': 0.9}", 0.377242431000013, 0.052137003000098),
    ('vehicle', 2, 'XGB', 'X', 'X', 0.0, 0.739644970414201, 0.74069830363435, 0.733441797128353, None, 677, 169, 18, "{'bus': 0.9772727272727273, 'opel': 0.4523809523809524, 'saab': 0.5581395348837209, 'van': 0.975}", 0.22750589799989, 0.009061228000064),
    ('vehicle', 2, 'XGB', 'H_local', 'L_d', 0.5, 0.715976331360947, 0.715704595791805, 0.714397801359412, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.47619047619047616, 'saab': 0.5116279069767442, 'van': 0.875}", 0.279776099000173, 0.008982328999991),
    ('vehicle', 2, 'XGB', 'H_distance', 'D_a', 0.5, 0.733727810650888, 0.733997785160576, 0.729029411348031, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5476190476190477, 'saab': 0.4883720930232558, 'van': 0.9}", 0.281956360000095, 0.010266374999901),
    ('vehicle', 3, 'SVM', 'X', 'X', 0.0, 0.816568047337278, 0.817691029900332, 0.812003968253968, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.6428571428571429, 'saab': 0.627906976744186, 'van': 1.0}", 0.03478141000005, 0.017366455000228),
    ('vehicle', 3, 'SVM', 'H_local', 'L_d', 0.5, 0.816568047337278, 0.817691029900332, 0.812667201712146, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.6428571428571429, 'saab': 0.627906976744186, 'van': 1.0}", 0.0281524789998, 0.011344676000135),
    ('vehicle', 3, 'SVM', 'H_distance', 'D_a', 0.5, 0.804733727810651, 0.805350221483942, 0.801278158603251, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5952380952380952, 'saab': 0.6511627906976745, 'van': 0.975}", 0.042339730000094, 0.011409347999688),
    ('vehicle', 3, 'kNN', 'X', 'X', 0.0, 0.727810650887574, 0.727582301419511, 0.724646028180207, None, 677, 169, 18, "{'bus': 0.9772727272727273, 'opel': 0.5714285714285714, 'saab': 0.5116279069767442, 'van': 0.85}", 0.008864293999977, 0.008784188999925),
    ('vehicle', 3, 'kNN', 'H_local', 'L_c', 1.0, 0.739644970414201, 0.738933353468237, 0.740194860370299, None, 677, 169, 22, "{'bus': 0.9772727272727273, 'opel': 0.5238095238095238, 'saab': 0.6046511627906976, 'van': 0.85}", 0.006403843000044, 0.006925939000212),
    ('vehicle', 3, 'kNN', 'H_distance', 'D_c', 1.0, 0.763313609467456, 0.76304049632538, 0.763508778043662, None, 677, 169, 22, "{'bus': 0.9772727272727273, 'opel': 0.5952380952380952, 'saab': 0.6046511627906976, 'van': 0.875}", 0.006540029000007, 0.00698575000024),
    ('vehicle', 3, 'RF', 'X', 'X', 0.0, 0.751479289940828, 0.751619601328904, 0.744467425942962, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.42857142857142855, 'saab': 0.627906976744186, 'van': 0.95}", 0.341805817000022, 0.050337098),
    ('vehicle', 3, 'RF', 'H_local', 'L_c', 1.0, 0.78698224852071, 0.78788130474177, 0.78646523687735, None, 677, 169, 22, "{'bus': 0.9772727272727273, 'opel': 0.6428571428571429, 'saab': 0.5813953488372093, 'van': 0.95}", 0.363550672000201, 0.050257141000202),
    ('vehicle', 3, 'RF', 'H_distance', 'D_c', 1.0, 0.781065088757396, 0.781652068861371, 0.780399960260487, None, 677, 169, 22, "{'bus': 0.9772727272727273, 'opel': 0.5714285714285714, 'saab': 0.627906976744186, 'van': 0.95}", 0.343023205999998, 0.050485310000113),
    ('vehicle', 3, 'XGB', 'X', 'X', 0.0, 0.745562130177515, 0.745189645625692, 0.747584126488792, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.5476190476190477, 'saab': 0.5581395348837209, 'van': 0.875}", 0.201628217000234, 0.008891974000107),
    ('vehicle', 3, 'XGB', 'H_local', 'L_d', 0.5, 0.804733727810651, 0.805052602436323, 0.807442557442558, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.6190476190476191, 'saab': 0.6511627906976745, 'van': 0.95}", 0.287905231999957, 0.00864766299992),
    ('vehicle', 3, 'XGB', 'H_distance', 'D_b', 1.0, 0.775147928994083, 0.775429125138428, 0.773931517565069, None, 677, 169, 22, "{'bus': 1.0, 'opel': 0.5238095238095238, 'saab': 0.627906976744186, 'van': 0.95}", 0.315542199999982, 0.009042601000146),
    ('vehicle', 4, 'SVM', 'X', 'X', 0.0, 0.733727810650888, 0.740618393234672, 0.725805529501634, None, 677, 169, 18, "{'bus': 0.9767441860465116, 'opel': 0.37209302325581395, 'saab': 0.6136363636363636, 'van': 1.0}", 0.034270861000095, 0.019134702999963),
    ('vehicle', 4, 'SVM', 'H_local', 'L_a', 0.5, 0.733727810650888, 0.740354122621564, 0.727066887361005, None, 677, 169, 22, "{'bus': 0.9534883720930233, 'opel': 0.3488372093023256, 'saab': 0.6590909090909091, 'van': 1.0}", 0.027348306000022, 0.012440409999726),
    ('vehicle', 4, 'SVM', 'H_distance', 'D_a', 0.5, 0.733727810650888, 0.740354122621564, 0.728288925472024, None, 677, 169, 22, "{'bus': 0.9534883720930233, 'opel': 0.3488372093023256, 'saab': 0.6590909090909091, 'van': 1.0}", 0.022621479999998, 0.01264984699992),
    ('vehicle', 4, 'kNN', 'X', 'X', 0.0, 0.739644970414201, 0.745239740879276, 0.736405376662025, None, 677, 169, 18, "{'bus': 1.0, 'opel': 0.4186046511627907, 'saab': 0.6136363636363636, 'van': 0.9487179487179487}", 0.007607116999679, 0.007143323000037),
    ('vehicle', 4, 'kNN', 'H_local', 'L_d', 0.5, 0.72189349112426, 0.727797880414159, 0.719578146348632, None, 677, 169, 22, "{'bus': 0.9534883720930233, 'opel': 0.3953488372093023, 'saab': 0.6136363636363636, 'van': 0.9487179487179487}", 0.006143271000383, 0.007801783000104),
    ('vehicle', 4, 'kNN', 'H_distance', 'D_c', 1.0, 0.739644970414201, 0.745107605572722, 0.741836942621731, None, 677, 169, 22, "{'bus': 0.9534883720930233, 'opel': 0.4418604651162791, 'saab': 0.6363636363636364, 'van': 0.9487179487179487}", 0.006450373999996, 0.006876777999878),
    ('vehicle', 4, 'RF', 'X', 'X', 0.0, 0.757396449704142, 0.762549466037838, 0.76021082431933, None, 677, 169, 18, "{'bus': 0.9767441860465116, 'opel': 0.4883720930232558, 'saab': 0.6363636363636364, 'van': 0.9487179487179487}", 0.343189278000409, 0.051191343000028),
    ('vehicle', 4, 'RF', 'H_local', 'L_d', 0.5, 0.781065088757396, 0.786005176993549, 0.780451846927464, None, 677, 169, 22, "{'bus': 0.9767441860465116, 'opel': 0.4883720930232558, 'saab': 0.7045454545454546, 'van': 0.9743589743589743}", 0.360696590000316, 0.050771550999798),
    ('vehicle', 4, 'RF', 'H_distance', 'D_b', 1.0, 0.769230769230769, 0.774973572938689, 0.764125509358673, None, 677, 169, 22, "{'bus': 0.9767441860465116, 'opel': 0.4186046511627907, 'saab': 0.7045454545454546, 'van': 1.0}", 0.379321182999774, 0.040439761000016),
    ('vehicle', 4, 'XGB', 'X', 'X', 0.0, 0.727810650887574, 0.734008239822193, 0.732200396261564, None, 677, 169, 18, "{'bus': 0.9767441860465116, 'opel': 0.46511627906976744, 'saab': 0.5454545454545454, 'van': 0.9487179487179487}", 0.214055534000181, 0.009095837000132),
    ('vehicle', 4, 'XGB', 'H_local', 'L_d', 0.5, 0.727810650887574, 0.73387610451564, 0.728936455020902, None, 677, 169, 22, "{'bus': 0.9767441860465116, 'opel': 0.4418604651162791, 'saab': 0.5681818181818182, 'van': 0.9487179487179487}", 0.296169067999926, 0.009132960999978),
    ('vehicle', 4, 'XGB', 'H_distance', 'D_b', 1.0, 0.751479289940828, 0.757067544858243, 0.747207947554321, None, 677, 169, 22, "{'bus': 0.9767441860465116, 'opel': 0.3953488372093023, 'saab': 0.6818181818181818, 'van': 0.9743589743589743}", 0.321658547999959, 0.013169129999824),
    ('segment', 0, 'SVM', 'X', 'X', 0.0, 0.935064935064935, 0.935064935064935, 0.934251361269956, None, 1848, 462, 18, "{'brickface': 0.9696969696969697, 'cement': 0.8636363636363636, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.7272727272727273}", 0.064513077000356, 0.045068614999764),
    ('segment', 0, 'SVM', 'H_local', 'L_a', 0.5, 0.963203463203463, 0.963203463203463, 0.963153806034656, None, 1848, 462, 25, "{'brickface': 0.9696969696969697, 'cement': 0.9090909090909091, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.039291175000017, 0.019872028000009),
    ('segment', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.963203463203463, 0.963203463203463, 0.963271889047785, None, 1848, 462, 25, "{'brickface': 0.9696969696969697, 'cement': 0.9090909090909091, 'foliage': 0.9848484848484849, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8939393939393939}", 0.048709912000049, 0.01992737799992),
    ('segment', 0, 'kNN', 'X', 'X', 0.0, 0.963203463203463, 0.963203463203463, 0.963379901111036, None, 1848, 462, 18, "{'brickface': 0.9848484848484849, 'cement': 0.9242424242424242, 'foliage': 0.9393939393939394, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9090909090909091}", 0.006676894000066, 0.011667763999867),
    ('segment', 0, 'kNN', 'H_local', 'L_d', 0.5, 0.96969696969697, 0.96969696969697, 0.969886506384239, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9393939393939394, 'foliage': 0.9545454545454546, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.00660090700012, 0.01618857099993),
    ('segment', 0, 'kNN', 'H_distance', 'D_d', 0.5, 0.967532467532468, 0.967532467532468, 0.967747582836287, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9242424242424242, 'foliage': 0.9545454545454546, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.005953099999715, 0.012299983000048),
    ('segment', 0, 'RF', 'X', 'X', 0.0, 0.980519480519481, 0.98051948051948, 0.980576018398496, None, 1848, 462, 18, "{'brickface': 0.9848484848484849, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.504207732000396, 0.050667351999891),
    ('segment', 0, 'RF', 'H_local', 'L_b', 1.0, 0.980519480519481, 0.98051948051948, 0.980576018398496, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.558027715000208, 0.050963932999821),
    ('segment', 0, 'RF', 'H_distance', 'D_b', 1.0, 0.982683982683983, 0.982683982683983, 0.982832972953304, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.530823249999685, 0.050195622000046),
    ('segment', 0, 'XGB', 'X', 'X', 0.0, 0.980519480519481, 0.98051948051948, 0.980608810034341, None, 1848, 462, 18, "{'brickface': 0.9696969696969697, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.434422618000099, 0.012711115999991),
    ('segment', 0, 'XGB', 'H_local', 'L_b', 1.0, 0.982683982683983, 0.982683982683983, 0.98278944495064, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.511177531000158, 0.011223661000258),
    ('segment', 0, 'XGB', 'H_distance', 'D_b', 1.0, 0.982683982683983, 0.982683982683983, 0.982832972953304, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9545454545454546, 'foliage': 1.0, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.571021652000127, 0.011738228000013),
    ('segment', 1, 'SVM', 'X', 'X', 0.0, 0.943722943722944, 0.943722943722944, 0.942712711811168, None, 1848, 462, 18, "{'brickface': 0.9848484848484849, 'cement': 0.9242424242424242, 'foliage': 0.9545454545454546, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.7424242424242424}", 0.066707330000099, 0.045415766000133),
    ('segment', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.948051948051948, 0.948051948051948, 0.948474307284376, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.8939393939393939, 'foliage': 0.8787878787878788, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.03175677199988, 0.017534512000111),
    ('segment', 1, 'SVM', 'H_distance', 'D_c', 1.0, 0.95021645021645, 0.95021645021645, 0.950829663091925, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9090909090909091, 'foliage': 0.8636363636363636, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8939393939393939}", 0.033733523000137, 0.017220381999778),
    ('segment', 1, 'kNN', 'X', 'X', 0.0, 0.937229437229437, 0.937229437229437, 0.937223983497147, None, 1848, 462, 18, "{'brickface': 0.9848484848484849, 'cement': 0.8787878787878788, 'foliage': 0.8636363636363636, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8333333333333334}", 0.006368293000378, 0.01172733400017),
    ('segment', 1, 'kNN', 'H_local', 'L_d', 0.5, 0.945887445887446, 0.945887445887446, 0.945685264155413, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.8939393939393939, 'foliage': 0.8636363636363636, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8636363636363636}", 0.009827742000198, 0.013516805000108),
    ('segment', 1, 'kNN', 'H_distance', 'D_d', 0.5, 0.948051948051948, 0.948051948051948, 0.947790590116644, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.8939393939393939, 'foliage': 0.8787878787878788, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8636363636363636}", 0.006199289999586, 0.01321783000003),
    ('segment', 1, 'RF', 'X', 'X', 0.0, 0.980519480519481, 0.98051948051948, 0.980516124702171, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.502388422999957, 0.050981280000087),
    ('segment', 1, 'RF', 'H_local', 'L_a', 0.5, 0.978354978354978, 0.978354978354978, 0.978332533172759, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.510679497999718, 0.051381485000093),
    ('segment', 1, 'RF', 'H_distance', 'D_a', 0.5, 0.978354978354978, 0.978354978354978, 0.978332533172759, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.495150966999972, 0.051294754999617),
    ('segment', 1, 'XGB', 'X', 'X', 0.0, 0.984848484848485, 0.984848484848485, 0.98484749081764, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.456001886000195, 0.011320868999974),
    ('segment', 1, 'XGB', 'H_local', 'L_a', 0.5, 0.978354978354978, 0.978354978354978, 0.978398802444338, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.483291888000167, 0.011260102000051),
    ('segment', 1, 'XGB', 'H_distance', 'D_b', 1.0, 0.978354978354978, 0.978354978354978, 0.978338331205231, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9545454545454546, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.615954532999694, 0.01312259100041),
    ('segment', 2, 'SVM', 'X', 'X', 0.0, 0.924242424242424, 0.924242424242424, 0.923863880654329, None, 1848, 462, 18, "{'brickface': 0.9545454545454546, 'cement': 0.8939393939393939, 'foliage': 0.8939393939393939, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.7272727272727273}", 0.067616305999763, 0.04581224399999),
    ('segment', 2, 'SVM', 'H_local', 'L_c', 1.0, 0.943722943722944, 0.943722943722944, 0.943878823316975, None, 1848, 462, 25, "{'brickface': 0.9545454545454546, 'cement': 0.8787878787878788, 'foliage': 0.8787878787878788, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8939393939393939}", 0.03175952599986, 0.018204321000212),
    ('segment', 2, 'SVM', 'H_distance', 'D_c', 1.0, 0.943722943722944, 0.943722943722944, 0.943990793167464, None, 1848, 462, 25, "{'brickface': 0.9545454545454546, 'cement': 0.8787878787878788, 'foliage': 0.8787878787878788, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8939393939393939}", 0.031758608000018, 0.01820847099998),
    ('segment', 2, 'kNN', 'X', 'X', 0.0, 0.937229437229437, 0.937229437229437, 0.9365870357467, None, 1848, 462, 18, "{'brickface': 0.9696969696969697, 'cement': 0.8333333333333334, 'foliage': 0.8939393939393939, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8636363636363636}", 0.007691462999901, 0.014142474999971),
    ('segment', 2, 'kNN', 'H_local', 'L_b', 1.0, 0.952380952380952, 0.952380952380952, 0.951989693972558, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9090909090909091, 'foliage': 0.8939393939393939, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8636363636363636}", 0.006438990999868, 0.012314954999965),
    ('segment', 2, 'kNN', 'H_distance', 'D_d', 0.5, 0.954545454545455, 0.954545454545454, 0.954104252998453, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.8939393939393939, 'foliage': 0.9090909090909091, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.00646005300041, 0.013572098999702),
    ('segment', 2, 'RF', 'X', 'X', 0.0, 0.978354978354978, 0.978354978354978, 0.978175349597203, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 1.0, 'foliage': 0.9242424242424242, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.542219357000249, 0.051298359000157),
    ('segment', 2, 'RF', 'H_local', 'L_c', 1.0, 0.974025974025974, 0.974025974025974, 0.97396642597455, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9848484848484849, 'foliage': 0.9242424242424242, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.50823619699986, 0.045467977000044),
    ('segment', 2, 'RF', 'H_distance', 'D_b', 1.0, 0.978354978354978, 0.978354978354978, 0.978335100647775, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9696969696969697, 'foliage': 0.9545454545454546, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.523837894999815, 0.053324812000028),
    ('segment', 2, 'XGB', 'X', 'X', 0.0, 0.987012987012987, 0.987012987012987, 0.986890352233397, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 1.0, 'foliage': 0.9242424242424242, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9848484848484849}", 0.428893377999884, 0.012402548999944),
    ('segment', 2, 'XGB', 'H_local', 'L_b', 1.0, 0.987012987012987, 0.987012987012987, 0.98687491984225, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 1.0, 'foliage': 0.9242424242424242, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9848484848484849}", 0.556211842000266, 0.011133652000353),
    ('segment', 2, 'XGB', 'H_distance', 'D_b', 1.0, 0.980519480519481, 0.980519480519481, 0.98051688259194, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9242424242424242, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9696969696969697}", 0.55890288799992, 0.014076677000048),
    ('segment', 3, 'SVM', 'X', 'X', 0.0, 0.93939393939394, 0.939393939393939, 0.938018870169512, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9393939393939394, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.7121212121212122}", 0.064044208999803, 0.044239215999824),
    ('segment', 3, 'SVM', 'H_local', 'L_a', 0.5, 0.967532467532468, 0.967532467532468, 0.96764282489619, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9393939393939394, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9090909090909091}", 0.034947917999943, 0.019898838000245),
    ('segment', 3, 'SVM', 'H_distance', 'D_a', 0.5, 0.965367965367965, 0.965367965367965, 0.965460783019491, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9090909090909091}", 0.040638754000156, 0.02014189800002),
    ('segment', 3, 'kNN', 'X', 'X', 0.0, 0.958874458874459, 0.958874458874459, 0.958931560899637, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9242424242424242, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.006551545000093, 0.013174500999867),
    ('segment', 3, 'kNN', 'H_local', 'L_b', 1.0, 0.956709956709957, 0.956709956709957, 0.956996801743229, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.8939393939393939, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.007555511000191, 0.020869700000276),
    ('segment', 3, 'kNN', 'H_distance', 'D_b', 1.0, 0.954545454545455, 0.954545454545454, 0.954876437620845, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9393939393939394, 'foliage': 0.8787878787878788, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.006617774999995, 0.023292896999919),
    ('segment', 3, 'RF', 'X', 'X', 0.0, 0.967532467532468, 0.967532467532468, 0.967626013890816, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9090909090909091}", 0.514885525000409, 0.053306136999708),
    ('segment', 3, 'RF', 'H_local', 'L_d', 0.5, 0.971861471861472, 0.971861471861472, 0.971988583577143, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9393939393939394, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.559996511999998, 0.050638703000004),
    ('segment', 3, 'RF', 'H_distance', 'D_d', 0.5, 0.974025974025974, 0.974025974025974, 0.974105719798195, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9545454545454546, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.52329520000012, 0.050723798000035),
    ('segment', 3, 'XGB', 'X', 'X', 0.0, 0.978354978354978, 0.978354978354978, 0.978539951396856, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9393939393939394, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.463029128000016, 0.011350325999956),
    ('segment', 3, 'XGB', 'H_local', 'L_d', 0.5, 0.978354978354978, 0.978354978354978, 0.97841555112978, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.523495739999817, 0.011620807000327),
    ('segment', 3, 'XGB', 'H_distance', 'D_d', 0.5, 0.978354978354978, 0.978354978354978, 0.978495798449508, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9545454545454546, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.543898864999846, 0.011057460000302),
    ('segment', 4, 'SVM', 'X', 'X', 0.0, 0.935064935064935, 0.935064935064935, 0.933768417618215, None, 1848, 462, 18, "{'brickface': 0.9848484848484849, 'cement': 0.9242424242424242, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.6818181818181818}", 0.062131983999734, 0.044629592000092),
    ('segment', 4, 'SVM', 'H_local', 'L_c', 1.0, 0.965367965367965, 0.965367965367965, 0.965471180243467, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9393939393939394, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.057383342000321, 0.017799325000396),
    ('segment', 4, 'SVM', 'H_distance', 'D_c', 1.0, 0.967532467532468, 0.967532467532468, 0.967578091200864, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.9393939393939394, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8939393939393939}", 0.031303812999795, 0.017550082000071),
    ('segment', 4, 'kNN', 'X', 'X', 0.0, 0.948051948051948, 0.948051948051948, 0.947730798933422, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 0.8787878787878788, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8484848484848485}", 0.006953242000236, 0.012794248999853),
    ('segment', 4, 'kNN', 'H_local', 'L_d', 0.5, 0.948051948051948, 0.948051948051948, 0.947883639550159, None, 1848, 462, 25, "{'brickface': 0.9848484848484849, 'cement': 0.8636363636363636, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.005925805000061, 0.013856287000181),
    ('segment', 4, 'kNN', 'H_distance', 'D_a', 0.5, 0.954545454545455, 0.954545454545454, 0.954301361238757, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.8939393939393939, 'foliage': 0.9242424242424242, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.8787878787878788}", 0.007622360999903, 0.016964488000212),
    ('segment', 4, 'RF', 'X', 'X', 0.0, 0.987012987012987, 0.987012987012987, 0.98694373731243, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 1.0, 'foliage': 0.9848484848484849, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.501602660000117, 0.050178390999918),
    ('segment', 4, 'RF', 'H_local', 'L_a', 0.5, 0.978354978354978, 0.978354978354978, 0.978365219781738, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.492942506999952, 0.052428168999995),
    ('segment', 4, 'RF', 'H_distance', 'D_a', 0.5, 0.978354978354978, 0.978354978354978, 0.978381866931485, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9696969696969697, 'foliage': 0.9696969696969697, 'grass': 0.9848484848484849, 'path': 1.0, 'sky': 1.0, 'window': 0.9242424242424242}", 0.491933048000192, 0.050577609999891),
    ('segment', 4, 'XGB', 'X', 'X', 0.0, 0.989177489177489, 0.989177489177489, 0.989124395259483, None, 1848, 462, 18, "{'brickface': 1.0, 'cement': 1.0, 'foliage': 0.9848484848484849, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.433904679000079, 0.011478000000352),
    ('segment', 4, 'XGB', 'H_local', 'L_d', 0.5, 0.982683982683983, 0.982683982683983, 0.982633657069747, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9545454545454546}", 0.572579445999963, 0.011602087000028),
    ('segment', 4, 'XGB', 'H_distance', 'D_d', 0.5, 0.980519480519481, 0.98051948051948, 0.980529467747513, None, 1848, 462, 25, "{'brickface': 1.0, 'cement': 0.9545454545454546, 'foliage': 0.9696969696969697, 'grass': 1.0, 'path': 1.0, 'sky': 1.0, 'window': 0.9393939393939394}", 0.596273090000068, 0.012706864000393),
    ('page-blocks', 0, 'SVM', 'X', 'X', 0.0, 0.950684931506849, 0.640143676319015, 0.697203882832625, None, 4378, 1095, 10, "{'1': 0.9949135300101729, '2': 0.6060606060606061, '3': 0.5, '4': 0.8823529411764706, '5': 0.21739130434782608}", 0.187376800000038, 0.052491560999897),
    ('page-blocks', 0, 'SVM', 'H_local', 'L_c', 1.0, 0.950684931506849, 0.693658149953535, 0.762238444245822, None, 4378, 1095, 15, "{'1': 0.982706002034588, '2': 0.7272727272727273, '3': 0.5, '4': 0.8235294117647058, '5': 0.43478260869565216}", 0.164973587000077, 0.045317334999709),
    ('page-blocks', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.953424657534246, 0.714079757331664, 0.778774355786823, None, 4378, 1095, 15, "{'1': 0.982706002034588, '2': 0.7424242424242424, '3': 0.5, '4': 0.8235294117647058, '5': 0.5217391304347826}", 0.144597579000219, 0.048510985999656),
    ('page-blocks', 0, 'kNN', 'X', 'X', 0.0, 0.964383561643836, 0.763797019296261, 0.830860756824516, None, 4378, 1095, 10, "{'1': 0.9908443540183113, '2': 0.7727272727272727, '3': 0.6666666666666666, '4': 0.8235294117647058, '5': 0.5652173913043478}", 0.012307342999975, 0.031326129999798),
    ('page-blocks', 0, 'kNN', 'H_local', 'L_c', 1.0, 0.955251141552512, 0.78640011245975, 0.816977276115665, None, 4378, 1095, 15, "{'1': 0.9806714140386572, '2': 0.7727272727272727, '3': 0.8333333333333334, '4': 0.8235294117647058, '5': 0.5217391304347826}", 0.015856208000059, 0.058791210999971),
    ('page-blocks', 0, 'kNN', 'H_distance', 'D_c', 1.0, 0.951598173515982, 0.749629558496928, 0.78741923236766, None, 4378, 1095, 15, "{'1': 0.9786368260427264, '2': 0.7575757575757576, '3': 0.6666666666666666, '4': 0.8235294117647058, '5': 0.5217391304347826}", 0.019059656000081, 0.042060121999839),
    ('page-blocks', 0, 'RF', 'X', 'X', 0.0, 0.979908675799087, 0.887248929704693, 0.900151221858539, None, 4378, 1095, 10, "{'1': 0.9908443540183113, '2': 0.9696969696969697, '3': 1.0, '4': 0.8235294117647058, '5': 0.6521739130434783}", 0.952961598000002, 0.071046298000056),
    ('page-blocks', 0, 'RF', 'H_local', 'L_d', 0.5, 0.972602739726027, 0.862994844780079, 0.878604163370033, None, 4378, 1095, 15, "{'1': 0.9888097660223805, '2': 0.8939393939393939, '3': 1.0, '4': 0.8235294117647058, '5': 0.6086956521739131}", 1.335794733000057, 0.053469222999865),
    ('page-blocks', 0, 'RF', 'H_distance', 'D_b', 1.0, 0.976255707762557, 0.869462368439871, 0.888696743320006, None, 4378, 1095, 15, "{'1': 0.9908443540183113, '2': 0.9242424242424242, '3': 1.0, '4': 0.8235294117647058, '5': 0.6086956521739131}", 1.353530601999864, 0.04342815200016),
    ('page-blocks', 0, 'XGB', 'X', 'X', 0.0, 0.978082191780822, 0.853712137571767, 0.882352587299036, None, 4378, 1095, 10, "{'1': 0.9898270600203459, '2': 0.9696969696969697, '3': 0.8333333333333334, '4': 0.8235294117647058, '5': 0.6521739130434783}", 0.53401827100015, 0.017651233999914),
    ('page-blocks', 0, 'XGB', 'H_local', 'L_c', 1.0, 0.974429223744292, 0.830260227163335, 0.85103377846632, None, 4378, 1095, 15, "{'1': 0.9898270600203459, '2': 0.9393939393939394, '3': 0.8333333333333334, '4': 0.8235294117647058, '5': 0.5652173913043478}", 0.637030071000026, 0.016747295999721),
    ('page-blocks', 0, 'XGB', 'H_distance', 'D_c', 1.0, 0.976255707762557, 0.833493988993231, 0.859232589587559, None, 4378, 1095, 15, "{'1': 0.9908443540183113, '2': 0.9545454545454546, '3': 0.8333333333333334, '4': 0.8235294117647058, '5': 0.5652173913043478}", 0.643257480999637, 0.01678346000017),
    ('page-blocks', 1, 'SVM', 'X', 'X', 0.0, 0.938812785388128, 0.486656150765446, 0.570078166367911, None, 4378, 1095, 10, "{'1': 0.9969481180061037, '2': 0.5454545454545454, '3': 0.3333333333333333, '4': 0.47058823529411764, '5': 0.08695652173913043}", 0.183319785000094, 0.050005704000341),
    ('page-blocks', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.94703196347032, 0.604516160924983, 0.688823283617523, None, 4378, 1095, 15, "{'1': 0.9867751780264497, '2': 0.6666666666666666, '3': 0.3333333333333333, '4': 0.47058823529411764, '5': 0.5652173913043478}", 0.169077567000386, 0.045776260999901),
    ('page-blocks', 1, 'SVM', 'H_distance', 'D_c', 1.0, 0.947945205479452, 0.604719619724576, 0.690223031172507, None, 4378, 1095, 15, "{'1': 0.987792472024415, '2': 0.6666666666666666, '3': 0.3333333333333333, '4': 0.47058823529411764, '5': 0.5652173913043478}", 0.222736695000094, 0.076035149999825),
    ('page-blocks', 1, 'kNN', 'X', 'X', 0.0, 0.947945205479452, 0.601053876530327, 0.697970266339164, None, 4378, 1095, 10, "{'1': 0.9918616480162767, '2': 0.6515151515151515, '3': 0.5, '4': 0.47058823529411764, '5': 0.391304347826087}", 0.016548562000025, 0.060789208999722),
    ('page-blocks', 1, 'kNN', 'H_local', 'L_a', 0.5, 0.94337899543379, 0.52895038328481, 0.57935293373156, None, 4378, 1095, 15, "{'1': 0.9857578840284842, '2': 0.6666666666666666, '3': 0.0, '4': 0.47058823529411764, '5': 0.5217391304347826}", 0.02476980199981, 0.077938729999914),
    ('page-blocks', 1, 'kNN', 'H_distance', 'D_a', 0.5, 0.945205479452055, 0.565314019648446, 0.638791208791209, None, 4378, 1095, 15, "{'1': 0.9857578840284842, '2': 0.6818181818181818, '3': 0.16666666666666666, '4': 0.47058823529411764, '5': 0.5217391304347826}", 0.02312374999974, 0.055585103999874),
    ('page-blocks', 1, 'RF', 'X', 'X', 0.0, 0.9662100456621, 0.761607641460277, 0.818067792106957, None, 4378, 1095, 10, "{'1': 0.9928789420142421, '2': 0.7878787878787878, '3': 0.6666666666666666, '4': 0.8823529411764706, '5': 0.4782608695652174}", 1.551824658999976, 0.052894121000008),
    ('page-blocks', 1, 'RF', 'H_local', 'L_a', 0.5, 0.967123287671233, 0.81191370086006, 0.834201558049882, None, 4378, 1095, 15, "{'1': 0.9888097660223805, '2': 0.8333333333333334, '3': 0.8333333333333334, '4': 0.8823529411764706, '5': 0.5217391304347826}", 0.716370885000288, 0.05158107699981),
    ('page-blocks', 1, 'RF', 'H_distance', 'D_c', 1.0, 0.962557077625571, 0.782120224235155, 0.80215328531118, None, 4378, 1095, 15, "{'1': 0.987792472024415, '2': 0.803030303030303, '3': 0.8333333333333334, '4': 0.7647058823529411, '5': 0.5217391304347826}", 0.725670845999957, 0.052015890000348),
    ('page-blocks', 1, 'XGB', 'X', 'X', 0.0, 0.967123287671233, 0.79577987375715, 0.844899853244754, None, 4378, 1095, 10, "{'1': 0.9898270600203459, '2': 0.7878787878787878, '3': 0.6666666666666666, '4': 0.8823529411764706, '5': 0.6521739130434783}", 0.509470874999806, 0.018144287999803),
    ('page-blocks', 1, 'XGB', 'H_local', 'L_c', 1.0, 0.967123287671233, 0.78444917546993, 0.837698924092605, None, 4378, 1095, 15, "{'1': 0.9898270600203459, '2': 0.8181818181818182, '3': 0.6666666666666666, '4': 0.8823529411764706, '5': 0.5652173913043478}", 0.59752356700028, 0.016755744999955),
    ('page-blocks', 1, 'XGB', 'H_distance', 'D_d', 0.5, 0.964383561643836, 0.769450707757681, 0.824215450823225, None, 4378, 1095, 15, "{'1': 0.9888097660223805, '2': 0.803030303030303, '3': 0.6666666666666666, '4': 0.8235294117647058, '5': 0.5652173913043478}", 0.653531732999909, 0.017965585000184),
    ('page-blocks', 2, 'SVM', 'X', 'X', 0.0, 0.949771689497717, 0.570979184221698, 0.651836696474554, None, 4378, 1095, 10, "{'1': 0.9979654120040692, '2': 0.6153846153846154, '3': 0.3333333333333333, '4': 0.7777777777777778, '5': 0.13043478260869565}", 0.30200340500005, 0.090430445999573),
    ('page-blocks', 2, 'SVM', 'H_local', 'L_c', 1.0, 0.955251141552512, 0.674362656426436, 0.737038876932014, None, 4378, 1095, 15, "{'1': 0.987792472024415, '2': 0.7076923076923077, '3': 0.3333333333333333, '4': 0.7777777777777778, '5': 0.5652173913043478}", 0.28359072100011, 0.084364178999749),
    ('page-blocks', 2, 'SVM', 'H_distance', 'D_c', 1.0, 0.954337899543379, 0.674159197626843, 0.737216312506876, None, 4378, 1095, 15, "{'1': 0.9867751780264497, '2': 0.7076923076923077, '3': 0.3333333333333333, '4': 0.7777777777777778, '5': 0.5652173913043478}", 0.269928356000037, 0.077738617999785),
    ('page-blocks', 2, 'kNN', 'X', 'X', 0.0, 0.957990867579909, 0.729867124241046, 0.774691438136694, None, 4378, 1095, 10, "{'1': 0.9908443540183113, '2': 0.6923076923076923, '3': 0.6666666666666666, '4': 0.7777777777777778, '5': 0.5217391304347826}", 0.013836209999681, 0.03163508300031),
    ('page-blocks', 2, 'kNN', 'H_local', 'L_c', 1.0, 0.94337899543379, 0.626126861967456, 0.696844192730655, None, 4378, 1095, 15, "{'1': 0.9847405900305188, '2': 0.6, '3': 0.3333333333333333, '4': 0.7777777777777778, '5': 0.43478260869565216}", 0.014443612000377, 0.053476147999845),
    ('page-blocks', 2, 'kNN', 'H_distance', 'D_c', 1.0, 0.942465753424658, 0.620304674070873, 0.67911217580328, None, 4378, 1095, 15, "{'1': 0.9837232960325534, '2': 0.6153846153846154, '3': 0.3333333333333333, '4': 0.7777777777777778, '5': 0.391304347826087}", 0.018987208999988, 0.054763557000115),
    ('page-blocks', 2, 'RF', 'X', 'X', 0.0, 0.972602739726027, 0.845280530822572, 0.870736393985125, None, 4378, 1095, 10, "{'1': 0.987792472024415, '2': 0.9076923076923077, '3': 0.8333333333333334, '4': 0.8888888888888888, '5': 0.6086956521739131}", 0.936010408999664, 0.052140120999866),
    ('page-blocks', 2, 'RF', 'H_local', 'L_a', 0.5, 0.968036529680365, 0.719268833642756, 0.777918595127898, None, 4378, 1095, 15, "{'1': 0.9908443540183113, '2': 0.8615384615384616, '3': 0.3333333333333333, '4': 0.8888888888888888, '5': 0.5217391304347826}", 0.744604381000045, 0.055571856999904),
    ('page-blocks', 2, 'RF', 'H_distance', 'D_a', 0.5, 0.967123287671233, 0.719065374843163, 0.774401960418475, None, 4378, 1095, 15, "{'1': 0.9898270600203459, '2': 0.8615384615384616, '3': 0.3333333333333333, '4': 0.8888888888888888, '5': 0.5217391304347826}", 0.735016309999992, 0.052159074999963),
    ('page-blocks', 2, 'XGB', 'X', 'X', 0.0, 0.970776255707763, 0.825473767537548, 0.854330058576634, None, 4378, 1095, 10, "{'1': 0.987792472024415, '2': 0.9076923076923077, '3': 0.8333333333333334, '4': 0.8333333333333334, '5': 0.5652173913043478}", 0.514392485999906, 0.023048776999985),
    ('page-blocks', 2, 'XGB', 'H_local', 'L_a', 0.5, 0.97351598173516, 0.845483989622165, 0.872329610328868, None, 4378, 1095, 15, "{'1': 0.9888097660223805, '2': 0.9076923076923077, '3': 0.8333333333333334, '4': 0.8888888888888888, '5': 0.6086956521739131}", 0.647626047000358, 0.016671344000315),
    ('page-blocks', 2, 'XGB', 'H_distance', 'D_a', 0.5, 0.97351598173516, 0.836991796247845, 0.864607235413225, None, 4378, 1095, 15, "{'1': 0.9898270600203459, '2': 0.9076923076923077, '3': 0.8333333333333334, '4': 0.8888888888888888, '5': 0.5652173913043478}", 0.606127907999962, 0.021228628000244),
    ('page-blocks', 3, 'SVM', 'X', 'X', 0.0, 0.943327239488117, 0.587684459936297, 0.654055804822355, None, 4379, 1094, 10, "{'1': 0.9938900203665988, '2': 0.5909090909090909, '3': 0.6, '4': 0.6666666666666666, '5': 0.08695652173913043}", 0.180312472999958, 0.049001154000052),
    ('page-blocks', 3, 'SVM', 'H_local', 'L_c', 1.0, 0.961608775137112, 0.775857503575559, 0.787535533505615, None, 4379, 1094, 15, "{'1': 0.9857433808553971, '2': 0.8181818181818182, '3': 0.8, '4': 0.6666666666666666, '5': 0.6086956521739131}", 0.162545475000115, 0.04649340900005),
    ('page-blocks', 3, 'SVM', 'H_distance', 'D_c', 1.0, 0.960694698354662, 0.767161851401646, 0.780932352927785, None, 4379, 1094, 15, "{'1': 0.9857433808553971, '2': 0.8181818181818182, '3': 0.8, '4': 0.6666666666666666, '5': 0.5652173913043478}", 0.143570637999801, 0.046856112999649),
    ('page-blocks', 3, 'kNN', 'X', 'X', 0.0, 0.960694698354662, 0.716034819102206, 0.756379781283182, None, 4379, 1094, 10, "{'1': 0.9867617107942973, '2': 0.8484848484848485, '3': 0.6, '4': 0.6666666666666666, '5': 0.4782608695652174}", 0.013320059999842, 0.031669687999965),
    ('page-blocks', 3, 'kNN', 'H_local', 'L_a', 0.5, 0.956124314442413, 0.72069391336548, 0.758355935999063, None, 4379, 1094, 15, "{'1': 0.9837067209775967, '2': 0.7878787878787878, '3': 0.6, '4': 0.6666666666666666, '5': 0.5652173913043478}", 0.01630953699987, 0.031576029000007),
    ('page-blocks', 3, 'kNN', 'H_distance', 'D_a', 0.5, 0.957038391224863, 0.71523223020965, 0.7547308566272, None, 4379, 1094, 15, "{'1': 0.984725050916497, '2': 0.803030303030303, '3': 0.6, '4': 0.6666666666666666, '5': 0.5217391304347826}", 0.016878673000065, 0.031973509000181),
    ('page-blocks', 3, 'RF', 'X', 'X', 0.0, 0.976234003656307, 0.902562595761923, 0.862659219263163, None, 4379, 1094, 10, "{'1': 0.9877800407331976, '2': 0.9090909090909091, '3': 1.0, '4': 0.8333333333333334, '5': 0.782608695652174}", 0.931663599999865, 0.050878676000138),
    ('page-blocks', 3, 'RF', 'H_local', 'L_c', 1.0, 0.974405850091408, 0.842548320359354, 0.844073068429033, None, 4379, 1094, 15, "{'1': 0.9898167006109979, '2': 0.8939393939393939, '3': 0.8, '4': 0.8333333333333334, '5': 0.6956521739130435}", 0.749533121999775, 0.052349689000039),
    ('page-blocks', 3, 'RF', 'H_distance', 'D_a', 0.5, 0.974405850091408, 0.842959498464678, 0.841390749969151, None, 4379, 1094, 15, "{'1': 0.9887983706720977, '2': 0.9090909090909091, '3': 0.8, '4': 0.7777777777777778, '5': 0.7391304347826086}", 0.753900463999798, 0.052523487000144),
    ('page-blocks', 3, 'XGB', 'X', 'X', 0.0, 0.975319926873857, 0.89386694358801, 0.863638844017071, None, 4379, 1094, 10, "{'1': 0.9877800407331976, '2': 0.9090909090909091, '3': 1.0, '4': 0.8333333333333334, '5': 0.7391304347826086}", 0.501399130000209, 0.01716868199992),
    ('page-blocks', 3, 'XGB', 'H_local', 'L_c', 1.0, 0.973491773308958, 0.867397359766084, 0.844436219524217, None, 4379, 1094, 15, "{'1': 0.984725050916497, '2': 0.9242424242424242, '3': 0.8, '4': 0.8888888888888888, '5': 0.7391304347826086}", 0.591345941999862, 0.018063089999941),
    ('page-blocks', 3, 'XGB', 'H_distance', 'D_c', 1.0, 0.973491773308958, 0.864981900828886, 0.843078540507112, None, 4379, 1094, 15, "{'1': 0.984725050916497, '2': 0.9242424242424242, '3': 0.8, '4': 0.8333333333333334, '5': 0.782608695652174}", 0.622297172999879, 0.017004025000006),
    ('page-blocks', 4, 'SVM', 'X', 'X', 0.0, 0.945155393053016, 0.593345962950142, 0.647902793723689, None, 4379, 1094, 10, "{'1': 0.9969450101832994, '2': 0.5606060606060606, '3': 0.6, '4': 0.7222222222222222, '5': 0.08695652173913043}", 0.188595619999887, 0.050567335999858),
    ('page-blocks', 4, 'SVM', 'H_local', 'L_a', 0.5, 0.959780621572212, 0.675810831238087, 0.761207294905574, None, 4379, 1094, 15, "{'1': 0.994908350305499, '2': 0.7575757575757576, '3': 0.6, '4': 0.7222222222222222, '5': 0.30434782608695654}", 0.164786691000245, 0.050735157999952),
    ('page-blocks', 4, 'SVM', 'H_distance', 'D_a', 0.5, 0.959780621572212, 0.675810831238087, 0.761207294905574, None, 4379, 1094, 15, "{'1': 0.994908350305499, '2': 0.7575757575757576, '3': 0.6, '4': 0.7222222222222222, '5': 0.30434782608695654}", 0.148951802999818, 0.048424165000142),
    ('page-blocks', 4, 'kNN', 'X', 'X', 0.0, 0.960694698354662, 0.761097399211275, 0.788105110975761, None, 4379, 1094, 10, "{'1': 0.9887983706720977, '2': 0.7727272727272727, '3': 0.8, '4': 0.7222222222222222, '5': 0.5217391304347826}", 0.013329459000033, 0.032671783999831),
    ('page-blocks', 4, 'kNN', 'H_local', 'L_a', 0.5, 0.961608775137112, 0.710161957841051, 0.779404381207528, None, 4379, 1094, 15, "{'1': 0.9887983706720977, '2': 0.8484848484848485, '3': 0.6, '4': 0.7222222222222222, '5': 0.391304347826087}", 0.016548247000173, 0.055077128999983),
    ('page-blocks', 4, 'kNN', 'H_distance', 'D_a', 0.5, 0.964351005484461, 0.722091579033047, 0.79225723636501, None, 4379, 1094, 15, "{'1': 0.9898167006109979, '2': 0.8636363636363636, '3': 0.6, '4': 0.7222222222222222, '5': 0.43478260869565216}", 0.016816204999941, 0.031322954000188),
    ('page-blocks', 4, 'RF', 'X', 'X', 0.0, 0.972577696526508, 0.864367056735781, 0.825409563034314, None, 4379, 1094, 10, "{'1': 0.984725050916497, '2': 0.9090909090909091, '3': 0.8, '4': 0.8888888888888888, '5': 0.7391304347826086}", 0.936341473000084, 0.051348855000015),
    ('page-blocks', 4, 'RF', 'H_local', 'L_a', 0.5, 0.976234003656307, 0.881905480019356, 0.849503460008385, None, 4379, 1094, 15, "{'1': 0.9887983706720977, '2': 0.9545454545454546, '3': 1.0, '4': 0.9444444444444444, '5': 0.5217391304347826}", 0.988374429000032, 0.052272147000167),
    ('page-blocks', 4, 'RF', 'H_distance', 'D_c', 1.0, 0.977148080438757, 0.887774495150746, 0.860873947469409, None, 4379, 1094, 15, "{'1': 0.9898167006109979, '2': 0.9393939393939394, '3': 1.0, '4': 0.9444444444444444, '5': 0.5652173913043478}", 1.338206804000038, 0.056383804999768),
    ('page-blocks', 4, 'XGB', 'X', 'X', 0.0, 0.978062157221207, 0.916292831798012, 0.879377281333422, None, 4379, 1094, 10, "{'1': 0.9887983706720977, '2': 0.9090909090909091, '3': 1.0, '4': 0.9444444444444444, '5': 0.7391304347826086}", 1.272014806999778, 0.056534241000008),
    ('page-blocks', 4, 'XGB', 'H_local', 'L_d', 0.5, 0.978062157221207, 0.924784817984145, 0.88087142550566, None, 4379, 1094, 15, "{'1': 0.9877800407331976, '2': 0.9090909090909091, '3': 1.0, '4': 0.9444444444444444, '5': 0.782608695652174}", 0.743169463000413, 0.017139485999905),
    ('page-blocks', 4, 'XGB', 'H_distance', 'D_a', 0.5, 0.979890310786106, 0.927607608896903, 0.893989793145536, None, 4379, 1094, 15, "{'1': 0.9898167006109979, '2': 0.9090909090909091, '3': 1.0, '4': 1.0, '5': 0.7391304347826086}", 0.640695266999956, 0.01728636900043),
    ('magic', 0, 'SVM', 'X', 'X', 0.0, 0.859621451104101, 0.8179426924559, 0.835448095256148, 0.909382154082354, 15216, 3804, 10, "{'g': 0.9582488852857722, 'h': 0.6776364996260285}", 6.420444022000083, 2.727176634999978),
    ('magic', 0, 'SVM', 'H_local', 'L_c', 1.0, 0.858832807570978, 0.823330035753926, 0.837259646542982, 0.891896898446176, 15216, 3804, 12, "{'g': 0.9428455614106201, 'h': 0.7038145100972326}", 6.761158999000145, 3.168656817000283),
    ('magic', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.858307045215562, 0.82275338886162, 0.83665353721912, 0.891783206235548, 15216, 3804, 12, "{'g': 0.9424402107823268, 'h': 0.7030665669409125}", 5.403022637000049, 2.711613255999964),
    ('magic', 0, 'kNN', 'X', 'X', 0.0, 0.830441640378549, 0.78962165960916, 0.803212831757229, 0.877716902757385, 15216, 3804, 10, "{'g': 0.9270368869071747, 'h': 0.6522064323111444}", 0.026944963999995, 0.363439071999892),
    ('magic', 0, 'kNN', 'H_local', 'L_b', 1.0, 0.836225026288118, 0.801274959608947, 0.812505681455421, 0.878336146331274, 15216, 3804, 12, "{'g': 0.9189298743413052, 'h': 0.6836200448765893}", 0.0383191359997, 0.390687038999658),
    ('magic', 0, 'kNN', 'H_distance', 'D_b', 1.0, 0.835699263932702, 0.801040905244667, 0.812064472754882, 0.878248830713511, 15216, 3804, 12, "{'g': 0.9177138224564249, 'h': 0.6843679880329095}", 0.038063022000188, 0.406618832999811),
    ('magic', 0, 'RF', 'X', 'X', 0.0, 0.88459516298633, 0.860321842941639, 0.869782172584963, 0.939010798940934, 15216, 3804, 10, "{'g': 0.9420348601540333, 'h': 0.7786088257292446}", 6.590711361999638, 0.249971324999933),
    ('magic', 0, 'RF', 'H_local', 'L_d', 0.5, 0.875657202944269, 0.848120698076237, 0.858897817113725, 0.934256190692458, 15216, 3804, 12, "{'g': 0.9408188082691528, 'h': 0.7554225878833208}", 8.073528177999833, 0.144191735999812),
    ('magic', 0, 'RF', 'H_distance', 'D_d', 0.5, 0.877760252365931, 0.849228211797371, 0.860881708555021, 0.934817678623348, 15216, 3804, 12, "{'g': 0.945277665180381, 'h': 0.7531787584143605}", 6.290770824999981, 0.233970552999836),
    ('magic', 0, 'XGB', 'X', 'X', 0.0, 0.879337539432177, 0.855240559074624, 0.864066608791066, 0.932734534145409, 15216, 3804, 10, "{'g': 0.9363599513579246, 'h': 0.7741211667913238}", 0.366712728000039, 0.032350892999602),
    ('magic', 0, 'XGB', 'H_local', 'L_a', 0.5, 0.88117770767613, 0.856830582537665, 0.866006401488278, 0.93375473224878, 15216, 3804, 12, "{'g': 0.9387920551276855, 'h': 0.774869109947644}", 0.434598693000225, 0.030187370000021),
    ('magic', 0, 'XGB', 'H_distance', 'D_d', 0.5, 0.883806519453207, 0.859371224471172, 0.868866052710392, 0.932720284721677, 15216, 3804, 12, "{'g': 0.9416295095257398, 'h': 0.7771129394166043}", 0.390241882999817, 0.033935761000066),
    ('magic', 1, 'SVM', 'X', 'X', 0.0, 0.860672975814932, 0.82098024514466, 0.837518697132247, 0.908199755091819, 15216, 3804, 10, "{'g': 0.954600729631131, 'h': 0.6873597606581899}", 5.271138752999832, 2.849765030999606),
    ('magic', 1, 'SVM', 'H_local', 'L_d', 0.5, 0.862776025236593, 0.827397943050207, 0.841700553066868, 0.903558687464358, 15216, 3804, 12, "{'g': 0.9464937170652614, 'h': 0.7083021690351533}", 6.403925804999744, 2.930772727000204),
    ('magic', 1, 'SVM', 'H_distance', 'D_d', 0.5, 0.862513144058885, 0.827195267736061, 0.841432376315361, 0.903461670111288, 15216, 3804, 12, "{'g': 0.946088366436968, 'h': 0.7083021690351533}", 5.092478406999817, 2.728986480999993),
    ('magic', 1, 'kNN', 'X', 'X', 0.0, 0.841482649842271, 0.800018281707469, 0.815181959571809, 0.887470330122766, 15216, 3804, 10, "{'g': 0.9396027563842724, 'h': 0.6604338070306657}", 0.030706433999967, 0.327906734999942),
    ('magic', 1, 'kNN', 'H_local', 'L_b', 1.0, 0.836750788643533, 0.805277531781521, 0.814671178564505, 0.878896269955636, 15216, 3804, 12, "{'g': 0.9112282124037292, 'h': 0.6993268511593119}", 0.03177492299983, 0.396948941000119),
    ('magic', 1, 'kNN', 'H_distance', 'D_a', 0.5, 0.839116719242902, 0.805217350704695, 0.816169196657002, 0.87891931157699, 15216, 3804, 12, "{'g': 0.9193352249695987, 'h': 0.6910994764397905}", 0.03263073700009, 0.418224654000369),
    ('magic', 1, 'RF', 'X', 'X', 0.0, 0.882229232386961, 0.854900543570038, 0.866217845659164, 0.935638536384084, 15216, 3804, 10, "{'g': 0.9468990676935549, 'h': 0.762902019446522}", 8.327436431000024, 0.16456189199971),
    ('magic', 1, 'RF', 'H_local', 'L_d', 0.5, 0.873028391167192, 0.84403838976661, 0.855496484370054, 0.930512988349732, 15216, 3804, 12, "{'g': 0.9416295095257398, 'h': 0.7464472700074795}", 5.962724376000096, 0.150414985000225),
    ('magic', 1, 'RF', 'H_distance', 'D_b', 1.0, 0.874605678233438, 0.844055367803397, 0.856689679672636, 0.932146366442425, 15216, 3804, 12, "{'g': 0.9468990676935549, 'h': 0.7412116679132386}", 7.850210645000061, 0.145958231999884),
    ('magic', 1, 'XGB', 'X', 'X', 0.0, 0.878548895899054, 0.852748274228038, 0.862656240475524, 0.937629059607765, 15216, 3804, 10, "{'g': 0.9396027563842724, 'h': 0.7658937920718025}", 1.833695473999796, 0.085869055999865),
    ('magic', 1, 'XGB', 'H_local', 'L_b', 1.0, 0.88459516298633, 0.858437584037492, 0.869201468021149, 0.934002429678336, 15216, 3804, 12, "{'g': 0.9464937170652614, 'h': 0.7703814510097232}", 1.021767809000266, 0.031472100999963),
    ('magic', 1, 'XGB', 'H_distance', 'D_d', 0.5, 0.884332281808622, 0.859091390043412, 0.869196419500499, 0.93655459242252, 15216, 3804, 12, "{'g': 0.9440616132955006, 'h': 0.7741211667913238}", 0.420882618000178, 0.030380664000404),
    ('magic', 2, 'SVM', 'X', 'X', 0.0, 0.866719242902208, 0.828657181616168, 0.845033946843543, 0.915601356323428, 15216, 3804, 10, "{'g': 0.9570154095701541, 'h': 0.7002989536621823}", 6.199011122000229, 2.602230587000122),
    ('magic', 2, 'SVM', 'H_local', 'L_d', 0.5, 0.863564668769716, 0.826395026167538, 0.841869871651368, 0.911612276739441, 15216, 3804, 12, "{'g': 0.9517437145174371, 'h': 0.7010463378176383}", 4.81325726599971, 3.345983733000139),
    ('magic', 2, 'SVM', 'H_distance', 'D_d', 0.5, 0.864353312302839, 0.827174233249321, 0.842748413034889, 0.911621975155084, 15216, 3804, 12, "{'g': 0.9525547445255474, 'h': 0.7017937219730942}", 5.481678928000292, 2.570809259999805),
    ('magic', 2, 'kNN', 'X', 'X', 0.0, 0.840168243953733, 0.801512225459068, 0.815127490564662, 0.880296395705057, 15216, 3804, 10, "{'g': 0.9318734793187348, 'h': 0.6711509715994021}", 0.047142035999968, 0.565312436000568),
    ('magic', 2, 'kNN', 'H_local', 'L_d', 0.5, 0.845951629863302, 0.811955600653188, 0.823678711952182, 0.882701905859904, 15216, 3804, 12, "{'g': 0.9266017842660178, 'h': 0.6973094170403588}", 0.050930834999235, 0.569736010999804),
    ('magic', 2, 'kNN', 'H_distance', 'D_d', 0.5, 0.845425867507886, 0.811037281922032, 0.822925216598267, 0.882334123754208, 15216, 3804, 12, "{'g': 0.927007299270073, 'h': 0.695067264573991}", 0.046081722999588, 0.630447736999486),
    ('magic', 2, 'RF', 'X', 'X', 0.0, 0.884069400630915, 0.857594223138722, 0.86855179061675, 0.940348076137412, 15216, 3804, 10, "{'g': 0.9468775344687753, 'h': 0.7683109118086696}", 6.263627512000312, 0.146348623999984),
    ('magic', 2, 'RF', 'H_local', 'L_d', 0.5, 0.8801261829653, 0.852159776548504, 0.863716073267036, 0.934485383881476, 15216, 3804, 12, "{'g': 0.9464720194647201, 'h': 0.757847533632287}", 7.779649840000275, 0.14651082599994),
    ('magic', 2, 'RF', 'H_distance', 'D_b', 1.0, 0.879074658254469, 0.850494073661891, 0.862348904275755, 0.935384002705858, 15216, 3804, 12, "{'g': 0.9468775344687753, 'h': 0.7541106128550075}", 5.84370242299974, 0.159422635000738),
    ('magic', 2, 'XGB', 'X', 'X', 0.0, 0.887749737118822, 0.863680585105416, 0.873341657616809, 0.940605387227429, 15216, 3804, 10, "{'g': 0.9448499594484996, 'h': 0.7825112107623319}", 0.352588407999974, 0.032092823000312),
    ('magic', 2, 'XGB', 'H_local', 'L_d', 0.5, 0.884332281808622, 0.859335391822053, 0.869301991298669, 0.937574632339124, 15216, 3804, 12, "{'g': 0.9436334144363342, 'h': 0.7750373692077728}", 0.503527963999659, 0.032505223000044),
    ('magic', 2, 'XGB', 'H_distance', 'D_d', 0.5, 0.887486855941115, 0.863648762179088, 0.873121105834033, 0.935999549023673, 15216, 3804, 12, "{'g': 0.9440389294403893, 'h': 0.7832585949177877}", 0.402022598000258, 0.029742779000116),
    ('magic', 3, 'SVM', 'X', 'X', 0.0, 0.852786540483701, 0.811928323859194, 0.828162328133288, 0.906426655125552, 15216, 3804, 10, "{'g': 0.9497161394971614, 'h': 0.6741405082212257}", 6.238938834000692, 2.605886604999796),
    ('magic', 3, 'SVM', 'H_local', 'L_d', 0.5, 0.853312302839117, 0.813701315468852, 0.829328436094409, 0.901755049540719, 15216, 3804, 12, "{'g': 0.9472830494728305, 'h': 0.680119581464873}", 4.805003334000503, 4.313346246000037),
    ('magic', 3, 'SVM', 'H_distance', 'D_b', 1.0, 0.851997896950578, 0.814055004564317, 0.828618358692522, 0.89076219848535, 15216, 3804, 12, "{'g': 0.9420113544201135, 'h': 0.6860986547085202}", 4.921205026999814, 2.523206290000417),
    ('magic', 3, 'kNN', 'X', 'X', 0.0, 0.832281808622503, 0.791156136005732, 0.805126956637923, 0.871811797395248, 15216, 3804, 10, "{'g': 0.929845904298459, 'h': 0.6524663677130045}", 0.028257480999855, 0.328411415000119),
    ('magic', 3, 'kNN', 'H_local', 'L_b', 1.0, 0.836750788643533, 0.800756658265414, 0.812624080970932, 0.873408095994918, 15216, 3804, 12, "{'g': 0.9221411192214112, 'h': 0.679372197309417}", 0.031371211000078, 0.380634131000079),
    ('magic', 3, 'kNN', 'H_distance', 'D_b', 1.0, 0.837276550998948, 0.800478434966668, 0.812820737641826, 0.87422912749416, 15216, 3804, 12, "{'g': 0.9245742092457421, 'h': 0.6763826606875935}", 0.033484039000541, 0.388923798000178),
    ('magic', 3, 'RF', 'X', 'X', 0.0, 0.870662460567823, 0.842980226142807, 0.853380316777884, 0.92943751007726, 15216, 3804, 10, "{'g': 0.9363341443633414, 'h': 0.749626307922272}", 7.058432840999558, 0.166529852999702),
    ('magic', 3, 'RF', 'H_local', 'L_b', 1.0, 0.868559411146162, 0.83879414749108, 0.850316742993061, 0.926802571777368, 15216, 3804, 12, "{'g': 0.9391727493917275, 'h': 0.7384155455904334}", 7.535095024999464, 0.240026895000483),
    ('magic', 3, 'RF', 'H_distance', 'D_b', 1.0, 0.869610935856993, 0.840117981226292, 0.851576209827771, 0.926768627322619, 15216, 3804, 12, "{'g': 0.9395782643957826, 'h': 0.7406576980568012}", 6.41099389700048, 0.179599584999778),
    ('magic', 3, 'XGB', 'X', 'X', 0.0, 0.875131440588854, 0.850358598918384, 0.859272270422168, 0.928466001597814, 15216, 3804, 10, "{'g': 0.9339010543390105, 'h': 0.7668161434977578}", 0.374913597999694, 0.029745832999652),
    ('magic', 3, 'XGB', 'H_local', 'L_d', 0.5, 0.878023133543638, 0.853101735167789, 0.862394101392606, 0.929911368604046, 15216, 3804, 12, "{'g': 0.9371451743714517, 'h': 0.7690582959641256}", 0.385414699000648, 0.029998934000105),
    ('magic', 3, 'XGB', 'H_distance', 'D_d', 0.5, 0.879600420609884, 0.853292672725752, 0.86367955471872, 0.929488729834872, 15216, 3804, 12, "{'g': 0.9420113544201135, 'h': 0.7645739910313901}", 0.404771565000374, 0.032087108000269),
    ('magic', 4, 'SVM', 'X', 'X', 0.0, 0.856729758149316, 0.818901181630716, 0.833948131117525, 0.912238430699365, 15216, 3804, 10, "{'g': 0.9464720194647201, 'h': 0.6913303437967115}", 6.110107894000066, 2.575065183999868),
    ('magic', 4, 'SVM', 'H_local', 'L_b', 1.0, 0.852260778128286, 0.817505519004652, 0.830315949085451, 0.897447134542483, 15216, 3804, 12, "{'g': 0.9347120843471208, 'h': 0.7002989536621823}", 4.878876525999658, 3.811455998999918),
    ('magic', 4, 'SVM', 'H_distance', 'D_b', 1.0, 0.851997896950578, 0.817473696078324, 0.830124569382664, 0.89762170602405, 15216, 3804, 12, "{'g': 0.9339010543390105, 'h': 0.7010463378176383}", 5.366378916000031, 2.514058392999686),
    ('magic', 4, 'kNN', 'X', 'X', 0.0, 0.828864353312303, 0.790229634236377, 0.802624238969981, 0.87601181751946, 15216, 3804, 10, "{'g': 0.9205190592051906, 'h': 0.6599402092675636}", 0.073587780000707, 1.111732268000196),
    ('magic', 4, 'kNN', 'H_local', 'L_b', 1.0, 0.833333333333333, 0.800513894798861, 0.810359946655931, 0.876263218637445, 15216, 3804, 12, "{'g': 0.9111922141119222, 'h': 0.6898355754857997}", 0.09140963200025, 1.437817768000059),
    ('magic', 4, 'kNN', 'H_distance', 'D_b', 1.0, 0.830178759200841, 0.797738935623129, 0.807090911374598, 0.874815275489558, 15216, 3804, 12, "{'g': 0.9071370640713706, 'h': 0.6883408071748879}", 0.07394128299984, 1.312478930999532),
    ('magic', 4, 'RF', 'X', 'X', 0.0, 0.879074658254469, 0.856134914660004, 0.864172553578348, 0.936261860859256, 15216, 3804, 10, "{'g': 0.9334955393349554, 'h': 0.7787742899850523}", 8.18799751899951, 0.17129285899955),
    ('magic', 4, 'RF', 'H_local', 'L_b', 1.0, 0.875920084121977, 0.851650609727268, 0.860299747160693, 0.930571770094208, 15216, 3804, 12, "{'g': 0.9334955393349554, 'h': 0.7698056801195815}", 8.806957464999869, 0.17791833299998),
    ('magic', 4, 'RF', 'H_distance', 'D_b', 1.0, 0.874342797055731, 0.849579391836601, 0.858411616665006, 0.930341584260441, 15216, 3804, 12, "{'g': 0.9330900243309003, 'h': 0.7660687593423019}", 6.226452042999881, 0.158232372000384),
    ('magic', 4, 'XGB', 'X', 'X', 0.0, 0.880389064143007, 0.859370851654247, 0.866194006398772, 0.935071531876874, 15216, 3804, 10, "{'g': 0.9302514193025142, 'h': 0.7884902840059791}", 0.408558721999725, 0.035380626000006),
    ('magic', 4, 'XGB', 'H_local', 'L_b', 1.0, 0.882492113564669, 0.860480107943366, 0.868191135364954, 0.93524367875453, 15216, 3804, 12, "{'g': 0.9347120843471208, 'h': 0.7862481315396114}", 0.478855878000104, 0.03557550000005),
    ('magic', 4, 'XGB', 'H_distance', 'D_c', 1.0, 0.881440588853838, 0.859498143359555, 0.8670632443823, 0.933640106343128, 15216, 3804, 12, "{'g': 0.9334955393349554, 'h': 0.7855007473841554}", 0.408142789000522, 0.033223121999981),
    ('adult', 0, 'SVM', 'X', 'X', 0.0, 0.8555, 0.76176613094582, 0.783381379193519, 0.899745239858785, 16000, 4000, 123, "{'<=50K': 0.9415050936575747, '>50K': 0.5820271682340648}", 19.367292719000037, 6.86999797000044),
    ('adult', 0, 'SVM', 'H_local', 'L_d', 0.5, 0.85625, 0.762617220054867, 0.784412438127542, 0.899404598181894, 16000, 4000, 125, "{'<=50K': 0.9421623397962537, '>50K': 0.5830721003134797}", 19.920913055999332, 7.317911596999693),
    ('adult', 0, 'SVM', 'H_distance', 'D_d', 0.5, 0.8565, 0.762781531589536, 0.784694155046465, 0.899331456370223, 16000, 4000, 125, "{'<=50K': 0.9424909628655932, '>50K': 0.5830721003134797}", 19.6795724829999, 7.384817365000345),
    ('adult', 0, 'kNN', 'X', 'X', 0.0, 0.829, 0.740051254210376, 0.752284397792144, 0.844355598318906, 16000, 4000, 123, "{'<=50K': 0.9106145251396648, '>50K': 0.5694879832810867}", 0.011001093000232, 1.808978148000278),
    ('adult', 0, 'kNN', 'H_local', 'L_b', 1.0, 0.834, 0.744053793913846, 0.757960952248685, 0.839788870838085, 16000, 4000, 125, "{'<=50K': 0.9165297403877752, '>50K': 0.5715778474399164}", 0.007546456999989, 1.768364503000157),
    ('adult', 0, 'kNN', 'H_distance', 'D_c', 1.0, 0.82375, 0.733377321436972, 0.744987258858098, 0.842444296329414, 16000, 4000, 125, "{'<=50K': 0.9066710483075912, '>50K': 0.5600835945663531}", 0.006244881000384, 1.756709987000249),
    ('adult', 0, 'RF', 'X', 'X', 0.0, 0.836, 0.75360583980707, 0.764502820940294, 0.879164061204244, 16000, 4000, 123, "{'<=50K': 0.9116003943476833, '>50K': 0.5956112852664577}", 2.217282985000565, 0.207457851000072),
    ('adult', 0, 'RF', 'H_local', 'L_a', 0.5, 0.8525, 0.765883019115424, 0.78315512237218, 0.900543790483392, 16000, 4000, 125, "{'<=50K': 0.9319750246467302, '>50K': 0.599791013584117}", 2.641260099999272, 0.347930392999842),
    ('adult', 0, 'RF', 'H_distance', 'D_d', 0.5, 0.85075, 0.766523610897924, 0.782116291323657, 0.896860087268826, 16000, 4000, 125, "{'<=50K': 0.9280315478146566, '>50K': 0.6050156739811913}", 4.173447853999278, 0.236190733000512),
    ('adult', 0, 'XGB', 'X', 'X', 0.0, 0.85425, 0.771689208423602, 0.787399907247284, 0.909845334256362, 16000, 4000, 123, "{'<=50K': 0.9300032862306934, '>50K': 0.61337513061651}", 0.56524724800056, 0.042234319000272),
    ('adult', 0, 'XGB', 'H_local', 'L_d', 0.5, 0.85725, 0.772944637829563, 0.790399469795086, 0.90757622115062, 16000, 4000, 125, "{'<=50K': 0.9346040092014459, '>50K': 0.6112852664576802}", 0.583761041999424, 0.043342424000002),
    ('adult', 0, 'XGB', 'H_distance', 'D_a', 0.5, 0.85475, 0.772017831492941, 0.787955720701918, 0.909316000440911, 16000, 4000, 125, "{'<=50K': 0.9306605323693723, '>50K': 0.61337513061651}", 0.629356165999525, 0.03589336100049),
    ('adult', 1, 'SVM', 'X', 'X', 0.0, 0.8505, 0.761703290797764, 0.779480229738824, 0.890589808014763, 16000, 4000, 123, "{'<=50K': 0.9319750246467302, '>50K': 0.5914315569487983}", 17.6537389719997, 7.95200568600012),
    ('adult', 1, 'SVM', 'H_local', 'L_a', 0.5, 0.85075, 0.761509447827396, 0.779572031900026, 0.89089679759051, 16000, 4000, 125, "{'<=50K': 0.9326322707854091, '>50K': 0.5903866248693835}", 19.18206861100043, 7.503225297999961),
    ('adult', 1, 'SVM', 'H_distance', 'D_a', 0.5, 0.8505, 0.761345136292727, 0.779295398715042, 0.890903665366253, 16000, 4000, 125, "{'<=50K': 0.9323036477160697, '>50K': 0.5903866248693835}", 19.04527924499962, 6.957500817999971),
    ('adult', 1, 'kNN', 'X', 'X', 0.0, 0.81575, 0.723105189257013, 0.733839868205592, 0.829547128565792, 16000, 4000, 123, "{'<=50K': 0.9007558330594808, '>50K': 0.5454545454545454}", 0.006301151000116, 1.626495722999607),
    ('adult', 1, 'kNN', 'H_local', 'L_b', 1.0, 0.81575, 0.726328579802352, 0.735738080940342, 0.839606188003301, 16000, 4000, 125, "{'<=50K': 0.8977982254354255, '>50K': 0.554858934169279}", 0.009118259000388, 1.645714575999591),
    ('adult', 1, 'kNN', 'H_distance', 'D_b', 1.0, 0.8185, 0.730284933713945, 0.739784946236559, 0.839784063395064, 16000, 4000, 125, "{'<=50K': 0.8994413407821229, '>50K': 0.5611285266457681}", 0.005999775999953, 1.654114721999576),
    ('adult', 1, 'RF', 'X', 'X', 0.0, 0.82775, 0.746750941142818, 0.755064873592234, 0.869627124417656, 16000, 4000, 123, "{'<=50K': 0.9020703253368386, '>50K': 0.5914315569487983}", 2.113579825999296, 0.182752435999646),
    ('adult', 1, 'RF', 'H_local', 'L_d', 0.5, 0.83925, 0.753234808222513, 0.766662048897728, 0.889779925560179, 16000, 4000, 125, "{'<=50K': 0.9181728557344726, '>50K': 0.5882967607105538}", 2.275105757999881, 0.18965276400013),
    ('adult', 1, 'RF', 'H_distance', 'D_d', 0.5, 0.842, 0.757549316639144, 0.770931829022357, 0.891738786896696, 16000, 4000, 125, "{'<=50K': 0.9194873480118304, '>50K': 0.5956112852664577}", 2.257777151000482, 0.278795723999792),
    ('adult', 1, 'XGB', 'X', 'X', 0.0, 0.84675, 0.765327244363359, 0.778443591530582, 0.902340915701143, 16000, 4000, 123, "{'<=50K': 0.9214590864278672, '>50K': 0.6091954022988506}", 0.501195976000417, 0.037837134000256),
    ('adult', 1, 'XGB', 'H_local', 'L_b', 1.0, 0.85, 0.767821448819103, 0.782178102800318, 0.900105626390939, 16000, 4000, 125, "{'<=50K': 0.9254025632599409, '>50K': 0.6102403343782654}", 0.651272453000274, 0.034697778999544),
    ('adult', 1, 'XGB', 'H_distance', 'D_b', 1.0, 0.84725, 0.767088485452849, 0.779696271106995, 0.899036313707634, 16000, 4000, 125, "{'<=50K': 0.9208018402891883, '>50K': 0.61337513061651}", 0.577706754000246, 0.045669799000279),
    ('adult', 2, 'SVM', 'X', 'X', 0.0, 0.86075, 0.774170535799826, 0.793821282844348, 0.903155433904354, 16000, 4000, 123, "{'<=50K': 0.9401906013802169, '>50K': 0.6081504702194357}", 18.293238762999863, 7.981418778999796),
    ('adult', 2, 'SVM', 'H_local', 'L_c', 1.0, 0.862, 0.773559475453024, 0.794542268461792, 0.901082739184884, 16000, 4000, 125, "{'<=50K': 0.9431482090042721, '>50K': 0.6039707419017764}", 19.08796221800003, 8.364119468000354),
    ('adult', 2, 'SVM', 'H_distance', 'D_c', 1.0, 0.8625, 0.774246253027402, 0.795286680532582, 0.901077588353076, 16000, 4000, 125, "{'<=50K': 0.9434768320736115, '>50K': 0.6050156739811913}", 19.674914489000003, 8.25809804200071),
    ('adult', 2, 'kNN', 'X', 'X', 0.0, 0.82475, 0.73116933153535, 0.744369356741588, 0.845548187576812, 16000, 4000, 123, "{'<=50K': 0.9106145251396648, '>50K': 0.5517241379310345}", 0.010671473999537, 1.654545590000453),
    ('adult', 2, 'kNN', 'H_local', 'L_d', 0.5, 0.82525, 0.735795808665141, 0.747360636998167, 0.848667359625239, 16000, 4000, 125, "{'<=50K': 0.9073282944462702, '>50K': 0.5642633228840125}", 0.010077855000418, 1.630755617999966),
    ('adult', 2, 'kNN', 'H_distance', 'D_d', 0.5, 0.82675, 0.737139832378198, 0.749126081791956, 0.847286593311954, 16000, 4000, 125, "{'<=50K': 0.9089714097929674, '>50K': 0.5653082549634274}", 0.00681453299967, 1.637934045000293),
    ('adult', 2, 'RF', 'X', 'X', 0.0, 0.83675, 0.756964010451381, 0.766775698134893, 0.88381989807534, 16000, 4000, 123, "{'<=50K': 0.9099572790009859, '>50K': 0.6039707419017764}", 2.147684140999445, 0.189566113999717),
    ('adult', 2, 'RF', 'H_local', 'L_a', 0.5, 0.84575, 0.76001398965919, 0.775001274050727, 0.897128273911621, 16000, 4000, 125, "{'<=50K': 0.9244166940519224, '>50K': 0.5956112852664577}", 2.284275023000191, 0.201599173999966),
    ('adult', 2, 'RF', 'H_distance', 'D_a', 0.5, 0.84625, 0.757477376688228, 0.774060677933691, 0.895344369162176, 16000, 4000, 125, "{'<=50K': 0.9277029247453171, '>50K': 0.587251828631139}", 2.24721540200062, 0.186292185000639),
    ('adult', 2, 'XGB', 'X', 'X', 0.0, 0.8495, 0.774655915850517, 0.785074840011068, 0.902699070206181, 16000, 4000, 123, "{'<=50K': 0.9181728557344726, '>50K': 0.6311389759665622}", 0.680564659000083, 0.034545316000731),
    ('adult', 2, 'XGB', 'H_local', 'L_a', 0.5, 0.853, 0.776239968325818, 0.78857925257732, 0.904523666526907, 16000, 4000, 125, "{'<=50K': 0.923430824843904, '>50K': 0.6290491118077325}", 0.63657215100011, 0.034063306999997),
    ('adult', 2, 'XGB', 'H_distance', 'D_c', 1.0, 0.85325, 0.770315653274847, 0.785941244518277, 0.902845010440736, 16000, 4000, 125, "{'<=50K': 0.9293460400920145, '>50K': 0.6112852664576802}", 0.582740816999831, 0.034538730000349),
    ('adult', 3, 'SVM', 'X', 'X', 0.0, 0.85325, 0.755273164063265, 0.778178152985464, 0.88750617670581, 16000, 4000, 123, "{'<=50K': 0.9431482090042721, '>50K': 0.567398119122257}", 18.80068458200003, 6.819197514001644),
    ('adult', 3, 'SVM', 'H_local', 'L_d', 0.5, 0.854, 0.755407944162236, 0.778825076388668, 0.8863592581566, 16000, 4000, 125, "{'<=50K': 0.94446270128163, '>50K': 0.5663531870428422}", 19.41921536100017, 6.904882258000725),
    ('adult', 3, 'SVM', 'H_distance', 'D_a', 0.5, 0.854, 0.755766098667274, 0.779020158734663, 0.886886359944934, 16000, 4000, 125, "{'<=50K': 0.9441340782122905, '>50K': 0.567398119122257}", 19.298788969999805, 6.948122832000081),
    ('adult', 3, 'kNN', 'X', 'X', 0.0, 0.828, 0.729365681930642, 0.745437767489221, 0.83193213538721, 16000, 4000, 123, "{'<=50K': 0.918501478803812, '>50K': 0.5402298850574713}", 0.015970346001268, 2.814973767999618),
    ('adult', 3, 'kNN', 'H_local', 'L_d', 0.5, 0.83125, 0.737232203961951, 0.752223541351459, 0.832551093676118, 16000, 4000, 125, "{'<=50K': 0.9175156095957936, '>50K': 0.5569487983281086}", 0.010172698999668, 1.950865985998462),
    ('adult', 3, 'kNN', 'H_distance', 'D_d', 0.5, 0.832, 0.737008829555885, 0.752605647880526, 0.835023149555088, 16000, 4000, 125, "{'<=50K': 0.919158724942491, '>50K': 0.554858934169279}", 0.006691143998978, 1.654976366000483),
    ('adult', 3, 'RF', 'X', 'X', 0.0, 0.835, 0.7454273490626, 0.759419018801404, 0.871723856352229, 16000, 4000, 123, "{'<=50K': 0.9171869865264541, '>50K': 0.5736677115987461}", 2.423594276999211, 0.302092780999374),
    ('adult', 3, 'RF', 'H_local', 'L_c', 1.0, 0.84475, 0.75183549891472, 0.769936924373432, 0.884557325495828, 16000, 4000, 125, "{'<=50K': 0.9300032862306934, '>50K': 0.5736677115987461}", 3.736107534999974, 0.188566565999281),
    ('adult', 3, 'RF', 'H_distance', 'D_c', 1.0, 0.84325, 0.752282247726852, 0.769075891992706, 0.884014084434495, 16000, 4000, 125, "{'<=50K': 0.9267170555372988, '>50K': 0.5778474399164054}", 2.339687763998882, 0.187767354000243),
    ('adult', 3, 'XGB', 'X', 'X', 0.0, 0.8505, 0.765642990353179, 0.781482585842995, 0.894931959228763, 16000, 4000, 123, "{'<=50K': 0.928360170883996, '>50K': 0.6029258098223615}", 0.527104382001198, 0.035079682998912),
    ('adult', 3, 'XGB', 'H_local', 'L_a', 0.5, 0.85275, 0.764256558124905, 0.78252584051778, 0.894484523639056, 16000, 4000, 125, "{'<=50K': 0.933946763062767, '>50K': 0.5945663531870429}", 0.564881407999564, 0.036459438000747),
    ('adult', 3, 'XGB', 'H_distance', 'D_c', 1.0, 0.85, 0.765314367283839, 0.780931632048388, 0.891433857653672, 16000, 4000, 125, "{'<=50K': 0.9277029247453171, '>50K': 0.6029258098223615}", 0.59738360800111, 0.037490768998396),
    ('adult', 4, 'SVM', 'X', 'X', 0.0, 0.85025, 0.747081224718932, 0.771422007920285, 0.895324537889176, 16000, 4000, 123, "{'<=50K': 0.9451019066403682, '>50K': 0.5490605427974948}", 19.124542518000453, 7.006961111999772),
    ('adult', 4, 'SVM', 'H_local', 'L_d', 0.5, 0.85, 0.746559304050873, 0.770937723693629, 0.894189420486193, 16000, 4000, 125, "{'<=50K': 0.9451019066403682, '>50K': 0.5480167014613778}", 19.967266457000733, 7.012539172999823),
    ('adult', 4, 'SVM', 'H_distance', 'D_b', 1.0, 0.84975, 0.74675249362097, 0.77086411393658, 0.891716388103091, 16000, 4000, 125, "{'<=50K': 0.9444444444444444, '>50K': 0.5490605427974948}", 19.705559532001644, 7.018811002000803),
    ('adult', 4, 'kNN', 'X', 'X', 0.0, 0.823, 0.733098486189862, 0.74441531212197, 0.840741106760056, 16000, 4000, 123, "{'<=50K': 0.9056541748849442, '>50K': 0.5605427974947808}", 0.006284446000791, 1.629141067998717),
    ('adult', 4, 'kNN', 'H_local', 'L_d', 0.5, 0.82175, 0.736567319873888, 0.74554523491073, 0.837060210634966, 16000, 4000, 125, "{'<=50K': 0.9000657462195923, '>50K': 0.5730688935281837}", 0.006329686000754, 1.678070972999194),
    ('adult', 4, 'kNN', 'H_distance', 'D_b', 1.0, 0.81875, 0.726728720666411, 0.73796346469767, 0.83781272347195, 16000, 4000, 125, "{'<=50K': 0.903353057199211, '>50K': 0.5501043841336117}", 0.006583013999261, 1.668182518000322),
    ('adult', 4, 'RF', 'X', 'X', 0.0, 0.8245, 0.734084679483748, 0.745970263322448, 0.874115033923128, 16000, 4000, 123, "{'<=50K': 0.9076265614727154, '>50K': 0.5605427974947808}", 2.076298403999317, 0.188104269000178),
    ('adult', 4, 'RF', 'H_local', 'L_d', 0.5, 0.84525, 0.759168783859646, 0.774271942686224, 0.889784149259017, 16000, 4000, 125, "{'<=50K': 0.9243918474687706, '>50K': 0.593945720250522}", 2.279183451999415, 0.187618830999782),
    ('adult', 4, 'RF', 'H_distance', 'D_d', 0.5, 0.839, 0.752199204182503, 0.766014814459558, 0.891496604942084, 16000, 4000, 125, "{'<=50K': 0.9188034188034188, '>50K': 0.5855949895615866}", 2.286292298998887, 0.186035998000079),
    ('adult', 4, 'XGB', 'X', 'X', 0.0, 0.84175, 0.760800772483766, 0.772489383961095, 0.902441497531428, 16000, 4000, 123, "{'<=50K': 0.9161735700197239, '>50K': 0.605427974947808}", 0.522462029999588, 0.035598399001174),
    ('adult', 4, 'XGB', 'H_local', 'L_b', 1.0, 0.83825, 0.751348552416482, 0.765020164411432, 0.900194253313733, 16000, 4000, 125, "{'<=50K': 0.9181459566074951, '>50K': 0.5845511482254697}", 0.591714121999758, 0.038218992000111),
    ('adult', 4, 'XGB', 'H_distance', 'D_a', 0.5, 0.84775, 0.767605986611928, 0.780417396242487, 0.902364290332012, 16000, 4000, 125, "{'<=50K': 0.9214332675871137, '>50K': 0.6137787056367432}", 0.647889432999364, 0.03495965699949),
    ('bank', 0, 'SVM', 'X', 'X', 0.0, 0.894, 0.586861515230711, 0.616844041970036, 0.91449059151494, 16000, 4000, 51, "{'1': 0.9878255945639864, '2': 0.1858974358974359}", 6.34561619699889, 2.60903770799996),
    ('bank', 0, 'SVM', 'H_local', 'L_c', 1.0, 0.89475, 0.590066643435839, 0.621300625461146, 0.91297998277047, 16000, 4000, 53, "{'1': 0.9878255945639864, '2': 0.19230769230769232}", 5.224893785998575, 4.06400800099982),
    ('bank', 0, 'SVM', 'H_distance', 'D_a', 0.5, 0.8945, 0.588998267367463, 0.61981981981982, 0.915079226800631, 16000, 4000, 53, "{'1': 0.9878255945639864, '2': 0.19017094017094016}", 5.468181383999763, 2.677016441000887),
    ('bank', 0, 'kNN', 'X', 'X', 0.0, 0.8875, 0.607278024605318, 0.636438845782206, 0.772010603904715, 16000, 4000, 51, "{'1': 0.9731030577576444, '2': 0.24145299145299146}", 0.007847097000194, 1.023502143001679),
    ('bank', 0, 'kNN', 'H_local', 'L_b', 1.0, 0.888, 0.607561150313132, 0.637079755774118, 0.766731640386793, 16000, 4000, 53, "{'1': 0.9736693091732729, '2': 0.24145299145299146}", 0.00943461299903, 1.048789931001011),
    ('bank', 0, 'kNN', 'H_distance', 'D_b', 1.0, 0.88875, 0.61076627851826, 0.640960442917652, 0.770320621715016, 16000, 4000, 53, "{'1': 0.9736693091732729, '2': 0.24786324786324787}", 0.007376034000117, 1.04642372499984),
    ('bank', 0, 'RF', 'X', 'X', 0.0, 0.903, 0.652200636911849, 0.69310692850657, 0.929470240342268, 16000, 4000, 51, "{'1': 0.9796149490373726, '2': 0.3247863247863248}", 2.353763070999776, 0.213966116998563),
    ('bank', 0, 'RF', 'H_local', 'L_b', 1.0, 0.9015, 0.655058512646282, 0.693954672667434, 0.926734265954255, 16000, 4000, 53, "{'1': 0.9767836919592299, '2': 0.3333333333333333}", 3.448893311000575, 0.143178357000579),
    ('bank', 0, 'RF', 'H_distance', 'D_d', 0.5, 0.9045, 0.653050014035292, 0.695460042683428, 0.924807438220519, 16000, 4000, 53, "{'1': 0.9813137032842583, '2': 0.3247863247863248}", 2.266197441998884, 0.134081515001526),
    ('bank', 0, 'XGB', 'X', 'X', 0.0, 0.90825, 0.727464887572475, 0.752531620069955, 0.929088504612287, 16000, 4000, 51, "{'1': 0.9634767836919592, '2': 0.49145299145299143}", 0.410016349000216, 0.032213391001278),
    ('bank', 0, 'XGB', 'H_local', 'L_b', 1.0, 0.9045, 0.720707378691524, 0.74378648695055, 0.930473884678302, 16000, 4000, 53, "{'1': 0.9606455266138165, '2': 0.4807692307692308}", 0.397417042000598, 0.031706769999801),
    ('bank', 0, 'XGB', 'H_distance', 'D_d', 0.5, 0.91125, 0.734724521106175, 0.760623229222981, 0.930879516701997, 16000, 4000, 53, "{'1': 0.9651755379388448, '2': 0.5042735042735043}", 0.407278389999192, 0.045480253998903),
    ('bank', 1, 'SVM', 'X', 'X', 0.0, 0.8965, 0.601252528772348, 0.635927452828861, 0.896264676559127, 16000, 4000, 51, "{'1': 0.9866930917327293, '2': 0.21581196581196582}", 9.498200308999005, 4.020364743000755),
    ('bank', 1, 'SVM', 'H_local', 'L_a', 0.5, 0.89675, 0.602320904840724, 0.637346385351077, 0.895715969257872, 16000, 4000, 53, "{'1': 0.9866930917327293, '2': 0.21794871794871795}", 9.032470830999957, 6.259589624),
    ('bank', 1, 'SVM', 'H_distance', 'D_d', 0.5, 0.89675, 0.602320904840724, 0.637346385351077, 0.896447377336392, 16000, 4000, 53, "{'1': 0.9866930917327293, '2': 0.21794871794871795}", 8.41249879499992, 5.273404116000165),
    ('bank', 1, 'kNN', 'X', 'X', 0.0, 0.889, 0.593298390297258, 0.621882768329105, 0.746581317575089, 16000, 4000, 51, "{'1': 0.9793318233295584, '2': 0.20726495726495728}", 0.01417227499951, 1.077116921000197),
    ('bank', 1, 'kNN', 'H_local', 'L_b', 1.0, 0.8885, 0.604137023163071, 0.633758589428598, 0.756749946762688, 16000, 4000, 53, "{'1': 0.9753680634201586, '2': 0.2329059829059829}", 0.00688971099953, 1.246263224000359),
    ('bank', 1, 'kNN', 'H_distance', 'D_b', 1.0, 0.88925, 0.608268964582668, 0.638694660082427, 0.755079021111014, 16000, 4000, 53, "{'1': 0.9750849377123443, '2': 0.24145299145299146}", 0.009305018000305, 1.826643882999633),
    ('bank', 1, 'RF', 'X', 'X', 0.0, 0.90425, 0.67422515511417, 0.712392881836465, 0.920594128408398, 16000, 4000, 51, "{'1': 0.9745186862967158, '2': 0.37393162393162394}", 2.051772897000774, 0.166900153000824),
    ('bank', 1, 'RF', 'H_local', 'L_b', 1.0, 0.90375, 0.661893457618259, 0.702088418222981, 0.914807897997309, 16000, 4000, 53, "{'1': 0.9776330690826727, '2': 0.34615384615384615}", 2.847019724998972, 0.169493511000837),
    ('bank', 1, 'RF', 'H_distance', 'D_d', 0.5, 0.90225, 0.659190454065879, 0.698213924262886, 0.914858715432045, 16000, 4000, 53, "{'1': 0.9765005662514157, '2': 0.3418803418803419}", 3.551269689000037, 0.240418794001016),
    ('bank', 1, 'XGB', 'X', 'X', 0.0, 0.90625, 0.717064252596529, 0.743842616903826, 0.924292306724357, 16000, 4000, 51, "{'1': 0.9640430351075878, '2': 0.4700854700854701}", 0.423187668000537, 0.034658493999814),
    ('bank', 1, 'XGB', 'H_local', 'L_c', 1.0, 0.90225, 0.703677488360388, 0.730565531579218, 0.922445939928952, 16000, 4000, 53, "{'1': 0.9629105322763307, '2': 0.4444444444444444}", 0.427447468000537, 0.041400297001019),
    ('bank', 1, 'XGB', 'H_distance', 'D_a', 0.5, 0.901, 0.705750113734259, 0.730377287963184, 0.918621927965076, 16000, 4000, 53, "{'1': 0.9606455266138165, '2': 0.45085470085470086}", 0.454260512000474, 0.034387879999485),
    ('bank', 2, 'SVM', 'X', 'X', 0.0, 0.89425, 0.586076264870149, 0.615976032546712, 0.898065065675485, 16000, 4000, 51, "{'1': 0.9883918459796149, '2': 0.18376068376068377}", 4.799080418000813, 2.618788054998731),
    ('bank', 2, 'SVM', 'H_local', 'L_a', 0.5, 0.894, 0.585007888801773, 0.614472204264265, 0.898296164009641, 16000, 4000, 53, "{'1': 0.9883918459796149, '2': 0.18162393162393162}", 6.333526153999628, 2.63652020399968),
    ('bank', 2, 'SVM', 'H_distance', 'D_a', 0.5, 0.89425, 0.58514945165568, 0.614784883994927, 0.898197553987475, 16000, 4000, 53, "{'1': 0.9886749716874292, '2': 0.18162393162393162}", 4.945561677999649, 3.59568851900076),
    ('bank', 2, 'kNN', 'X', 'X', 0.0, 0.88775, 0.592590576027722, 0.620340209840249, 0.735436267677208, 16000, 4000, 51, "{'1': 0.977916194790487, '2': 0.20726495726495728}", 0.008353027998964, 1.023033075998683),
    ('bank', 2, 'kNN', 'H_local', 'L_b', 1.0, 0.8915, 0.616957535983584, 0.649365464598839, 0.740975973032881, 16000, 4000, 53, "{'1': 0.9753680634201586, '2': 0.25854700854700857}", 0.006200162000823, 1.04545687800055),
    ('bank', 2, 'kNN', 'H_distance', 'D_b', 1.0, 0.892, 0.619094288120336, 0.651915792628834, 0.740496534734926, 16000, 4000, 53, "{'1': 0.9753680634201586, '2': 0.26282051282051283}", 0.006177405000926, 1.048359726000854),
    ('bank', 2, 'RF', 'X', 'X', 0.0, 0.89925, 0.6602721394624, 0.695881132537153, 0.914060155743338, 16000, 4000, 51, "{'1': 0.9722536806342016, '2': 0.3482905982905983}", 1.722866189000342, 0.156461147998925),
    ('bank', 2, 'RF', 'H_local', 'L_d', 0.5, 0.9005, 0.662833580160874, 0.699283115124699, 0.9094508934189, 16000, 4000, 53, "{'1': 0.9731030577576444, '2': 0.3525641025641026}", 2.235823779999919, 0.145546574998662),
    ('bank', 2, 'RF', 'H_distance', 'D_d', 0.5, 0.9, 0.660696828024121, 0.697022717994048, 0.9102830289127, 16000, 4000, 53, "{'1': 0.9731030577576444, '2': 0.3482905982905983}", 2.167087851999895, 0.145759877001183),
    ('bank', 2, 'XGB', 'X', 'X', 0.0, 0.9, 0.70518386231863, 0.728828083106057, 0.922822835903244, 16000, 4000, 51, "{'1': 0.9595130237825594, '2': 0.45085470085470086}", 0.387510283000665, 0.031800611001017),
    ('bank', 2, 'XGB', 'H_local', 'L_d', 0.5, 0.8955, 0.691513972374674, 0.714780121402681, 0.91685904695531, 16000, 4000, 53, "{'1': 0.9578142695356738, '2': 0.4252136752136752}", 0.39657430599982, 0.031960923000952),
    ('bank', 2, 'XGB', 'H_distance', 'D_b', 1.0, 0.90125, 0.705891676588166, 0.730766458476435, 0.922665543843347, 16000, 4000, 53, "{'1': 0.9609286523216308, '2': 0.45085470085470086}", 0.440863299998455, 0.032047334998424),
    ('bank', 3, 'SVM', 'X', 'X', 0.0, 0.89225, 0.593285080969113, 0.623774566767903, 0.912897706923754, 16000, 4000, 51, "{'1': 0.9835787089467724, '2': 0.202991452991453}", 6.166126468999209, 2.57844595700044),
    ('bank', 3, 'SVM', 'H_local', 'L_d', 0.5, 0.89225, 0.593285080969113, 0.623774566767903, 0.913024750510594, 16000, 4000, 53, "{'1': 0.9835787089467724, '2': 0.202991452991453}", 4.96027500800119, 4.417971103001037),
    ('bank', 3, 'SVM', 'H_distance', 'D_a', 0.5, 0.8925, 0.592499830608551, 0.622978661469033, 0.912234660394343, 16000, 4000, 53, "{'1': 0.984144960362401, '2': 0.20085470085470086}", 4.830984768001144, 2.676274650000778),
    ('bank', 3, 'kNN', 'X', 'X', 0.0, 0.889, 0.594225203511727, 0.622961956521739, 0.756607778939319, 16000, 4000, 51, "{'1': 0.9790486976217441, '2': 0.2094017094017094}", 0.005814647998704, 1.041160353001032),
    ('bank', 3, 'kNN', 'H_local', 'L_b', 1.0, 0.8845, 0.598164764642681, 0.624727074235808, 0.752796168849396, 16000, 4000, 53, "{'1': 0.9719705549263873, '2': 0.22435897435897437}", 0.006445009999879, 1.045350413000051),
    ('bank', 3, 'kNN', 'H_distance', 'D_b', 1.0, 0.885, 0.599374703564964, 0.626351632355999, 0.754701520167262, 16000, 4000, 53, "{'1': 0.9722536806342016, '2': 0.2264957264957265}", 0.008290999001474, 1.039930064998771),
    ('bank', 3, 'RF', 'X', 'X', 0.0, 0.9055, 0.686981541171802, 0.723253513691996, 0.924592371577083, 16000, 4000, 51, "{'1': 0.9722536806342016, '2': 0.4017094017094017}", 1.678843173998757, 0.147230095999475),
    ('bank', 3, 'RF', 'H_local', 'L_b', 1.0, 0.90275, 0.675229404419665, 0.711421709878298, 0.92112529159528, 16000, 4000, 53, "{'1': 0.9722536806342016, '2': 0.3782051282051282}", 2.138531678998333, 0.143155165998905),
    ('bank', 3, 'RF', 'H_distance', 'D_b', 1.0, 0.90225, 0.669385399425037, 0.706385422449237, 0.91845979614949, 16000, 4000, 53, "{'1': 0.9733861834654587, '2': 0.36538461538461536}", 2.171313652999743, 0.17391668900018),
    ('bank', 3, 'XGB', 'X', 'X', 0.0, 0.909, 0.734377268635479, 0.757404332998542, 0.931402512801154, 16000, 4000, 51, "{'1': 0.9623442808607021, '2': 0.5064102564102564}", 0.888111674999891, 0.032382753999627),
    ('bank', 3, 'XGB', 'H_local', 'L_a', 0.5, 0.9075, 0.726113385796285, 0.750775290919329, 0.928919113163168, 16000, 4000, 53, "{'1': 0.9629105322763307, '2': 0.4893162393162393}", 0.421235967998655, 0.036439688999962),
    ('bank', 3, 'XGB', 'H_distance', 'D_c', 1.0, 0.90675, 0.725688697234564, 0.749556814597682, 0.928207064107404, 16000, 4000, 53, "{'1': 0.9620611551528879, '2': 0.4893162393162393}", 0.387049175000357, 0.033230363000257),
    ('bank', 4, 'SVM', 'X', 'X', 0.0, 0.8935, 0.596689449946529, 0.62868665773539, 0.90955406243452, 16000, 4000, 51, "{'1': 0.9844236760124611, '2': 0.208955223880597}", 6.113275842000803, 2.605778205999741),
    ('bank', 4, 'SVM', 'H_local', 'L_d', 0.5, 0.8935, 0.596689449946529, 0.62868665773539, 0.909448992445226, 16000, 4000, 53, "{'1': 0.9844236760124611, '2': 0.208955223880597}", 4.896760917999927, 3.693001695999556),
    ('bank', 4, 'SVM', 'H_distance', 'D_d', 0.5, 0.8935, 0.596689449946529, 0.62868665773539, 0.909553458584007, 16000, 4000, 53, "{'1': 0.9844236760124611, '2': 0.208955223880597}", 5.607551011000396, 2.695512607999262),
    ('bank', 4, 'kNN', 'X', 'X', 0.0, 0.89425, 0.619302142038925, 0.654066325626223, 0.777176141383144, 16000, 4000, 51, "{'1': 0.978476352308128, '2': 0.2601279317697228}", 0.009504867999567, 1.176683596000657),
    ('bank', 4, 'kNN', 'H_local', 'L_b', 1.0, 0.8935, 0.626273294288359, 0.660382141840681, 0.775983838544865, 16000, 4000, 53, "{'1': 0.9753610875106202, '2': 0.2771855010660981}", 0.01426914699914, 1.812709983998502),
    ('bank', 4, 'kNN', 'H_distance', 'D_b', 1.0, 0.89325, 0.628905176750064, 0.662700634371635, 0.778035722588659, 16000, 4000, 53, "{'1': 0.9742282639478901, '2': 0.2835820895522388}", 0.014583635000236, 1.80053744900033),
    ('bank', 4, 'RF', 'X', 'X', 0.0, 0.90425, 0.667493036093957, 0.707356525901717, 0.924935040781044, 16000, 4000, 51, "{'1': 0.9767771169640328, '2': 0.3582089552238806}", 1.732352826000351, 0.146863320000193),
    ('bank', 4, 'RF', 'H_local', 'L_b', 1.0, 0.90275, 0.668492408693274, 0.706446055972587, 0.92187351867921, 16000, 4000, 53, "{'1': 0.9745114698385726, '2': 0.3624733475479744}", 2.248962620000384, 0.146293968000464),
    ('bank', 4, 'RF', 'H_distance', 'D_d', 0.5, 0.90475, 0.675172203070097, 0.713894746683272, 0.924776530021334, 16000, 4000, 53, "{'1': 0.9750778816199377, '2': 0.3752665245202559}", 2.779273265001393, 0.223810568999397),
    ('bank', 4, 'XGB', 'X', 'X', 0.0, 0.9065, 0.728859646421371, 0.751263633945198, 0.926944353363659, 16000, 4000, 51, "{'1': 0.9609175870858114, '2': 0.4968017057569296}", 0.350467988000673, 0.032216392000919),
    ('bank', 4, 'XGB', 'H_local', 'L_a', 0.5, 0.908, 0.72231330300796, 0.749441520127404, 0.931952689519993, 16000, 4000, 53, "{'1': 0.9648824695553667, '2': 0.47974413646055436}", 0.38729387300009, 0.032236886001556),
    ('bank', 4, 'XGB', 'H_distance', 'D_b', 1.0, 0.90625, 0.724095567797618, 0.74821395569472, 0.928203381683644, 16000, 4000, 53, "{'1': 0.9620504106485415, '2': 0.4861407249466951}", 0.435618859000897, 0.032318484998541),
    ('shuttle', 0, 'SVM', 'X', 'X', 0.0, 0.99025, 0.471309886664415, 0.494947603129425, None, 16000, 4000, 9, "{'1': 0.9984091632198536, '2': 0.0, '3': 0.3333333333333333, '4': 0.9674267100977199, '5': 1.0, '6': 0.0, '7': 0.0}", 1.076295937999021, 0.407296690000294),
    ('shuttle', 0, 'SVM', 'H_local', 'L_c', 1.0, 0.99675, 0.83231716690797, 0.79519686138982, None, 16000, 4000, 16, "{'1': 0.9977728285077951, '2': 1.0, '3': 0.8333333333333334, '4': 0.995114006514658, '5': 1.0, '6': 0.0, '7': 1.0}", 0.171316866999405, 0.050930352999785),
    ('shuttle', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.9965, 0.689460024050827, 0.699642009737407, None, 16000, 4000, 16, "{'1': 0.9977728285077951, '2': 1.0, '3': 0.8333333333333334, '4': 0.995114006514658, '5': 1.0, '6': 0.0, '7': 0.0}", 0.157188441999096, 0.048736196000391),
    ('shuttle', 0, 'kNN', 'X', 'X', 0.0, 0.9975, 0.607006499704559, 0.645612929418818, None, 16000, 4000, 9, "{'1': 0.9990454979319122, '2': 0.5, '3': 0.75, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.041539306999766, 0.129515818998698),
    ('shuttle', 0, 'kNN', 'H_local', 'L_c', 1.0, 0.9975, 0.844312833771597, 0.796600809267937, None, 16000, 4000, 16, "{'1': 0.9984091632198536, '2': 1.0, '3': 0.9166666666666666, '4': 0.995114006514658, '5': 1.0, '6': 0.0, '7': 1.0}", 0.008630502999949, 0.380150910999873),
    ('shuttle', 0, 'kNN', 'H_distance', 'D_c', 1.0, 0.99775, 0.84435828625103, 0.802317149831733, None, 16000, 4000, 16, "{'1': 0.9987273305758829, '2': 1.0, '3': 0.9166666666666666, '4': 0.995114006514658, '5': 1.0, '6': 0.0, '7': 1.0}", 0.006360581999616, 0.374860003999856),
    ('shuttle', 0, 'RF', 'X', 'X', 0.0, 0.99975, 0.857142857142857, 0.857026618621411, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 1.349759558999722, 0.069635018999179),
    ('shuttle', 0, 'RF', 'H_local', 'L_d', 0.5, 0.9995, 0.856910190786412, 0.856910190786412, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 1.0, '4': 0.998371335504886, '5': 1.0, '6': 0.0, '7': 1.0}", 1.446746289000657, 0.069281194000723),
    ('shuttle', 0, 'RF', 'H_distance', 'D_c', 1.0, 0.9995, 0.857097404663424, 0.85128960305146, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 1.0, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 1.14559851499871, 0.06395536799937),
    ('shuttle', 0, 'XGB', 'X', 'X', 0.0, 0.9995, 0.856910190786412, 0.856910190786412, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 1.0, '4': 0.998371335504886, '5': 1.0, '6': 0.0, '7': 1.0}", 0.579910962000213, 0.029447344999426),
    ('shuttle', 0, 'XGB', 'H_local', 'L_b', 1.0, 0.99975, 0.999954547520567, 0.994262984430049, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 1.0, '4': 1.0, '5': 1.0, '6': 1.0, '7': 1.0}", 0.695486034999703, 0.030632768999567),
    ('shuttle', 0, 'XGB', 'H_distance', 'D_d', 0.5, 0.99925, 0.85686473830698, 0.835416397710602, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 1.0, '4': 0.998371335504886, '5': 1.0, '6': 0.0, '7': 1.0}", 0.703363066000748, 0.030432604000452),
    ('shuttle', 1, 'SVM', 'X', 'X', 0.0, 0.99275, 0.46062613101701, 0.482065352285433, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.0, '3': 0.25, '4': 0.9788273615635179, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.944059393999851, 0.363649094999346),
    ('shuttle', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.9975, 0.617901913220376, 0.633672162208796, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 0.5, '3': 0.8333333333333334, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.169039133999831, 0.049647137000647),
    ('shuttle', 1, 'SVM', 'H_distance', 'D_c', 1.0, 0.9975, 0.617901913220376, 0.633672162208796, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 0.5, '3': 0.8333333333333334, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.172504359999948, 0.052034465999895),
    ('shuttle', 1, 'kNN', 'X', 'X', 0.0, 0.99825, 0.749365079365079, 0.788545012972073, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.5, '3': 0.75, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 1.0}", 0.053502247001234, 0.12194283899953),
    ('shuttle', 1, 'kNN', 'H_local', 'L_c', 1.0, 0.998, 0.903616198934662, 0.871835438221784, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 0.5, '3': 0.8333333333333334, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 1.0, '7': 1.0}", 0.009075808999114, 0.636522598999363),
    ('shuttle', 1, 'kNN', 'H_distance', 'D_c', 1.0, 0.9975, 0.748854294172757, 0.753948214586592, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 0.5, '3': 0.75, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 1.0, '7': 0.0}", 0.008932008000556, 0.629683332999775),
    ('shuttle', 1, 'RF', 'X', 'X', 0.0, 0.999, 0.642857142857143, 0.660790704408398, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.5, '3': 1.0, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.802360888001203, 0.066151408998849),
    ('shuttle', 1, 'RF', 'H_local', 'L_d', 0.5, 0.99875, 0.642222222222222, 0.660449828878599, None, 16000, 4000, 16, "{'1': 1.0, '2': 0.5, '3': 1.0, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.824715826000102, 0.051875017001294),
    ('shuttle', 1, 'RF', 'H_distance', 'D_c', 1.0, 0.999, 0.642857142857143, 0.666482281948914, None, 16000, 4000, 16, "{'1': 1.0, '2': 0.5, '3': 1.0, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.749644969000656, 0.05497215899959),
    ('shuttle', 1, 'XGB', 'X', 'X', 0.0, 0.9995, 0.845238095238095, 0.85079271587227, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.589113676000124, 0.029840201001207),
    ('shuttle', 1, 'XGB', 'H_local', 'L_a', 0.5, 0.9985, 0.63031746031746, 0.659907539778895, None, 16000, 4000, 16, "{'1': 1.0, '2': 0.5, '3': 0.9166666666666666, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.665344036000533, 0.029716594999627),
    ('shuttle', 1, 'XGB', 'H_distance', 'D_a', 0.5, 0.9985, 0.63031746031746, 0.659907539778895, None, 16000, 4000, 16, "{'1': 1.0, '2': 0.5, '3': 0.9166666666666666, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.649050394000369, 0.043895773998884),
    ('shuttle', 2, 'SVM', 'X', 'X', 0.0, 0.98775, 0.458406584289271, 0.476037687259096, None, 16000, 4000, 9, "{'1': 0.9958638243716195, '2': 0.0, '3': 0.25, '4': 0.9674267100977199, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.957424862999687, 0.573493960000633),
    ('shuttle', 2, 'SVM', 'H_local', 'L_c', 1.0, 0.9985, 0.689795817361837, 0.695104191041724, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.8333333333333334, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.260067336001157, 0.075831010000911),
    ('shuttle', 2, 'SVM', 'H_distance', 'D_c', 1.0, 0.99825, 0.654081531647551, 0.669520044339565, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 0.75, '3': 0.8333333333333334, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.260815011999512, 0.076247539000178),
    ('shuttle', 2, 'kNN', 'X', 'X', 0.0, 0.998, 0.64217676974279, 0.667310161928405, None, 16000, 4000, 9, "{'1': 0.9996818326439707, '2': 0.75, '3': 0.75, '4': 1.0, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.029830937999577, 0.094636255000296),
    ('shuttle', 2, 'kNN', 'H_local', 'L_c', 1.0, 0.998, 0.689330484648947, 0.666299717023876, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.8333333333333334, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.008952455000326, 0.38291491200107),
    ('shuttle', 2, 'kNN', 'H_distance', 'D_c', 1.0, 0.998, 0.689330484648947, 0.666299717023876, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.8333333333333334, '4': 0.996742671009772, '5': 0.9955555555555555, '6': 0.0, '7': 0.0}", 0.006969215000936, 0.394185538998499),
    ('shuttle', 2, 'RF', 'X', 'X', 0.0, 0.9995, 0.845238095238095, 0.850886238996096, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 1.0, '7': 0.0}", 0.828343082001084, 0.053451335999853),
    ('shuttle', 2, 'RF', 'H_local', 'L_d', 0.5, 0.9995, 0.988049785615805, 0.993627128874898, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 1.0, '7': 1.0}", 0.790353800000958, 0.053121173999898),
    ('shuttle', 2, 'RF', 'H_distance', 'D_d', 0.5, 0.99925, 0.845192642758662, 0.845076404237216, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 1.0, '7': 0.0}", 0.793575161000263, 0.052697394999996),
    ('shuttle', 2, 'XGB', 'X', 'X', 0.0, 0.9995, 0.988049785615805, 0.993426610982026, None, 16000, 4000, 9, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 1.0, '7': 1.0}", 0.591041401001348, 0.029433785999572),
    ('shuttle', 2, 'XGB', 'H_local', 'L_b', 1.0, 0.99875, 0.987351786546471, 0.954115717793582, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.9166666666666666, '4': 0.995114006514658, '5': 1.0, '6': 1.0, '7': 1.0}", 0.674599650001255, 0.02901269799986),
    ('shuttle', 2, 'XGB', 'H_distance', 'D_d', 0.5, 0.999, 0.987584452902916, 0.964622136500553, None, 16000, 4000, 16, "{'1': 0.9996818326439707, '2': 1.0, '3': 0.9166666666666666, '4': 0.996742671009772, '5': 1.0, '6': 1.0, '7': 1.0}", 0.683421683001143, 0.031214155998896),
    ('shuttle', 3, 'SVM', 'X', 'X', 0.0, 0.993, 0.449588956103614, 0.46397938088112, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.0, '3': 0.16666666666666666, '4': 0.9804560260586319, '5': 1.0, '6': 0.0, '7': 0.0}", 0.966982346000805, 0.361914688000979),
    ('shuttle', 3, 'SVM', 'H_local', 'L_c', 1.0, 0.99825, 0.797573580673517, 0.819273625867623, None, 16000, 4000, 16, "{'1': 0.9996817313812858, '2': 1.0, '3': 0.5833333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.167440230001375, 0.04504676200122),
    ('shuttle', 3, 'SVM', 'H_distance', 'D_c', 1.0, 0.998, 0.654716437816374, 0.671153325115744, None, 16000, 4000, 16, "{'1': 0.9996817313812858, '2': 1.0, '3': 0.5833333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.162903383001321, 0.047083578998354),
    ('shuttle', 3, 'kNN', 'X', 'X', 0.0, 0.997, 0.523809523809524, 0.564642768399943, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.25, '3': 0.4166666666666667, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.03334009900027, 0.084663421999721),
    ('shuttle', 3, 'kNN', 'H_local', 'L_c', 1.0, 0.998, 0.940152590228684, 0.956728438696263, None, 16000, 4000, 16, "{'1': 0.9993634627625716, '2': 1.0, '3': 0.5833333333333334, '4': 0.998371335504886, '5': 1.0, '6': 1.0, '7': 1.0}", 0.009290066998801, 0.375728552999135),
    ('shuttle', 3, 'kNN', 'H_distance', 'D_c', 1.0, 0.9975, 0.654438304514399, 0.666229561721302, None, 16000, 4000, 16, "{'1': 0.9993634627625716, '2': 1.0, '3': 0.5833333333333334, '4': 0.998371335504886, '5': 1.0, '6': 0.0, '7': 0.0}", 0.00581085200065, 0.391928185999859),
    ('shuttle', 3, 'RF', 'X', 'X', 0.0, 0.99925, 0.964285714285714, 0.979523668859941, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 0.75, '4': 1.0, '5': 1.0, '6': 1.0, '7': 1.0}", 1.027875178999238, 0.081913717000134),
    ('shuttle', 3, 'RF', 'H_local', 'L_d', 0.5, 0.99875, 0.809523809523809, 0.823038375655606, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.6666666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 1.553556000000754, 0.067437993999192),
    ('shuttle', 3, 'RF', 'H_distance', 'D_d', 0.5, 0.9985, 0.797619047619048, 0.81417213729187, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.5833333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 1.461652086998583, 0.078156719000617),
    ('shuttle', 3, 'XGB', 'X', 'X', 0.0, 0.99975, 0.99995453305447, 0.994262977194698, None, 16000, 4000, 9, "{'1': 0.9996817313812858, '2': 1.0, '3': 1.0, '4': 1.0, '5': 1.0, '6': 1.0, '7': 1.0}", 0.631414251000024, 0.029534065999542),
    ('shuttle', 3, 'XGB', 'H_local', 'L_b', 1.0, 0.99925, 0.987817104793263, 0.940314295541371, None, 16000, 4000, 16, "{'1': 0.9996817313812858, '2': 1.0, '3': 0.9166666666666666, '4': 0.998371335504886, '5': 1.0, '6': 1.0, '7': 1.0}", 0.675471262999054, 0.029529452000133),
    ('shuttle', 3, 'XGB', 'H_distance', 'D_b', 1.0, 0.99925, 0.987817104793263, 0.972060327287403, None, 16000, 4000, 16, "{'1': 0.9996817313812858, '2': 1.0, '3': 0.9166666666666666, '4': 0.998371335504886, '5': 1.0, '6': 1.0, '7': 1.0}", 0.636829999999463, 0.029472618),
    ('shuttle', 4, 'SVM', 'X', 'X', 0.0, 0.9845, 0.418334108887855, 0.419774485178558, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.0, '3': 0.0, '4': 0.9283387622149837, '5': 1.0, '6': 0.0, '7': 0.0}", 1.26589555099963, 0.499219058998278),
    ('shuttle', 4, 'SVM', 'H_local', 'L_c', 1.0, 0.99775, 0.678435027734837, 0.692358128445302, None, 16000, 4000, 16, "{'1': 0.9990451941438574, '2': 1.0, '3': 0.75, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.149712600001294, 0.044568360000994),
    ('shuttle', 4, 'SVM', 'H_distance', 'D_c', 1.0, 0.998, 0.690339789639599, 0.699894951608214, None, 16000, 4000, 16, "{'1': 0.9990451941438574, '2': 1.0, '3': 0.8333333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.0}", 0.133297559999846, 0.045410228000037),
    ('shuttle', 4, 'kNN', 'X', 'X', 0.0, 0.99825, 0.69047619047619, 0.751254630757124, None, 16000, 4000, 9, "{'1': 1.0, '2': 0.6666666666666666, '3': 0.6666666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.5}", 0.043395238999437, 0.142900510998516),
    ('shuttle', 4, 'kNN', 'H_local', 'L_c', 1.0, 0.9975, 0.749772665272347, 0.772382971858013, None, 16000, 4000, 16, "{'1': 0.998408656906429, '2': 1.0, '3': 0.75, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.5}", 0.010281048000252, 0.635253968001052),
    ('shuttle', 4, 'kNN', 'H_distance', 'D_c', 1.0, 0.99775, 0.761677427177109, 0.77964168997148, None, 16000, 4000, 16, "{'1': 0.998408656906429, '2': 1.0, '3': 0.8333333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.5}", 0.008808770000542, 0.622023858999455),
    ('shuttle', 4, 'RF', 'X', 'X', 0.0, 0.99975, 0.857142857142857, 0.856827499211605, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 1.0, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.827981471000385, 0.054339764999895),
    ('shuttle', 4, 'RF', 'H_local', 'L_a', 0.5, 0.99925, 0.833333333333333, 0.843410279013882, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.8333333333333334, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.815174139001101, 0.054353814000933),
    ('shuttle', 4, 'RF', 'H_distance', 'D_d', 0.5, 0.99925, 0.773809523809524, 0.796989720998532, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 0.5}", 0.8522268050001, 0.052718036000442),
    ('shuttle', 4, 'XGB', 'X', 'X', 0.0, 0.99925, 0.84500542888165, 0.850163192553164, None, 16000, 4000, 9, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 0.998371335504886, '5': 1.0, '6': 0.0, '7': 1.0}", 0.614596964000157, 0.033068590999392),
    ('shuttle', 4, 'XGB', 'H_local', 'L_c', 1.0, 0.9995, 0.845238095238095, 0.850302350398118, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.634741059999214, 0.029930867000076),
    ('shuttle', 4, 'XGB', 'H_distance', 'D_d', 0.5, 0.9995, 0.845238095238095, 0.850302350398118, None, 16000, 4000, 16, "{'1': 1.0, '2': 1.0, '3': 0.9166666666666666, '4': 1.0, '5': 1.0, '6': 0.0, '7': 1.0}", 0.698042146999796, 0.029654984000444),
    ('covertype', 0, 'SVM', 'X', 'X', 0.0, 0.727, 0.454683711446343, 0.453554319953739, None, 16000, 4000, 53, "{'1': 0.6803840877914952, '2': 0.8306824012314007, '3': 0.8292682926829268, '4': 0.21052631578947367, '5': 0.0, '6': 0.03333333333333333, '7': 0.5985915492957746}", 12.375158691000252, 4.879881222001131),
    ('covertype', 0, 'SVM', 'H_local', 'L_c', 1.0, 0.75725, 0.51246851105342, 0.524594157419169, None, 16000, 4000, 60, "{'1': 0.7290809327846365, '2': 0.8327347357619292, '3': 0.8414634146341463, '4': 0.21052631578947367, '5': 0.0, '6': 0.2833333333333333, '7': 0.6901408450704225}", 11.486086559998512, 5.520455098001548),
    ('covertype', 0, 'SVM', 'H_distance', 'D_c', 1.0, 0.757, 0.512395213391616, 0.524514104107788, None, 16000, 4000, 60, "{'1': 0.7290809327846365, '2': 0.8322216521292971, '3': 0.8414634146341463, '4': 0.21052631578947367, '5': 0.0, '6': 0.2833333333333333, '7': 0.6901408450704225}", 11.393359771000178, 4.428359032999651),
    ('covertype', 0, 'kNN', 'X', 'X', 0.0, 0.769, 0.582059939317068, 0.607492359234546, None, 16000, 4000, 53, "{'1': 0.7455418381344308, '2': 0.831708568496665, '3': 0.7439024390243902, '4': 0.2631578947368421, '5': 0.2878787878787879, '6': 0.44166666666666665, '7': 0.7605633802816901}", 0.008742873000301, 0.544129163999969),
    ('covertype', 0, 'kNN', 'H_local', 'L_d', 0.5, 0.768, 0.58642384163495, 0.61302633323305, None, 16000, 4000, 60, "{'1': 0.7469135802469136, '2': 0.827603899435608, '3': 0.7398373983739838, '4': 0.2631578947368421, '5': 0.3181818181818182, '6': 0.44166666666666665, '7': 0.7676056338028169}", 0.006497529999251, 0.564293449999241),
    ('covertype', 0, 'kNN', 'H_distance', 'D_d', 0.5, 0.76775, 0.586325860055487, 0.612935845104624, None, 16000, 4000, 60, "{'1': 0.7462277091906722, '2': 0.827603899435608, '3': 0.7398373983739838, '4': 0.2631578947368421, '5': 0.3181818181818182, '6': 0.44166666666666665, '7': 0.7676056338028169}", 0.006130746998679, 0.558376344999488),
    ('covertype', 0, 'RF', 'X', 'X', 0.0, 0.8285, 0.638884621550812, 0.680039446049514, None, 16000, 4000, 53, "{'1': 0.808641975308642, '2': 0.8830169317598768, '3': 0.8658536585365854, '4': 0.3157894736842105, '5': 0.25757575757575757, '6': 0.5666666666666667, '7': 0.7746478873239436}", 2.954408756999328, 0.097017034000601),
    ('covertype', 0, 'RF', 'H_local', 'L_b', 1.0, 0.79725, 0.60471540710921, 0.633388714292956, None, 16000, 4000, 60, "{'1': 0.7757201646090535, '2': 0.8527449974345819, '3': 0.8414634146341463, '4': 0.3157894736842105, '5': 0.15151515151515152, '6': 0.5, '7': 0.795774647887324}", 3.349495218999436, 0.09901964600067),
    ('covertype', 0, 'RF', 'H_distance', 'D_b', 1.0, 0.796, 0.611758431729241, 0.63993142811165, None, 16000, 4000, 60, "{'1': 0.7695473251028807, '2': 0.8527449974345819, '3': 0.8373983739837398, '4': 0.3157894736842105, '5': 0.19696969696969696, '6': 0.5, '7': 0.8098591549295775}", 5.253659579000669, 0.099177019001218),
    ('covertype', 0, 'XGB', 'X', 'X', 0.0, 0.809, 0.702997543430784, 0.729680605299736, None, 16000, 4000, 53, "{'1': 0.7777777777777778, '2': 0.8594150846587993, '3': 0.8414634146341463, '4': 0.7368421052631579, '5': 0.2878787878787879, '6': 0.65, '7': 0.7676056338028169}", 4.713095445000363, 0.134697149000203),
    ('covertype', 0, 'XGB', 'H_local', 'L_c', 1.0, 0.815, 0.701097788084481, 0.728049852984688, None, 16000, 4000, 60, "{'1': 0.7866941015089163, '2': 0.8640328373524885, '3': 0.8577235772357723, '4': 0.6842105263157895, '5': 0.3333333333333333, '6': 0.6, '7': 0.7816901408450704}", 4.051029768999797, 0.066383150999172),
    ('covertype', 0, 'XGB', 'H_distance', 'D_c', 1.0, 0.82175, 0.726409058407876, 0.748063552268086, None, 16000, 4000, 60, "{'1': 0.7983539094650206, '2': 0.8655720882503848, '3': 0.8699186991869918, '4': 0.7894736842105263, '5': 0.3939393939393939, '6': 0.6, '7': 0.7676056338028169}", 3.396019929999966, 0.065990710001642),
    ('covertype', 1, 'SVM', 'X', 'X', 0.0, 0.731, 0.45687814048492, 0.457668876057901, None, 16000, 4000, 52, "{'1': 0.6906721536351166, '2': 0.8286300667008722, '3': 0.8658536585365854, '4': 0.21052631578947367, '5': 0.0, '6': 0.025, '7': 0.5774647887323944}", 12.504429877999428, 4.062025249000726),
    ('covertype', 1, 'SVM', 'H_local', 'L_c', 1.0, 0.7635, 0.489211300373554, 0.50363480989531, None, 16000, 4000, 59, "{'1': 0.7544581618655692, '2': 0.8388917393535146, '3': 0.8495934959349594, '4': 0.21052631578947367, '5': 0.0, '6': 0.15833333333333333, '7': 0.6126760563380281}", 12.51780108999992, 5.358196757000769),
    ('covertype', 1, 'SVM', 'H_distance', 'D_c', 1.0, 0.764, 0.490475074225835, 0.50700436130188, None, 16000, 4000, 59, "{'1': 0.7544581618655692, '2': 0.8394048229861467, '3': 0.8495934959349594, '4': 0.21052631578947367, '5': 0.0, '6': 0.16666666666666666, '7': 0.6126760563380281}", 12.13965547999942, 4.80956790900018),
    ('covertype', 1, 'kNN', 'X', 'X', 0.0, 0.77675, 0.580898471663161, 0.620497638784922, None, 16000, 4000, 52, "{'1': 0.7702331961591221, '2': 0.8291431503335044, '3': 0.7845528455284553, '4': 0.3157894736842105, '5': 0.19696969696969696, '6': 0.4583333333333333, '7': 0.7112676056338029}", 0.013333225000679, 0.527099197001007),
    ('covertype', 1, 'kNN', 'H_local', 'L_d', 0.5, 0.77925, 0.566237978140048, 0.605275328636912, None, 16000, 4000, 59, "{'1': 0.7743484224965707, '2': 0.8332478193945613, '3': 0.7804878048780488, '4': 0.21052631578947367, '5': 0.21212121212121213, '6': 0.44166666666666665, '7': 0.7112676056338029}", 0.005713905999073, 0.539798829000574),
    ('covertype', 1, 'kNN', 'H_distance', 'D_d', 0.5, 0.77925, 0.566237978140048, 0.605275328636912, None, 16000, 4000, 59, "{'1': 0.7743484224965707, '2': 0.8332478193945613, '3': 0.7804878048780488, '4': 0.21052631578947367, '5': 0.21212121212121213, '6': 0.44166666666666665, '7': 0.7112676056338029}", 0.005551889000344, 0.556401767998977),
    ('covertype', 1, 'RF', 'X', 'X', 0.0, 0.8345, 0.67553245397229, 0.726604852061004, None, 16000, 4000, 52, "{'1': 0.8141289437585734, '2': 0.8896870189840944, '3': 0.8780487804878049, '4': 0.5789473684210527, '5': 0.2727272727272727, '6': 0.5416666666666666, '7': 0.7535211267605634}", 2.982317231000707, 0.106316019000587),
    ('covertype', 1, 'RF', 'H_local', 'L_c', 1.0, 0.80975, 0.643530666732027, 0.686024084481284, None, 16000, 4000, 59, "{'1': 0.8024691358024691, '2': 0.8563365828630066, '3': 0.8495934959349594, '4': 0.47368421052631576, '5': 0.30303030303030304, '6': 0.5083333333333333, '7': 0.7112676056338029}", 4.785533934000341, 0.162908981999863),
    ('covertype', 1, 'RF', 'H_distance', 'D_a', 0.5, 0.81025, 0.640195758795021, 0.686887913236729, None, 16000, 4000, 59, "{'1': 0.8072702331961591, '2': 0.8568496664956388, '3': 0.8292682926829268, '4': 0.47368421052631576, '5': 0.30303030303030304, '6': 0.5, '7': 0.7112676056338029}", 3.590057221999814, 0.094986165999217),
    ('covertype', 1, 'XGB', 'X', 'X', 0.0, 0.824, 0.706250391398547, 0.740456193666403, None, 16000, 4000, 52, "{'1': 0.8182441700960219, '2': 0.8671113391482812, '3': 0.8089430894308943, '4': 0.7368421052631579, '5': 0.4090909090909091, '6': 0.55, '7': 0.7535211267605634}", 5.313356742000906, 0.064623517000655),
    ('covertype', 1, 'XGB', 'H_local', 'L_a', 0.5, 0.82075, 0.716663999023185, 0.743254733179416, None, 16000, 4000, 59, "{'1': 0.8161865569272977, '2': 0.8563365828630066, '3': 0.8048780487804879, '4': 0.6842105263157895, '5': 0.48484848484848486, '6': 0.6166666666666667, '7': 0.7535211267605634}", 3.473519164999743, 0.08554148300027),
    ('covertype', 1, 'XGB', 'H_distance', 'D_a', 0.5, 0.82925, 0.719112494463998, 0.750322783067208, None, 16000, 4000, 59, "{'1': 0.8189300411522634, '2': 0.8676244227809133, '3': 0.8170731707317073, '4': 0.631578947368421, '5': 0.48484848484848486, '6': 0.625, '7': 0.7887323943661971}", 3.468633757000134, 0.069348823000837),
    ('covertype', 2, 'SVM', 'X', 'X', 0.0, 0.73725, 0.474989224153837, 0.483160033418088, None, 16000, 4000, 53, "{'1': 0.710562414266118, '2': 0.8199076449461262, '3': 0.8906882591093117, '4': 0.2631578947368421, '5': 0.0, '6': 0.04201680672268908, '7': 0.5985915492957746}", 12.70867199299937, 5.513145869001164),
    ('covertype', 2, 'SVM', 'H_local', 'L_c', 1.0, 0.77425, 0.520550440977883, 0.534359232524015, None, 16000, 4000, 60, "{'1': 0.7592592592592593, '2': 0.8455618265777322, '3': 0.8502024291497976, '4': 0.2631578947368421, '5': 0.0, '6': 0.19327731092436976, '7': 0.7323943661971831}", 12.855051972001093, 4.637590743001056),
    ('covertype', 2, 'SVM', 'H_distance', 'D_c', 1.0, 0.77475, 0.521679142692309, 0.53513407539387, None, 16000, 4000, 60, "{'1': 0.7606310013717421, '2': 0.8450487429451, '3': 0.8502024291497976, '4': 0.2631578947368421, '5': 0.0, '6': 0.19327731092436976, '7': 0.7394366197183099}", 12.996267684999111, 3.951968628998657),
    ('covertype', 2, 'kNN', 'X', 'X', 0.0, 0.795, 0.635512619966778, 0.662703794226118, None, 16000, 4000, 53, "{'1': 0.7887517146776406, '2': 0.8399179066187789, '3': 0.8137651821862348, '4': 0.47368421052631576, '5': 0.3333333333333333, '6': 0.40336134453781514, '7': 0.795774647887324}", 0.007200423999166, 0.517862091999632),
    ('covertype', 2, 'kNN', 'H_local', 'L_a', 0.5, 0.7885, 0.61673184248772, 0.650428659866894, None, 16000, 4000, 60, "{'1': 0.7921810699588477, '2': 0.8296562339661365, '3': 0.7975708502024291, '4': 0.42105263157894735, '5': 0.3181818181818182, '6': 0.3697478991596639, '7': 0.7887323943661971}", 0.00577879499906, 0.557637177000288),
    ('covertype', 2, 'kNN', 'H_distance', 'D_a', 0.5, 0.78875, 0.616829824067183, 0.65051755933785, None, 16000, 4000, 60, "{'1': 0.7928669410150891, '2': 0.8296562339661365, '3': 0.7975708502024291, '4': 0.42105263157894735, '5': 0.3181818181818182, '6': 0.3697478991596639, '7': 0.7887323943661971}", 0.005489814000612, 0.544091383000705),
    ('covertype', 2, 'RF', 'X', 'X', 0.0, 0.84075, 0.706935353721921, 0.755092674062296, None, 16000, 4000, 53, "{'1': 0.831275720164609, '2': 0.8860954335556696, '3': 0.9068825910931174, '4': 0.7368421052631579, '5': 0.3787878787878788, '6': 0.46218487394957986, '7': 0.7464788732394366}", 4.121588162999615, 0.097464213000421),
    ('covertype', 2, 'RF', 'H_local', 'L_a', 0.5, 0.81875, 0.673970365372452, 0.718411009006489, None, 16000, 4000, 60, "{'1': 0.8052126200274349, '2': 0.8645459209851206, '3': 0.8623481781376519, '4': 0.5789473684210527, '5': 0.3333333333333333, '6': 0.47058823529411764, '7': 0.8028169014084507}", 3.340451785999903, 0.097784988000058),
    ('covertype', 2, 'RF', 'H_distance', 'D_c', 1.0, 0.815, 0.678175190737091, 0.717770742442572, None, 16000, 4000, 60, "{'1': 0.7997256515775034, '2': 0.8609543355566958, '3': 0.8663967611336032, '4': 0.631578947368421, '5': 0.3333333333333333, '6': 0.44537815126050423, '7': 0.8098591549295775}", 3.268935910999062, 0.093756741000106),
    ('covertype', 2, 'XGB', 'X', 'X', 0.0, 0.82225, 0.704927962420143, 0.74618271195149, None, 16000, 4000, 53, "{'1': 0.803840877914952, '2': 0.8614674191893279, '3': 0.8785425101214575, '4': 0.631578947368421, '5': 0.3484848484848485, '6': 0.6218487394957983, '7': 0.7887323943661971}", 4.215550637998604, 0.075813808000021),
    ('covertype', 2, 'XGB', 'H_local', 'L_c', 1.0, 0.83475, 0.745106459195699, 0.77358260305965, None, 16000, 4000, 60, "{'1': 0.8168724279835391, '2': 0.8717290918419702, '3': 0.8582995951417004, '4': 0.7368421052631579, '5': 0.48484848484848486, '6': 0.6302521008403361, '7': 0.8169014084507042}", 3.502468155000315, 0.075169748999542),
    ('covertype', 2, 'XGB', 'H_distance', 'D_b', 1.0, 0.81525, 0.706831343178666, 0.730581843995186, None, 16000, 4000, 60, "{'1': 0.8004115226337448, '2': 0.8558234992303746, '3': 0.8461538461538461, '4': 0.7368421052631579, '5': 0.36363636363636365, '6': 0.5210084033613446, '7': 0.823943661971831}", 3.53402770700086, 0.07653822499924),
    ('covertype', 3, 'SVM', 'X', 'X', 0.0, 0.72525, 0.460404253598994, 0.456409373134088, None, 16000, 4000, 53, "{'1': 0.6856554564172959, '2': 0.8215384615384616, '3': 0.854251012145749, '4': 0.2631578947368421, '5': 0.0, '6': 0.016666666666666666, '7': 0.5815602836879432}", 12.655865434000589, 4.036524597000607),
    ('covertype', 3, 'SVM', 'H_local', 'L_c', 1.0, 0.773, 0.505210167861976, 0.515959216335111, None, 16000, 4000, 60, "{'1': 0.755662319835278, '2': 0.8528205128205129, '3': 0.8623481781376519, '4': 0.2631578947368421, '5': 0.0, '6': 0.15, '7': 0.6524822695035462}", 12.841682210999352, 5.258356983998965),
    ('covertype', 3, 'SVM', 'H_distance', 'D_c', 1.0, 0.773, 0.505210167861976, 0.515959216335111, None, 16000, 4000, 60, "{'1': 0.755662319835278, '2': 0.8528205128205129, '3': 0.8623481781376519, '4': 0.2631578947368421, '5': 0.0, '6': 0.15, '7': 0.6524822695035462}", 12.092265298999337, 5.101422216999708),
    ('covertype', 3, 'kNN', 'X', 'X', 0.0, 0.78425, 0.629610800883784, 0.671622661293582, None, 16000, 4000, 53, "{'1': 0.7700754975978037, '2': 0.841025641025641, '3': 0.7449392712550608, '4': 0.5263157894736842, '5': 0.3181818181818182, '6': 0.48333333333333334, '7': 0.723404255319149}", 0.008372190000955, 0.538633760999801),
    ('covertype', 3, 'kNN', 'H_local', 'L_a', 0.5, 0.7855, 0.621294595661897, 0.660439536434676, None, 16000, 4000, 60, "{'1': 0.7872340425531915, '2': 0.8343589743589743, '3': 0.757085020242915, '4': 0.5263157894736842, '5': 0.3181818181818182, '6': 0.4166666666666667, '7': 0.7092198581560284}", 0.00566453799911, 0.533474395000667),
    ('covertype', 3, 'kNN', 'H_distance', 'D_a', 0.5, 0.78575, 0.621392644490213, 0.660528591553643, None, 16000, 4000, 60, "{'1': 0.787920384351407, '2': 0.8343589743589743, '3': 0.757085020242915, '4': 0.5263157894736842, '5': 0.3181818181818182, '6': 0.4166666666666667, '7': 0.7092198581560284}", 0.006327993998639, 0.563490182999885),
    ('covertype', 3, 'RF', 'X', 'X', 0.0, 0.834, 0.666765738385686, 0.716071468032408, None, 16000, 4000, 53, "{'1': 0.8277282086479066, '2': 0.8851282051282051, '3': 0.8663967611336032, '4': 0.631578947368421, '5': 0.22727272727272727, '6': 0.49166666666666664, '7': 0.7375886524822695}", 2.921573581999837, 0.117551710000043),
    ('covertype', 3, 'RF', 'H_local', 'L_b', 1.0, 0.80925, 0.644757833287617, 0.684929929517703, None, 16000, 4000, 60, "{'1': 0.8037062457103638, '2': 0.8584615384615385, '3': 0.8461538461538461, '4': 0.631578947368421, '5': 0.16666666666666666, '6': 0.48333333333333334, '7': 0.723404255319149}", 4.850004464999074, 0.152729437000744),
    ('covertype', 3, 'RF', 'H_distance', 'D_b', 1.0, 0.81, 0.661250433692546, 0.700167012353052, None, 16000, 4000, 60, "{'1': 0.7968428277282087, '2': 0.8630769230769231, '3': 0.854251012145749, '4': 0.7368421052631579, '5': 0.18181818181818182, '6': 0.4583333333333333, '7': 0.7375886524822695}", 3.581828848999066, 0.095866035000654),
    ('covertype', 3, 'XGB', 'X', 'X', 0.0, 0.81725, 0.681481960946253, 0.721984210005081, None, 16000, 4000, 53, "{'1': 0.8064516129032258, '2': 0.86, '3': 0.8582995951417004, '4': 0.6842105263157895, '5': 0.21212121212121213, '6': 0.5833333333333334, '7': 0.7659574468085106}", 5.224629692000235, 0.065321414000209),
    ('covertype', 3, 'XGB', 'H_local', 'L_c', 1.0, 0.8255, 0.724666667604933, 0.753446003707552, None, 16000, 4000, 60, "{'1': 0.8078242964996568, '2': 0.8702564102564102, '3': 0.8178137651821862, '4': 0.7894736842105263, '5': 0.3787878787878788, '6': 0.6, '7': 0.8085106382978723}", 3.410318914000527, 0.086788425000122),
    ('covertype', 3, 'XGB', 'H_distance', 'D_c', 1.0, 0.824, 0.70626137935082, 0.743548138424291, None, 16000, 4000, 60, "{'1': 0.8078242964996568, '2': 0.8702564102564102, '3': 0.805668016194332, '4': 0.6842105263157895, '5': 0.36363636363636365, '6': 0.625, '7': 0.7872340425531915}", 3.44364722300088, 0.065586599999733),
    ('covertype', 4, 'SVM', 'X', 'X', 0.0, 0.72775, 0.458473179303678, 0.467905604913714, None, 16000, 4000, 53, "{'1': 0.7023319615912208, '2': 0.8158974358974359, '3': 0.8495934959349594, '4': 0.25, '5': 0.0, '6': 0.06666666666666667, '7': 0.524822695035461}", 13.116002757999013, 6.132072820000758),
    ('covertype', 4, 'SVM', 'H_local', 'L_c', 1.0, 0.771, 0.519726844558285, 0.53834093171447, None, 16000, 4000, 60, "{'1': 0.7585733882030178, '2': 0.8420512820512821, '3': 0.8170731707317073, '4': 0.25, '5': 0.0, '6': 0.325, '7': 0.6453900709219859}", 13.409392890000165, 4.263090876000206),
    ('covertype', 4, 'SVM', 'H_distance', 'D_c', 1.0, 0.77075, 0.520544052625296, 0.538918008696114, None, 16000, 4000, 60, "{'1': 0.757201646090535, '2': 0.8420512820512821, '3': 0.8170731707317073, '4': 0.25, '5': 0.0, '6': 0.325, '7': 0.6524822695035462}", 13.616737532000116, 4.005887841000003),
    ('covertype', 4, 'kNN', 'X', 'X', 0.0, 0.78, 0.600600572167679, 0.628733965223656, None, 16000, 4000, 53, "{'1': 0.7784636488340192, '2': 0.8338461538461538, '3': 0.7235772357723578, '4': 0.45, '5': 0.24615384615384617, '6': 0.44166666666666665, '7': 0.7304964539007093}", 0.013543055998525, 0.915091700999255),
    ('covertype', 4, 'kNN', 'H_local', 'L_d', 0.5, 0.78025, 0.608498021746787, 0.634757886745548, None, 16000, 4000, 60, "{'1': 0.7764060356652949, '2': 0.8323076923076923, '3': 0.7195121951219512, '4': 0.45, '5': 0.24615384615384617, '6': 0.48333333333333334, '7': 0.75177304964539}", 0.012222153000039, 0.924425702998633),
    ('covertype', 4, 'kNN', 'H_distance', 'D_d', 0.5, 0.78025, 0.609437932899464, 0.635358159541351, None, 16000, 4000, 60, "{'1': 0.7764060356652949, '2': 0.8317948717948718, '3': 0.7195121951219512, '4': 0.45, '5': 0.24615384615384617, '6': 0.48333333333333334, '7': 0.7588652482269503}", 0.008690282000316, 0.938301580999905),
    ('covertype', 4, 'RF', 'X', 'X', 0.0, 0.82625, 0.635029088298515, 0.685672356863352, None, 16000, 4000, 53, "{'1': 0.8141289437585734, '2': 0.8830769230769231, '3': 0.8495934959349594, '4': 0.45, '5': 0.2, '6': 0.525, '7': 0.723404255319149}", 2.972472084000401, 0.097289627999999),
    ('covertype', 4, 'RF', 'H_local', 'L_d', 0.5, 0.80475, 0.650504067489114, 0.684202386153629, None, 16000, 4000, 60, "{'1': 0.7956104252400549, '2': 0.8543589743589743, '3': 0.8292682926829268, '4': 0.65, '5': 0.2, '6': 0.4583333333333333, '7': 0.7659574468085106}", 3.425001892001092, 0.0937341810004),
    ('covertype', 4, 'RF', 'H_distance', 'D_c', 1.0, 0.807, 0.637552532164191, 0.675513586247791, None, 16000, 4000, 60, "{'1': 0.7901234567901234, '2': 0.8589743589743589, '3': 0.8008130081300813, '4': 0.4, '5': 0.26153846153846155, '6': 0.55, '7': 0.8014184397163121}", 4.68913081699975, 0.163363338000636),
    ('covertype', 4, 'XGB', 'X', 'X', 0.0, 0.80575, 0.671792584162993, 0.706993737549979, None, 16000, 4000, 53, "{'1': 0.7860082304526749, '2': 0.8502564102564103, '3': 0.8252032520325203, '4': 0.5, '5': 0.35384615384615387, '6': 0.6, '7': 0.7872340425531915}", 2.885289285000908, 0.069349769999462),
    ('covertype', 4, 'XGB', 'H_local', 'L_a', 0.5, 0.81675, 0.696824578741202, 0.713924839822586, None, 16000, 4000, 60, "{'1': 0.8024691358024691, '2': 0.862051282051282, '3': 0.8008130081300813, '4': 0.7, '5': 0.3230769230769231, '6': 0.5666666666666667, '7': 0.8226950354609929}", 6.058562480000546, 0.075837382999452),
    ('covertype', 4, 'XGB', 'H_distance', 'D_a', 0.5, 0.81925, 0.708208795581607, 0.721315849820631, None, 16000, 4000, 60, "{'1': 0.8058984910836763, '2': 0.8605128205128205, '3': 0.8170731707317073, '4': 0.7, '5': 0.38461538461538464, '6': 0.5666666666666667, '7': 0.8226950354609929}", 3.464027801001066, 0.068851826999889),
]
HIST_ROWS = [dict(zip(HIST_COLUMNS, row)) for row in HIST_VALUES]
assert len(HIST_ROWS) == 11 * 5 * len(MODELS) * 3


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


def local_query_bank(A, B, y, kclasses, specs, global_control=False):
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


query_bank = local_query_bank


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
    return RUN / 'checkpoints' / OUTER_MODE / name / f'outer_{i}'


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
# Supplementary representations
# Matched local/global use the same beta, rho, lambda and kth-distance bandwidth.
# Graph diffusion averages one- and two-step reference support.

from scipy import sparse

BASE_GRID = [
    dict(id=f'b{i}', k=k, lam=w)
    for i, (k, w) in enumerate([(15, 0.5), (15, 1.0), (50, 0.5), (50, 1.0)])
]
FIXED = dict(GRID[1])  # predeclared B, not selected using outer outcomes
MATCHED = {'matched_local': (FIXED, 'local'), 'matched_global': (FIXED, 'global_matched')}
BASE_SPECS = {f'{kind}_{c["id"]}': (c, kind) for kind in ('fknn', 'graph') for c in BASE_GRID}


def global_matched(A, B, Q, G, y, K, cfg, scale):
    out = np.empty((len(B), K), np.float32)
    counts = np.bincount(y, minlength=K)
    Y = np.eye(K)[y]
    A64 = A.astype(float)
    B64 = B.astype(float)
    for i in range(0, len(B), BLOCK):
        j = min(i + BLOCK, len(B))
        q = Q[i:j]
        with threadpool_limits(limits=JOBS):
            D = np.round(np.maximum(euclidean_distances(B64[i:j], A64, squared=True), 0), 12)
            ker = np.exp(-D / (2 * scale[i:j, None]))
            N = np.zeros(D.shape, np.float32)
            for v in range(q.shape[1]):
                ix = np.flatnonzero(q[:, v] >= cfg['beta'])
                if len(ix):
                    N[ix] = np.maximum(N[ix], np.minimum(q[ix, v, None], G[None, :, v]))
            w = ker * N
            zero = w.sum(1) <= 1e-30
            w[zero] = ker[zero]
            u = (w @ Y) / np.maximum(counts, 1.0) ** cfg['rho']
            s = u.sum(1)
            ok = s > 1e-30
            u[ok] /= s[ok, None]
            u[~ok] = 1 / K
            out[i:j] = (1 - SHRINK) * u + SHRINK / K
    return out


def transition(idx, n):
    k = idx.shape[1]
    return sparse.csr_matrix(
        (np.full(idx.size, 1 / k), (np.repeat(np.arange(len(idx)), k), idx.ravel())),
        shape=(len(idx), n),
    )


def graph_reference(A, k):
    k = min(k, len(A) - 1)
    if k < 1:
        raise ValueError('Graph requires at least two reference rows')
    idx, _ = nearest(A, A, k + 1)
    ids = np.stack([row[row != i][:k] for i, row in enumerate(idx)])
    return transition(ids, len(A))


def query_bank(A, B, y, kclasses, specs, global_control=False):
    if all(kind in ('local', 'distance', 'no_beta') for c, kind in specs.values()):
        return local_query_bank(A, B, y, kclasses, specs, global_control)
    assert not global_control
    maxk = max(c['k'] for c, kind in specs.values())
    idx, D = nearest(A, B, maxk)
    needs_cover = any(kind in ('local', 'global_matched', 'no_beta') for c, kind in specs.values())
    if needs_cover:
        model = CoverGamma().fit(A)
        G = model.transform(A)
        Q = model.transform(B)
    out = {}
    diag = {}
    graph = {}
    Y = np.eye(kclasses)[y]
    for key, (c, kind) in specs.items():
        k = min(c['k'], len(A))
        ids = idx[:, :k]
        d = D[:, :k]
        if kind in ('local', 'distance', 'no_beta'):
            out[key], diag[key] = local_support(
                idx, D, Q if needs_cover else None, G if needs_cover else None, y, kclasses, c, kind
            )
        elif kind == 'global_matched':
            out[key] = global_matched(A, B, Q, G, y, kclasses, c, np.maximum(d[:, -1], 1e-12))
        elif kind == 'fknn':
            zero = d <= 1e-20
            w = 1 / np.maximum(d, 1e-20)
            has = zero.any(1)
            w[has] = zero[has]
            out[key] = normalized_support(w, y[ids], np.bincount(y, minlength=kclasses), 0.0, 0.0)
        elif kind == 'graph':
            kg = min(c['k'], len(A) - 1)
            if kg not in graph:
                graph[kg] = graph_reference(A, kg)
            T = transition(idx[:, :kg], len(A))
            # (T + T @ P) @ Y / 2, without constructing T @ P.
            out[key] = np.asarray((T @ Y + T @ (graph[kg] @ Y)) * 0.5, dtype=np.float32)
        else:
            raise ValueError(kind)
        assert np.isfinite(out[key]).all() and np.allclose(out[key].sum(1), 1, atol=2e-6)
    return out, diag


# Test labels are used only here, for diagnostic evaluation.
def purity_rows(d, tr, te, i):
    _, A, B = partition(d, tr, te)
    le, y = fold_labels(d, tr)
    t = le.transform(d['y'][te])
    K = len(le.classes_)
    model = CoverGamma().fit(A)
    G = model.transform(A)
    Q = model.transform(B)
    idx, D = nearest(A, B, max(c['k'] for c in GRID))
    out = []
    for c in GRID:
        k = min(c['k'], idx.shape[1])
        ids = idx[:, :k]
        dd = D[:, :k]
        labels = y[ids]
        hit = labels == t[:, None]
        kernel = np.exp(-dd / (2 * np.maximum(dd[:, -1:], 1e-12)))
        cover = cover_local(Q, G, ids, c['beta'])
        w = kernel * cover
        fallback = w.sum(1) <= 1e-30
        w[fallback] = kernel[fallback]
        p = lambda a: (a * hit).sum(1) / np.maximum(a.sum(1), 1e-60)
        eff = lambda a: a.sum(1) ** 2 / np.maximum((a * a).sum(1), 1e-60)
        cnt = np.bincount(y, minlength=K)
        zl = normalized_support(w, labels, cnt, c['rho'])
        zd = normalized_support(kernel, labels, cnt, c['rho'])
        f = pd.DataFrame(
            dict(
                dataset=d['name'],
                fold=i,
                config=c['id'],
                row_id=d['ids'][te],
                label=d['y'][te],
                purity_unweighted=hit.mean(1),
                purity_distance=p(kernel),
                purity_fuzzy=p(w),
                true_support_distance=zd[np.arange(len(t)), t],
                true_support_fuzzy=zl[np.arange(len(t)), t],
                effective_distance=eff(kernel),
                effective_fuzzy=eff(w),
                cover_mean=cover.mean(1),
                cover_sd=cover.std(1),
                cover_zero=(cover <= 1e-12).mean(1),
                fallback=fallback.astype(int),
                same_class_count=hit.sum(1),
                k=k,
            )
        )
        out.append(f)
    return pd.concat(out, ignore_index=True)


# Notebook code cell 16
# Nested supplementary evaluation
# Select the new baseline configurations using inner macro-F1.
# Fresh IID or grouped runs reselect the LCB configuration.


def supplemental_inner(name, i):
    d = DATA[name]
    root = folder(name, i)
    rows = []
    for j, (r, q) in enumerate(INNER[name, i]):
        fp = root / f'supp_inner_complete_{j}.json'
        split = ids_hash(d, r, q)
        if fp.exists():
            v = json.loads(fp.read_text())
            assert v['split'] == split
            saved = v['rows']
            assert len(saved) == len(MODELS) * len(BASE_SPECS) and {
                (x['classifier'], x['arm']) for x in saved
            } == {(c, k) for c in MODELS for k in BASE_SPECS}
            rows.extend(saved)
            continue
        P = build_partition(d, r, q, BASE_SPECS, SEED + 1000 + i * 10 + j)
        saved = []
        for clf in MODELS:
            for key, (c, kind) in BASE_SPECS.items():
                a = hybrid(P['A'], P['ztr'][key], c['lam'])
                b = hybrid(P['B'], P['zq'][key], c['lam'])
                v = evaluate_cached(
                    root / 'supp_inner' / f'{j}_{clf}_{key}.json', d, r, q, clf, key, P, a, b
                )
                saved.append(dict(dataset=name, fold=i, inner_fold=j, classifier=clf, arm=key, **v))
        write_json(fp, dict(split=split, rows=saved))
        rows.extend(saved)
        del P
        gc.collect()
    tab = pd.DataFrame(rows).groupby(['classifier', 'arm']).macro_f1.mean()
    selected = {
        c: {
            kind: max(
                [a for a in BASE_SPECS if a.startswith(kind + '_')], key=lambda a: float(tab[c, a])
            )
            for kind in ('fknn', 'graph')
        }
        for c in MODELS
    }
    return rows, selected


def supplemental_outer(name, i, tr, te):
    d = DATA[name]
    root = folder(name, i)
    split = ids_hash(d, tr, te)
    done = root / 'supp_done.json'
    if done.exists():
        v = json.loads(done.read_text())
        assert v['split'] == split
        assert len(v['rows']) == 4 * len(MODELS) and len(v['inner']) == len(INNER[name, i]) * len(
            MODELS
        ) * len(BASE_SPECS)
        assert (root / 'purity.csv').is_file() and hashlib.sha256(
            (root / 'purity.csv').read_bytes()
        ).hexdigest() == v['purity_sha256']
        return v
    ins, sel = supplemental_inner(name, i)
    keys = set(a for v in sel.values() for a in v.values())
    specs = {**MATCHED, **{a: BASE_SPECS[a] for a in sorted(keys)}}
    P = build_partition(d, tr, te, specs, SEED + 2000 + i)
    rows = []
    for clf in MODELS:
        for arm, key in [
            ('H_matched_local', 'matched_local'),
            ('H_matched_global', 'matched_global'),
            ('H_Fuzzy_kNN', sel[clf]['fknn']),
            ('H_GraphDiffusion', sel[clf]['graph']),
        ]:
            c, _ = specs[key]
            a = hybrid(P['A'], P['ztr'][key], c['lam'])
            b = hybrid(P['B'], P['zq'][key], c['lam'])
            v = evaluate_cached(
                root / 'supp_outer' / f'{clf}_{arm}.json', d, tr, te, clf, arm + '_' + key, P, a, b
            )
            rows.append(
                dict(dataset=name, fold=i, classifier=clf, arm=arm, chosen=key, lam=c['lam'], **v)
            )
    del P
    gc.collect()
    purity = purity_rows(d, tr, te, i)
    write_csv(root / 'purity.csv', purity)
    v = dict(
        split=split,
        rows=rows,
        inner=ins,
        selection=sel,
        purity_sha256=hashlib.sha256((root / 'purity.csv').read_bytes()).hexdigest(),
    )
    write_json(done, v)
    return v


def fresh_outer(name, i, tr, te):
    d = DATA[name]
    root = folder(name, i)
    done = root / 'fresh_done.json'
    split = ids_hash(d, tr, te)
    if done.exists():
        v = json.loads(done.read_text())
        assert v['split'] == split and len(v['rows']) == 3 * len(MODELS)
        return v
    scores = inner_search(name, i)
    sel = choose(scores)
    keys = {v[a] for v in sel.values() for a in ('local', 'distance')}
    specs = {k: bank_specs()[k] for k in sorted(keys)}
    P = build_partition(d, tr, te, specs, SEED + 2000 + i)
    rows = []
    for clf in MODELS:
        for arm, key in [
            ('X', 'X'),
            ('H_local', sel[clf]['local']),
            ('H_distance', sel[clf]['distance']),
        ]:
            a, b = candidate_matrices(P, key)
            v = evaluate_cached(
                root / 'fresh_outer' / f'{clf}_{arm}.json', d, tr, te, clf, arm + '_' + key, P, a, b
            )
            lam = 0.0 if key == 'X' else specs[key][0]['lam']
            rows.append(
                dict(dataset=name, fold=i, classifier=clf, arm=arm, chosen=key, lam=lam, **v)
            )
    v = dict(split=split, rows=rows, inner=scores, selection=sel)
    write_json(done, v)
    del P
    gc.collect()
    return v


# Notebook code cell 17
# Supplementary numerical checks

rng = np.random.default_rng(123)
aa = rng.random((18, 4)).astype(np.float32)
bb = rng.random((7, 4)).astype(np.float32)
yy = np.arange(18) % 3
cc = dict(FIXED, k=len(aa))
zz, _ = query_bank(aa, bb, yy, 3, {'l': (cc, 'local'), 'g': (cc, 'global_matched')})
assert np.allclose(
    zz['l'], zz['g'], atol=1e-6
), 'Full local support must equal matched global support'
P = graph_reference(aa, 5)
assert np.allclose(P.sum(1), 1) and np.all(P.diagonal() == 0)
zz, _ = query_bank(aa, bb, yy, 3, BASE_SPECS)
assert all(np.allclose(v.sum(1), 1, atol=1e-6) for v in zz.values())
print('Supplemental checks PASS: full-local/global equivalence, graph transition, baseline simplex')

# Verify the sparse graph identity used to avoid the large two-step matrix.
ids, _ = nearest(aa, bb, 5)
T = transition(ids, len(aa))
Y = np.eye(3)[yy]
assert np.allclose((T + T @ P) @ Y * 0.5, (T @ Y + T @ (P @ Y)) * 0.5)
print('Graph diffusion algebra: PASS')
write_json(RUN / 'supp_unit_tests.json', {'passed': 4})


# Notebook code cell 18
# IID evaluation and archived results


def historical_reuse():
    software_ok = (
        HIST_ENV['versions'] == ENV['versions']
        and HIST_ENV['python'].split()[0] == ENV['python'].split()[0]
    )
    protocol_ok = all(HIST_CONFIG[k] == canonical(globals()[k]) for k in HIST_CONFIG)
    current = pd.read_csv(RUN / 'inner_assignments.csv').sort_values(
        ['dataset', 'outer_fold', 'inner_fold', 'row_id']
    )
    data_match = {m['dataset']: m['historical_data_match'] for m in META}
    eligible = {}
    for name in DATA:
        if name not in PRIOR:
            eligible[name] = False
            continue
        h = hashlib.sha256(
            current.loc[current.dataset == name, ['outer_fold', 'inner_fold', 'row_id']]
            .to_numpy(dtype='<i8')
            .tobytes()
        ).hexdigest()
        inner_match = h == HIST_INNER_HASH[name]
        if not inner_match and STRICT_HISTORICAL_MATCH:
            raise ValueError(f'Historical inner split mismatch: {name}')
        outer_match = json.loads((RUN / 'checkpoints' / name / 'split.json').read_text())[
            'historical_match'
        ]
        eligible[name] = bool(
            software_ok
            and protocol_ok
            and data_match[name] is True
            and outer_match is True
            and inner_match
        )
    return eligible


HIST_OK = historical_reuse()
verify_record(RUN / 'historical_reuse.json', HIST_OK)
print('Reuse archived IID results:', [n for n, ok in HIST_OK.items() if ok])
print('Recompute IID results:', [n for n, ok in HIST_OK.items() if not ok])

for name, d in DATA.items():
    d['name'] = name

supp_rows = []
inner_rows = []
old_rows = []
diag_files = []
expected_arms = {(c, a) for c in MODELS for a in ('X', 'H_local', 'H_distance')}
for name, fs in PLAN.items():
    for i, (tr, te) in enumerate(fs):
        if HIST_OK[name]:
            rr = [r for r in HIST_ROWS if r['dataset'] == name and r['fold'] == i]
            assert len(rr) == len(expected_arms)
            assert {(r['classifier'], r['arm']) for r in rr} == expected_arms
            assert all(r['n_train'] == len(tr) and r['n_test'] == len(te) for r in rr)
            old_rows.extend(dict(r, provenance='archived_iid') for r in rr)
        else:
            rr = fresh_outer(name, i, tr, te)['rows']
            old_rows.extend(dict(r, provenance='recomputed_iid') for r in rr)
        v = supplemental_outer(name, i, tr, te)
        supp_rows.extend(dict(r, provenance='new_iid') for r in v['rows'])
        inner_rows.extend(v['inner'])
        diag_files.append(folder(name, i) / 'purity.csv')
    write_csv(RUN / 'iid_partial.csv', pd.DataFrame(old_rows + supp_rows))
    print('[IID COMPLETE]', name, flush=True)

IID = pd.DataFrame(old_rows + supp_rows)
INNER_SUPP = pd.DataFrame(inner_rows)
assert set(IID.dataset) == set(ORIGINAL12)
assert not IID.duplicated(['dataset', 'fold', 'classifier', 'arm']).any()
assert len(IID) == sum(map(len, PLAN.values())) * len(MODELS) * 7
assert IID[METRICS[:3]].apply(lambda x: x.between(0, 1).all()).all()
write_csv(RUN / 'iid_results.csv', IID)
write_csv(RUN / 'baseline_inner_scores.csv', INNER_SUPP)
PURITY = pd.concat([pd.read_csv(p) for p in diag_files], ignore_index=True)
assert not PURITY.duplicated(['dataset', 'config', 'row_id']).any()
assert len(PURITY) == len(GRID) * sum(len(d['y']) for d in DATA.values())
write_csv(RUN / 'purity_per_query.csv', PURITY)


# Notebook code cell 19
# Grouped sensitivity
# Prespecified duplicate audit for Segment and Page-blocks only.
# All three split levels keep duplicate-feature groups separate.


def make_group_plan(names):
    plans = {}
    ins = {}
    records = []
    innerrecords = []
    for name in names:
        d = DATA[name]
        fs = strat_splits(d['y'], d['groups'], OUTER_FOLDS, SEED, True)
        plans[name] = fs
        for i, (tr, te) in enumerate(fs):
            assert not np.intersect1d(d['groups'][tr], d['groups'][te]).size
            records.extend(
                dict(dataset=name, fold=i, row_id=int(r), group=str(g))
                for r, g in zip(d['ids'][te], d['groups'][te])
            )
            vv = strat_splits(d['y'][tr], d['groups'][tr], INNER_FOLDS, SEED + 100 + i, True)
            ins[name, i] = [(tr[a], tr[b]) for a, b in vv]
            for j, (a, b) in enumerate(ins[name, i]):
                assert not np.intersect1d(d['groups'][a], d['groups'][b]).size
                innerrecords.extend(
                    dict(dataset=name, outer_fold=i, inner_fold=j, row_id=int(r), group=str(g))
                    for r, g in zip(d['ids'][b], d['groups'][b])
                )
    return plans, ins, records, innerrecords


GROUPED = pd.DataFrame()
GROUPED_INNER = pd.DataFrame()
if GROUP_TARGETS:
    gp, gi, gr, gir = make_group_plan(GROUP_TARGETS)
    write_csv(RUN / 'grouped_outer_assignments.csv', pd.DataFrame(gr))
    write_csv(RUN / 'grouped_inner_assignments.csv', pd.DataFrame(gir))
    oldmode, oldinner = OUTER_MODE, INNER
    try:
        OUTER_MODE = 'grouped'
        INNER = gi
        rr = []
        ii = []
        for name, fs in gp.items():
            for i, (tr, te) in enumerate(fs):
                v = fresh_outer(name, i, tr, te)
                rr.extend(v['rows'])
                ii.extend(v['inner'])
            write_csv(RUN / 'grouped_partial.csv', pd.DataFrame(rr))
        GROUPED = pd.DataFrame(rr)
        GROUPED_INNER = pd.DataFrame(ii)
        assert len(GROUPED) == sum(map(len, gp.values())) * 3 * len(MODELS)
        write_csv(RUN / 'grouped_results.csv', GROUPED)
        write_csv(RUN / 'grouped_inner_scores.csv', GROUPED_INNER)
    finally:
        OUTER_MODE, INNER = oldmode, oldinner
else:
    print('Grouped CV skipped: no prespecified duplicate-audit dataset in this notebook.')


# Notebook code cell 20
# Dataset-level statistics and purity
# Each dataset contributes one paired mean, not one observation per fold.
# Purity summaries are macro-averaged within class and evaluated on query labels.

metrics = METRICS[:3]
MEANS = IID.groupby(['dataset', 'classifier', 'arm'], as_index=False)[metrics].mean()
write_csv(RUN / 'iid_dataset_means.csv', MEANS)
write_csv(
    RUN / 'iid_dataset_sd.csv',
    IID.groupby(['dataset', 'classifier', 'arm'], as_index=False)[metrics].std(),
)
comparisons = [
    ('H_matched_local', 'H_matched_global'),
    ('H_local', 'H_Fuzzy_kNN'),
    ('H_local', 'H_GraphDiffusion'),
    ('H_local', 'H_distance'),
    ('H_local', 'X'),
]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def paired_summary(MEANS):
    rows = []
    for metric in metrics:
        for a, b in comparisons:
            fam = []
            for clf in MODELS:
                tab = MEANS[MEANS.classifier == clf].pivot(
                    index='dataset', columns='arm', values=metric
                )
                assert set(tab.index) == set(ORIGINAL12)
                assert tab[[a, b]].notna().all().all()
                delta = (tab[a] - tab[b]).to_numpy()
                nonzero = delta[np.abs(delta) > 1e-12]
                n = len(delta)
                rank = stats.rankdata(abs(nonzero))
                rbc = float(np.sum(np.sign(nonzero) * rank) / rank.sum()) if len(rank) else 0.0
                p = (
                    float(stats.wilcoxon(nonzero).pvalue)
                    if len(nonzero) and n > 1
                    else (1.0 if n > 1 else np.nan)
                )
                rng = np.random.default_rng(SEED)
                ci = (
                    np.quantile(
                        rng.choice(delta, size=(10000, n), replace=True).mean(1), [0.025, 0.975]
                    )
                    if n > 1
                    else [np.nan, np.nan]
                )
                fam.append(
                    dict(
                        metric=metric,
                        comparison=a + ' vs ' + b,
                        classifier=clf,
                        n_dataset=n,
                        mean_delta_pp=100 * delta.mean(),
                        wins=int((delta > 1e-12).sum()),
                        ties=int((abs(delta) <= 1e-12).sum()),
                        losses=int((delta < -1e-12).sum()),
                        p=p,
                        rank_biserial=rbc if n > 1 else np.nan,
                        ci_low_pp=100 * ci[0],
                        ci_high_pp=100 * ci[1],
                    )
                )
            adj = holm([r['p'] for r in fam]) if n > 1 else [np.nan] * len(fam)
            for r, p in zip(fam, adj):
                rows.append(dict(r, holm_within_comparison_metric=p))
    return pd.DataFrame(rows)


STATS = paired_summary(MEANS)
write_csv(RUN / 'iid_paired_statistics.csv', STATS)
PURITY['delta_purity'] = PURITY.purity_fuzzy - PURITY.purity_distance
PURITY['delta_true_support'] = PURITY.true_support_fuzzy - PURITY.true_support_distance
cols = [
    'purity_unweighted',
    'purity_distance',
    'purity_fuzzy',
    'delta_purity',
    'true_support_distance',
    'true_support_fuzzy',
    'delta_true_support',
    'effective_distance',
    'effective_fuzzy',
    'cover_mean',
    'cover_sd',
    'cover_zero',
    'fallback',
]
classmeans = PURITY.groupby(['dataset', 'config', 'label'], as_index=False)[cols].mean()
write_csv(RUN / 'purity_class_means.csv', classmeans)
write_csv(
    RUN / 'purity_macro_class.csv',
    classmeans.groupby(['dataset', 'config'], as_index=False)[cols].mean(),
)
write_csv(
    RUN / 'purity_micro.csv', PURITY.groupby(['dataset', 'config'], as_index=False)[cols].mean()
)
sel = IID[IID.arm == 'H_local'][['dataset', 'fold', 'classifier', 'chosen']].copy()
sel['config'] = sel.chosen.str.split('_').str[-1]
qsel = PURITY.merge(
    sel[['dataset', 'fold', 'classifier', 'config']],
    on=['dataset', 'fold', 'config'],
    validate='many_to_many',
)
sc = qsel.groupby(['dataset', 'classifier', 'label'], as_index=False)[cols].mean()
write_csv(RUN / 'purity_selected_class_means.csv', sc)
write_csv(
    RUN / 'purity_selected_macro.csv',
    sc.groupby(['dataset', 'classifier'], as_index=False)[cols].mean(),
)
if len(GROUPED):
    g = GROUPED.groupby(['dataset', 'classifier', 'arm'], as_index=False)[metrics].mean()
    h = MEANS[MEANS.arm.isin(['X', 'H_local', 'H_distance'])]
    compare = g.merge(
        h, on=['dataset', 'classifier', 'arm'], suffixes=('_grouped', '_iid'), validate='one_to_one'
    )
    for m in metrics:
        compare[m + '_grouped_minus_iid_pp'] = 100 * (compare[m + '_grouped'] - compare[m + '_iid'])
    write_csv(RUN / 'grouped_vs_iid.csv', compare)
display(STATS[STATS.metric == 'macro_f1'].round(5))
display(classmeans.head())


# Notebook code cell 21
# Export results and backup

assert set(IID.dataset) == set(ORIGINAL12) and len(PURITY) > 0
write_json(
    RUN / 'completion.json',
    dict(
        complete=True,
        datasets=list(DATA),
        iid_rows=len(IID),
        inner_rows=len(INNER_SUPP),
        purity_rows=len(PURITY),
        grouped_rows=len(GROUPED),
        historical_reused=[n for n, ok in HIST_OK.items() if ok],
        external_included=False,
    ),
)
manifest = {
    str(p.relative_to(RUN)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(RUN.rglob('*'))
    if p.is_file() and p.name != 'manifest_sha256.json' and not p.name.endswith('.tmp')
}
write_json(RUN / 'manifest_sha256.json', manifest)
print('SUPPLEMENT COMPLETE')
backup_checkpoints(download=False)

