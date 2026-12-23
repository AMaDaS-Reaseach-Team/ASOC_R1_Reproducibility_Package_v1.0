# Generated from archived source cells. See docs/source_provenance.json.
# Notebook cell 1
# CELL01 | LCB supplementary protocol
# CELL01 | Environment, fixed research protocol, local checkpoints
# LCB-FBCRM: proposed local/class-balanced FBCRM; exploratory development on previously viewed benchmarks.
# No Drive. All outer test labels are used only for splitting/evaluation. Do not edit grid after seeing results.
import os,sys,time,json,hashlib,platform,gc,random,shutil,inspect,threading
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.datasets import fetch_openml,fetch_covtype,load_wine,load_breast_cancer,load_iris,make_classification
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold,KFold,GroupKFold
from sklearn.preprocessing import OneHotEncoder,MinMaxScaler,LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import psutil
import matplotlib.pyplot as plt
from IPython.display import display
SMOKE=os.environ.get('FBCRM_SMOKE','0')=='1'
SEED=42; JOBS=2; MAIN_CAP=20000; OUTER_FOLDS=5; INNER_FOLDS=3; CF_FOLDS=3
ANCHORS=32; BLOCK=128; SHRINK=.05; MODELS=('SVM','kNN','RF','XGB')
# iid: same original outer splits. grouped: separate duplicate-aware sensitivity run.
OUTER_MODE='iid'  # separate grouped sensitivity executed later
STRICT_HISTORICAL_MATCH=True # False permits a NEW run with explicit non-comparability flag.
GLOBAL_CONTROL=True # exact global cover comparator, cross-fitted, at beta=.5/lambda=1
RUN_SCALABILITY=True; SCALE_SIZES=(500,1000,2000,5000,10000,20000)
NOISE_LEVELS=(0.,.05,.10); ROBUST_MODELS=('SVM','kNN')
# Equal candidate budgets for fuzzy and distance-only support. Fixed, not dataset-specific.
GRID=[dict(id='a',k=15,beta=.5,rho=0.,lam=.5),dict(id='b',k=50,beta=.5,rho=.5,lam=1.),dict(id='c',k=15,beta=.8,rho=.5,lam=1.),dict(id='d',k=50,beta=.3,rho=0.,lam=.5)]
if SMOKE:
    MAIN_CAP=90; OUTER_FOLDS=2; INNER_FOLDS=2; CF_FOLDS=2; ANCHORS=8; BLOCK=16; SCALE_SIZES=(30,60)
    GRID=[dict(id='a',k=5,beta=.5,rho=0.,lam=.5),dict(id='b',k=10,beta=.8,rho=.5,lam=1.)]
random.seed(SEED); np.random.seed(SEED)
assert OUTER_MODE in ('iid','grouped')
ROOT=Path(os.environ.get('FBCRM_OUT','/content/LCB_supp_mnist' if Path('/content').is_dir() else 'LCB_supp_mnist'))
RUN=ROOT/(('smoke_' if SMOKE else '')+os.environ.get('FBCRM_RUN_ID','supp_mnist_v1'))
RUN.mkdir(parents=True,exist_ok=True)
for p in ('checkpoints','figures','sessions'): (RUN/p).mkdir(exist_ok=True)
SESSION=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())
CONFIG={k:globals()[k] for k in ('SMOKE','SEED','JOBS','MAIN_CAP','OUTER_FOLDS','INNER_FOLDS','CF_FOLDS','ANCHORS','BLOCK','SHRINK','MODELS','OUTER_MODE','STRICT_HISTORICAL_MATCH','GLOBAL_CONTROL','RUN_SCALABILITY','SCALE_SIZES','NOISE_LEVELS','ROBUST_MODELS','GRID')}
CONFIG.update(release_fingerprint='140243b5cd8537c4e134e1a34b1a2175e2a2d07b3baeb21e98408fa65c9b80ae',schema='lcb-supp-v1',dataset_scope='MNIST',primary_metric='macro_f1',primary_group='MNIST',primary_arm='H_matched_local vs H_matched_global',selection='same frozen LCB grid; baseline grid k=15/50 x lambda=.5/1',classifier='SVM RBF C=1 fixed gamma from X; kNN k=5; RF/XGB 100 trees (smoke 5)',crossfit='label-independent KFold or GroupKFold; reference-only fit',sampling='same constrained stratified quota',status='exploratory supplements; frozen external validation optional',matched_config='B (second original grid entry)',group_targets=[])
ENV=dict(python=sys.version,platform=platform.platform(),ram=psutil.virtual_memory().total,cpu=os.cpu_count(),versions={p:version(p) for p in ('numpy','pandas','scipy','scikit-learn','xgboost','psutil','matplotlib','threadpoolctl')})
def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8'); t.replace(path)
def write_csv(path,df):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp'); df.to_csv(t,index=False); t.replace(path)
def canonical(x): return json.loads(json.dumps(x,default=str))
def verify_record(path,obj):
    path=Path(path)
    if path.exists() and json.loads(path.read_text())!=canonical(obj): raise ValueError(f'Incompatible checkpoint: {path}; use a new RUN_ID')
    if not path.exists(): write_json(path,obj)
verify_record(RUN/'config.json',CONFIG)
if (RUN/'environment.json').exists():
    old=json.loads((RUN/'environment.json').read_text())
    if old['versions']!=ENV['versions'] or old['python'].split()[0]!=ENV['python'].split()[0]: raise ValueError('Software changed; use original environment or new run ID')
else: write_json(RUN/'environment.json',ENV)
write_json(RUN/'sessions'/(SESSION+'.json'),ENV)
(RUN/'completion.json').unlink(missing_ok=True)
def backup_checkpoints(download=False):
    path=shutil.make_archive(str(ROOT/(RUN.name+'_'+time.strftime('%Y%m%d_%H%M%S'))),'zip',root_dir=ROOT,base_dir=RUN.name)
    print(path)
    if download:
        from google.colab import files
        files.download(path)
    return path
print('RUN:',RUN,'SMOKE:',SMOKE,'RAM GiB:',round(psutil.virtual_memory().available/2**30,2))
print('Local storage only. Download backups. Full mode is computationally expensive.')


# Notebook cell 2
# CELL02 | LCB supplementary protocol
# Dataset specs and archived LCB reference results (immutable source: lcb_mnist_v1_iid_20261211_160953.zip)
UNION=['mnist_784']
SPECS={'mnist_784': {'n': 70000, 'd': 784, 'classes': 10, 'openml_id': '554', 'openml_version': '1', 'source_md5': '0298d579eb1b86163de7723944c7e495', 'categorical_columns': [], 'numerical_columns': ['pixel1', 'pixel2', 'pixel3', 'pixel4', 'pixel5', 'pixel6', 'pixel7', 'pixel8', 'pixel9', 'pixel10', 'pixel11', 'pixel12', 'pixel13', 'pixel14', 'pixel15', 'pixel16', 'pixel17', 'pixel18', 'pixel19', 'pixel20', 'pixel21', 'pixel22', 'pixel23', 'pixel24', 'pixel25', 'pixel26', 'pixel27', 'pixel28', 'pixel29', 'pixel30', 'pixel31', 'pixel32', 'pixel33', 'pixel34', 'pixel35', 'pixel36', 'pixel37', 'pixel38', 'pixel39', 'pixel40', 'pixel41', 'pixel42', 'pixel43', 'pixel44', 'pixel45', 'pixel46', 'pixel47', 'pixel48', 'pixel49', 'pixel50', 'pixel51', 'pixel52', 'pixel53', 'pixel54', 'pixel55', 'pixel56', 'pixel57', 'pixel58', 'pixel59', 'pixel60', 'pixel61', 'pixel62', 'pixel63', 'pixel64', 'pixel65', 'pixel66', 'pixel67', 'pixel68', 'pixel69', 'pixel70', 'pixel71', 'pixel72', 'pixel73', 'pixel74', 'pixel75', 'pixel76', 'pixel77', 'pixel78', 'pixel79', 'pixel80', 'pixel81', 'pixel82', 'pixel83', 'pixel84', 'pixel85', 'pixel86', 'pixel87', 'pixel88', 'pixel89', 'pixel90', 'pixel91', 'pixel92', 'pixel93', 'pixel94', 'pixel95', 'pixel96', 'pixel97', 'pixel98', 'pixel99', 'pixel100', 'pixel101', 'pixel102', 'pixel103', 'pixel104', 'pixel105', 'pixel106', 'pixel107', 'pixel108', 'pixel109', 'pixel110', 'pixel111', 'pixel112', 'pixel113', 'pixel114', 'pixel115', 'pixel116', 'pixel117', 'pixel118', 'pixel119', 'pixel120', 'pixel121', 'pixel122', 'pixel123', 'pixel124', 'pixel125', 'pixel126', 'pixel127', 'pixel128', 'pixel129', 'pixel130', 'pixel131', 'pixel132', 'pixel133', 'pixel134', 'pixel135', 'pixel136', 'pixel137', 'pixel138', 'pixel139', 'pixel140', 'pixel141', 'pixel142', 'pixel143', 'pixel144', 'pixel145', 'pixel146', 'pixel147', 'pixel148', 'pixel149', 'pixel150', 'pixel151', 'pixel152', 'pixel153', 'pixel154', 'pixel155', 'pixel156', 'pixel157', 'pixel158', 'pixel159', 'pixel160', 'pixel161', 'pixel162', 'pixel163', 'pixel164', 'pixel165', 'pixel166', 'pixel167', 'pixel168', 'pixel169', 'pixel170', 'pixel171', 'pixel172', 'pixel173', 'pixel174', 'pixel175', 'pixel176', 'pixel177', 'pixel178', 'pixel179', 'pixel180', 'pixel181', 'pixel182', 'pixel183', 'pixel184', 'pixel185', 'pixel186', 'pixel187', 'pixel188', 'pixel189', 'pixel190', 'pixel191', 'pixel192', 'pixel193', 'pixel194', 'pixel195', 'pixel196', 'pixel197', 'pixel198', 'pixel199', 'pixel200', 'pixel201', 'pixel202', 'pixel203', 'pixel204', 'pixel205', 'pixel206', 'pixel207', 'pixel208', 'pixel209', 'pixel210', 'pixel211', 'pixel212', 'pixel213', 'pixel214', 'pixel215', 'pixel216', 'pixel217', 'pixel218', 'pixel219', 'pixel220', 'pixel221', 'pixel222', 'pixel223', 'pixel224', 'pixel225', 'pixel226', 'pixel227', 'pixel228', 'pixel229', 'pixel230', 'pixel231', 'pixel232', 'pixel233', 'pixel234', 'pixel235', 'pixel236', 'pixel237', 'pixel238', 'pixel239', 'pixel240', 'pixel241', 'pixel242', 'pixel243', 'pixel244', 'pixel245', 'pixel246', 'pixel247', 'pixel248', 'pixel249', 'pixel250', 'pixel251', 'pixel252', 'pixel253', 'pixel254', 'pixel255', 'pixel256', 'pixel257', 'pixel258', 'pixel259', 'pixel260', 'pixel261', 'pixel262', 'pixel263', 'pixel264', 'pixel265', 'pixel266', 'pixel267', 'pixel268', 'pixel269', 'pixel270', 'pixel271', 'pixel272', 'pixel273', 'pixel274', 'pixel275', 'pixel276', 'pixel277', 'pixel278', 'pixel279', 'pixel280', 'pixel281', 'pixel282', 'pixel283', 'pixel284', 'pixel285', 'pixel286', 'pixel287', 'pixel288', 'pixel289', 'pixel290', 'pixel291', 'pixel292', 'pixel293', 'pixel294', 'pixel295', 'pixel296', 'pixel297', 'pixel298', 'pixel299', 'pixel300', 'pixel301', 'pixel302', 'pixel303', 'pixel304', 'pixel305', 'pixel306', 'pixel307', 'pixel308', 'pixel309', 'pixel310', 'pixel311', 'pixel312', 'pixel313', 'pixel314', 'pixel315', 'pixel316', 'pixel317', 'pixel318', 'pixel319', 'pixel320', 'pixel321', 'pixel322', 'pixel323', 'pixel324', 'pixel325', 'pixel326', 'pixel327', 'pixel328', 'pixel329', 'pixel330', 'pixel331', 'pixel332', 'pixel333', 'pixel334', 'pixel335', 'pixel336', 'pixel337', 'pixel338', 'pixel339', 'pixel340', 'pixel341', 'pixel342', 'pixel343', 'pixel344', 'pixel345', 'pixel346', 'pixel347', 'pixel348', 'pixel349', 'pixel350', 'pixel351', 'pixel352', 'pixel353', 'pixel354', 'pixel355', 'pixel356', 'pixel357', 'pixel358', 'pixel359', 'pixel360', 'pixel361', 'pixel362', 'pixel363', 'pixel364', 'pixel365', 'pixel366', 'pixel367', 'pixel368', 'pixel369', 'pixel370', 'pixel371', 'pixel372', 'pixel373', 'pixel374', 'pixel375', 'pixel376', 'pixel377', 'pixel378', 'pixel379', 'pixel380', 'pixel381', 'pixel382', 'pixel383', 'pixel384', 'pixel385', 'pixel386', 'pixel387', 'pixel388', 'pixel389', 'pixel390', 'pixel391', 'pixel392', 'pixel393', 'pixel394', 'pixel395', 'pixel396', 'pixel397', 'pixel398', 'pixel399', 'pixel400', 'pixel401', 'pixel402', 'pixel403', 'pixel404', 'pixel405', 'pixel406', 'pixel407', 'pixel408', 'pixel409', 'pixel410', 'pixel411', 'pixel412', 'pixel413', 'pixel414', 'pixel415', 'pixel416', 'pixel417', 'pixel418', 'pixel419', 'pixel420', 'pixel421', 'pixel422', 'pixel423', 'pixel424', 'pixel425', 'pixel426', 'pixel427', 'pixel428', 'pixel429', 'pixel430', 'pixel431', 'pixel432', 'pixel433', 'pixel434', 'pixel435', 'pixel436', 'pixel437', 'pixel438', 'pixel439', 'pixel440', 'pixel441', 'pixel442', 'pixel443', 'pixel444', 'pixel445', 'pixel446', 'pixel447', 'pixel448', 'pixel449', 'pixel450', 'pixel451', 'pixel452', 'pixel453', 'pixel454', 'pixel455', 'pixel456', 'pixel457', 'pixel458', 'pixel459', 'pixel460', 'pixel461', 'pixel462', 'pixel463', 'pixel464', 'pixel465', 'pixel466', 'pixel467', 'pixel468', 'pixel469', 'pixel470', 'pixel471', 'pixel472', 'pixel473', 'pixel474', 'pixel475', 'pixel476', 'pixel477', 'pixel478', 'pixel479', 'pixel480', 'pixel481', 'pixel482', 'pixel483', 'pixel484', 'pixel485', 'pixel486', 'pixel487', 'pixel488', 'pixel489', 'pixel490', 'pixel491', 'pixel492', 'pixel493', 'pixel494', 'pixel495', 'pixel496', 'pixel497', 'pixel498', 'pixel499', 'pixel500', 'pixel501', 'pixel502', 'pixel503', 'pixel504', 'pixel505', 'pixel506', 'pixel507', 'pixel508', 'pixel509', 'pixel510', 'pixel511', 'pixel512', 'pixel513', 'pixel514', 'pixel515', 'pixel516', 'pixel517', 'pixel518', 'pixel519', 'pixel520', 'pixel521', 'pixel522', 'pixel523', 'pixel524', 'pixel525', 'pixel526', 'pixel527', 'pixel528', 'pixel529', 'pixel530', 'pixel531', 'pixel532', 'pixel533', 'pixel534', 'pixel535', 'pixel536', 'pixel537', 'pixel538', 'pixel539', 'pixel540', 'pixel541', 'pixel542', 'pixel543', 'pixel544', 'pixel545', 'pixel546', 'pixel547', 'pixel548', 'pixel549', 'pixel550', 'pixel551', 'pixel552', 'pixel553', 'pixel554', 'pixel555', 'pixel556', 'pixel557', 'pixel558', 'pixel559', 'pixel560', 'pixel561', 'pixel562', 'pixel563', 'pixel564', 'pixel565', 'pixel566', 'pixel567', 'pixel568', 'pixel569', 'pixel570', 'pixel571', 'pixel572', 'pixel573', 'pixel574', 'pixel575', 'pixel576', 'pixel577', 'pixel578', 'pixel579', 'pixel580', 'pixel581', 'pixel582', 'pixel583', 'pixel584', 'pixel585', 'pixel586', 'pixel587', 'pixel588', 'pixel589', 'pixel590', 'pixel591', 'pixel592', 'pixel593', 'pixel594', 'pixel595', 'pixel596', 'pixel597', 'pixel598', 'pixel599', 'pixel600', 'pixel601', 'pixel602', 'pixel603', 'pixel604', 'pixel605', 'pixel606', 'pixel607', 'pixel608', 'pixel609', 'pixel610', 'pixel611', 'pixel612', 'pixel613', 'pixel614', 'pixel615', 'pixel616', 'pixel617', 'pixel618', 'pixel619', 'pixel620', 'pixel621', 'pixel622', 'pixel623', 'pixel624', 'pixel625', 'pixel626', 'pixel627', 'pixel628', 'pixel629', 'pixel630', 'pixel631', 'pixel632', 'pixel633', 'pixel634', 'pixel635', 'pixel636', 'pixel637', 'pixel638', 'pixel639', 'pixel640', 'pixel641', 'pixel642', 'pixel643', 'pixel644', 'pixel645', 'pixel646', 'pixel647', 'pixel648', 'pixel649', 'pixel650', 'pixel651', 'pixel652', 'pixel653', 'pixel654', 'pixel655', 'pixel656', 'pixel657', 'pixel658', 'pixel659', 'pixel660', 'pixel661', 'pixel662', 'pixel663', 'pixel664', 'pixel665', 'pixel666', 'pixel667', 'pixel668', 'pixel669', 'pixel670', 'pixel671', 'pixel672', 'pixel673', 'pixel674', 'pixel675', 'pixel676', 'pixel677', 'pixel678', 'pixel679', 'pixel680', 'pixel681', 'pixel682', 'pixel683', 'pixel684', 'pixel685', 'pixel686', 'pixel687', 'pixel688', 'pixel689', 'pixel690', 'pixel691', 'pixel692', 'pixel693', 'pixel694', 'pixel695', 'pixel696', 'pixel697', 'pixel698', 'pixel699', 'pixel700', 'pixel701', 'pixel702', 'pixel703', 'pixel704', 'pixel705', 'pixel706', 'pixel707', 'pixel708', 'pixel709', 'pixel710', 'pixel711', 'pixel712', 'pixel713', 'pixel714', 'pixel715', 'pixel716', 'pixel717', 'pixel718', 'pixel719', 'pixel720', 'pixel721', 'pixel722', 'pixel723', 'pixel724', 'pixel725', 'pixel726', 'pixel727', 'pixel728', 'pixel729', 'pixel730', 'pixel731', 'pixel732', 'pixel733', 'pixel734', 'pixel735', 'pixel736', 'pixel737', 'pixel738', 'pixel739', 'pixel740', 'pixel741', 'pixel742', 'pixel743', 'pixel744', 'pixel745', 'pixel746', 'pixel747', 'pixel748', 'pixel749', 'pixel750', 'pixel751', 'pixel752', 'pixel753', 'pixel754', 'pixel755', 'pixel756', 'pixel757', 'pixel758', 'pixel759', 'pixel760', 'pixel761', 'pixel762', 'pixel763', 'pixel764', 'pixel765', 'pixel766', 'pixel767', 'pixel768', 'pixel769', 'pixel770', 'pixel771', 'pixel772', 'pixel773', 'pixel774', 'pixel775', 'pixel776', 'pixel777', 'pixel778', 'pixel779', 'pixel780', 'pixel781', 'pixel782', 'pixel783', 'pixel784'], 'label_values': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'], 'source': {'provider': 'openml', 'identifier': 'mnist_784', 'requested_version': 1}}}
PRIOR={'mnist_784': {'n': 20000, 'folds': 5, 'assignment_sha256': 'e8ac4f14e12bd91372e08e64c56b13a3136c9ae1882a4deabaf846acf99e528c', 'sample_data_sha256': '4082b2084ace076d0b94229569a525df023f2f66b803656967bfb8cfa6cc1709'}}
GROUPS={'MNIST': ['mnist_784']}
GROUP_TARGETS=[]
HIST_CONFIG={'SMOKE': False, 'SEED': 42, 'JOBS': 2, 'MAIN_CAP': 20000, 'OUTER_FOLDS': 5, 'INNER_FOLDS': 3, 'CF_FOLDS': 3, 'ANCHORS': 32, 'BLOCK': 128, 'SHRINK': 0.05, 'MODELS': ['SVM', 'kNN', 'RF', 'XGB'], 'OUTER_MODE': 'iid', 'STRICT_HISTORICAL_MATCH': True, 'GLOBAL_CONTROL': True, 'RUN_SCALABILITY': True, 'SCALE_SIZES': [500, 1000, 2000, 5000, 10000, 20000], 'NOISE_LEVELS': [0.0, 0.05, 0.1], 'ROBUST_MODELS': ['SVM', 'kNN'], 'GRID': [{'id': 'a', 'k': 15, 'beta': 0.5, 'rho': 0.0, 'lam': 0.5}, {'id': 'b', 'k': 50, 'beta': 0.5, 'rho': 0.5, 'lam': 1.0}, {'id': 'c', 'k': 15, 'beta': 0.8, 'rho': 0.5, 'lam': 1.0}, {'id': 'd', 'k': 50, 'beta': 0.3, 'rho': 0.0, 'lam': 0.5}], 'release_fingerprint': '4f17f15d3b02eb6dd4b665fec4662b06189918c659fa80cb0daf5f7bdee7c98a', 'schema': 'lcb-v2-mnist-only', 'dataset_scope': 'MNIST only; merge with Original11 and Union20 after compatibility checks', 'primary_metric': 'macro_f1', 'primary_group': 'MNIST_only (descriptive; pooled primary Original12 after merge)', 'primary_arm': 'H_local vs X', 'selection': 'inner mean macro-F1; deterministic grid order ties; gate separately', 'classifier': 'SVM RBF C=1 fixed gamma from X per training partition; kNN k=5; RF/XGB 100 trees (smoke 5)', 'crossfit': 'label-independent KFold or GroupKFold; preprocess/anchors fitted on refs only', 'sampling': 'same constrained stratified quota as original', 'status': 'exploratory post-benchmark model development'}
HIST_ENV={'python': '3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]', 'platform': 'Linux-6.6.159+-x86_64-with-glibc2.39', 'ram': 13605818368, 'cpu': 2, 'versions': {'numpy': '2.4.6', 'pandas': '2.2.3', 'scipy': '1.16.3', 'scikit-learn': '1.6.1', 'xgboost': '3.4.1', 'psutil': '5.9.5', 'matplotlib': '3.10.0', 'threadpoolctl': '3.8.0'}}
HIST_INNER_HASH={'mnist_784': '9095f0c280208346820cd5b46fd9666fd6e669ff8843db79db8f1f8f5052be28'}
HIST_ROWS=[{'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.97025, 'balanced_accuracy': 0.970143653585419, 'macro_f1': 0.970045146902685, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9898477157360406, '1': 0.9844444444444445, '2': 0.9699248120300752, '3': 0.9558823529411765, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9688249400479616, '8': 0.9487179487179487, '9': 0.957286432160804}", 'fit_s': 22.78029829299976, 'predict_s': 17.947986821000086}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.9715, 'balanced_accuracy': 0.971327437263957, 'macro_f1': 0.971278107475016, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9866666666666667, '2': 0.9724310776942355, '3': 0.9632352941176471, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.941025641025641, '9': 0.9597989949748744}", 'fit_s': 24.60559652100028, 'predict_s': 16.630491401999734}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.9715, 'balanced_accuracy': 0.971338749481152, 'macro_f1': 0.971284850582755, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9866666666666667, '2': 0.9724310776942355, '3': 0.9607843137254902, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.9435897435897436, '9': 0.9597989949748744}", 'fit_s': 22.98829593099981, 'predict_s': 16.386375089000012}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95475, 'balanced_accuracy': 0.954092763701873, 'macro_f1': 0.95430396539652, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9538461538461539, '5': 0.9556786703601108, '6': 0.9821882951653944, '7': 0.9688249400479616, '8': 0.8564102564102564, '9': 0.9396984924623115}", 'fit_s': 0.009818490000271, 'predict_s': 2.952796026000214}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.95525, 'balanced_accuracy': 0.954593542591773, 'macro_f1': 0.954835286864499, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9564102564102565, '5': 0.9556786703601108, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.8615384615384616, '9': 0.9396984924623115}", 'fit_s': 0.00936204699974, 'predict_s': 3.003012240999851}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.95525, 'balanced_accuracy': 0.954593542591773, 'macro_f1': 0.954835286864499, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9564102564102565, '5': 0.9556786703601108, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.8615384615384616, '9': 0.9396984924623115}", 'fit_s': 0.009605792000002, 'predict_s': 4.431417264000174}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'RF', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95825, 'balanced_accuracy': 0.958026615618637, 'macro_f1': 0.957957874545314, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9755555555555555, '2': 0.9548872180451128, '3': 0.946078431372549, '4': 0.9564102564102565, '5': 0.9529085872576177, '6': 0.9770992366412213, '7': 0.9520383693045563, '8': 0.9256410256410257, '9': 0.9447236180904522}", 'fit_s': 8.529357793000145, 'predict_s': 0.104693595000299}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'RF', 'arm': 'H_local', 'chosen': 'L_a', 'lam': 0.5, 'accuracy': 0.96675, 'balanced_accuracy': 0.966337072133396, 'macro_f1': 0.966373553445232, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9866666666666667, '2': 0.9724310776942355, '3': 0.9607843137254902, '4': 0.9692307692307692, '5': 0.9584487534626038, '6': 0.9796437659033079, '7': 0.973621103117506, '8': 0.9153846153846154, '9': 0.9547738693467337}", 'fit_s': 10.10213310800009, 'predict_s': 0.100145414000053}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'RF', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.966, 'balanced_accuracy': 0.965722712934192, 'macro_f1': 0.965695754220203, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9844444444444445, '2': 0.9724310776942355, '3': 0.9534313725490197, '4': 0.9666666666666667, '5': 0.9667590027700831, '6': 0.9821882951653944, '7': 0.9712230215827338, '8': 0.9179487179487179, '9': 0.949748743718593}", 'fit_s': 10.121575300999666, 'predict_s': 0.10812843199983}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'XGB', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.962, 'balanced_accuracy': 0.961837901751776, 'macro_f1': 0.961758678888584, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9898477157360406, '1': 0.9777777777777777, '2': 0.9423558897243107, '3': 0.9583333333333334, '4': 0.9692307692307692, '5': 0.96398891966759, '6': 0.9643765903307888, '7': 0.9592326139088729, '8': 0.9384615384615385, '9': 0.9547738693467337}", 'fit_s': 122.98364088900009, 'predict_s': 0.096224623000126}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'XGB', 'arm': 'H_local', 'chosen': 'L_a', 'lam': 0.5, 'accuracy': 0.97075, 'balanced_accuracy': 0.970502168889078, 'macro_f1': 0.970547969418765, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.98, '2': 0.9724310776942355, '3': 0.9705882352941176, '4': 0.9692307692307692, '5': 0.96398891966759, '6': 0.9847328244274809, '7': 0.9760191846522782, '8': 0.9333333333333333, '9': 0.9623115577889447}", 'fit_s': 101.2422155539998, 'predict_s': 0.091926882999814}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'XGB', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.971, 'balanced_accuracy': 0.970777323654898, 'macro_f1': 0.970836920885684, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9777777777777777, '2': 0.974937343358396, '3': 0.9730392156862745, '4': 0.9692307692307692, '5': 0.961218836565097, '6': 0.9821882951653944, '7': 0.9712230215827338, '8': 0.9358974358974359, '9': 0.9673366834170855}", 'fit_s': 97.03067123500024, 'predict_s': 0.08715042699987}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.96725, 'balanced_accuracy': 0.96703535195184, 'macro_f1': 0.967048616741078, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 682, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9888888888888889, '2': 0.9423558897243107, '3': 0.9411764705882353, '4': 0.9846153846153847, '5': 0.9584487534626038, '6': 0.9770992366412213, '7': 0.9663461538461539, '8': 0.9692307692307692, '9': 0.9447236180904522}", 'fit_s': 25.429047374999755, 'predict_s': 16.386853138000333}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.97075, 'balanced_accuracy': 0.970564588524162, 'macro_f1': 0.970750993145892, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9423558897243107, '3': 0.9607843137254902, '4': 0.9871794871794872, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9615384615384616, '8': 0.9717948717948718, '9': 0.9472361809045227}", 'fit_s': 22.52923667699997, 'predict_s': 14.586945863999972}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.9705, 'balanced_accuracy': 0.970313332242755, 'macro_f1': 0.970482871647839, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9423558897243107, '3': 0.9607843137254902, '4': 0.9871794871794872, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9615384615384616, '8': 0.9717948717948718, '9': 0.9447236180904522}", 'fit_s': 22.21410360400023, 'predict_s': 14.587739691000024}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95675, 'balanced_accuracy': 0.956201026875564, 'macro_f1': 0.956644356229855, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 682, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9147869674185464, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9445983379501385, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}", 'fit_s': 0.009710545999951, 'predict_s': 2.931965804000356}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.95675, 'balanced_accuracy': 0.956201026875564, 'macro_f1': 0.956650118962809, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9147869674185464, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9445983379501385, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}", 'fit_s': 0.009350670999993, 'predict_s': 3.684822057999554}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.95675, 'balanced_accuracy': 0.95617464513173, 'macro_f1': 0.956641316413476, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9172932330827067, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9418282548476454, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}", 'fit_s': 0.014802699000029, 'predict_s': 3.778522595000141}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'RF', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.958, 'balanced_accuracy': 0.957342688034164, 'macro_f1': 0.957397659709463, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 682, 'class_recall': "{'0': 0.9924050632911392, '1': 0.9844444444444445, '2': 0.9298245614035088, '3': 0.946078431372549, '4': 0.9794871794871794, '5': 0.9141274238227147, '6': 0.9770992366412213, '7': 0.9591346153846154, '8': 0.9435897435897436, '9': 0.9472361809045227}", 'fit_s': 9.358262873000058, 'predict_s': 0.182290187000035}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'RF', 'arm': 'H_local', 'chosen': 'L_a', 'lam': 0.5, 'accuracy': 0.96925, 'balanced_accuracy': 0.969149906253297, 'macro_f1': 0.969173762079059, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9866666666666667, '2': 0.9548872180451128, '3': 0.9436274509803921, '4': 0.9846153846153847, '5': 0.9667590027700831, '6': 0.9821882951653944, '7': 0.9615384615384616, '8': 0.958974358974359, '9': 0.9547738693467337}", 'fit_s': 9.471388704000674, 'predict_s': 0.10862396199991}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'RF', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.9705, 'balanced_accuracy': 0.970266057814501, 'macro_f1': 0.970394118327287, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9573934837092731, '3': 0.9509803921568627, '4': 0.982051282051282, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9663461538461539, '8': 0.9538461538461539, '9': 0.957286432160804}", 'fit_s': 10.24900695100041, 'predict_s': 0.097855693000383}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'XGB', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.96575, 'balanced_accuracy': 0.965555687924121, 'macro_f1': 0.965594339995015, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 682, 'class_recall': "{'0': 0.9873417721518988, '1': 0.9888888888888889, '2': 0.9348370927318296, '3': 0.9485294117647058, '4': 0.9769230769230769, '5': 0.9667590027700831, '6': 0.9643765903307888, '7': 0.9615384615384616, '8': 0.9615384615384616, '9': 0.964824120603015}", 'fit_s': 124.06611854699986, 'predict_s': 0.10038672599967}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'XGB', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.971, 'balanced_accuracy': 0.970832023292774, 'macro_f1': 0.971013418603508, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9898734177215189, '1': 0.9866666666666667, '2': 0.9573934837092731, '3': 0.9656862745098039, '4': 0.9769230769230769, '5': 0.9667590027700831, '6': 0.9821882951653944, '7': 0.9591346153846154, '8': 0.9538461538461539, '9': 0.9698492462311558}", 'fit_s': 100.56612785000016, 'predict_s': 0.087062411000261}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'XGB', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.971, 'balanced_accuracy': 0.970828733220714, 'macro_f1': 0.971025346043685, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 692, 'class_recall': "{'0': 0.9924050632911392, '1': 0.9888888888888889, '2': 0.9548872180451128, '3': 0.9607843137254902, '4': 0.982051282051282, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9567307692307693, '8': 0.9615384615384616, '9': 0.964824120603015}", 'fit_s': 98.87154945899964, 'predict_s': 0.088577155000166}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.962, 'balanced_accuracy': 0.9618498337859, 'macro_f1': 0.961666909503125, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9822784810126582, '1': 0.9911111111111112, '2': 0.9548872180451128, '3': 0.9436274509803921, '4': 0.9743589743589743, '5': 0.9722991689750693, '6': 0.9770992366412213, '7': 0.9496402877697842, '8': 0.9512820512820512, '9': 0.9219143576826196}", 'fit_s': 23.307048337001103, 'predict_s': 17.967228477999015}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.96625, 'balanced_accuracy': 0.966139513182265, 'macro_f1': 0.966077602998276, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9873417721518988, '1': 0.9933333333333333, '2': 0.9548872180451128, '3': 0.9534313725490197, '4': 0.9717948717948718, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9496402877697842, '8': 0.958974358974359, '9': 0.9345088161209067}", 'fit_s': 24.271038490000137, 'predict_s': 16.171603187000073}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.96625, 'balanced_accuracy': 0.96615082539946, 'macro_f1': 0.966083515883388, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9873417721518988, '1': 0.9933333333333333, '2': 0.9548872180451128, '3': 0.9509803921568627, '4': 0.9743589743589743, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9496402877697842, '8': 0.958974358974359, '9': 0.9345088161209067}", 'fit_s': 23.25773616699917, 'predict_s': 16.002196821000325}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.9485, 'balanced_accuracy': 0.948097479100777, 'macro_f1': 0.948446072088408, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.9223057644110275, '3': 0.9338235294117647, '4': 0.941025641025641, '5': 0.9695290858725761, '6': 0.9694656488549618, '7': 0.9376498800959233, '8': 0.8897435897435897, '9': 0.929471032745592}", 'fit_s': 0.009497046999968, 'predict_s': 2.967966308000541}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.9505, 'balanced_accuracy': 0.950068582168414, 'macro_f1': 0.950524172590947, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.9223057644110275, '3': 0.9411764705882353, '4': 0.941025641025641, '5': 0.9667590027700831, '6': 0.9694656488549618, '7': 0.9400479616306955, '8': 0.8974358974358975, '9': 0.9345088161209067}", 'fit_s': 0.009518611001113, 'predict_s': 2.984547553000084}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.9505, 'balanced_accuracy': 0.95006279847842, 'macro_f1': 0.950513068092795, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.924812030075188, '3': 0.9411764705882353, '4': 0.941025641025641, '5': 0.9667590027700831, '6': 0.9694656488549618, '7': 0.9400479616306955, '8': 0.8948717948717949, '9': 0.9345088161209067}", 'fit_s': 0.009440617001019, 'predict_s': 3.723696060998918}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'RF', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.9535, 'balanced_accuracy': 0.953167492368421, 'macro_f1': 0.953178744585885, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9898734177215189, '1': 0.9866666666666667, '2': 0.9473684210526315, '3': 0.9313725490196079, '4': 0.9512820512820512, '5': 0.9529085872576177, '6': 0.9745547073791349, '7': 0.9424460431654677, '8': 0.9307692307692308, '9': 0.924433249370277}", 'fit_s': 9.186224536000736, 'predict_s': 0.094613519999257}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'RF', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.96325, 'balanced_accuracy': 0.963118219667301, 'macro_f1': 0.963074460160177, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.979746835443038, '1': 0.9888888888888889, '2': 0.9649122807017544, '3': 0.946078431372549, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9745547073791349, '7': 0.9520383693045563, '8': 0.9435897435897436, '9': 0.9345088161209067}", 'fit_s': 10.153481753999586, 'predict_s': 0.09589137399962}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'RF', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.9645, 'balanced_accuracy': 0.9644295171318, 'macro_f1': 0.964338924392367, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9873417721518988, '1': 0.9866666666666667, '2': 0.9598997493734336, '3': 0.9436274509803921, '4': 0.9692307692307692, '5': 0.9750692520775623, '6': 0.9745547073791349, '7': 0.9520383693045563, '8': 0.9512820512820512, '9': 0.9445843828715366}", 'fit_s': 9.708168337001553, 'predict_s': 0.19491909700082}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'XGB', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95525, 'balanced_accuracy': 0.954841704658011, 'macro_f1': 0.954914552159103, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9822784810126582, '1': 0.9933333333333333, '2': 0.9523809523809523, '3': 0.9411764705882353, '4': 0.9461538461538461, '5': 0.9584487534626038, '6': 0.9669211195928753, '7': 0.9424460431654677, '8': 0.9307692307692308, '9': 0.9345088161209067}", 'fit_s': 126.9306368969992, 'predict_s': 0.096037031999003}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'XGB', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.96475, 'balanced_accuracy': 0.964659019752324, 'macro_f1': 0.964485315007878, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9772151898734177, '1': 0.9888888888888889, '2': 0.9624060150375939, '3': 0.9436274509803921, '4': 0.9692307692307692, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9544364508393285, '8': 0.9487179487179487, '9': 0.9445843828715366}", 'fit_s': 98.97537450000164, 'predict_s': 0.085744586998771}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'XGB', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.966, 'balanced_accuracy': 0.965905339468147, 'macro_f1': 0.965766358553377, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.979746835443038, '1': 0.9911111111111112, '2': 0.9674185463659147, '3': 0.9411764705882353, '4': 0.9692307692307692, '5': 0.9778393351800554, '6': 0.9770992366412213, '7': 0.9544364508393285, '8': 0.9564102564102565, '9': 0.9445843828715366}", 'fit_s': 100.68345763700016, 'predict_s': 0.08887607899851}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.9705, 'balanced_accuracy': 0.970378749494059, 'macro_f1': 0.970246406865444, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9873096446700508, '1': 0.9866666666666667, '2': 0.9575, '3': 0.9632352941176471, '4': 0.9769230769230769, '5': 0.9778393351800554, '6': 0.9745547073791349, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.9345088161209067}", 'fit_s': 24.943341030000735, 'predict_s': 19.075224325000818}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.9735, 'balanced_accuracy': 0.973375610021018, 'macro_f1': 0.973305546689818, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9911111111111112, '2': 0.96, '3': 0.9632352941176471, '4': 0.9794871794871794, '5': 0.9806094182825484, '6': 0.9821882951653944, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.947103274559194}", 'fit_s': 22.61934325099901, 'predict_s': 16.99624839599892}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.9735, 'balanced_accuracy': 0.97337794822436, 'macro_f1': 0.973294945589224, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9911111111111112, '2': 0.9625, '3': 0.9607843137254902, '4': 0.9794871794871794, '5': 0.9806094182825484, '6': 0.9796437659033079, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.9496221662468514}", 'fit_s': 22.5781524189988, 'predict_s': 17.05136423300064}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.955, 'balanced_accuracy': 0.954395094448473, 'macro_f1': 0.954679582538864, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.96398891966759, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.882051282051282, '9': 0.9319899244332494}", 'fit_s': 0.009465368000747, 'predict_s': 2.955197740000585}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.956, 'balanced_accuracy': 0.955432291352664, 'macro_f1': 0.955706698050052, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.9667590027700831, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.8846153846153846, '9': 0.9370277078085643}", 'fit_s': 0.009684257000117, 'predict_s': 4.245546025000294}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.95575, 'balanced_accuracy': 0.955175881096254, 'macro_f1': 0.955445207756921, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.9667590027700831, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.882051282051282, '9': 0.9370277078085643}", 'fit_s': 0.017442599999413, 'predict_s': 3.184241078000923}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'RF', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95375, 'balanced_accuracy': 0.953400858267689, 'macro_f1': 0.953310677436744, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9822335025380711, '1': 0.9777777777777777, '2': 0.9425, '3': 0.9240196078431373, '4': 0.9538461538461539, '5': 0.9501385041551247, '6': 0.9694656488549618, '7': 0.9712230215827338, '8': 0.9333333333333333, '9': 0.929471032745592}", 'fit_s': 9.74327152099977, 'predict_s': 0.182756407999477}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'RF', 'arm': 'H_local', 'chosen': 'L_a', 'lam': 0.5, 'accuracy': 0.96675, 'balanced_accuracy': 0.966633582084209, 'macro_f1': 0.966487744613769, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9844444444444445, '2': 0.9625, '3': 0.9436274509803921, '4': 0.958974358974359, '5': 0.9806094182825484, '6': 0.9796437659033079, '7': 0.9784172661870504, '8': 0.9512820512820512, '9': 0.9420654911838791}", 'fit_s': 8.771764429999166, 'predict_s': 0.095824455000184}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'RF', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.96725, 'balanced_accuracy': 0.967145314467485, 'macro_f1': 0.966995285061443, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9873096446700508, '1': 0.9866666666666667, '2': 0.97, '3': 0.9436274509803921, '4': 0.9615384615384616, '5': 0.9806094182825484, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.9487179487179487, '9': 0.9370277078085643}", 'fit_s': 10.064992490000805, 'predict_s': 0.094280481000169}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'XGB', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.96275, 'balanced_accuracy': 0.962703271086244, 'macro_f1': 0.962533292552823, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 685, 'class_recall': "{'0': 0.9771573604060914, '1': 0.9755555555555555, '2': 0.9525, '3': 0.9436274509803921, '4': 0.958974358974359, '5': 0.9722991689750693, '6': 0.9770992366412213, '7': 0.9688249400479616, '8': 0.9564102564102565, '9': 0.9445843828715366}", 'fit_s': 125.83554129200093, 'predict_s': 0.158760061998692}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'XGB', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.96925, 'balanced_accuracy': 0.969057625587023, 'macro_f1': 0.968989410124277, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9822335025380711, '1': 0.9866666666666667, '2': 0.96, '3': 0.9558823529411765, '4': 0.9641025641025641, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9832134292565947, '8': 0.9564102564102565, '9': 0.9445843828715366}", 'fit_s': 102.15996669699962, 'predict_s': 0.086860174000321}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'XGB', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.97025, 'balanced_accuracy': 0.970104017834462, 'macro_f1': 0.970011912060738, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 695, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9866666666666667, '2': 0.9625, '3': 0.9558823529411765, '4': 0.958974358974359, '5': 0.9778393351800554, '6': 0.9821882951653944, '7': 0.9760191846522782, '8': 0.9615384615384616, '9': 0.9546599496221663}", 'fit_s': 100.66075232899856, 'predict_s': 0.086967721999827}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.973, 'balanced_accuracy': 0.972798686099339, 'macro_f1': 0.972785881110612, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 683, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.975, '3': 0.9534313725490197, '4': 0.9743589743589743, '5': 0.9555555555555556, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9717948717948718, '9': 0.957286432160804}", 'fit_s': 30.36539664600059, 'predict_s': 18.36936427800174}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.97375, 'balanced_accuracy': 0.97355257041543, 'macro_f1': 0.973585573015325, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.97, '3': 0.9583333333333334, '4': 0.9717948717948718, '5': 0.9583333333333334, '6': 0.9923664122137404, '7': 0.9712230215827338, '8': 0.9717948717948718, '9': 0.9623115577889447}", 'fit_s': 29.032572956999505, 'predict_s': 17.55536195500099}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.97425, 'balanced_accuracy': 0.974077151548406, 'macro_f1': 0.974112850014362, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.9725, '3': 0.9583333333333334, '4': 0.9717948717948718, '5': 0.9611111111111111, '6': 0.989821882951654, '7': 0.9712230215827338, '8': 0.9717948717948718, '9': 0.964824120603015}", 'fit_s': 30.04312223800298, 'predict_s': 16.53870896599983}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95725, 'balanced_accuracy': 0.956652241006403, 'macro_f1': 0.957009024918758, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 683, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9461538461538461, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9051282051282051, '9': 0.9371859296482412}", 'fit_s': 0.01679957899978, 'predict_s': 3.309609651998471}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.9585, 'balanced_accuracy': 0.957923984338448, 'macro_f1': 0.958293005027838, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9487179487179487, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9102564102564102, '9': 0.9422110552763819}", 'fit_s': 0.009401988001628, 'predict_s': 2.97669642999972}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'accuracy': 0.95825, 'balanced_accuracy': 0.957672728057041, 'macro_f1': 0.958032011281868, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9487179487179487, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9102564102564102, '9': 0.9396984924623115}", 'fit_s': 0.0094784110006, 'predict_s': 2.976380842999788}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'RF', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.95475, 'balanced_accuracy': 0.954444533747465, 'macro_f1': 0.954429595383914, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 683, 'class_recall': "{'0': 0.9822335025380711, '1': 0.9733333333333334, '2': 0.9425, '3': 0.9191176470588235, '4': 0.9615384615384616, '5': 0.9333333333333333, '6': 0.9770992366412213, '7': 0.9592326139088729, '8': 0.9538461538461539, '9': 0.9422110552763819}", 'fit_s': 10.470412293001573, 'predict_s': 0.104538134000904}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'RF', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'accuracy': 0.96375, 'balanced_accuracy': 0.963572085548759, 'macro_f1': 0.963500708580077, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9822335025380711, '1': 0.9777777777777777, '2': 0.975, '3': 0.9313725490196079, '4': 0.9615384615384616, '5': 0.9555555555555556, '6': 0.989821882951654, '7': 0.9688249400479616, '8': 0.9564102564102565, '9': 0.9371859296482412}", 'fit_s': 10.390917574000923, 'predict_s': 0.106017152000277}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'RF', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.967, 'balanced_accuracy': 0.966852437141756, 'macro_f1': 0.96683878647763, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9873096446700508, '1': 0.9733333333333334, '2': 0.9725, '3': 0.9509803921568627, '4': 0.9615384615384616, '5': 0.9555555555555556, '6': 0.989821882951654, '7': 0.9712230215827338, '8': 0.9615384615384616, '9': 0.9447236180904522}", 'fit_s': 8.545598893000715, 'predict_s': 0.216473557000427}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'XGB', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'accuracy': 0.96375, 'balanced_accuracy': 0.963466572604929, 'macro_f1': 0.963514755038795, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 683, 'class_recall': "{'0': 0.9822335025380711, '1': 0.9777777777777777, '2': 0.965, '3': 0.9607843137254902, '4': 0.9717948717948718, '5': 0.95, '6': 0.9796437659033079, '7': 0.9616306954436451, '8': 0.9435897435897436, '9': 0.9422110552763819}", 'fit_s': 129.53579566900223, 'predict_s': 0.098575585998333}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'XGB', 'arm': 'H_local', 'chosen': 'L_a', 'lam': 0.5, 'accuracy': 0.97, 'balanced_accuracy': 0.969798702202851, 'macro_f1': 0.969854882337604, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9923857868020305, '1': 0.9777777777777777, '2': 0.98, '3': 0.9583333333333334, '4': 0.9692307692307692, '5': 0.9583333333333334, '6': 0.9847328244274809, '7': 0.9784172661870504, '8': 0.9641025641025641, '9': 0.9346733668341709}", 'fit_s': 105.18392276899976, 'predict_s': 0.08692695100035}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'XGB', 'arm': 'H_distance', 'chosen': 'D_a', 'lam': 0.5, 'accuracy': 0.9695, 'balanced_accuracy': 0.969270920888893, 'macro_f1': 0.969351143070489, 'roc_auc': None, 'n_train': 16000, 'n_test': 4000, 'dimension': 693, 'class_recall': "{'0': 0.9847715736040609, '1': 0.9755555555555555, '2': 0.9775, '3': 0.9632352941176471, '4': 0.9615384615384616, '5': 0.9555555555555556, '6': 0.989821882951654, '7': 0.9784172661870504, '8': 0.9641025641025641, '9': 0.9422110552763819}", 'fit_s': 104.19772579300115, 'predict_s': 0.088631647999136}]
assert len(UNION)==1 and set(SPECS)==set(PRIOR)==set(UNION)


# Notebook cell 3
# CELL03 | LCB supplementary protocol
# CELL03 | Load and retain only the sampled raw rows (no fitted preprocessing)
def stratified_ids(y,cap,seed):
    y=np.asarray(y); n=len(y); cap=min(int(cap),n)
    if cap==n: return np.arange(n,dtype=int)
    labels,counts=np.unique(y,return_counts=True)
    if counts.min()<2 or cap<2*len(labels): raise ValueError('Cannot retain at least two per class')
    # Constrained proportional allocation: 2 per class, then allocate residual by largest remainder.
    rest=counts-2; target=(cap-2*len(labels))*rest/rest.sum()
    q=2+np.floor(target).astype(int); remain=cap-int(q.sum())
    for j in np.argsort(-(target-np.floor(target)),kind='stable'):
        if remain and q[j]<counts[j]: q[j]+=1; remain-=1
    assert remain==0 and q.sum()==cap and np.all(q<=counts)
    rng=np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),int(a),replace=False) for c,a in zip(labels,q)]))

DATA={}; META=[]; audit=[]
def table_hash(X,y):
    return hashlib.sha256(pd.util.hash_pandas_object(X,index=False).to_numpy(dtype='<u8').tobytes()+pd.util.hash_pandas_object(pd.Series(y),index=False).to_numpy(dtype='<u8').tobytes()).hexdigest()
def register(name,X,y,cat,meta):
    y=np.asarray(y).astype(str); X=X.reset_index(drop=True)
    ids=stratified_ids(y,MAIN_CAP,SEED); sx=X.iloc[ids].reset_index(drop=True).copy(); sy=y[ids]
    h=table_hash(sx,sy)
    match=(None if SMOKE else h==PRIOR[name]['sample_data_sha256'])
    if match is False and STRICT_HISTORICAL_MATCH: raise ValueError(f'{name}: historical sampled table hash differs. Check versions, loader and dtype; do not merge.')
    # Hash excludes labels; exact duplicate feature vectors get same group (conservative hash collisions).
    groups=pd.util.hash_pandas_object(sx,index=False).to_numpy(dtype=np.uint64)
    DATA[name]=dict(X=sx,y=sy,cat=cat,ids=ids,groups=groups)
    META.append(dict(dataset=name,n_raw=len(y),n_sample=len(ids),d=sx.shape[1],classes=len(set(sy)),categorical=cat,sample_hash=h,historical_data_match=match,source=meta))
    missing=int(sx.isna().sum().sum()); duplicate=int(sx.duplicated().sum())
    for label,count in zip(*np.unique(y,return_counts=True)):
        audit.append(dict(dataset=name,label=label,before=int(count),after=int((sy==label).sum()),missing_cells_sample=missing,duplicate_rows_sample=duplicate))
    print('[DATA]',name,len(ids),'historical hash',match,flush=True)
if SMOKE:
    # Offline, ten-class integration test; never substitute for MNIST results.
    from sklearn.datasets import load_digits
    b=load_digits(as_frame=True)
    register('digits_smoke',b.data,b.target,[],{'smoke':True,'source':'sklearn.load_digits'})
    GROUPS={'MNIST_smoke':['digits_smoke']}
    del b
else:
    name='mnist_784'; s=SPECS[name]; oid=int(s['openml_id'])
    b=fetch_openml(data_id=oid,as_frame=False)
    details=getattr(b,'details',{}) or {}
    if int(details['id'])!=oid or int(details['version'])!=int(s['openml_version']): raise ValueError('MNIST source version mismatch')
    if s['source_md5'] and details.get('md5_checksum')!=s['source_md5']: raise ValueError('MNIST source checksum mismatch')
    raw=np.asarray(b.data); cols=list(map(str,b.feature_names)); y0=pd.Series(np.asarray(b.target).ravel())
    if y0.isna().any(): raise ValueError('MNIST missing labels')
    y=y0.astype(str).to_numpy()
    if (len(raw),raw.shape[1],len(set(y)))!=(s['n'],s['d'],s['classes']) or sorted(set(y))!=s['label_values']: raise ValueError('MNIST shape/labels mismatch')
    if cols!=s['numerical_columns']: raise ValueError('MNIST feature order mismatch')
    # Validate all pixels; compact to uint8 before sampling. The raw table has integer pixels.
    # Hash and sample order are identical to historical uint8 registration.
    for i in range(0,len(raw),2048):
        q=raw[i:i+2048]
        if not np.isfinite(q).all() or q.min()<0 or q.max()>255 or not np.equal(q,np.floor(q)).all(): raise ValueError('Invalid MNIST pixels')
    del q
    pix=np.empty(raw.shape,np.uint8)
    for i in range(0,len(raw),2048): pix[i:i+2048]=raw[i:i+2048].astype(np.uint8)
    X=pd.DataFrame(pix,columns=cols,copy=False)
    del raw,b,pix,y0; gc.collect()
    register(name,X,y,[],s['source']); del X,y; gc.collect()
    assert list(DATA)==UNION
write_json(RUN/'benchmark_groups.json',GROUPS)
verify_record(RUN/'dataset_metadata.json',META)
write_csv(RUN/'dataset_audit.csv',pd.DataFrame(audit)); display(pd.DataFrame(META)[['dataset','n_raw','n_sample','d','classes','historical_data_match']])


# Notebook cell 4
# CELL04 | LCB supplementary protocol
# CELL04 | Outer/inner split protocol; duplicate audit; no dataset-specific tuning
# All methods use exactly these splits. Grouped mode is a separate sensitivity run.
def strat_splits(y,groups,n,seed,grouped=False):
    y=np.asarray(y); classes=set(y); maxk=min(n,int(pd.Series(y).value_counts().min()))
    for k in range(maxk,1,-1):
        splitter=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed) if grouped else StratifiedKFold(n_splits=k,shuffle=True,random_state=seed)
        fs=list(splitter.split(np.zeros(len(y)),y,groups if grouped else None))
        if all(set(y[a])==classes and set(y[b])==classes and (not grouped or not np.intersect1d(groups[a],groups[b]).size) for a,b in fs): return fs
    raise ValueError('Cannot form at least 2 folds with all classes in train/validation; no silent class deletion')
PLAN={}; rows=[]; checks=[]
for name,d in DATA.items():
    fs=strat_splits(d['y'],d['groups'],OUTER_FOLDS,SEED,OUTER_MODE=='grouped'); PLAN[name]=fs; assign=np.full(len(d['y']),-1)
    for i,(tr,te) in enumerate(fs):
        assign[te]=i; assert not np.intersect1d(tr,te).size
        checks.append(dict(dataset=name,fold=i,n_train=len(tr),n_test=len(te),duplicate_test_rows=int(np.isin(d['groups'][te],d['groups'][tr]).sum())))
    assert (assign>=0).all()
    digest=hashlib.sha256(np.column_stack([d['ids'],assign]).astype('<i8').tobytes()).hexdigest()
    same=None if SMOKE or OUTER_MODE!='iid' else digest==PRIOR[name]['assignment_sha256']
    if same is False and STRICT_HISTORICAL_MATCH: raise ValueError(f'{name}: historical split differs')
    for rid,f in zip(d['ids'],assign): rows.append(dict(dataset=name,row_id=int(rid),test_fold=int(f)))
    print(name,len(fs),'historical split match',same)
    verify_record(RUN/'checkpoints'/name/'split.json',dict(assignment_sha256=digest,historical_match=same))
write_csv(RUN/'fold_assignments.csv',pd.DataFrame(rows)); write_csv(RUN/'duplicate_audit.csv',pd.DataFrame(checks))
# Freeze all inner folds before any scoring, and persist row IDs for audit.
INNER={}; innerrows=[]
for name,fs in PLAN.items():
    d=DATA[name]
    for f,(tr,te) in enumerate(fs):
        vv=strat_splits(d['y'][tr],d['groups'][tr],INNER_FOLDS,SEED+100+f,OUTER_MODE=='grouped')
        INNER[name,f]=[(tr[a],tr[b]) for a,b in vv]
        for j,(a,b) in enumerate(INNER[name,f]):
            assert not np.intersect1d(te,np.r_[a,b]).size
            for rid in d['ids'][b]: innerrows.append(dict(dataset=name,outer_fold=f,inner_fold=j,row_id=int(rid)))
write_csv(RUN/'inner_assignments.csv',pd.DataFrame(innerrows)); display(pd.DataFrame(checks).groupby('dataset').duplicate_test_rows.sum().to_frame())


# Notebook cell 5
# CELL05 | LCB supplementary protocol
# CELL05 | Fold-wise preprocessing
class FoldPreprocessor:
    # Numeric median and categorical one-hot fitted on train only. Missing category is explicit.
    # Constant/empty numeric columns and constant one-hot columns removed on train only.
    def fit(self,X,cat):
        self.cat=list(cat); self.num=[c for c in X if c not in self.cat]
        a=self.numeric(X); self.nkeep=np.any(np.isfinite(a),axis=0)
        a=a[:,self.nkeep]; self.imp=SimpleImputer(strategy='median') if a.shape[1] else None
        a=self.imp.fit_transform(a) if self.imp else a
        self.nvar=np.ptp(a,axis=0)>1e-12 if a.shape[1] else np.zeros(0,bool)
        a=a[:,self.nvar]; self.n_num=a.shape[1]; self.scaler=MinMaxScaler(clip=True).fit(a) if self.n_num else None
        self.enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float32,**({'sparse_output':False} if 'sparse_output' in inspect.signature(OneHotEncoder).parameters else {'sparse':False})) if self.cat else None
        b=self.enc.fit_transform(self.categorical(X)) if self.enc else np.empty((len(X),0))
        self.cvar=np.ptp(b,axis=0)>0 if b.shape[1] else np.zeros(0,bool)
        if self.n_num+int(self.cvar.sum())==0: raise ValueError('All training features constant/empty')
        return self
    def numeric(self,X):
        a=X[self.num].to_numpy(dtype=np.float64,na_value=np.nan,copy=True); a[~np.isfinite(a)]=np.nan; return a
    def categorical(self,X):
        # Prefix observed strings to distinguish literal missing-marker strings.
        return np.column_stack([X[c].map(lambda v:'M:' if pd.isna(v) else 'V:'+str(v)).to_numpy() for c in self.cat]) if self.cat else np.empty((len(X),0),object)
    def transform(self,X):
        a=self.numeric(X)[:,self.nkeep]; a=self.imp.transform(a) if self.imp else a; a=a[:,self.nvar]
        b=self.enc.transform(self.categorical(X))[:,self.cvar] if self.enc else np.empty((len(X),0))
        scaled=self.scaler.transform(a) if self.scaler else a
        return np.ascontiguousarray(np.hstack([a,b]),dtype=np.float32),np.ascontiguousarray(np.hstack([scaled,b]),dtype=np.float32)


def partition(d,ref,q):
    p=FoldPreprocessor().fit(d['X'].iloc[ref],d['cat']); _,A=p.transform(d['X'].iloc[ref]); _,B=p.transform(d['X'].iloc[q]); return p,A,B
# Only ref rows determine preprocessing; label coding is handled independently.


# Notebook cell 6
# CELL06 | LCB supplementary protocol
# CELL06 | Gamma fit/transform: corrected fuzzy covering and legacy comparator
# Revised construction (a substantive change from original Eq.9):
# c_v(x)=exp(-||x-p_v||²/(2*s²)); Gamma_v(x)=c_v(x)/max_w c_w(x).
# Stable exponent subtraction makes max Gamma exactly 1 for every object, including test.
# Therefore {Gamma_v} is a fuzzy beta-covering for every beta in (0,1].
# p_v and s learned from training FEATURES only. Prototype co-membership is not a metric.
class CoverGamma:
    def fit(self,A):
        k=min(ANCHORS,len(A)); km=MiniBatchKMeans(n_clusters=k,random_state=SEED,n_init=3,batch_size=min(1024,max(k,len(A))),max_iter=100)
        with threadpool_limits(limits=JOBS): km.fit(A)
        self.anchors=km.cluster_centers_.astype(np.float64)
        # Median nearest positive inter-anchor distance (robust training-only bandwidth).
        D=euclidean_distances(self.anchors,squared=False); np.fill_diagonal(D,np.inf); D[D<=1e-12]=np.inf
        nearest=D.min(axis=1); finite=nearest[np.isfinite(nearest)]
        self.s=max(float(np.median(finite)) if len(finite) else 1.,1e-6)
        return self
    def affinity(self,A):
        D=euclidean_distances(A.astype(np.float64),self.anchors,squared=True)
        return np.exp(-D/(2*self.s**2))
    def transform(self,A):
        D=euclidean_distances(A.astype(np.float64),self.anchors,squared=True)
        D-=D.min(axis=1,keepdims=True)
        return np.exp(-D/(2*self.s**2)).astype(np.float32)


# Notebook cell 7
# CELL07 | LCB supplementary protocol
# CELL07 | Local reference selection; exact Euclidean search in bounded blocks
# Deterministic reference-row tie resolution; squared distances rounded at 12 decimals.
def nearest(A,B,k):
    k=min(k,len(A)); ai=np.asarray(A,dtype=np.float64); bi=np.asarray(B,dtype=np.float64)
    idx=np.empty((len(B),k),np.int64); dist=np.empty((len(B),k),np.float64)
    with threadpool_limits(limits=JOBS):
        for start in range(0,len(B),BLOCK):
            end=min(start+BLOCK,len(B)); D=euclidean_distances(bi[start:end],ai,squared=True); D=np.round(np.maximum(D,0.),12)
            # Partial selection with exact, deterministic handling of boundary ties.
            kth=np.partition(D,k-1,axis=1)[:,k-1]
            for j,row in enumerate(D):
                lo=np.flatnonzero(row<kth[j]); eq=np.flatnonzero(row==kth[j]); sel=np.r_[lo,eq[:k-len(lo)]]
                sel=sel[np.lexsort((sel,row[sel]))]; idx[start+j]=sel; dist[start+j]=row[sel]
    return idx,dist
# Locality gates aggregation, NOT the underlying fuzzy rough approximation operator.
def cover_local(Q,G,idx,beta):
    assert 0<beta<=1
    out=np.zeros(idx.shape,np.float32)
    for v in range(Q.shape[1]):
        eligible=Q[:,v]>=beta
        if eligible.any(): out[eligible]=np.maximum(out[eligible],np.minimum(Q[eligible,v,None],G[idx[eligible],v]))
    return out


# Notebook cell 8
# CELL08 | LCB supplementary protocol
# CELL08 | LCB-FBCRM mathematical construction
# W(q,r) = 1[r in L_k(q)] * exp(-d²/(2*s_q²)) * N_beta(q,r).
# N_beta = max_{v:Gamma(q,v)>=beta} min(Gamma(q,v),Gamma(r,v)).
# s_q² = max(kth squared distance,1e-12).  rho corrects reference class prevalence.
# Distance-only uses precisely the same local support, normalization, rho, and fusion.
# Reference-class counts and all parameters depend on training reference rows only.
# Optional fixed global cover control uses rho=0, no local kernel, no shrink (same as old aggregation).
def normalized_support(weights,labels,counts,rho,shrink=SHRINK):
    weights=np.asarray(weights,dtype=np.float64); labels=np.asarray(labels,dtype=int); counts=np.asarray(counts,dtype=float)
    k=len(counts); n=len(weights); z=np.zeros((n,k),float)
    for c in range(k): z[:,c]=np.sum(weights*(labels==c),axis=1)/(max(counts[c],1.)**rho)
    sums=z.sum(axis=1); ok=sums>1e-30
    z[ok]/=sums[ok,None]; z[~ok]=1/k
    return ((1-shrink)*z+shrink/k).astype(np.float32)
def local_support(idx,D,Q,G,y,kclasses,cfg,kind='local'):
    k=min(cfg['k'],idx.shape[1]); ids=idx[:,:k]; d=D[:,:k]; sig=np.maximum(d[:,-1:],1e-12)
    kernel=np.exp(-d/(2*sig)); w=kernel.copy(); zero=np.zeros(len(w),bool)
    if kind in ('local','no_beta'):
        if kind=='local': cover=cover_local(Q,G,ids,cfg['beta'])
        else: # same max-min aggregation, but all covering elements eligible
            cover=np.zeros(ids.shape,np.float32)
            for v in range(Q.shape[1]): cover=np.maximum(cover,np.minimum(Q[:,v,None],G[ids,v]))
        w*=cover; zero=w.sum(axis=1)<=1e-30; w[zero]=kernel[zero] # explicit distance-only fallback
    elif kind!='distance': raise ValueError(kind)
    counts=np.bincount(y,minlength=kclasses)
    z=normalized_support(w,y[ids],counts,cfg['rho'])
    effective=w.sum(axis=1)**2/np.maximum((w*w).sum(axis=1),1e-60)
    return z,dict(fallback=int(zero.sum()),effective_n=float(effective.mean()),n_query=len(z))
def global_support(Q,G,y,kclasses,beta=.5):
    out=np.empty((len(Q),kclasses),np.float32); counts=np.bincount(y,minlength=kclasses); Y=np.eye(kclasses)[y]
    with threadpool_limits(limits=JOBS):
        for i in range(0,len(Q),BLOCK):
            q=Q[i:i+BLOCK]; W=np.zeros((len(q),len(G)),np.float32)
            for v in range(q.shape[1]):
                j=np.flatnonzero(q[:,v]>=beta)
                if len(j): W[j]=np.maximum(W[j],np.minimum(q[j,v,None],G[None,:,v]))
            z=W.astype(np.float64)@Y; s=z.sum(1); ok=s>1e-30; z[ok]/=s[ok,None]; z[~ok]=counts/counts.sum(); out[i:i+len(q)]=z
    return out
# Properties: coverage and reflexivity of N_beta, pointwise antitone in beta;
# Z in simplex; local W need not be symmetric/transitive. No universal accuracy/margin claim.
# Fallback activates when local covering weight vanishes; report its rate.
# Fixed counts, support, rho: u_c=sum(w_r*1[y_r=c])/max(n_c,1)^rho.
# For s=||u||_1>0 and t=||v||_1>0, ||u/s-v/t||_1 <= 2||u-v||_1/min(s,t).
# Uniform shrink multiplies the bound by (1-SHRINK). No unconditional global Lipschitz claim:
# top-k changes, beta eligibility transitions, and the numerical fallback can be discontinuous.
# Antitonicity is asserted only for the underlying N_beta (and pre-fallback W at fixed k),
# not normalized Z or operational fallback weights. Local W need not be reflexive under ties.


# Notebook cell 9
# CELL09 | LCB supplementary protocol
# CELL09 | Feature banks for multiple candidates; reference-only fit
# Configured keys are computed on shared preprocessing and reference search.
def bank_specs(full=False):
    out={}
    for c in GRID:
        out['L_'+c['id']]=(c,'local'); out['D_'+c['id']]=(c,'distance')
        if full:
            out['NB_'+c['id']]=(c,'no_beta'); out['NC_'+c['id']]=(dict(c,rho=0.),'local')
    return out
def query_bank(A,B,y,kclasses,specs,global_control=False):
    model=CoverGamma().fit(A); G=model.transform(A); Q=model.transform(B)
    idx,D=nearest(A,B,max(c['k'] for c,_ in specs.values()))
    out={}; diag={}
    for key,(c,kind) in specs.items(): out[key],diag[key]=local_support(idx,D,Q,G,y,kclasses,c,kind)
    if global_control: out['G_fixed']=global_support(Q,G,y,kclasses)
    return out,diag
# No query labels are accepted by query_bank.
def fold_labels(d,ref):
    le=LabelEncoder().fit(d['y'][ref]); return le,le.transform(d['y'][ref])
def label_independent_cf(d,ref,seed):
    n=min(CF_FOLDS,len(ref))
    if OUTER_MODE=='grouped':
        groups=d['groups'][ref]; n=min(n,len(np.unique(groups))); fs=list(GroupKFold(n_splits=n).split(np.zeros(len(ref)),groups=groups))
    else: fs=list(KFold(n_splits=n,shuffle=True,random_state=seed).split(ref))
    return fs


# Notebook cell 10
# CELL10 | LCB supplementary protocol
# CELL10 | Fully cross-fitted training representations and inductive inference
# Each CF reference partition fits its OWN preprocessing, anchors, and class support.
# Class vocabulary from the training partition only. CF assignment does not depend on labels.
def crossfit_bank(d,ref,le,specs,seed,global_control=False):
    y=le.transform(d['y'][ref]); k=len(le.classes_); keys=list(specs)+(['G_fixed'] if global_control else [])
    out={key:np.empty((len(ref),k),np.float32) for key in keys}; seen=np.zeros(len(ref),int)
    for r,q in label_independent_cf(d,ref,seed):
        assert not np.intersect1d(r,q).size
        if OUTER_MODE=='grouped': assert not np.intersect1d(d['groups'][ref[r]],d['groups'][ref[q]]).size
        _,A,B=partition(d,ref[r],ref[q]); sub,_=query_bank(A,B,y[r],k,specs,global_control)
        for key in keys: out[key][q]=sub[key]
        seen[q]+=1; del A,B,sub
    assert np.all(seen==1)
    return out
def build_partition(d,ref,q,specs,seed,global_control=False):
    le,y=fold_labels(d,ref); p,A,B=partition(d,ref,q)
    ztr=crossfit_bank(d,ref,le,specs,seed,global_control); zq,diag=query_bank(A,B,y,len(le.classes_),specs,global_control)
    return dict(A=A,B=B,y=y,le=le,p=p,ztr=ztr,zq=zq,diag=diag)
def hybrid(A,Z,lam): return np.ascontiguousarray(np.hstack([A,lam*Z]),dtype=np.float32)
def fixed_gamma(A):
    var=float(A.var(dtype=np.float64)); return 1/(A.shape[1]*var) if var>0 else 1.
# SVM gamma fixed to X-training scale within each comparison, even if representation changes.
# This isolates added coordinates from automatic gamma rescaling.


# Notebook cell 11
# CELL11 | LCB supplementary protocol
# CELL11 | Independent numeric checks and leakage tests (not a proof of absence of all leakage)
tests=[]
def check(name,cond):
    assert cond,name; tests.append(name); print('[PASS]',name)
Q=np.array([[1,.4],[.7,1],[.3,1]],np.float32); I=np.tile(np.arange(3),(3,1))
W=cover_local(Q,Q,I,.3); V=cover_local(Q,Q,I,.8)
check('reflexivity and beta antitonicity',np.allclose(np.diag(W),1) and np.all(V<=W))
oracle=np.array([[max(min(x[v],y[v]) for v in range(2) if x[v]>=.8) for y in Q] for x in Q])
check('independent cover oracle',np.allclose(V,oracle))
a=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],np.float32); b=np.array([[.5,.5],[0.,0.]],np.float32)
ii,dd=nearest(a,b,2); i1,d1=nearest(a,b[:1],2)
check('nearest deterministic tie and query-batch invariance',np.array_equal(ii[:1],i1) and np.array_equal(i1,[[0,1]]) and np.allclose(dd[:1],d1))
cc=GRID[0]; y=np.array([0,1,0,1]); z,di=local_support(ii,dd,np.ones((2,1)),np.ones((4,1)),y,2,cc)
check('simplex',np.all(z>=0) and np.allclose(z.sum(1),1))
zz=normalized_support(np.ones((1,2)),np.array([[0,1]]),np.array([10,1]),1.,0.)
check('class correction',np.allclose(zz,[[1/11,10/11]]))
z0,di0=local_support(ii,dd,np.ones((2,1)),np.zeros((4,1)),y,2,cc)
zd,_=local_support(ii,dd,np.ones((2,1)),np.zeros((4,1)),y,2,cc,'distance')
check('zero-cover fallback',di0['fallback']==2 and np.allclose(z0,zd))
# Cross-fit training query label perturbation: same vocabulary, assignments and reference labels for target row.
d=dict(X=pd.DataFrame(np.random.default_rng(4).normal(size=(30,3))),y=np.array(['0','1']*15),cat=[],groups=np.arange(30))
ref=np.arange(30); le=LabelEncoder().fit(d['y']); spec={'L_a':(cc,'local')}
z1=crossfit_bank(d,ref,le,spec,42)['L_a']; d2=dict(d,y=d['y'].copy()); d2['y'][0]='1'; z2=crossfit_bank(d2,ref,le,spec,42)['L_a']
check('own-label perturbation invariant in crossfit',np.allclose(z1[0],z2[0],atol=1e-7))
# Query-only changes elsewhere cannot alter a fixed query's representation (same ref/model).
_,A,B=partition(d,np.arange(20),np.arange(20,30)); lab=le.transform(d['y'][:20]); q1,_=query_bank(A,B,lab,2,spec); q2,_=query_bank(A,B[:1],lab,2,spec)
check('query batch invariant',np.allclose(q1['L_a'][0],q2['L_a'][0],atol=1e-6))
check('no query label argument',list(inspect.signature(query_bank).parameters)==['A','B','y','kclasses','specs','global_control'])
write_json(RUN/'unit_tests.json',dict(passed=tests,n=len(tests)))


# Notebook cell 12
# CELL12 | LCB supplementary protocol
# CELL12 | Common classifiers, metrics and atomic per-task checkpoints
METRICS=['accuracy','balanced_accuracy','macro_f1','roc_auc']
def classifier(name,k,A):
    if name=='SVM': return SVC(kernel='rbf',C=1.,gamma=fixed_gamma(A),cache_size=256)
    if name=='kNN': return KNeighborsClassifier(n_neighbors=min(5,len(A)),n_jobs=JOBS)
    trees=5 if SMOKE else 100
    if name=='RF': return RandomForestClassifier(n_estimators=trees,random_state=SEED,n_jobs=JOBS)
    if name=='XGB': return XGBClassifier(n_estimators=trees,max_depth=6,learning_rate=.3,tree_method='hist',random_state=SEED,n_jobs=JOBS,eval_metric='logloss' if k==2 else 'mlogloss',objective='binary:logistic' if k==2 else 'multi:softprob',**({} if k==2 else {'num_class':k}))
    raise ValueError(name)
def fit_score(clf,A,X,T,y,t,labels):
    m=classifier(clf,len(labels),A); t0=time.perf_counter()
    with threadpool_limits(limits=JOBS):
        m.fit(X,y); fit_s=time.perf_counter()-t0; t0=time.perf_counter(); p=m.predict(T)
        auc=None
        if len(labels)==2:
            scores=m.decision_function(T) if hasattr(m,'decision_function') else m.predict_proba(T)[:,1]
            auc=float(roc_auc_score(t,scores))
    rec=recall_score(t,p,labels=np.arange(len(labels)),average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(t,p)),balanced_accuracy=float(balanced_accuracy_score(t,p)),macro_f1=float(f1_score(t,p,labels=np.arange(len(labels)),average='macro',zero_division=0)),roc_auc=auc,class_recall=dict(zip(map(str,labels),map(float,rec))),fit_s=fit_s,predict_s=time.perf_counter()-t0,n_train=len(y),n_test=len(t),dimension=X.shape[1])
def cached(path,identity,fn):
    path=Path(path)
    if path.exists():
        v=json.loads(path.read_text())
        if v['identity']!=canonical(identity): raise ValueError(f'Checkpoint identity mismatch {path}')
        if not all(0<=v['result'][m]<=1 for m in METRICS[:3]): raise ValueError(f'Invalid checkpoint {path}')
        return v['result']
    v=fn(); write_json(path,dict(identity=identity,result=v)); print('[SAVED]',path.parent.name,path.name,flush=True); return v
def folder(name,i): return RUN/'checkpoints'/name/f'outer_{i}'
def ids_hash(d,ref,q): return hashlib.sha256(np.r_[d['ids'][ref],[-1],d['ids'][q]].astype('<i8').tobytes()).hexdigest()
def evaluate_cached(path,d,ref,q,clf,arm,P,X,T):
    ident=dict(split=ids_hash(d,ref,q),classifier=clf,arm=arm,dimension=X.shape[1]); labels=P['le'].classes_; target=P['le'].transform(d['y'][q])
    return cached(path,ident,lambda:fit_score(clf,P['A'],X,T,P['y'],target,labels))
print('Checkpoint writes are atomic; identity includes split, classifier, arm and dimension.')


# Notebook cell 13
# CELL13 | LCB supplementary protocol
# CELL13 | Nested inner validation: equal budget fuzzy vs distance-only
# Every candidate is fitted inside each inner train partition, with additional cross-fitting.
# No outer test data are accessed by this function.
def candidate_matrices(P,key):
    if key=='X': return P['A'],P['B']
    cfg=next(c for c in GRID if c['id']==key.split('_')[1]); return hybrid(P['A'],P['ztr'][key],cfg['lam']),hybrid(P['B'],P['zq'][key],cfg['lam'])
def inner_search(name,i):
    d=DATA[name]; root=folder(name,i); scores=[]; spec=bank_specs(); arms=['X']+list(spec)
    for j,(ref,q) in enumerate(INNER[name,i]):
        # completed inner folds are restored without recalculating feature banks
        fp=root/f'inner_{j}.json'
        if fp.exists():
            data=json.loads(fp.read_text()); assert data['split']==ids_hash(d,ref,q); rows=data['rows']
            assert {(r['classifier'],r['arm']) for r in rows}=={(c,a) for c in MODELS for a in arms} and len(rows)==len(MODELS)*len(arms)
            assert all(r['n_train']==len(ref) and r['n_test']==len(q) and all(0<=r[m]<=1 for m in METRICS[:3]) for r in rows)
        else:
            P=build_partition(d,ref,q,spec,SEED+1000+i*10+j); rows=[]
            for clf in MODELS:
                for key in arms:
                    X,T=candidate_matrices(P,key); r=evaluate_cached(root/'inner_tasks'/f'{j}_{clf}_{key}.json',d,ref,q,clf,key,P,X,T)
                    rows.append(dict(classifier=clf,arm=key,**r)); del X,T
            write_json(fp,dict(split=ids_hash(d,ref,q),rows=rows)); del P; gc.collect()
        scores.extend(dict(dataset=name,outer_fold=i,inner_fold=j,**r) for r in rows)
    return scores
print('Primary selection objective: inner mean macro-F1, no outer-label tuning.')


# Notebook cell 14
# CELL14 | LCB supplementary protocol
# CELL14 | Selection rule and adaptive abstention from augmentation
# H_local is ALWAYS a fuzzy candidate; H_gate can choose X if no validation advantage.
# H_distance is separately tuned with exactly the same grid budget.
# Tie rule: earlier fixed grid order; gate favors X within 1e-12.
def choose(scores):
    tab=pd.DataFrame(scores).groupby(['classifier','arm']).macro_f1.mean()
    out={}
    for c in MODELS:
        def best(prefix): return max([prefix+x['id'] for x in GRID],key=lambda a:float(tab[c,a]))
        l=best('L_'); d=best('D_'); x=float(tab[c,'X']); v=float(tab[c,l])
        out[c]=dict(local=l,distance=d,gate=l if v>x+1e-12 else 'X',inner_X=x,inner_local=v,inner_distance=float(tab[c,d]))
    return out
# Gate result must not replace the primary H_local result; report selection frequency separately.
print('Locked: H_local vs X primary; H_gate and H_distance secondary.')


# Notebook cell 15
# CELL15 | LCB supplementary protocol
# Supplementary feature builders: same reference-only preprocessing and cross-fitting.
from scipy import sparse
if 'original_query_bank' not in globals(): original_query_bank=query_bank
BASE_GRID=[dict(id=f'b{i}',k=k,lam=w) for i,(k,w) in enumerate([(15,.5),(15,1.),(50,.5),(50,1.)])]
if SMOKE: BASE_GRID=[dict(id='b0',k=5,lam=.5),dict(id='b1',k=10,lam=1.)]
FIXED=dict(GRID[1])  # predeclared B, not selected using outer outcomes
MATCHED={'matched_local':(FIXED,'local'),'matched_global':(FIXED,'global_matched')}
BASE_SPECS={f'{kind}_{c["id"]}':(c,kind) for kind in ('fknn','graph') for c in BASE_GRID}

def row_support(w,labels,counts,rho,shrink=SHRINK):
    return normalized_support(w,labels,counts,rho,shrink)

def global_matched(A,B,Q,G,y,K,cfg,scale):
    # All reference objects, same local kth-distance bandwidth, beta, rho, smoothing.
    # Blocks bound memory; no full n_query*n_reference matrix retained.
    out=np.empty((len(B),K),np.float32); counts=np.bincount(y,minlength=K); Y=np.eye(K)[y]; A64=A.astype(float); B64=B.astype(float)
    for i in range(0,len(B),BLOCK):
        j=min(i+BLOCK,len(B)); q=Q[i:j]
        with threadpool_limits(limits=JOBS):
            D=np.round(np.maximum(euclidean_distances(B64[i:j],A64,squared=True),0),12)
            ker=np.exp(-D/(2*scale[i:j,None])); N=np.zeros(D.shape,np.float32)
            for v in range(q.shape[1]):
                ix=np.flatnonzero(q[:,v]>=cfg['beta'])
                if len(ix): N[ix]=np.maximum(N[ix],np.minimum(q[ix,v,None],G[None,:,v]))
            w=ker*N; zero=w.sum(1)<=1e-30; w[zero]=ker[zero]
            u=(w@Y)/np.maximum(counts,1.)**cfg['rho']; s=u.sum(1); ok=s>1e-30
            u[ok]/=s[ok,None]; u[~ok]=1/K; out[i:j]=(1-SHRINK)*u+SHRINK/K
    return out

def transition(idx,n):
    k=idx.shape[1]; return sparse.csr_matrix((np.full(idx.size,1/k),(np.repeat(np.arange(len(idx)),k),idx.ravel())),shape=(len(idx),n))

def graph_reference(A,k):
    k=min(k,len(A)-1)
    if k<1: raise ValueError('Graph requires at least two reference rows')
    idx,_=nearest(A,A,k+1)
    # Self exclusion robust even when self not included among boundary ties.
    ids=np.stack([row[row!=i][:k] for i,row in enumerate(idx)])
    return transition(ids,len(A))

def query_bank(A,B,y,kclasses,specs,global_control=False):
    if all(kind in ('local','distance','no_beta') for c,kind in specs.values()):
        return original_query_bank(A,B,y,kclasses,specs,global_control)
    assert not global_control
    maxk=max(c['k'] for c,kind in specs.values()); idx,D=nearest(A,B,maxk)
    needs_cover=any(kind in ('local','global_matched','no_beta') for c,kind in specs.values())
    if needs_cover:
        model=CoverGamma().fit(A); G=model.transform(A); Q=model.transform(B)
    out={}; diag={}; graph={}; Y=np.eye(kclasses)[y]
    for key,(c,kind) in specs.items():
        k=min(c['k'],len(A)); ids=idx[:,:k]; d=D[:,:k]
        if kind in ('local','distance','no_beta'):
            out[key],diag[key]=local_support(idx,D,Q if needs_cover else None,G if needs_cover else None,y,kclasses,c,kind)
        elif kind=='global_matched':
            out[key]=global_matched(A,B,Q,G,y,kclasses,c,np.maximum(d[:,-1],1e-12))
        elif kind=='fknn':
            # Inverse squared Euclidean distance, crisp reference class labels; exact-match convention.
            zero=d<=1e-20; w=1/np.maximum(d,1e-20); has=zero.any(1); w[has]=zero[has]
            out[key]=normalized_support(w,y[ids],np.bincount(y,minlength=kclasses),0.,0.)
        elif kind=='graph':
            kg=min(c['k'],len(A)-1)
            if kg not in graph: graph[kg]=graph_reference(A,kg)
            T=transition(idx[:,:kg],len(A)); E=(T+T@graph[kg])*.5
            out[key]=np.asarray(E@Y,dtype=np.float32)
        else: raise ValueError(kind)
        assert np.isfinite(out[key]).all() and np.allclose(out[key].sum(1),1,atol=2e-6)
    return out,diag

# Purity is an evaluation-only diagnostic; test labels never enter a feature bank.
def purity_rows(d,tr,te,i):
    _,A,B=partition(d,tr,te); le,y=fold_labels(d,tr); t=le.transform(d['y'][te]); K=len(le.classes_)
    model=CoverGamma().fit(A); G=model.transform(A); Q=model.transform(B); idx,D=nearest(A,B,max(c['k'] for c in GRID)); out=[]
    for c in GRID:
        k=min(c['k'],idx.shape[1]); ids=idx[:,:k]; dd=D[:,:k]; labels=y[ids]; hit=labels==t[:,None]; kernel=np.exp(-dd/(2*np.maximum(dd[:,-1:],1e-12)))
        cover=cover_local(Q,G,ids,c['beta']); w=kernel*cover; fallback=w.sum(1)<=1e-30; w[fallback]=kernel[fallback]
        p=lambda a:(a*hit).sum(1)/np.maximum(a.sum(1),1e-60)
        eff=lambda a:a.sum(1)**2/np.maximum((a*a).sum(1),1e-60)
        cnt=np.bincount(y,minlength=K); zl=normalized_support(w,labels,cnt,c['rho']); zd=normalized_support(kernel,labels,cnt,c['rho'])
        f=pd.DataFrame(dict(dataset=d['name'],fold=i,config=c['id'],row_id=d['ids'][te],label=d['y'][te],purity_unweighted=hit.mean(1),purity_distance=p(kernel),purity_fuzzy=p(w),true_support_distance=zd[np.arange(len(t)),t],true_support_fuzzy=zl[np.arange(len(t)),t],effective_distance=eff(kernel),effective_fuzzy=eff(w),cover_mean=cover.mean(1),cover_sd=cover.std(1),cover_zero=(cover<=1e-12).mean(1),fallback=fallback.astype(int),same_class_count=hit.sum(1),k=k))
        out.append(f)
    return pd.concat(out,ignore_index=True)


# Notebook cell 16
# CELL16 | LCB supplementary protocol
# New supplementary tasks only. Original X/H_local/H_distance read from supplied verified archive.
def supplemental_inner(name,i):
    d=DATA[name]; root=folder(name,i); rows=[]
    for j,(r,q) in enumerate(INNER[name,i]):
        fp=root/f'supp_inner_complete_{j}.json'; split=ids_hash(d,r,q)
        if fp.exists():
            v=json.loads(fp.read_text()); assert v['split']==split
            saved=v['rows']; assert len(saved)==len(MODELS)*len(BASE_SPECS) and {(x['classifier'],x['arm']) for x in saved}=={(c,k) for c in MODELS for k in BASE_SPECS}
            rows.extend(saved); continue
        P=build_partition(d,r,q,BASE_SPECS,SEED+1000+i*10+j); saved=[]
        for clf in MODELS:
            for key,(c,kind) in BASE_SPECS.items():
                a=hybrid(P['A'],P['ztr'][key],c['lam']); b=hybrid(P['B'],P['zq'][key],c['lam'])
                v=evaluate_cached(root/'supp_inner'/f'{j}_{clf}_{key}.json',d,r,q,clf,key,P,a,b)
                saved.append(dict(dataset=name,fold=i,inner_fold=j,classifier=clf,arm=key,**v))
        write_json(fp,dict(split=split,rows=saved)); rows.extend(saved); del P; gc.collect()
    tab=pd.DataFrame(rows).groupby(['classifier','arm']).macro_f1.mean()
    selected={c:{kind:max([a for a in BASE_SPECS if a.startswith(kind+'_')],key=lambda a:float(tab[c,a])) for kind in ('fknn','graph')} for c in MODELS}
    return rows,selected

def supplemental_outer(name,i,tr,te):
    d=DATA[name]; root=folder(name,i); split=ids_hash(d,tr,te); done=root/'supp_done.json'
    if done.exists():
        v=json.loads(done.read_text()); assert v['split']==split
        assert len(v['rows'])==4*len(MODELS) and len(v['inner'])==len(INNER[name,i])*len(MODELS)*len(BASE_SPECS)
        assert (root/'purity.csv').is_file() and hashlib.sha256((root/'purity.csv').read_bytes()).hexdigest()==v['purity_sha256']
        return v
    ins,sel=supplemental_inner(name,i); keys=set(a for v in sel.values() for a in v.values()); specs={**MATCHED,**{a:BASE_SPECS[a] for a in sorted(keys)}}
    P=build_partition(d,tr,te,specs,SEED+2000+i); rows=[]
    for clf in MODELS:
        for arm,key in [('H_matched_local','matched_local'),('H_matched_global','matched_global'),('H_Fuzzy_kNN',sel[clf]['fknn']),('H_GraphDiffusion',sel[clf]['graph'])]:
            c,_=specs[key]; a=hybrid(P['A'],P['ztr'][key],c['lam']); b=hybrid(P['B'],P['zq'][key],c['lam'])
            v=evaluate_cached(root/'supp_outer'/f'{clf}_{arm}.json',d,tr,te,clf,arm+'_'+key,P,a,b)
            rows.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,chosen=key,lam=c['lam'],**v))
    del P; gc.collect()
    purity=purity_rows(d,tr,te,i); write_csv(root/'purity.csv',purity)
    v=dict(split=split,rows=rows,inner=ins,selection=sel,purity_sha256=hashlib.sha256((root/'purity.csv').read_bytes()).hexdigest()); write_json(done,v); return v

# Independent grouped or frozen-procedure evaluation, without reusing IID decisions.
def fresh_outer(name,i,tr,te):
    d=DATA[name]; root=folder(name,i); done=root/'fresh_done.json'; split=ids_hash(d,tr,te)
    if done.exists():
        v=json.loads(done.read_text()); assert v['split']==split and len(v['rows'])==3*len(MODELS); return v
    scores=inner_search(name,i); sel=choose(scores); keys={v[a] for v in sel.values() for a in ('local','distance')}; specs={k:bank_specs()[k] for k in sorted(keys)}
    P=build_partition(d,tr,te,specs,SEED+2000+i); rows=[]
    for clf in MODELS:
        for arm,key in [('X','X'),('H_local',sel[clf]['local']),('H_distance',sel[clf]['distance'])]:
            a,b=candidate_matrices(P,key); v=evaluate_cached(root/'fresh_outer'/f'{clf}_{arm}.json',d,tr,te,clf,arm+'_'+key,P,a,b)
            rows.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,chosen=key,**v))
    v=dict(split=split,rows=rows,inner=scores,selection=sel); write_json(done,v); del P; gc.collect(); return v


# Notebook cell 17
# CELL17 | LCB supplementary protocol
# Additional mathematical / graph unit checks
rng=np.random.default_rng(123); aa=rng.random((18,4)).astype(np.float32); bb=rng.random((7,4)).astype(np.float32); yy=np.arange(18)%3
cc=dict(FIXED,k=len(aa)); zz,_=query_bank(aa,bb,yy,3,{'l':(cc,'local'),'g':(cc,'global_matched')})
assert np.allclose(zz['l'],zz['g'],atol=1e-6), 'Full local support must equal matched global support'
P=graph_reference(aa,5); assert np.allclose(P.sum(1),1) and np.all(P.diagonal()==0)
zz,_=query_bank(aa,bb,yy,3,BASE_SPECS); assert all(np.allclose(v.sum(1),1,atol=1e-6) for v in zz.values())
print('Supplemental checks PASS: full-local/global equivalence, graph transition, baseline simplex')
write_json(RUN/'supp_unit_tests.json',{'passed':3})


# Notebook cell 18
# CELL18 | LCB supplementary protocol
# IID supplemental evaluation, preserving Original12 protocol.
# Historical outputs are only reused if software, data and exact fold identities match.
import ast
HIST_OK=False
if not SMOKE:
    HIST_OK=(HIST_ENV['versions']==ENV['versions'] and HIST_ENV['python'].split()[0]==ENV['python'].split()[0])
    assert all(HIST_CONFIG[k]==canonical(globals()[k]) for k in ('SEED','JOBS','MAIN_CAP','OUTER_FOLDS','INNER_FOLDS','CF_FOLDS','ANCHORS','BLOCK','SHRINK','MODELS','GRID'))
    # Original CELL04 has already checked sampled table and outer assignments.
    current=pd.read_csv(RUN/'inner_assignments.csv').sort_values(['dataset','outer_fold','inner_fold','row_id'])
    for name in DATA:
        h=hashlib.sha256(current[current.dataset==name][['outer_fold','inner_fold','row_id']].to_numpy(dtype='<i8').tobytes()).hexdigest()
        assert h==HIST_INNER_HASH[name],f'Historical inner split mismatch: {name}'
    print('Historical software compatibility:',HIST_OK,'; False => recompute X/H_local/H_distance')
for name,d in DATA.items(): d['name']=name

def folder(name,i): return RUN/'checkpoints'/OUTER_MODE/name/f'outer_{i}'

supp_rows=[]; inner_rows=[]; old_rows=[]; diag_files=[]
for name,fs in PLAN.items():
    for i,(tr,te) in enumerate(fs):
        if HIST_OK:
            rr=[r for r in HIST_ROWS if r['dataset']==name and r['fold']==i]
            assert len(rr)==3*len(MODELS) and all(r['n_train']==len(tr) and r['n_test']==len(te) for r in rr)
            old_rows.extend(dict(r,provenance='archived_iid') for r in rr)
        else:
            rr=fresh_outer(name,i,tr,te)['rows']; old_rows.extend(dict(r,provenance='recomputed_iid') for r in rr)
        v=supplemental_outer(name,i,tr,te); supp_rows.extend(dict(r,provenance='new_iid') for r in v['rows']); inner_rows.extend(v['inner']); diag_files.append(folder(name,i)/'purity.csv')
    write_csv(RUN/'iid_partial.csv',pd.DataFrame(old_rows+supp_rows)); print('[IID COMPLETE]',name,flush=True)
IID=pd.DataFrame(old_rows+supp_rows); INNER_SUPP=pd.DataFrame(inner_rows)
assert not IID.duplicated(['dataset','fold','classifier','arm']).any()
assert len(IID)==sum(map(len,PLAN.values()))*len(MODELS)*7
write_csv(RUN/'iid_results.csv',IID); write_csv(RUN/'baseline_inner_scores.csv',INNER_SUPP)
PURITY=pd.concat([pd.read_csv(p) for p in diag_files],ignore_index=True)
assert not PURITY.duplicated(['dataset','config','row_id']).any()
write_csv(RUN/'purity_per_query.csv',PURITY)


# Notebook cell 19
# CELL19 | LCB supplementary protocol
# Grouped sensitivity: only Original datasets with prespecified duplicate concerns.
# Every split level excludes duplicate-feature groups, including cross-fitting.
def make_group_plan(names):
    plans={}; ins={}; records=[]; innerrecords=[]
    for name in names:
        d=DATA[name]; fs=strat_splits(d['y'],d['groups'],OUTER_FOLDS,SEED,True); plans[name]=fs
        for i,(tr,te) in enumerate(fs):
            assert not np.intersect1d(d['groups'][tr],d['groups'][te]).size
            records.extend(dict(dataset=name,fold=i,row_id=int(r),group=str(g)) for r,g in zip(d['ids'][te],d['groups'][te]))
            vv=strat_splits(d['y'][tr],d['groups'][tr],INNER_FOLDS,SEED+100+i,True); ins[name,i]=[(tr[a],tr[b]) for a,b in vv]
            for j,(a,b) in enumerate(ins[name,i]):
                assert not np.intersect1d(d['groups'][a],d['groups'][b]).size
                innerrecords.extend(dict(dataset=name,outer_fold=i,inner_fold=j,row_id=int(r),group=str(g)) for r,g in zip(d['ids'][b],d['groups'][b]))
    return plans,ins,records,innerrecords
GROUPED=pd.DataFrame(); GROUPED_INNER=pd.DataFrame()
if GROUP_TARGETS:
    gp,gi,gr,gir=make_group_plan(GROUP_TARGETS)
    write_csv(RUN/'grouped_outer_assignments.csv',pd.DataFrame(gr)); write_csv(RUN/'grouped_inner_assignments.csv',pd.DataFrame(gir))
    oldmode,oldinner=OUTER_MODE,INNER
    try:
        OUTER_MODE='grouped'; INNER=gi; rr=[]; ii=[]
        for name,fs in gp.items():
            for i,(tr,te) in enumerate(fs):
                v=fresh_outer(name,i,tr,te); rr.extend(v['rows']); ii.extend(v['inner'])
            write_csv(RUN/'grouped_partial.csv',pd.DataFrame(rr))
        GROUPED=pd.DataFrame(rr); GROUPED_INNER=pd.DataFrame(ii)
        assert len(GROUPED)==sum(map(len,gp.values()))*3*len(MODELS)
        write_csv(RUN/'grouped_results.csv',GROUPED); write_csv(RUN/'grouped_inner_scores.csv',GROUPED_INNER)
    finally: OUTER_MODE,INNER=oldmode,oldinner
else: print('Grouped CV skipped: no prespecified duplicate-audit dataset in this notebook.')


# Notebook cell 20
# CELL20 | LCB supplementary protocol
# Dataset is the unit of analysis; MNIST alone is descriptive only.
metrics=METRICS[:3]
MEANS=IID.groupby(['dataset','classifier','arm'],as_index=False)[metrics].mean()
write_csv(RUN/'iid_dataset_means.csv',MEANS)
write_csv(RUN/'iid_dataset_sd.csv',IID.groupby(['dataset','classifier','arm'],as_index=False)[metrics].std())
comparisons=[('H_matched_local','H_matched_global'),('H_local','H_Fuzzy_kNN'),('H_local','H_GraphDiffusion'),('H_local','H_distance'),('H_local','X')]
def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); adj=np.empty(len(p)); adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])); return adj
def paired_summary(MEANS):
    rows=[]
    for metric in metrics:
        for a,b in comparisons:
            fam=[]
            for clf in MODELS:
                tab=MEANS[MEANS.classifier==clf].pivot(index='dataset',columns='arm',values=metric)
                delta=(tab[a]-tab[b]).to_numpy(); nonzero=delta[np.abs(delta)>1e-12]; n=len(delta)
                rank=stats.rankdata(abs(nonzero)); rbc=float(np.sum(np.sign(nonzero)*rank)/rank.sum()) if len(rank) else 0.
                p=float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) and n>1 else (1. if n>1 else np.nan)
                rng=np.random.default_rng(SEED); ci=np.quantile(rng.choice(delta,size=(10000,n),replace=True).mean(1),[.025,.975]) if n>1 else [np.nan,np.nan]
                fam.append(dict(metric=metric,comparison=a+' vs '+b,classifier=clf,n_dataset=n,mean_delta_pp=100*delta.mean(),wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum()),p=p,rank_biserial=rbc if n>1 else np.nan,ci_low_pp=100*ci[0],ci_high_pp=100*ci[1]))
            adj=holm([r['p'] for r in fam]) if n>1 else [np.nan]*len(fam)
            for r,p in zip(fam,adj): rows.append(dict(r,holm_within_comparison_metric=p))
    return pd.DataFrame(rows)
STATS=paired_summary(MEANS); write_csv(RUN/'iid_paired_statistics.csv',STATS)
# Purity: paired within each query, class macro means to avoid majority dominance.
PURITY['delta_purity']=PURITY.purity_fuzzy-PURITY.purity_distance
PURITY['delta_true_support']=PURITY.true_support_fuzzy-PURITY.true_support_distance
cols=['purity_unweighted','purity_distance','purity_fuzzy','delta_purity','true_support_distance','true_support_fuzzy','delta_true_support','effective_distance','effective_fuzzy','cover_mean','cover_sd','cover_zero','fallback']
classmeans=PURITY.groupby(['dataset','config','label'],as_index=False)[cols].mean()
write_csv(RUN/'purity_class_means.csv',classmeans)
write_csv(RUN/'purity_macro_class.csv',classmeans.groupby(['dataset','config'],as_index=False)[cols].mean())
write_csv(RUN/'purity_micro.csv',PURITY.groupby(['dataset','config'],as_index=False)[cols].mean())
# Diagnostics under the configuration actually chosen by inner CV per classifier.
sel=IID[IID.arm=='H_local'][['dataset','fold','classifier','chosen']].copy(); sel['config']=sel.chosen.str.split('_').str[-1]
qsel=PURITY.merge(sel[['dataset','fold','classifier','config']],on=['dataset','fold','config'],validate='many_to_many')
sc=qsel.groupby(['dataset','classifier','label'],as_index=False)[cols].mean()
write_csv(RUN/'purity_selected_class_means.csv',sc)
write_csv(RUN/'purity_selected_macro.csv',sc.groupby(['dataset','classifier'],as_index=False)[cols].mean())
if len(GROUPED):
    g=GROUPED.groupby(['dataset','classifier','arm'],as_index=False)[metrics].mean()
    h=MEANS[MEANS.arm.isin(['X','H_local','H_distance'])]
    compare=g.merge(h,on=['dataset','classifier','arm'],suffixes=('_grouped','_iid'),validate='one_to_one')
    for m in metrics: compare[m+'_grouped_minus_iid_pp']=100*(compare[m+'_grouped']-compare[m+'_iid'])
    write_csv(RUN/'grouped_vs_iid.csv',compare)
display(STATS[STATS.metric=='macro_f1'].round(5)); display(classmeans.head())


# Notebook cell 21
# CELL21 | LCB supplementary protocol
# Final exports and checkpoint archive
assert len(IID)>0 and len(PURITY)>0
write_json(RUN/'completion.json',dict(complete=True,smoke=SMOKE,datasets=list(DATA),iid_rows=len(IID),inner_rows=len(INNER_SUPP),purity_rows=len(PURITY),grouped_rows=len(GROUPED),historical_reused=HIST_OK,external_included=False))
manifest={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RUN.rglob('*')) if p.is_file() and p.name!='manifest_sha256.json'}
write_json(RUN/'manifest_sha256.json',manifest)
print('SUPPLEMENT COMPLETE'); backup_checkpoints(download=False)
# To download at any time, run backup_checkpoints(download=True).
