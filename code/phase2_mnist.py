# Generated from archived source cells. See docs/source_provenance.json.
# Notebook cell 1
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

# CELL01 | Fixed protocol and local checkpoint directory
from sklearn.decomposition import PCA, TruncatedSVD
from contextlib import contextmanager
import zipfile, io, traceback, subprocess
SMOKE=os.environ.get('FBCRM_SMOKE','0')=='1'  # True = offline synthetic smoke; False = actual Original benchmark
RUN_ID='phase2_v1'
RESTORE_ZIP=''  # e.g. /content/phase2_v1_Original11.zip; upload manually before running
RUN_MODULES=tuple(os.environ.get('LCB_MODULES','repeat,sensitivity,baselines,profile,case').split(','))
# To run only one module, edit RUN_MODULES; the scientific configuration remains unchanged.
SCOPE='MNIST_Only'
SEED=42; JOBS=2; MAIN_CAP=20000; OUTER_FOLDS=5; INNER_FOLDS=3; CF_FOLDS=3
ANCHORS=32; BLOCK=128; SHRINK=.05; OUTER_MODE='iid'; MODELS=('SVM','kNN')
GRID=[dict(id='a',k=15,beta=.5,rho=0.,lam=.5),dict(id='b',k=50,beta=.5,rho=.5,lam=1.),dict(id='c',k=15,beta=.8,rho=.5,lam=1.),dict(id='d',k=50,beta=.3,rho=0.,lam=.5)]
FIXED=dict(GRID[1]); SAMPLE_SEEDS=(42,137,271)
BETA_GRID=(.1,.3,.5,.7,.9); LAMBDA_GRID=(0.,.25,.5,.75,1.)
BASE_GRID=[(8,.5),(8,1.),(16,.5),(16,1.)]  # GraphFeatures uses k=15/50 instead of dimension
BASE_METHODS=('PCA','SVD','AnchorSpectral','GraphFeatures')
SCALE_SIZES=(2000,10000,20000); PROFILE_REPS=3
REUSE_ARCHIVED=os.environ.get('LCB_FRESH','0')!='1' # only if sample/split/environment match; otherwise new same-protocol evaluations
STRICT_SAMPLE42=True # fail closed on data/split mismatch, never silently substitute a dataset
if SMOKE:
    MAIN_CAP=90; OUTER_FOLDS=2; INNER_FOLDS=2; CF_FOLDS=2; ANCHORS=8; BLOCK=16
    SCALE_SIZES=(40,80); PROFILE_REPS=1
ROOT=Path(os.environ.get('FBCRM_OUT','LCB_Phase2'))
RUN=ROOT/(RUN_ID+'_'+SCOPE+('_smoke' if SMOKE else '')); RUN.mkdir(parents=True,exist_ok=True)
if RESTORE_ZIP:
    # Restore only our own relative paths. Never overwrite a different checkpoint silently.
    with zipfile.ZipFile(RESTORE_ZIP) as z:
        manifest=json.loads(z.read(RUN.name+'/sha256_manifest.json'))
        actual={str(Path(x.filename).relative_to(RUN.name)) for x in z.infolist() if not x.is_dir() and x.filename!=RUN.name+'/sha256_manifest.json'}
        if actual!=set(manifest):raise ValueError('Backup manifest/file list mismatch')
        for rel,h in manifest.items():
            if hashlib.sha256(z.read(RUN.name+'/'+rel)).hexdigest()!=h:raise ValueError('Backup checksum mismatch '+rel)
        for item in z.infolist():
            p=Path(item.filename)
            if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0]!=RUN.name: raise ValueError('Wrong or unsafe backup')
            if item.is_dir():continue
            target=ROOT/p; b=z.read(item); target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.read_bytes()!=b: raise ValueError(f'Restore conflict {target}')
            target.write_bytes(b)
ENV=dict(python=sys.version,platform=platform.platform(),cpu=os.cpu_count(),ram=psutil.virtual_memory().total,versions={p:version(p) for p in ('numpy','pandas','scipy','scikit-learn','xgboost','psutil','matplotlib','threadpoolctl')})
try: ENV['cpu_model']=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
except Exception: ENV['cpu_model']=platform.processor()
SESSION=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())
def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8'); t.replace(path)
def write_csv(path,df):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp'); df.to_csv(t,index=False); t.replace(path)
def canonical(x): return json.loads(json.dumps(x,default=str))
def verify_record(path,obj):
    path=Path(path)
    if path.exists() and json.loads(path.read_text())!=canonical(obj): raise ValueError(f'Incompatible checkpoint: {path}; use a new RUN_ID')
    if not path.exists(): write_json(path,obj)

CONFIG={k:globals()[k] for k in ('SCOPE','SMOKE','SEED','JOBS','MAIN_CAP','OUTER_FOLDS','INNER_FOLDS','CF_FOLDS','ANCHORS','BLOCK','SHRINK','GRID','FIXED','SAMPLE_SEEDS','BETA_GRID','LAMBDA_GRID','BASE_GRID','BASE_METHODS','SCALE_SIZES','PROFILE_REPS','REUSE_ARCHIVED','STRICT_SAMPLE42')}
CONFIG.update(schema='phase2-v1',source_core_sha256='4fcc4cb0d9e17050892537b64d12c242913448353b01ae44b90ced95aee7942b',phase2_code_sha256='31b225b91a2633d246b3bb8d3434df4520ecb71425daab762a5e4be08e537942')
verify_record(RUN/'config.json',CONFIG)
# No cross-version resume. Different hardware is allowed but kept as separate profiling sessions.
verify_record(RUN/'software.json',dict(python=ENV['python'].split()[0],versions=ENV['versions']))
write_json(RUN/'sessions'/(SESSION+'.json'),ENV)
random.seed(SEED); np.random.seed(SEED)
print(RUN, ENV, 'SMOKE=',SMOKE)


# Notebook cell 2
# CELL02 | Original data identifiers and archived phase-1 rows
NAMES=['mnist_784']
SPECS={'mnist_784': {'n': 70000, 'd': 784, 'classes': 10, 'openml_id': '554', 'openml_version': '1', 'source_md5': '0298d579eb1b86163de7723944c7e495', 'categorical_columns': [], 'numerical_columns': ['pixel1', 'pixel2', 'pixel3', 'pixel4', 'pixel5', 'pixel6', 'pixel7', 'pixel8', 'pixel9', 'pixel10', 'pixel11', 'pixel12', 'pixel13', 'pixel14', 'pixel15', 'pixel16', 'pixel17', 'pixel18', 'pixel19', 'pixel20', 'pixel21', 'pixel22', 'pixel23', 'pixel24', 'pixel25', 'pixel26', 'pixel27', 'pixel28', 'pixel29', 'pixel30', 'pixel31', 'pixel32', 'pixel33', 'pixel34', 'pixel35', 'pixel36', 'pixel37', 'pixel38', 'pixel39', 'pixel40', 'pixel41', 'pixel42', 'pixel43', 'pixel44', 'pixel45', 'pixel46', 'pixel47', 'pixel48', 'pixel49', 'pixel50', 'pixel51', 'pixel52', 'pixel53', 'pixel54', 'pixel55', 'pixel56', 'pixel57', 'pixel58', 'pixel59', 'pixel60', 'pixel61', 'pixel62', 'pixel63', 'pixel64', 'pixel65', 'pixel66', 'pixel67', 'pixel68', 'pixel69', 'pixel70', 'pixel71', 'pixel72', 'pixel73', 'pixel74', 'pixel75', 'pixel76', 'pixel77', 'pixel78', 'pixel79', 'pixel80', 'pixel81', 'pixel82', 'pixel83', 'pixel84', 'pixel85', 'pixel86', 'pixel87', 'pixel88', 'pixel89', 'pixel90', 'pixel91', 'pixel92', 'pixel93', 'pixel94', 'pixel95', 'pixel96', 'pixel97', 'pixel98', 'pixel99', 'pixel100', 'pixel101', 'pixel102', 'pixel103', 'pixel104', 'pixel105', 'pixel106', 'pixel107', 'pixel108', 'pixel109', 'pixel110', 'pixel111', 'pixel112', 'pixel113', 'pixel114', 'pixel115', 'pixel116', 'pixel117', 'pixel118', 'pixel119', 'pixel120', 'pixel121', 'pixel122', 'pixel123', 'pixel124', 'pixel125', 'pixel126', 'pixel127', 'pixel128', 'pixel129', 'pixel130', 'pixel131', 'pixel132', 'pixel133', 'pixel134', 'pixel135', 'pixel136', 'pixel137', 'pixel138', 'pixel139', 'pixel140', 'pixel141', 'pixel142', 'pixel143', 'pixel144', 'pixel145', 'pixel146', 'pixel147', 'pixel148', 'pixel149', 'pixel150', 'pixel151', 'pixel152', 'pixel153', 'pixel154', 'pixel155', 'pixel156', 'pixel157', 'pixel158', 'pixel159', 'pixel160', 'pixel161', 'pixel162', 'pixel163', 'pixel164', 'pixel165', 'pixel166', 'pixel167', 'pixel168', 'pixel169', 'pixel170', 'pixel171', 'pixel172', 'pixel173', 'pixel174', 'pixel175', 'pixel176', 'pixel177', 'pixel178', 'pixel179', 'pixel180', 'pixel181', 'pixel182', 'pixel183', 'pixel184', 'pixel185', 'pixel186', 'pixel187', 'pixel188', 'pixel189', 'pixel190', 'pixel191', 'pixel192', 'pixel193', 'pixel194', 'pixel195', 'pixel196', 'pixel197', 'pixel198', 'pixel199', 'pixel200', 'pixel201', 'pixel202', 'pixel203', 'pixel204', 'pixel205', 'pixel206', 'pixel207', 'pixel208', 'pixel209', 'pixel210', 'pixel211', 'pixel212', 'pixel213', 'pixel214', 'pixel215', 'pixel216', 'pixel217', 'pixel218', 'pixel219', 'pixel220', 'pixel221', 'pixel222', 'pixel223', 'pixel224', 'pixel225', 'pixel226', 'pixel227', 'pixel228', 'pixel229', 'pixel230', 'pixel231', 'pixel232', 'pixel233', 'pixel234', 'pixel235', 'pixel236', 'pixel237', 'pixel238', 'pixel239', 'pixel240', 'pixel241', 'pixel242', 'pixel243', 'pixel244', 'pixel245', 'pixel246', 'pixel247', 'pixel248', 'pixel249', 'pixel250', 'pixel251', 'pixel252', 'pixel253', 'pixel254', 'pixel255', 'pixel256', 'pixel257', 'pixel258', 'pixel259', 'pixel260', 'pixel261', 'pixel262', 'pixel263', 'pixel264', 'pixel265', 'pixel266', 'pixel267', 'pixel268', 'pixel269', 'pixel270', 'pixel271', 'pixel272', 'pixel273', 'pixel274', 'pixel275', 'pixel276', 'pixel277', 'pixel278', 'pixel279', 'pixel280', 'pixel281', 'pixel282', 'pixel283', 'pixel284', 'pixel285', 'pixel286', 'pixel287', 'pixel288', 'pixel289', 'pixel290', 'pixel291', 'pixel292', 'pixel293', 'pixel294', 'pixel295', 'pixel296', 'pixel297', 'pixel298', 'pixel299', 'pixel300', 'pixel301', 'pixel302', 'pixel303', 'pixel304', 'pixel305', 'pixel306', 'pixel307', 'pixel308', 'pixel309', 'pixel310', 'pixel311', 'pixel312', 'pixel313', 'pixel314', 'pixel315', 'pixel316', 'pixel317', 'pixel318', 'pixel319', 'pixel320', 'pixel321', 'pixel322', 'pixel323', 'pixel324', 'pixel325', 'pixel326', 'pixel327', 'pixel328', 'pixel329', 'pixel330', 'pixel331', 'pixel332', 'pixel333', 'pixel334', 'pixel335', 'pixel336', 'pixel337', 'pixel338', 'pixel339', 'pixel340', 'pixel341', 'pixel342', 'pixel343', 'pixel344', 'pixel345', 'pixel346', 'pixel347', 'pixel348', 'pixel349', 'pixel350', 'pixel351', 'pixel352', 'pixel353', 'pixel354', 'pixel355', 'pixel356', 'pixel357', 'pixel358', 'pixel359', 'pixel360', 'pixel361', 'pixel362', 'pixel363', 'pixel364', 'pixel365', 'pixel366', 'pixel367', 'pixel368', 'pixel369', 'pixel370', 'pixel371', 'pixel372', 'pixel373', 'pixel374', 'pixel375', 'pixel376', 'pixel377', 'pixel378', 'pixel379', 'pixel380', 'pixel381', 'pixel382', 'pixel383', 'pixel384', 'pixel385', 'pixel386', 'pixel387', 'pixel388', 'pixel389', 'pixel390', 'pixel391', 'pixel392', 'pixel393', 'pixel394', 'pixel395', 'pixel396', 'pixel397', 'pixel398', 'pixel399', 'pixel400', 'pixel401', 'pixel402', 'pixel403', 'pixel404', 'pixel405', 'pixel406', 'pixel407', 'pixel408', 'pixel409', 'pixel410', 'pixel411', 'pixel412', 'pixel413', 'pixel414', 'pixel415', 'pixel416', 'pixel417', 'pixel418', 'pixel419', 'pixel420', 'pixel421', 'pixel422', 'pixel423', 'pixel424', 'pixel425', 'pixel426', 'pixel427', 'pixel428', 'pixel429', 'pixel430', 'pixel431', 'pixel432', 'pixel433', 'pixel434', 'pixel435', 'pixel436', 'pixel437', 'pixel438', 'pixel439', 'pixel440', 'pixel441', 'pixel442', 'pixel443', 'pixel444', 'pixel445', 'pixel446', 'pixel447', 'pixel448', 'pixel449', 'pixel450', 'pixel451', 'pixel452', 'pixel453', 'pixel454', 'pixel455', 'pixel456', 'pixel457', 'pixel458', 'pixel459', 'pixel460', 'pixel461', 'pixel462', 'pixel463', 'pixel464', 'pixel465', 'pixel466', 'pixel467', 'pixel468', 'pixel469', 'pixel470', 'pixel471', 'pixel472', 'pixel473', 'pixel474', 'pixel475', 'pixel476', 'pixel477', 'pixel478', 'pixel479', 'pixel480', 'pixel481', 'pixel482', 'pixel483', 'pixel484', 'pixel485', 'pixel486', 'pixel487', 'pixel488', 'pixel489', 'pixel490', 'pixel491', 'pixel492', 'pixel493', 'pixel494', 'pixel495', 'pixel496', 'pixel497', 'pixel498', 'pixel499', 'pixel500', 'pixel501', 'pixel502', 'pixel503', 'pixel504', 'pixel505', 'pixel506', 'pixel507', 'pixel508', 'pixel509', 'pixel510', 'pixel511', 'pixel512', 'pixel513', 'pixel514', 'pixel515', 'pixel516', 'pixel517', 'pixel518', 'pixel519', 'pixel520', 'pixel521', 'pixel522', 'pixel523', 'pixel524', 'pixel525', 'pixel526', 'pixel527', 'pixel528', 'pixel529', 'pixel530', 'pixel531', 'pixel532', 'pixel533', 'pixel534', 'pixel535', 'pixel536', 'pixel537', 'pixel538', 'pixel539', 'pixel540', 'pixel541', 'pixel542', 'pixel543', 'pixel544', 'pixel545', 'pixel546', 'pixel547', 'pixel548', 'pixel549', 'pixel550', 'pixel551', 'pixel552', 'pixel553', 'pixel554', 'pixel555', 'pixel556', 'pixel557', 'pixel558', 'pixel559', 'pixel560', 'pixel561', 'pixel562', 'pixel563', 'pixel564', 'pixel565', 'pixel566', 'pixel567', 'pixel568', 'pixel569', 'pixel570', 'pixel571', 'pixel572', 'pixel573', 'pixel574', 'pixel575', 'pixel576', 'pixel577', 'pixel578', 'pixel579', 'pixel580', 'pixel581', 'pixel582', 'pixel583', 'pixel584', 'pixel585', 'pixel586', 'pixel587', 'pixel588', 'pixel589', 'pixel590', 'pixel591', 'pixel592', 'pixel593', 'pixel594', 'pixel595', 'pixel596', 'pixel597', 'pixel598', 'pixel599', 'pixel600', 'pixel601', 'pixel602', 'pixel603', 'pixel604', 'pixel605', 'pixel606', 'pixel607', 'pixel608', 'pixel609', 'pixel610', 'pixel611', 'pixel612', 'pixel613', 'pixel614', 'pixel615', 'pixel616', 'pixel617', 'pixel618', 'pixel619', 'pixel620', 'pixel621', 'pixel622', 'pixel623', 'pixel624', 'pixel625', 'pixel626', 'pixel627', 'pixel628', 'pixel629', 'pixel630', 'pixel631', 'pixel632', 'pixel633', 'pixel634', 'pixel635', 'pixel636', 'pixel637', 'pixel638', 'pixel639', 'pixel640', 'pixel641', 'pixel642', 'pixel643', 'pixel644', 'pixel645', 'pixel646', 'pixel647', 'pixel648', 'pixel649', 'pixel650', 'pixel651', 'pixel652', 'pixel653', 'pixel654', 'pixel655', 'pixel656', 'pixel657', 'pixel658', 'pixel659', 'pixel660', 'pixel661', 'pixel662', 'pixel663', 'pixel664', 'pixel665', 'pixel666', 'pixel667', 'pixel668', 'pixel669', 'pixel670', 'pixel671', 'pixel672', 'pixel673', 'pixel674', 'pixel675', 'pixel676', 'pixel677', 'pixel678', 'pixel679', 'pixel680', 'pixel681', 'pixel682', 'pixel683', 'pixel684', 'pixel685', 'pixel686', 'pixel687', 'pixel688', 'pixel689', 'pixel690', 'pixel691', 'pixel692', 'pixel693', 'pixel694', 'pixel695', 'pixel696', 'pixel697', 'pixel698', 'pixel699', 'pixel700', 'pixel701', 'pixel702', 'pixel703', 'pixel704', 'pixel705', 'pixel706', 'pixel707', 'pixel708', 'pixel709', 'pixel710', 'pixel711', 'pixel712', 'pixel713', 'pixel714', 'pixel715', 'pixel716', 'pixel717', 'pixel718', 'pixel719', 'pixel720', 'pixel721', 'pixel722', 'pixel723', 'pixel724', 'pixel725', 'pixel726', 'pixel727', 'pixel728', 'pixel729', 'pixel730', 'pixel731', 'pixel732', 'pixel733', 'pixel734', 'pixel735', 'pixel736', 'pixel737', 'pixel738', 'pixel739', 'pixel740', 'pixel741', 'pixel742', 'pixel743', 'pixel744', 'pixel745', 'pixel746', 'pixel747', 'pixel748', 'pixel749', 'pixel750', 'pixel751', 'pixel752', 'pixel753', 'pixel754', 'pixel755', 'pixel756', 'pixel757', 'pixel758', 'pixel759', 'pixel760', 'pixel761', 'pixel762', 'pixel763', 'pixel764', 'pixel765', 'pixel766', 'pixel767', 'pixel768', 'pixel769', 'pixel770', 'pixel771', 'pixel772', 'pixel773', 'pixel774', 'pixel775', 'pixel776', 'pixel777', 'pixel778', 'pixel779', 'pixel780', 'pixel781', 'pixel782', 'pixel783', 'pixel784'], 'label_values': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'], 'source': {'provider': 'openml', 'identifier': 'mnist_784', 'requested_version': 1}}}
PRIOR={'mnist_784': {'n': 20000, 'folds': 5, 'assignment_sha256': 'e8ac4f14e12bd91372e08e64c56b13a3136c9ae1882a4deabaf846acf99e528c', 'sample_data_sha256': '4082b2084ace076d0b94229569a525df023f2f66b803656967bfb8cfa6cc1709'}}
ARCHIVE_ENV={'python': '3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]', 'platform': 'Linux-6.6.159+-x86_64-with-glibc2.39', 'ram': 13605818368, 'cpu': 2, 'versions': {'numpy': '2.4.6', 'pandas': '2.2.3', 'scipy': '1.16.3', 'scikit-learn': '1.6.1', 'xgboost': '3.4.1', 'psutil': '5.9.5', 'matplotlib': '3.10.0', 'threadpoolctl': '3.8.0'}}
ARCHIVE_SHA256='7d3f3f1c515441710e83bbcbc34035f515b541e9a16f375df5b9b18b8ddd836e'
ARCHIVE_ROWS=[{'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.97025, 'balanced_accuracy': 0.970143653585419, 'macro_f1': 0.970045146902685, 'roc_auc': None, 'class_recall': {'0': 0.9898477157360406, '1': 0.9844444444444445, '2': 0.9699248120300752, '3': 0.9558823529411765, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9688249400479616, '8': 0.9487179487179487, '9': 0.957286432160804}, 'fit_s': 22.78029829299976, 'predict_s': 17.947986821000086, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9715, 'balanced_accuracy': 0.971327437263957, 'macro_f1': 0.971278107475016, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9866666666666667, '2': 0.9724310776942355, '3': 0.9632352941176471, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.941025641025641, '9': 0.9597989949748744}, 'fit_s': 24.60559652100028, 'predict_s': 16.630491401999734, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9715, 'balanced_accuracy': 0.971338749481152, 'macro_f1': 0.971284850582755, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9866666666666667, '2': 0.9724310776942355, '3': 0.9607843137254902, '4': 0.9717948717948718, '5': 0.9750692520775623, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.9435897435897436, '9': 0.9597989949748744}, 'fit_s': 22.98829593099981, 'predict_s': 16.386375089000012, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.95475, 'balanced_accuracy': 0.954092763701873, 'macro_f1': 0.95430396539652, 'roc_auc': None, 'class_recall': {'0': 0.9949238578680203, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9538461538461539, '5': 0.9556786703601108, '6': 0.9821882951653944, '7': 0.9688249400479616, '8': 0.8564102564102564, '9': 0.9396984924623115}, 'fit_s': 0.009818490000271, 'predict_s': 2.952796026000214, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95525, 'balanced_accuracy': 0.954593542591773, 'macro_f1': 0.954835286864499, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9564102564102565, '5': 0.9556786703601108, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.8615384615384616, '9': 0.9396984924623115}, 'fit_s': 0.00936204699974, 'predict_s': 3.003012240999851, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 0, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95525, 'balanced_accuracy': 0.954593542591773, 'macro_f1': 0.954835286864499, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9888888888888889, '2': 0.9323308270676691, '3': 0.9681372549019608, '4': 0.9564102564102565, '5': 0.9556786703601108, '6': 0.9796437659033079, '7': 0.9712230215827338, '8': 0.8615384615384616, '9': 0.9396984924623115}, 'fit_s': 0.009605792000002, 'predict_s': 4.431417264000174, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.96725, 'balanced_accuracy': 0.96703535195184, 'macro_f1': 0.967048616741078, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9888888888888889, '2': 0.9423558897243107, '3': 0.9411764705882353, '4': 0.9846153846153847, '5': 0.9584487534626038, '6': 0.9770992366412213, '7': 0.9663461538461539, '8': 0.9692307692307692, '9': 0.9447236180904522}, 'fit_s': 25.429047374999755, 'predict_s': 16.386853138000333, 'n_train': 16000, 'n_test': 4000, 'dimension': 682}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.97075, 'balanced_accuracy': 0.970564588524162, 'macro_f1': 0.970750993145892, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9423558897243107, '3': 0.9607843137254902, '4': 0.9871794871794872, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9615384615384616, '8': 0.9717948717948718, '9': 0.9472361809045227}, 'fit_s': 22.52923667699997, 'predict_s': 14.586945863999972, 'n_train': 16000, 'n_test': 4000, 'dimension': 692}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9705, 'balanced_accuracy': 0.970313332242755, 'macro_f1': 0.970482871647839, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9423558897243107, '3': 0.9607843137254902, '4': 0.9871794871794872, '5': 0.96398891966759, '6': 0.9821882951653944, '7': 0.9615384615384616, '8': 0.9717948717948718, '9': 0.9447236180904522}, 'fit_s': 22.21410360400023, 'predict_s': 14.587739691000024, 'n_train': 16000, 'n_test': 4000, 'dimension': 692}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.95675, 'balanced_accuracy': 0.956201026875564, 'macro_f1': 0.956644356229855, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9147869674185464, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9445983379501385, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}, 'fit_s': 0.009710545999951, 'predict_s': 2.931965804000356, 'n_train': 16000, 'n_test': 4000, 'dimension': 682}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95675, 'balanced_accuracy': 0.956201026875564, 'macro_f1': 0.956650118962809, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9147869674185464, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9445983379501385, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}, 'fit_s': 0.009350670999993, 'predict_s': 3.684822057999554, 'n_train': 16000, 'n_test': 4000, 'dimension': 692}, {'dataset': 'mnist_784', 'fold': 1, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95675, 'balanced_accuracy': 0.95617464513173, 'macro_f1': 0.956641316413476, 'roc_auc': None, 'class_recall': {'0': 0.9974683544303797, '1': 0.9911111111111112, '2': 0.9172932330827067, '3': 0.9583333333333334, '4': 0.9641025641025641, '5': 0.9418282548476454, '6': 0.9821882951653944, '7': 0.9495192307692307, '8': 0.9051282051282051, '9': 0.9547738693467337}, 'fit_s': 0.014802699000029, 'predict_s': 3.778522595000141, 'n_train': 16000, 'n_test': 4000, 'dimension': 692}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.962, 'balanced_accuracy': 0.9618498337859, 'macro_f1': 0.961666909503125, 'roc_auc': None, 'class_recall': {'0': 0.9822784810126582, '1': 0.9911111111111112, '2': 0.9548872180451128, '3': 0.9436274509803921, '4': 0.9743589743589743, '5': 0.9722991689750693, '6': 0.9770992366412213, '7': 0.9496402877697842, '8': 0.9512820512820512, '9': 0.9219143576826196}, 'fit_s': 23.307048337001103, 'predict_s': 17.967228477999015, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.96625, 'balanced_accuracy': 0.966139513182265, 'macro_f1': 0.966077602998276, 'roc_auc': None, 'class_recall': {'0': 0.9873417721518988, '1': 0.9933333333333333, '2': 0.9548872180451128, '3': 0.9534313725490197, '4': 0.9717948717948718, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9496402877697842, '8': 0.958974358974359, '9': 0.9345088161209067}, 'fit_s': 24.271038490000137, 'predict_s': 16.171603187000073, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.96625, 'balanced_accuracy': 0.96615082539946, 'macro_f1': 0.966083515883388, 'roc_auc': None, 'class_recall': {'0': 0.9873417721518988, '1': 0.9933333333333333, '2': 0.9548872180451128, '3': 0.9509803921568627, '4': 0.9743589743589743, '5': 0.9778393351800554, '6': 0.9796437659033079, '7': 0.9496402877697842, '8': 0.958974358974359, '9': 0.9345088161209067}, 'fit_s': 23.25773616699917, 'predict_s': 16.002196821000325, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.9485, 'balanced_accuracy': 0.948097479100777, 'macro_f1': 0.948446072088408, 'roc_auc': None, 'class_recall': {'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.9223057644110275, '3': 0.9338235294117647, '4': 0.941025641025641, '5': 0.9695290858725761, '6': 0.9694656488549618, '7': 0.9376498800959233, '8': 0.8897435897435897, '9': 0.929471032745592}, 'fit_s': 0.009497046999968, 'predict_s': 2.967966308000541, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9505, 'balanced_accuracy': 0.950068582168414, 'macro_f1': 0.950524172590947, 'roc_auc': None, 'class_recall': {'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.9223057644110275, '3': 0.9411764705882353, '4': 0.941025641025641, '5': 0.9667590027700831, '6': 0.9694656488549618, '7': 0.9400479616306955, '8': 0.8974358974358975, '9': 0.9345088161209067}, 'fit_s': 0.009518611001113, 'predict_s': 2.984547553000084, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 2, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9505, 'balanced_accuracy': 0.95006279847842, 'macro_f1': 0.950513068092795, 'roc_auc': None, 'class_recall': {'0': 0.9924050632911392, '1': 0.9955555555555555, '2': 0.924812030075188, '3': 0.9411764705882353, '4': 0.941025641025641, '5': 0.9667590027700831, '6': 0.9694656488549618, '7': 0.9400479616306955, '8': 0.8948717948717949, '9': 0.9345088161209067}, 'fit_s': 0.009440617001019, 'predict_s': 3.723696060998918, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.9705, 'balanced_accuracy': 0.970378749494059, 'macro_f1': 0.970246406865444, 'roc_auc': None, 'class_recall': {'0': 0.9873096446700508, '1': 0.9866666666666667, '2': 0.9575, '3': 0.9632352941176471, '4': 0.9769230769230769, '5': 0.9778393351800554, '6': 0.9745547073791349, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.9345088161209067}, 'fit_s': 24.943341030000735, 'predict_s': 19.075224325000818, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9735, 'balanced_accuracy': 0.973375610021018, 'macro_f1': 0.973305546689818, 'roc_auc': None, 'class_recall': {'0': 0.9847715736040609, '1': 0.9911111111111112, '2': 0.96, '3': 0.9632352941176471, '4': 0.9794871794871794, '5': 0.9806094182825484, '6': 0.9821882951653944, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.947103274559194}, 'fit_s': 22.61934325099901, 'predict_s': 16.99624839599892, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9735, 'balanced_accuracy': 0.97337794822436, 'macro_f1': 0.973294945589224, 'roc_auc': None, 'class_recall': {'0': 0.9847715736040609, '1': 0.9911111111111112, '2': 0.9625, '3': 0.9607843137254902, '4': 0.9794871794871794, '5': 0.9806094182825484, '6': 0.9796437659033079, '7': 0.9760191846522782, '8': 0.9692307692307692, '9': 0.9496221662468514}, 'fit_s': 22.5781524189988, 'predict_s': 17.05136423300064, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.955, 'balanced_accuracy': 0.954395094448473, 'macro_f1': 0.954679582538864, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.96398891966759, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.882051282051282, '9': 0.9319899244332494}, 'fit_s': 0.009465368000747, 'predict_s': 2.955197740000585, 'n_train': 16000, 'n_test': 4000, 'dimension': 685}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.956, 'balanced_accuracy': 0.955432291352664, 'macro_f1': 0.955706698050052, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.9667590027700831, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.8846153846153846, '9': 0.9370277078085643}, 'fit_s': 0.009684257000117, 'predict_s': 4.245546025000294, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 3, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95575, 'balanced_accuracy': 0.955175881096254, 'macro_f1': 0.955445207756921, 'roc_auc': None, 'class_recall': {'0': 0.9923857868020305, '1': 0.9933333333333333, '2': 0.925, '3': 0.9607843137254902, '4': 0.9384615384615385, '5': 0.9667590027700831, '6': 0.9847328244274809, '7': 0.9712230215827338, '8': 0.882051282051282, '9': 0.9370277078085643}, 'fit_s': 0.017442599999413, 'predict_s': 3.184241078000923, 'n_train': 16000, 'n_test': 4000, 'dimension': 695}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.973, 'balanced_accuracy': 0.972798686099339, 'macro_f1': 0.972785881110612, 'roc_auc': None, 'class_recall': {'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.975, '3': 0.9534313725490197, '4': 0.9743589743589743, '5': 0.9555555555555556, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9717948717948718, '9': 0.957286432160804}, 'fit_s': 30.36539664600059, 'predict_s': 18.36936427800174, 'n_train': 16000, 'n_test': 4000, 'dimension': 683}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.97375, 'balanced_accuracy': 0.97355257041543, 'macro_f1': 0.973585573015325, 'roc_auc': None, 'class_recall': {'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.97, '3': 0.9583333333333334, '4': 0.9717948717948718, '5': 0.9583333333333334, '6': 0.9923664122137404, '7': 0.9712230215827338, '8': 0.9717948717948718, '9': 0.9623115577889447}, 'fit_s': 29.032572956999505, 'predict_s': 17.55536195500099, 'n_train': 16000, 'n_test': 4000, 'dimension': 693}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'SVM', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.97425, 'balanced_accuracy': 0.974077151548406, 'macro_f1': 0.974112850014362, 'roc_auc': None, 'class_recall': {'0': 0.9949238578680203, '1': 0.9844444444444445, '2': 0.9725, '3': 0.9583333333333334, '4': 0.9717948717948718, '5': 0.9611111111111111, '6': 0.989821882951654, '7': 0.9712230215827338, '8': 0.9717948717948718, '9': 0.964824120603015}, 'fit_s': 30.04312223800298, 'predict_s': 16.53870896599983, 'n_train': 16000, 'n_test': 4000, 'dimension': 693}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'X', 'chosen': 'X', 'lam': 0.0, 'reused_from': None, 'accuracy': 0.95725, 'balanced_accuracy': 0.956652241006403, 'macro_f1': 0.957009024918758, 'roc_auc': None, 'class_recall': {'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9461538461538461, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9051282051282051, '9': 0.9371859296482412}, 'fit_s': 0.01679957899978, 'predict_s': 3.309609651998471, 'n_train': 16000, 'n_test': 4000, 'dimension': 683}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'H_local', 'chosen': 'L_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.9585, 'balanced_accuracy': 0.957923984338448, 'macro_f1': 0.958293005027838, 'roc_auc': None, 'class_recall': {'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9487179487179487, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9102564102564102, '9': 0.9422110552763819}, 'fit_s': 0.009401988001628, 'predict_s': 2.97669642999972, 'n_train': 16000, 'n_test': 4000, 'dimension': 693}, {'dataset': 'mnist_784', 'fold': 4, 'classifier': 'kNN', 'arm': 'H_distance', 'chosen': 'D_c', 'lam': 1.0, 'reused_from': None, 'accuracy': 0.95825, 'balanced_accuracy': 0.957672728057041, 'macro_f1': 0.958032011281868, 'roc_auc': None, 'class_recall': {'0': 0.9847715736040609, '1': 0.9888888888888889, '2': 0.945, '3': 0.9509803921568627, '4': 0.9487179487179487, '5': 0.9472222222222222, '6': 0.9923664122137404, '7': 0.9688249400479616, '8': 0.9102564102564102, '9': 0.9396984924623115}, 'fit_s': 0.0094784110006, 'predict_s': 2.976380842999788, 'n_train': 16000, 'n_test': 4000, 'dimension': 693}]
ARCHIVE_MATCH=(not SMOKE and REUSE_ARCHIVED and ENV["versions"]==ARCHIVE_ENV["versions"] and ENV["python"].split()[0]==ARCHIVE_ENV["python"].split()[0])
print("Archived score reuse eligible:", ARCHIVE_MATCH)
if os.environ.get("LCB_DATASETS"):
    selected=os.environ["LCB_DATASETS"].split(",")
    if not set(selected)<=set(NAMES): raise ValueError("Dataset outside this source scope")
    NAMES=selected


# Notebook cell 3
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

# CELL04 | Outer/inner split protocol; duplicate audit; no dataset-specific tuning
# All methods use exactly these splits. Grouped mode is a separate sensitivity run.
def strat_splits(y,groups,n,seed,grouped=False):
    y=np.asarray(y); classes=set(y); maxk=min(n,int(pd.Series(y).value_counts().min()))
    for k in range(maxk,1,-1):
        splitter=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed) if grouped else StratifiedKFold(n_splits=k,shuffle=True,random_state=seed)
        fs=list(splitter.split(np.zeros(len(y)),y,groups if grouped else None))
        if all(set(y[a])==classes and set(y[b])==classes and (not grouped or not np.intersect1d(groups[a],groups[b]).size) for a,b in fs): return fs
    raise ValueError('Cannot form at least 2 folds with all classes in train/validation; no silent class deletion')
# CELL03 | One dataset in memory at a time; verify historical identities

def table_hash(X,y):
    return hashlib.sha256(pd.util.hash_pandas_object(X,index=False).to_numpy(dtype='<u8').tobytes()+pd.util.hash_pandas_object(pd.Series(y),index=False).to_numpy(dtype='<u8').tobytes()).hexdigest()
def load_raw(name):
    if SMOKE:
        x,y=make_classification(n_samples=120,n_features=12,n_informative=7,n_classes=3,random_state=12)
        X=pd.DataFrame(x); X.columns=X.columns.map(str); X['cat']=np.where(X['0']>0,'a','b'); X.loc[:2,'1']=np.nan
        return X,y.astype(str),['cat']
    s=SPECS[name]; oid=s['openml_id']; source=s['source']
    b=globals()[source['identifier']](as_frame=True) if oid is None else fetch_openml(data_id=int(oid),as_frame=True)
    if oid is not None:
        det=b.details
        if int(det['id'])!=int(oid) or int(det['version'])!=int(s['openml_version']) or (s['source_md5'] and det.get('md5_checksum')!=s['source_md5']):raise ValueError('Source version/checksum mismatch '+name)
    X=b.data.reset_index(drop=True) if isinstance(b.data,pd.DataFrame) else pd.DataFrame(b.data,columns=b.feature_names)
    X.columns=X.columns.map(str); y0=pd.Series(np.asarray(b.target).ravel()); assert not y0.isna().any(); y=y0.astype(str).to_numpy()
    cat=s['categorical_columns']; assert (len(X),X.shape[1],len(set(y)))==(s['n'],s['d'],s['classes']) and sorted(set(y))==s['label_values']
    assert not X.columns.duplicated().any() and set(X.columns)==set(cat+s['numerical_columns'])
    for c in cat:X[c]=X[c].astype(object).replace('?',np.nan)
    return X,y,cat

def sample_data(name,raw,seed,cap=None,profile=False):
    X,y,cat=raw; ids=stratified_ids(y,MAIN_CAP if cap is None else cap,seed); sx=X.iloc[ids].reset_index(drop=True).copy(); sy=y[ids]; h=table_hash(sx,sy)
    d=dict(X=sx,y=sy,cat=cat,ids=ids,groups=pd.util.hash_pandas_object(sx,index=False).to_numpy(dtype=np.uint64),hash=h,name=name,sample_seed=seed)
    if not profile:
        fs=strat_splits(sy,d['groups'],OUTER_FOLDS,SEED); assign=np.full(len(sy),-1)
        for i,(tr,te) in enumerate(fs):assign[te]=i
        assert (assign>=0).all(); digest=hashlib.sha256(np.column_stack([ids,assign]).astype('<i8').tobytes()).hexdigest()
        match=not SMOKE and seed==42 and h==PRIOR[name]['sample_data_sha256'] and digest==PRIOR[name]['assignment_sha256']
        if not SMOKE and seed==42 and STRICT_SAMPLE42 and not match:raise ValueError(f'{name}: archived sample/split differs. Check software and loader; do not merge.')
        d.update(plan=fs,archived_match=match,split_hash=digest)
        root=RUN/'data'/name/str(seed); root.mkdir(parents=True,exist_ok=True)
        verify_record(root/'identity.json',dict(sample_hash=h,split_hash=digest,archived_match=match,n=len(ids),categorical=cat))
        write_csv(root/'fold_assignments.csv',pd.DataFrame(dict(row_id=ids,test_fold=assign)))
        write_csv(root/'class_counts.csv',pd.DataFrame([dict(label=c,before=int((y==c).sum()),after=int((sy==c).sum())) for c in sorted(set(y))]))
    return d

def inner_plan(d,i,tr):
    v=strat_splits(d['y'][tr],d['groups'][tr],INNER_FOLDS,SEED+100+i)
    fs=[(tr[a],tr[b]) for a,b in v]; write_csv(RUN/'data'/d['name']/str(d['sample_seed'])/f'inner_{i}.csv',pd.DataFrame([dict(inner_fold=j,row_id=int(r)) for j,(a,b) in enumerate(fs) for r in d['ids'][b]]));return fs


# Notebook cell 4
# CELL04 | Frozen LCB core and classifier/metric functions from phase 1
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


# Notebook cell 5
# CELL05 | New experiments: common fold checkpoints, frozen LCB tuning and baselines

def path_task(module,d,i,extra=''):
    return RUN/'checkpoints'/module/d['name']/str(d['sample_seed'])/(f'fold_{i}'+extra+'.json')
def fold_task(module,d,i,tr,te,fn,extra=''):
    p=path_task(module,d,i,extra); identity=dict(module=module,dataset=d['name'],sample_seed=d['sample_seed'],sample_hash=d['hash'],split=ids_hash(d,tr,te),extra=extra)
    if p.exists():
        v=json.loads(p.read_text()); assert v['identity']==identity, str(p); print('[RESTORED]',p.relative_to(RUN),flush=True);return v['result']
    v=fn();write_json(p,dict(identity=identity,result=v));print('[SAVED]',p.relative_to(RUN),flush=True);return v

def evaluate(P,d,te,clf,arm,X,T,**extra):
    return dict(classifier=clf,arm=arm,**extra,**fit_score(clf,P['A'],X,T,P['y'],P['le'].transform(d['y'][te]),P['le'].classes_))

def cfg_by_key(key):return next(c for c in GRID if c['id']==key.split('_')[1])
def inner_lcb(d,i,tr):
    fs=inner_plan(d,i,tr); scores=[]; specs=bank_specs()
    for j,(a,b) in enumerate(fs):
        def work():
            P=build_partition(d,a,b,specs,SEED+1000+i*10+j); out=[]
            for c in MODELS:
                for key,(cfg,kind) in specs.items():
                    out.append(evaluate(P,d,b,c,key,hybrid(P['A'],P['ztr'][key],cfg['lam']),hybrid(P['B'],P['zq'][key],cfg['lam'])))
            return out
        rows=fold_task('control_inner',d,i,a,b,work,extra=f'_inner_{j}');scores.extend(dict(inner_fold=j,**r) for r in rows)
    means=pd.DataFrame(scores).groupby(['classifier','arm']).macro_f1.mean()
    chosen={c:{prefix:max([prefix+'_'+x['id'] for x in GRID],key=lambda k:float(means[c,k])) for prefix in ('L','D')} for c in MODELS}
    return chosen

def controls(d,i,tr,te):
    # Seed 42 scores are copied only from compatible archived full runs, never treated as a new replicate.
    def work():
        if ARCHIVE_MATCH and d['archived_match']:
            a=[dict(r,origin='phase1_archive',archive_sha256=ARCHIVE_SHA256) for r in ARCHIVE_ROWS if r['dataset']==d['name'] and r['fold']==i]
            assert len(a)==6 and {(r['classifier'],r['arm']) for r in a}=={(c,k) for c in MODELS for k in ('X','H_local','H_distance')}
            assert all(r['n_train']==len(tr) and r['n_test']==len(te) for r in a)
            return a
        selected=inner_lcb(d,i,tr); spec=bank_specs(); keys={k for x in selected.values() for k in x.values()}; P=build_partition(d,tr,te,{k:spec[k] for k in keys},SEED+2000+i); out=[]
        for c in MODELS:
            out.append(evaluate(P,d,te,c,'X',P['A'],P['B'],chosen='X',lam=0.,origin='phase2_refit'))
            for prefix,arm in [('L','H_local'),('D','H_distance')]:
                k=selected[c][prefix]; lam=spec[k][0]['lam'];out.append(evaluate(P,d,te,c,arm,hybrid(P['A'],P['ztr'][k],lam),hybrid(P['B'],P['zq'][k],lam),chosen=k,lam=lam,origin='phase2_refit'))
        return out
    return fold_task('controls',d,i,tr,te,work)

def sensitivity(d,i,tr,te):
    def work():
        specs={f'B{b:.2f}':(dict(FIXED,beta=b),'local') for b in BETA_GRID}; P=build_partition(d,tr,te,specs,SEED+2000+i);out=[]
        for b in BETA_GRID:
            key=f'B{b:.2f}';out.append(evaluate(P,d,te,'SVM','beta',hybrid(P['A'],P['ztr'][key],1.),hybrid(P['B'],P['zq'][key],1.),value=b,beta=b,lam=1.))
        common=next(r for r in out if r['value']==FIXED['beta']); key=f'B{FIXED["beta"]:.2f}'
        for lam in LAMBDA_GRID:
            if lam==1.:out.append(dict(common,arm='lambda',value=lam));continue
            X,T=(P['A'],P['B']) if lam==0 else (hybrid(P['A'],P['ztr'][key],lam),hybrid(P['B'],P['zq'][key],lam))
            out.append(evaluate(P,d,te,'SVM','lambda',X,T,value=lam,beta=FIXED['beta'],lam=lam))
        return out
    return fold_task('sensitivity',d,i,tr,te,work)

# Unsupervised hybrid controls: training-only fitting, no class labels used in features.
# Same candidate count and inner macro-F1 as LCB; unsupervised transforms need not be cross-fitted.
def base_embedding(A,B,method,dim):
    dim=min(dim,A.shape[1],len(A)-1)
    with threadpool_limits(limits=JOBS):
        if method=='PCA':
            m=PCA(n_components=dim,svd_solver='randomized',random_state=SEED).fit(A); U,V=m.transform(A),m.transform(B)
        elif method=='SVD':
            if A.shape[1]==1:U,V=A.copy(),B.copy()
            else:
                m=TruncatedSVD(n_components=dim,random_state=SEED).fit(A); U,V=m.transform(A),m.transform(B)
        elif method=='AnchorSpectral':
            m=CoverGamma().fit(A); U,V=m.affinity(A),m.affinity(B); col=np.maximum(U.sum(0),1e-15)
            norm=lambda M:M/np.sqrt(np.maximum(M.sum(1,keepdims=True),1e-15)*col[None,:])
            U,V=norm(U),norm(V); _,_,vt=np.linalg.svd(U,full_matrices=False); proj=vt[:min(dim,len(vt))].T; U,V=U@proj,V@proj
        else:raise ValueError(method)
    s=MinMaxScaler(clip=True).fit(U);return s.transform(U).astype(np.float32),s.transform(V).astype(np.float32)

def graph_embedding(A,B,k):
    k=min(k,len(A)-1); ia,da=nearest(A,A,k+1); ib,db=nearest(A,B,k)
    # Exclude the exact training row even when distance ties occur; retain k other rows.
    da=np.stack([da[i][ia[i]!=i][:k] for i in range(len(A))]);
    def g(D):
        D=np.sqrt(D);return np.column_stack((D.min(1),D.mean(1),D.max(1),D.std(1)))
    U,V=g(da),g(db);s=MinMaxScaler(clip=True).fit(U);return s.transform(U).astype(np.float32),s.transform(V).astype(np.float32)

def base_grid(method):return [(15,.5),(15,1.),(50,.5),(50,1.)] if method=='GraphFeatures' else BASE_GRID

def get_base(P,m,v):return graph_embedding(P['A'],P['B'],v) if m=='GraphFeatures' else base_embedding(P['A'],P['B'],m,v)
def prep_only(d,a,b):
    le,y=fold_labels(d,a);p,A,B=partition(d,a,b);return dict(A=A,B=B,y=y,le=le,p=p)
def baselines(d,i,tr,te):
    def work():
        fs=inner_plan(d,i,tr); score=[]
        for j,(a,b) in enumerate(fs):
            def innerwork():
                P=prep_only(d,a,b);out=[]
                for m in BASE_METHODS:
                    cache={}
                    for h,(v,lam) in enumerate(base_grid(m)):
                        if v not in cache:cache[v]=get_base(P,m,v)
                        U,V=cache[v];out.append(evaluate(P,d,b,'SVM',m,hybrid(P['A'],U,lam),hybrid(P['B'],V,lam),candidate=h,size=v,lam=lam))
                return out
            rows=fold_task('baseline_inner',d,i,a,b,innerwork,extra=f'_inner_{j}');score.extend(dict(inner_fold=j,**r) for r in rows)
        avg=pd.DataFrame(score).groupby(['arm','candidate']).macro_f1.mean();P=prep_only(d,tr,te);out=[]
        for m in BASE_METHODS:
            h=max(range(4),key=lambda a:float(avg[m,a]));v,lam=base_grid(m)[h];U,V=get_base(P,m,v)
            out.append(evaluate(P,d,te,'SVM',m,hybrid(P['A'],U,lam),hybrid(P['B'],V,lam),candidate=h,size=v,lam=lam,inner_mean=float(avg[m,h])))
        return out
    return fold_task('baselines',d,i,tr,te,work)

# Case study: selection rule fixed before looking at any predictions. No query label in construction.
def case_study(d):
    i=0;tr,te=d['plan'][i]; q=int(te[np.argmin(d['ids'][te])]); qpos=int(np.flatnonzero(te==q)[0])
    def work():
        c=[r for r in controls(d,i,tr,te) if r['classifier']=='SVM']; picked={r['arm']:r['chosen'] for r in c}; spec=bank_specs(); keys=[picked['H_local'],picked['H_distance']]
        P=build_partition(d,tr,te,{k:spec[k] for k in keys},SEED+2000+i); pred={}
        for arm in ('X','H_distance','H_local'):
            key=picked[arm]
            X,T=(P['A'],P['B']) if arm=='X' else (hybrid(P['A'],P['ztr'][key],spec[key][0]['lam']),hybrid(P['B'],P['zq'][key],spec[key][0]['lam']))
            model=classifier('SVM',len(P['le'].classes_),P['A'])
            with threadpool_limits(limits=JOBS):model.fit(X,P['y']); p=model.predict(T[qpos:qpos+1])
            pred[arm]=str(P['le'].inverse_transform(p)[0])
        key=picked['H_local'];cfg=spec[key][0]; A=P['A']; B=P['B'][qpos:qpos+1];model=CoverGamma().fit(A); G,Q=model.transform(A),model.transform(B); idx,D=nearest(A,B,cfg['k']); M=cover_local(Q,G,idx,cfg['beta']);kernel=np.exp(-D/(2*np.maximum(D[:,-1:],1e-12))); raw=kernel*M; fallback=bool(raw.sum()<=1e-30);w=kernel if fallback else raw
        counts=np.bincount(P['y'],minlength=len(P['le'].classes_)); lab=P['y'][idx]; u=np.array([np.sum(w*(lab==j))/max(counts[j],1.)**cfg['rho'] for j in range(len(counts))]); z=normalized_support(w,lab,counts,cfg['rho'])[0]; zd=normalized_support(kernel,lab,counts,cfg['rho'])[0]; assert np.allclose(z,P['zq'][key][qpos],atol=1e-6)
        neighbors=[dict(rank=j+1,reference_row_id=int(d['ids'][tr[r]]),label=str(P['le'].classes_[lab[0,j]]),squared_distance=float(D[0,j]),relation=float(M[0,j]),w_D=float(kernel[0,j]),w_F_raw=float(raw[0,j]),w_F=float(w[0,j]),corrected_contribution=float(w[0,j]/max(counts[lab[0,j]],1.)**cfg['rho'])) for j,r in enumerate(idx[0])]
        return dict(query_row_id=int(d['ids'][q]),fold=0,query_label=str(d['y'][q]),predictions=pred,chosen=picked,config=cfg,active_prototypes=np.flatnonzero(Q[0]>=cfg['beta']).tolist(),query_memberships=Q[0].tolist(),prototype_bandwidth=model.s,kth_squared_bandwidth=float(max(D[0,-1],1e-12)),fallback=fallback,neighbors=neighbors,classes=[dict(label=str(c),reference_count=int(counts[j]),uncorrected_weight=float(w[lab==j].sum()),corrected_support=float(u[j]),Z=float(z[j]),Z_distance_matched=float(zd[j]),Z_distance_tuned=float(P['zq'][picked['H_distance']][qpos,j])) for j,c in enumerate(P['le'].classes_)])
    return fold_task('case',d,i,tr,te,work)


# Notebook cell 6
# CELL06 | Staged cost measurements, fixed B, no nested search; process-wide sampled RSS
class StageProfiler:
    def __init__(self):self.rows=[];self.proc=psutil.Process()
    @contextmanager
    def stage(self,name,part):
        before=self.proc.memory_info().rss;peak=[before]; stop=threading.Event()
        def poll():
            while not stop.wait(.02):peak[0]=max(peak[0],self.proc.memory_info().rss)
        worker=threading.Thread(target=poll,daemon=True);worker.start();t=time.perf_counter()
        try:yield
        finally:
            elapsed=time.perf_counter()-t;end=self.proc.memory_info().rss;stop.set();worker.join();peak[0]=max(peak[0],end);self.rows.append(dict(stage=name,partition=part,seconds=elapsed,rss_start_mib=before/2**20,rss_end_mib=end/2**20,peak_rss_mib=peak[0]/2**20,peak_above_start_mib=(peak[0]-before)/2**20))

def prof_bank(A,B,y,K,kind,prof,part):
    cfg=FIXED
    if kind=='local':
        with prof.stage('prototype_fit_and_bandwidth',part):m=CoverGamma().fit(A)
        with prof.stage('Gamma',part):G,Q=m.transform(A),m.transform(B)
    with prof.stage('exact_neighbor_search',part):idx,D=nearest(A,B,cfg['k'])
    if kind=='local':
        with prof.stage('N_beta',part):cover=cover_local(Q,G,idx,cfg['beta'])
    with prof.stage('Z_aggregation',part):
        kernel=np.exp(-D/(2*np.maximum(D[:,-1:],1e-12)));w=kernel.copy()
        if kind=='local':w*=cover;zero=w.sum(1)<=1e-30;w[zero]=kernel[zero]
        z=normalized_support(w,y[idx],np.bincount(y,minlength=K),cfg['rho'])
    return z

def profile_one(d,tr,te,kind,rep):
    prof=StageProfiler(); start=time.perf_counter(); le,y=fold_labels(d,tr); K=len(le.classes_)
    with prof.stage('preprocessing','full'):p,A,B=partition(d,tr,te)
    ztr=np.empty((len(tr),K),np.float32);seen=np.zeros(len(tr),int)
    for j,(r,q) in enumerate(label_independent_cf(d,tr,SEED+2000)):
        part=f'cf{j}'
        with prof.stage('preprocessing',part):_,a,b=partition(d,tr[r],tr[q])
        ztr[q]=prof_bank(a,b,y[r],K,kind,prof,part);seen[q]+=1;del a,b
    assert np.all(seen==1)
    zq=prof_bank(A,B,y,K,kind,prof,'full')
    with prof.stage('hybrid','full'):X,T=hybrid(A,ztr,FIXED['lam']),hybrid(B,zq,FIXED['lam'])
    m=classifier('SVM',K,A)
    with prof.stage('classifier_fit','full'):
        with threadpool_limits(limits=JOBS):m.fit(X,y)
    with prof.stage('predict_and_evaluate','full'):
        with threadpool_limits(limits=JOBS):pred=m.predict(T)
        t=le.transform(d['y'][te]); F=float(f1_score(t,pred,labels=np.arange(K),average='macro',zero_division=0))
    return dict(dataset=d['name'],n=len(d['y']),repeat=rep,kind=kind,session=SESSION,cpu=ENV['cpu_model'],sample_hash=d['hash'],split_hash=ids_hash(d,tr,te),wall_s=time.perf_counter()-start,peak_rss_mib=max(r['peak_rss_mib'] for r in prof.rows),macro_f1=F,stages=prof.rows)

def profiling(name,raw):
    # Profile only Adult / MNIST. One fixed 80/20 split per size, repetitions are timing repeats, not data replicates.
    from sklearn.model_selection import StratifiedShuffleSplit
    for size in SCALE_SIZES:
        d=sample_data(name,raw,42,cap=size,profile=True);tr,te=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(d['X'],d['y']))
        assert set(d['y'][tr])==set(d['y'][te])==set(d['y'])
        for rep in range(PROFILE_REPS):
            # Alternate order to reduce systematic cache/order effects. Skip complete paired repetitions.
            for kind in (('local','distance') if rep%2==0 else ('distance','local')):
                p=RUN/'checkpoints'/'profile'/name/f'{size}_{rep}_{kind}.json';identity=dict(sample_hash=d['hash'],split=ids_hash(d,tr,te),rep=rep,kind=kind)
                if p.exists():assert json.loads(p.read_text())['identity']==identity;continue
                gc.collect();v=profile_one(d,tr,te,kind,rep);write_json(p,dict(identity=identity,result=v));print('[SAVED]',p.name,flush=True)
    # No peak allocator claim: RSS includes raw data, cached arrays, runtime and sampler; short peaks may be missed.


# Notebook cell 7
# CELL07 | Independent modules; interruption-safe at completed fold / profiling run granularity
# Each dataset downloaded once per invocation. Avoid retaining raw MNIST with any other benchmark.
assert set(RUN_MODULES)<=set(('repeat','sensitivity','baselines','profile','case'))

def expected_tasks(name,raw):
    capped=len(raw[1])>MAIN_CAP
    if SMOKE:capped=True
    for seed in SAMPLE_SEEDS:
        if seed!=42 and not capped:continue
        if seed==42 or ('repeat' in RUN_MODULES or 'sensitivity' in RUN_MODULES):yield seed,capped

def run_all():
    names=([NAMES[0]] if SMOKE else NAMES)
    for name in names:
        if not SMOKE:
            needed=('sensitivity' in RUN_MODULES or 'baselines' in RUN_MODULES or ('repeat' in RUN_MODULES and SPECS[name]['n']>MAIN_CAP) or ('profile' in RUN_MODULES and name in ('adult','mnist_784')) or ('case' in RUN_MODULES and name in ('page-blocks','mnist_784')))
            if not needed:continue
        raw=load_raw(name);print('[DATA]',name,len(raw[1]),flush=True)
        for seed,capped in expected_tasks(name,raw):
            d=sample_data(name,raw,seed);print('[SAMPLE]',name,seed,len(d['y']),flush=True)
            for i,(tr,te) in enumerate(d['plan']):
                print('[FOLD]',i+1,len(d['plan']),flush=True)
                if ('repeat' in RUN_MODULES and capped) or ('baselines' in RUN_MODULES and seed==42):controls(d,i,tr,te)
                if 'sensitivity' in RUN_MODULES:sensitivity(d,i,tr,te)
                if 'baselines' in RUN_MODULES and seed==42:baselines(d,i,tr,te)
            if 'case' in RUN_MODULES and seed==42 and (SMOKE or name in ('page-blocks','mnist_784')):case_study(d)
            del d;gc.collect()
        if 'profile' in RUN_MODULES and (SMOKE or name in ('adult','mnist_784')):profiling(name,raw)
        del raw;gc.collect()
        if 'export_results' in globals():
            export_results()
            # Save a rolling ZIP after each dataset, also available for manual download mid-run.
            backup(download=False,rolling=True)
    print('Requested modules completed:',RUN_MODULES,flush=True)
# Definitions and export are loaded before calling run_all in CELL09.


# Notebook cell 8
# CELL08 | Export and audit completed checkpoints, including partial runs

def export_results():
    records={m:[] for m in ('controls','control_inner','sensitivity','baselines','baseline_inner')};profiles=[];stages=[];cases=[];neighbors=[];supports=[]
    for p in sorted((RUN/'checkpoints').rglob('*.json')):
        if p.name.endswith('.tmp'):continue
        v=json.loads(p.read_text());r=v['result'];ident=v['identity'];module=p.relative_to(RUN/'checkpoints').parts[0]
        if module in records:
            i=int(p.stem.split('_')[1]);j=int(p.stem.split('_')[-1]) if module.endswith('_inner') else None
            for a in r:records[module].append(dict(a,dataset=ident['dataset'],sample_seed=ident['sample_seed'],fold=i,inner_fold=j,sample_hash=ident['sample_hash'],split_hash=ident['split']))
        elif module=='profile':
            a={k:x for k,x in r.items() if k!='stages'};profiles.append(a);stages.extend(dict(a,**s) for s in r['stages'])
        elif module=='case':
            a=dict(dataset=ident['dataset'],sample_hash=ident['sample_hash'],**{k:x for k,x in r.items() if k not in ('neighbors','classes')});cases.append(a);neighbors.extend(dict(dataset=ident['dataset'],query_row_id=r['query_row_id'],**b) for b in r['neighbors']);supports.extend(dict(dataset=ident['dataset'],query_row_id=r['query_row_id'],**b) for b in r['classes'])
    for name,rows in records.items():
        if not rows:continue
        df=pd.DataFrame(rows); keys=['dataset','sample_seed','fold','classifier','arm'];keys+=['inner_fold'] if name.endswith('_inner') else [];keys+=['candidate'] if name=='baseline_inner' else [];keys+=['value'] if name=='sensitivity' else []
        assert not df.duplicated(keys).any(),(name,keys)
        write_csv(RUN/f'{name}.csv',df)
        if not name.endswith('_inner'):
            by=['dataset','sample_seed','classifier','arm']+(['value'] if name=='sensitivity' else []);summary=df.groupby(by,dropna=False)[METRICS].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];write_csv(RUN/f'{name}_dataset_summary.csv',summary.reset_index())
    if profiles:
        write_csv(RUN/'profile_runs.csv',pd.DataFrame(profiles));write_csv(RUN/'profile_stages.csv',pd.DataFrame(stages))
        # Never pool elapsed time across distinct hardware/session; retain all raw records.
        a=pd.DataFrame(stages);s=a.groupby(['dataset','n','kind','session','repeat','stage']).agg(seconds=('seconds','sum'),peak_rss_mib=('peak_rss_mib','max')).reset_index();write_csv(RUN/'profile_stage_totals.csv',s)
        b=pd.DataFrame(profiles).groupby(['dataset','n','kind','session']).agg(n_runs=('wall_s','size'),wall_median_s=('wall_s','median'),wall_min_s=('wall_s','min'),wall_max_s=('wall_s','max'),rss_median_mib=('peak_rss_mib','median')).reset_index();write_csv(RUN/'profile_summary_by_session.csv',b)
    if cases:write_json(RUN/'case_queries.json',cases);write_csv(RUN/'case_neighbors.csv',pd.DataFrame(neighbors));write_csv(RUN/'case_class_support.csv',pd.DataFrame(supports))
    summary={m:len(r) for m,r in records.items()};summary.update(profile_runs=len(profiles),cases=len(cases),smoke=SMOKE,scope=SCOPE,archived_reuse_eligible=ARCHIVE_MATCH)
    write_json(RUN/'progress.json',summary);print('Exported',summary,flush=True)
    return summary

def backup(download=False,rolling=False):
    export_results(); manifest={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RUN.rglob('*')) if p.is_file() and p.name!='sha256_manifest.json' and not p.name.endswith('.tmp')};write_json(RUN/'sha256_manifest.json',manifest)
    path=ROOT/(RUN.name+('_latest' if rolling else '_'+time.strftime('%Y%m%d_%H%M%S'))+'.zip')
    tmp=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for rel in sorted(list(manifest)+['sha256_manifest.json']): z.write(RUN/rel,arcname=RUN.name+'/'+rel)
    os.replace(tmp,path); print(path)
    if download:
        from google.colab import files
        files.download(path)
    return path



# Notebook cell 9
# CELL09 | Lightweight independent checks before the full run (no downloads)
# Test new component profiler against the frozen numerical bank, not a benchmark.
def phase2_unit_checks():
    rng=np.random.default_rng(803); A=rng.random((37,7),dtype=np.float32);B=rng.random((9,7),dtype=np.float32);y=np.arange(len(A))%3
    out,_=query_bank(A,B,y,3,{'L_b':(FIXED,'local'),'D_b':(FIXED,'distance')})
    prof=StageProfiler()
    for kind,key in [('local','L_b'),('distance','D_b')]:
        z=prof_bank(A,B,y,3,kind,prof,'test');np.testing.assert_allclose(z,out[key],atol=1e-7,rtol=1e-7);np.testing.assert_allclose(z.sum(1),1,atol=1e-7)
    for method in BASE_METHODS:
        U,V=graph_embedding(A,B,15) if method=='GraphFeatures' else base_embedding(A,B,method,8 if method!='AnchorSpectral' else 16)
        assert len(U)==len(A) and len(V)==len(B) and U.shape[1]==V.shape[1] and np.isfinite(U).all() and np.isfinite(V).all()
    Z=out['L_b'];np.testing.assert_array_equal(hybrid(B,Z,0.)[:,:B.shape[1]],B)
    print('[PASS] profiled local/distance weights match original bank; baseline shapes; simplex; lambda=0 coordinates')
    write_json(RUN/'phase2_unit_checks.json',dict(passed=True,checks=['profile_local_equivalence','profile_distance_equivalence','simplex','baseline_shapes','lambda_zero_coordinates']))
phase2_unit_checks()


# Notebook cell 10
# CELL10 | Execute. On an interrupted run, run backup() or backup(download=True) independently.
run_all(); summary=export_results(); write_json(RUN/'last_requested_run.json',dict(completed_requested_modules=list(RUN_MODULES),smoke=SMOKE,summary=summary)); backup(download=False)
# Optional: backup(download=True)  # execute this line in a separate cell to save ZIP to your computer.
