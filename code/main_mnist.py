# Generated from archived source cells. See docs/source_provenance.json.
# Notebook cell 0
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
OUTER_MODE=os.environ.get('FBCRM_OUTER_MODE','iid')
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
ROOT=Path(os.environ.get('FBCRM_OUT','/content/FBCRM_LCB_MNIST_local' if Path('/content').is_dir() else 'FBCRM_LCB_MNIST_local'))
RUN=ROOT/(('smoke_' if SMOKE else '')+os.environ.get('FBCRM_RUN_ID','lcb_mnist_v1_'+OUTER_MODE))
RUN.mkdir(parents=True,exist_ok=True)
for p in ('checkpoints','figures','sessions'): (RUN/p).mkdir(exist_ok=True)
SESSION=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())
CONFIG={k:globals()[k] for k in ('SMOKE','SEED','JOBS','MAIN_CAP','OUTER_FOLDS','INNER_FOLDS','CF_FOLDS','ANCHORS','BLOCK','SHRINK','MODELS','OUTER_MODE','STRICT_HISTORICAL_MATCH','GLOBAL_CONTROL','RUN_SCALABILITY','SCALE_SIZES','NOISE_LEVELS','ROBUST_MODELS','GRID')}
CONFIG.update(release_fingerprint='4f17f15d3b02eb6dd4b665fec4662b06189918c659fa80cb0daf5f7bdee7c98a',schema='lcb-v2-mnist-only',dataset_scope='MNIST only; merge with Original11 and Union20 after compatibility checks',primary_metric='macro_f1',primary_group='MNIST_only (descriptive; pooled primary Original12 after merge)',primary_arm='H_local vs X',selection='inner mean macro-F1; deterministic grid order ties; gate separately',classifier='SVM RBF C=1 fixed gamma from X per training partition; kNN k=5; RF/XGB 100 trees (smoke 5)',crossfit='label-independent KFold or GroupKFold; preprocess/anchors fitted on refs only',sampling='same constrained stratified quota as original',status='exploratory post-benchmark model development')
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


# Notebook cell 1
# CELL02 | MNIST only; identity from the completed MNIST archive
UNION=['mnist_784']
SPECS={'mnist_784': {'n': 70000, 'd': 784, 'classes': 10, 'openml_id': '554', 'openml_version': '1', 'source_md5': '0298d579eb1b86163de7723944c7e495', 'categorical_columns': [], 'numerical_columns': ['pixel1', 'pixel2', 'pixel3', 'pixel4', 'pixel5', 'pixel6', 'pixel7', 'pixel8', 'pixel9', 'pixel10', 'pixel11', 'pixel12', 'pixel13', 'pixel14', 'pixel15', 'pixel16', 'pixel17', 'pixel18', 'pixel19', 'pixel20', 'pixel21', 'pixel22', 'pixel23', 'pixel24', 'pixel25', 'pixel26', 'pixel27', 'pixel28', 'pixel29', 'pixel30', 'pixel31', 'pixel32', 'pixel33', 'pixel34', 'pixel35', 'pixel36', 'pixel37', 'pixel38', 'pixel39', 'pixel40', 'pixel41', 'pixel42', 'pixel43', 'pixel44', 'pixel45', 'pixel46', 'pixel47', 'pixel48', 'pixel49', 'pixel50', 'pixel51', 'pixel52', 'pixel53', 'pixel54', 'pixel55', 'pixel56', 'pixel57', 'pixel58', 'pixel59', 'pixel60', 'pixel61', 'pixel62', 'pixel63', 'pixel64', 'pixel65', 'pixel66', 'pixel67', 'pixel68', 'pixel69', 'pixel70', 'pixel71', 'pixel72', 'pixel73', 'pixel74', 'pixel75', 'pixel76', 'pixel77', 'pixel78', 'pixel79', 'pixel80', 'pixel81', 'pixel82', 'pixel83', 'pixel84', 'pixel85', 'pixel86', 'pixel87', 'pixel88', 'pixel89', 'pixel90', 'pixel91', 'pixel92', 'pixel93', 'pixel94', 'pixel95', 'pixel96', 'pixel97', 'pixel98', 'pixel99', 'pixel100', 'pixel101', 'pixel102', 'pixel103', 'pixel104', 'pixel105', 'pixel106', 'pixel107', 'pixel108', 'pixel109', 'pixel110', 'pixel111', 'pixel112', 'pixel113', 'pixel114', 'pixel115', 'pixel116', 'pixel117', 'pixel118', 'pixel119', 'pixel120', 'pixel121', 'pixel122', 'pixel123', 'pixel124', 'pixel125', 'pixel126', 'pixel127', 'pixel128', 'pixel129', 'pixel130', 'pixel131', 'pixel132', 'pixel133', 'pixel134', 'pixel135', 'pixel136', 'pixel137', 'pixel138', 'pixel139', 'pixel140', 'pixel141', 'pixel142', 'pixel143', 'pixel144', 'pixel145', 'pixel146', 'pixel147', 'pixel148', 'pixel149', 'pixel150', 'pixel151', 'pixel152', 'pixel153', 'pixel154', 'pixel155', 'pixel156', 'pixel157', 'pixel158', 'pixel159', 'pixel160', 'pixel161', 'pixel162', 'pixel163', 'pixel164', 'pixel165', 'pixel166', 'pixel167', 'pixel168', 'pixel169', 'pixel170', 'pixel171', 'pixel172', 'pixel173', 'pixel174', 'pixel175', 'pixel176', 'pixel177', 'pixel178', 'pixel179', 'pixel180', 'pixel181', 'pixel182', 'pixel183', 'pixel184', 'pixel185', 'pixel186', 'pixel187', 'pixel188', 'pixel189', 'pixel190', 'pixel191', 'pixel192', 'pixel193', 'pixel194', 'pixel195', 'pixel196', 'pixel197', 'pixel198', 'pixel199', 'pixel200', 'pixel201', 'pixel202', 'pixel203', 'pixel204', 'pixel205', 'pixel206', 'pixel207', 'pixel208', 'pixel209', 'pixel210', 'pixel211', 'pixel212', 'pixel213', 'pixel214', 'pixel215', 'pixel216', 'pixel217', 'pixel218', 'pixel219', 'pixel220', 'pixel221', 'pixel222', 'pixel223', 'pixel224', 'pixel225', 'pixel226', 'pixel227', 'pixel228', 'pixel229', 'pixel230', 'pixel231', 'pixel232', 'pixel233', 'pixel234', 'pixel235', 'pixel236', 'pixel237', 'pixel238', 'pixel239', 'pixel240', 'pixel241', 'pixel242', 'pixel243', 'pixel244', 'pixel245', 'pixel246', 'pixel247', 'pixel248', 'pixel249', 'pixel250', 'pixel251', 'pixel252', 'pixel253', 'pixel254', 'pixel255', 'pixel256', 'pixel257', 'pixel258', 'pixel259', 'pixel260', 'pixel261', 'pixel262', 'pixel263', 'pixel264', 'pixel265', 'pixel266', 'pixel267', 'pixel268', 'pixel269', 'pixel270', 'pixel271', 'pixel272', 'pixel273', 'pixel274', 'pixel275', 'pixel276', 'pixel277', 'pixel278', 'pixel279', 'pixel280', 'pixel281', 'pixel282', 'pixel283', 'pixel284', 'pixel285', 'pixel286', 'pixel287', 'pixel288', 'pixel289', 'pixel290', 'pixel291', 'pixel292', 'pixel293', 'pixel294', 'pixel295', 'pixel296', 'pixel297', 'pixel298', 'pixel299', 'pixel300', 'pixel301', 'pixel302', 'pixel303', 'pixel304', 'pixel305', 'pixel306', 'pixel307', 'pixel308', 'pixel309', 'pixel310', 'pixel311', 'pixel312', 'pixel313', 'pixel314', 'pixel315', 'pixel316', 'pixel317', 'pixel318', 'pixel319', 'pixel320', 'pixel321', 'pixel322', 'pixel323', 'pixel324', 'pixel325', 'pixel326', 'pixel327', 'pixel328', 'pixel329', 'pixel330', 'pixel331', 'pixel332', 'pixel333', 'pixel334', 'pixel335', 'pixel336', 'pixel337', 'pixel338', 'pixel339', 'pixel340', 'pixel341', 'pixel342', 'pixel343', 'pixel344', 'pixel345', 'pixel346', 'pixel347', 'pixel348', 'pixel349', 'pixel350', 'pixel351', 'pixel352', 'pixel353', 'pixel354', 'pixel355', 'pixel356', 'pixel357', 'pixel358', 'pixel359', 'pixel360', 'pixel361', 'pixel362', 'pixel363', 'pixel364', 'pixel365', 'pixel366', 'pixel367', 'pixel368', 'pixel369', 'pixel370', 'pixel371', 'pixel372', 'pixel373', 'pixel374', 'pixel375', 'pixel376', 'pixel377', 'pixel378', 'pixel379', 'pixel380', 'pixel381', 'pixel382', 'pixel383', 'pixel384', 'pixel385', 'pixel386', 'pixel387', 'pixel388', 'pixel389', 'pixel390', 'pixel391', 'pixel392', 'pixel393', 'pixel394', 'pixel395', 'pixel396', 'pixel397', 'pixel398', 'pixel399', 'pixel400', 'pixel401', 'pixel402', 'pixel403', 'pixel404', 'pixel405', 'pixel406', 'pixel407', 'pixel408', 'pixel409', 'pixel410', 'pixel411', 'pixel412', 'pixel413', 'pixel414', 'pixel415', 'pixel416', 'pixel417', 'pixel418', 'pixel419', 'pixel420', 'pixel421', 'pixel422', 'pixel423', 'pixel424', 'pixel425', 'pixel426', 'pixel427', 'pixel428', 'pixel429', 'pixel430', 'pixel431', 'pixel432', 'pixel433', 'pixel434', 'pixel435', 'pixel436', 'pixel437', 'pixel438', 'pixel439', 'pixel440', 'pixel441', 'pixel442', 'pixel443', 'pixel444', 'pixel445', 'pixel446', 'pixel447', 'pixel448', 'pixel449', 'pixel450', 'pixel451', 'pixel452', 'pixel453', 'pixel454', 'pixel455', 'pixel456', 'pixel457', 'pixel458', 'pixel459', 'pixel460', 'pixel461', 'pixel462', 'pixel463', 'pixel464', 'pixel465', 'pixel466', 'pixel467', 'pixel468', 'pixel469', 'pixel470', 'pixel471', 'pixel472', 'pixel473', 'pixel474', 'pixel475', 'pixel476', 'pixel477', 'pixel478', 'pixel479', 'pixel480', 'pixel481', 'pixel482', 'pixel483', 'pixel484', 'pixel485', 'pixel486', 'pixel487', 'pixel488', 'pixel489', 'pixel490', 'pixel491', 'pixel492', 'pixel493', 'pixel494', 'pixel495', 'pixel496', 'pixel497', 'pixel498', 'pixel499', 'pixel500', 'pixel501', 'pixel502', 'pixel503', 'pixel504', 'pixel505', 'pixel506', 'pixel507', 'pixel508', 'pixel509', 'pixel510', 'pixel511', 'pixel512', 'pixel513', 'pixel514', 'pixel515', 'pixel516', 'pixel517', 'pixel518', 'pixel519', 'pixel520', 'pixel521', 'pixel522', 'pixel523', 'pixel524', 'pixel525', 'pixel526', 'pixel527', 'pixel528', 'pixel529', 'pixel530', 'pixel531', 'pixel532', 'pixel533', 'pixel534', 'pixel535', 'pixel536', 'pixel537', 'pixel538', 'pixel539', 'pixel540', 'pixel541', 'pixel542', 'pixel543', 'pixel544', 'pixel545', 'pixel546', 'pixel547', 'pixel548', 'pixel549', 'pixel550', 'pixel551', 'pixel552', 'pixel553', 'pixel554', 'pixel555', 'pixel556', 'pixel557', 'pixel558', 'pixel559', 'pixel560', 'pixel561', 'pixel562', 'pixel563', 'pixel564', 'pixel565', 'pixel566', 'pixel567', 'pixel568', 'pixel569', 'pixel570', 'pixel571', 'pixel572', 'pixel573', 'pixel574', 'pixel575', 'pixel576', 'pixel577', 'pixel578', 'pixel579', 'pixel580', 'pixel581', 'pixel582', 'pixel583', 'pixel584', 'pixel585', 'pixel586', 'pixel587', 'pixel588', 'pixel589', 'pixel590', 'pixel591', 'pixel592', 'pixel593', 'pixel594', 'pixel595', 'pixel596', 'pixel597', 'pixel598', 'pixel599', 'pixel600', 'pixel601', 'pixel602', 'pixel603', 'pixel604', 'pixel605', 'pixel606', 'pixel607', 'pixel608', 'pixel609', 'pixel610', 'pixel611', 'pixel612', 'pixel613', 'pixel614', 'pixel615', 'pixel616', 'pixel617', 'pixel618', 'pixel619', 'pixel620', 'pixel621', 'pixel622', 'pixel623', 'pixel624', 'pixel625', 'pixel626', 'pixel627', 'pixel628', 'pixel629', 'pixel630', 'pixel631', 'pixel632', 'pixel633', 'pixel634', 'pixel635', 'pixel636', 'pixel637', 'pixel638', 'pixel639', 'pixel640', 'pixel641', 'pixel642', 'pixel643', 'pixel644', 'pixel645', 'pixel646', 'pixel647', 'pixel648', 'pixel649', 'pixel650', 'pixel651', 'pixel652', 'pixel653', 'pixel654', 'pixel655', 'pixel656', 'pixel657', 'pixel658', 'pixel659', 'pixel660', 'pixel661', 'pixel662', 'pixel663', 'pixel664', 'pixel665', 'pixel666', 'pixel667', 'pixel668', 'pixel669', 'pixel670', 'pixel671', 'pixel672', 'pixel673', 'pixel674', 'pixel675', 'pixel676', 'pixel677', 'pixel678', 'pixel679', 'pixel680', 'pixel681', 'pixel682', 'pixel683', 'pixel684', 'pixel685', 'pixel686', 'pixel687', 'pixel688', 'pixel689', 'pixel690', 'pixel691', 'pixel692', 'pixel693', 'pixel694', 'pixel695', 'pixel696', 'pixel697', 'pixel698', 'pixel699', 'pixel700', 'pixel701', 'pixel702', 'pixel703', 'pixel704', 'pixel705', 'pixel706', 'pixel707', 'pixel708', 'pixel709', 'pixel710', 'pixel711', 'pixel712', 'pixel713', 'pixel714', 'pixel715', 'pixel716', 'pixel717', 'pixel718', 'pixel719', 'pixel720', 'pixel721', 'pixel722', 'pixel723', 'pixel724', 'pixel725', 'pixel726', 'pixel727', 'pixel728', 'pixel729', 'pixel730', 'pixel731', 'pixel732', 'pixel733', 'pixel734', 'pixel735', 'pixel736', 'pixel737', 'pixel738', 'pixel739', 'pixel740', 'pixel741', 'pixel742', 'pixel743', 'pixel744', 'pixel745', 'pixel746', 'pixel747', 'pixel748', 'pixel749', 'pixel750', 'pixel751', 'pixel752', 'pixel753', 'pixel754', 'pixel755', 'pixel756', 'pixel757', 'pixel758', 'pixel759', 'pixel760', 'pixel761', 'pixel762', 'pixel763', 'pixel764', 'pixel765', 'pixel766', 'pixel767', 'pixel768', 'pixel769', 'pixel770', 'pixel771', 'pixel772', 'pixel773', 'pixel774', 'pixel775', 'pixel776', 'pixel777', 'pixel778', 'pixel779', 'pixel780', 'pixel781', 'pixel782', 'pixel783', 'pixel784'], 'label_values': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'], 'source': {'provider': 'openml', 'identifier': 'mnist_784', 'requested_version': 1}}}
PRIOR={'mnist_784': {'n': 20000, 'folds': 5, 'assignment_sha256': 'e8ac4f14e12bd91372e08e64c56b13a3136c9ae1882a4deabaf846acf99e528c', 'sample_data_sha256': '4082b2084ace076d0b94229569a525df023f2f66b803656967bfb8cfa6cc1709'}}
GROUPS={'MNIST_only':UNION}
assert len(UNION)==1 and set(SPECS)==set(PRIOR)==set(UNION)
print('MNIST only; this dataset belongs to Original12 and Union21, not Selected12 or Extra9.')


# Notebook cell 2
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


# Notebook cell 3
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


# Notebook cell 4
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


# Notebook cell 5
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


# Notebook cell 6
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


# Notebook cell 7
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


# Notebook cell 8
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


# Notebook cell 9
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


# Notebook cell 10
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


# Notebook cell 11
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


# Notebook cell 12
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


# Notebook cell 13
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


# Notebook cell 14
# CELL15 | Outer evaluation, component ablations and noise test
# Outer test metrics never affect the grid, selection or classifier fitting.
def outer_arms(clf):
    a=['X','H_local','H_distance','H_gate','Z_local','H_fixed']
    if clf in ('SVM','kNN'):
        a+=['H_no_beta','H_no_balance','H_distance_matched']
        if GLOBAL_CONTROL: a+=['H_global_fixed']
    return a
def noise_bank(P,d,ref,q,specs,noise,seed):
    B=P['B'].copy(); num=P['p'].n_num
    if num: B[:,:num]=np.clip(B[:,:num]+np.random.default_rng(seed).normal(0,noise,(len(B),num)),0,1)
    z,_=query_bank(P['A'],B,P['y'],len(P['le'].classes_),specs)
    return B,z

def run_outer(name,i,tr,te):
    d=DATA[name]; root=folder(name,i); fp=root/'outer_complete.json'; split=ids_hash(d,tr,te)
    expected={(c,a) for c in MODELS for a in outer_arms(c)}
    if fp.exists():
        v=json.loads(fp.read_text()); assert v['split']==split
        assert {(r['classifier'],r['arm']) for r in v['rows']}==expected and len(v['rows'])==len(expected)
        assert {(r['classifier'],r['arm'],r['noise']) for r in v['noise_rows']}=={(c,a,n) for c in ROBUST_MODELS for a in ['X','H_local'] for n in NOISE_LEVELS}
        assert len(v['noise_rows'])==len(ROBUST_MODELS)*2*len(NOISE_LEVELS)
        assert all(r['n_train']==len(tr) and r['n_test']==len(te) and all(0<=r[m]<=1 for m in METRICS[:3]) for r in v['rows']+v['noise_rows'])
        print('[RESTORED]',name,i+1); return v
    print('[INNER]',name,i+1,flush=True); scores=inner_search(name,i); selected=choose(scores)
    write_json(root/'selection.json',selected)
    print('[OUTER]',name,i+1,selected,flush=True); P=build_partition(d,tr,te,bank_specs(True),SEED+2000+i,GLOBAL_CONTROL); rows=[]; noise_rows=[]
    cfg={c['id']:c for c in GRID}
    for clf in MODELS:
        info=selected[clf]; l=info['local']; dist=info['distance']; ident=l.split('_')[1]; lam=cfg[ident]['lam']
        pairs={'X':('X',0.),'H_local':(l,lam),'H_distance':(dist,cfg[dist.split('_')[1]]['lam']),'H_gate':(info['gate'],0. if info['gate']=='X' else lam),'Z_local':(l,None),'H_fixed':('L_'+GRID[0]['id'],GRID[0]['lam']),'H_no_beta':('NB_'+ident,lam),'H_no_balance':('NC_'+ident,lam),'H_distance_matched':('D_'+ident,lam),'H_global_fixed':('G_fixed',1.)}
        memo={}
        for arm in outer_arms(clf):
            key,w=pairs[arm]
            # Exact duplicate arm (gate/fixed/matched) uses the same predictions, not a new fit.
            signature=(key,w)
            if key.startswith('NC_') and cfg[ident]['rho']==0: signature=(l,w)
            if signature in memo:
                first,r=memo[signature]; rows.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,chosen=key,lam=w,reused_from=first,**r)); continue
            if key=='X': X,T=P['A'],P['B']
            elif w is None: X,T=P['ztr'][key],P['zq'][key]
            else: X,T=hybrid(P['A'],P['ztr'][key],w),hybrid(P['B'],P['zq'][key],w)
            r=evaluate_cached(root/'outer_tasks'/f'{clf}_{arm}.json',d,tr,te,clf,arm+'_'+key,P,X,T)
            memo[signature]=(arm,r); rows.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,chosen=key,lam=w,reused_from=None,**r)); del X,T
        print('  [SAVED]',clf,flush=True)
    # Zero noise reuses exact main predictions; higher noise uses frozen selected model settings.
    for noise in NOISE_LEVELS:
        if noise==0:
            for r in rows:
                if r['classifier'] in ROBUST_MODELS and r['arm'] in ('X','H_local'): noise_rows.append(dict(r,noise=noise))
            continue
        keys={selected[c]['local'] for c in ROBUST_MODELS}; spec={k:bank_specs()[k] for k in keys}
        B,z=noise_bank(P,d,tr,te,spec,noise,SEED+3000+i)
        for clf in ROBUST_MODELS:
            key=selected[clf]['local']; lam=cfg[key.split('_')[1]]['lam']
            for arm,X,T in [('X',P['A'],B),('H_local',hybrid(P['A'],P['ztr'][key],lam),hybrid(B,z[key],lam))]:
                r=evaluate_cached(root/'noise_tasks'/f'{clf}_{arm}_{noise}.json',d,tr,te,clf,arm+'_'+str(noise)+'_'+(key if arm=='H_local' else 'X'),P,X,T)
                noise_rows.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,noise=noise,chosen=key if arm=='H_local' else 'X',lam=lam if arm=='H_local' else 0.,**r))
        del B,z
    v=dict(split=split,rows=rows,noise_rows=noise_rows,inner=scores,selection=selected,diagnostics=P['diag']); write_json(fp,v); del P; gc.collect(); return v
print('Outer arms:',{c:outer_arms(c) for c in MODELS})


# Notebook cell 15
# CELL16 | Run MNIST only (offline Digits in smoke mode), with fold/method resume
# Can rerun this cell after interruption. For full VM loss restore the ZIP first.
mainrows=[]; allinner=[]; noiserows=[]; choices=[]; diagnostics=[]
for name,fs in PLAN.items():
    for i,(tr,te) in enumerate(fs):
        v=run_outer(name,i,tr,te); mainrows.extend(v['rows']); allinner.extend(v['inner']); noiserows.extend(v['noise_rows'])
        choices.extend(dict(dataset=name,fold=i,classifier=c,**s) for c,s in v['selection'].items())
        diagnostics.extend(dict(dataset=name,fold=i,arm=a,**s) for a,s in v['diagnostics'].items())
    # Interim export after every dataset, but not a completed benchmark.
    write_csv(RUN/'main_partial.csv',pd.DataFrame(mainrows)); print('[DATASET COMPLETE]',name,flush=True)
MAIN=pd.DataFrame(mainrows); INNER_RESULTS=pd.DataFrame(allinner); NOISE=pd.DataFrame(noiserows); CHOICES=pd.DataFrame(choices); DIAG=pd.DataFrame(diagnostics)
for df,keys in [(MAIN,['dataset','fold','classifier','arm']),(INNER_RESULTS,['dataset','outer_fold','inner_fold','classifier','arm']),(NOISE,['dataset','fold','classifier','arm','noise'])]:
    assert not df.duplicated(keys).any() and df[METRICS[:3]].apply(lambda x:x.between(0,1).all()).all()
assert len(MAIN)==sum(map(len,PLAN.values()))*sum(len(outer_arms(c)) for c in MODELS)
for fn,df in [('main.csv',MAIN),('inner_scores.csv',INNER_RESULTS),('noise.csv',NOISE),('selections.csv',CHOICES),('relation_diagnostics.csv',DIAG)]: write_csv(RUN/fn,df)
# Verify that adaptive gate outputs equal the already-evaluated arm selected by inner CV.
for _,r in MAIN[MAIN.arm=='H_gate'].iterrows():
    a='X' if r.chosen=='X' else 'H_local'; v=MAIN[(MAIN.dataset==r.dataset)&(MAIN.fold==r.fold)&(MAIN.classifier==r.classifier)&(MAIN.arm==a)].iloc[0]
    assert all(abs(float(r[m])-float(v[m]))<=1e-12 for m in METRICS[:3])
print('Completed outer records:',len(MAIN))


# Notebook cell 16
# CELL17 | Dataset-level summaries; never count overlapping groups as independent samples
DMEAN=MAIN.groupby(['dataset','classifier','arm'])[METRICS].mean().reset_index()
DSD=MAIN.groupby(['dataset','classifier','arm'])[METRICS].std(ddof=1).reset_index()
write_csv(RUN/'dataset_means.csv',DMEAN); write_csv(RUN/'dataset_sd.csv',DSD)
summary=[]; deltas=[]
for group,names in GROUPS.items():
    for clf in MODELS:
        s=DMEAN[(DMEAN.dataset.isin(names))&(DMEAN.classifier==clf)]
        for metric in METRICS:
            tab=s.pivot(index='dataset',columns='arm',values=metric)
            for arm in tab.columns:
                pair=tab[['X',arm]].dropna() if arm!='X' else tab[['X']].dropna()
                if len(pair)==0: continue
                delta=pair[arm]-pair['X'] if arm!='X' else pair['X']*0
                summary.append(dict(group=group,classifier=clf,arm=arm,metric=metric,n=len(delta),mean=float(pair[arm].mean()),baseline=float(pair['X'].mean()),delta=float(delta.mean()),wins=int((delta>1e-12).sum()),ties=int((delta.abs()<=1e-12).sum()),losses=int((delta< -1e-12).sum())))
                deltas.extend(dict(group=group,dataset=n,classifier=clf,arm=arm,metric=metric,delta=float(v)) for n,v in delta.items())
SUMMARY=pd.DataFrame(summary); DELTAS=pd.DataFrame(deltas); write_csv(RUN/'group_summary.csv',SUMMARY); write_csv(RUN/'paired_deltas.csv',DELTAS)
display(SUMMARY.query("metric=='macro_f1' and arm in ['H_local','H_distance','H_gate']").round(5))


# Notebook cell 17
# CELL18 | Diagnostic analysis: local support, noise, gate and ablation
SEL=CHOICES.assign(gated_to_X=CHOICES.gate.eq('X')).groupby(['dataset','classifier']).gated_to_X.mean().reset_index()
write_csv(RUN/'gate_frequency.csv',SEL)
NOISE_MEAN=NOISE.groupby(['dataset','classifier','arm','noise'])[METRICS[:3]].mean().reset_index(); nr=[]
for group,names in GROUPS.items():
    x=NOISE_MEAN[NOISE_MEAN.dataset.isin(names)].groupby(['classifier','arm','noise'])[METRICS[:3]].mean().reset_index(); x['group']=group; nr.append(x)
write_csv(RUN/'noise_group_summary.csv',pd.concat(nr,ignore_index=True))
# Compare chosen H to the matched no-beta/no-balance/distance-only controls, not optimized on test.
abl=[]
for group,names in GROUPS.items():
    for clf in ('SVM','kNN'):
        for metric in METRICS[:3]:
            t=DMEAN[(DMEAN.dataset.isin(names))&(DMEAN.classifier==clf)].pivot(index='dataset',columns='arm',values=metric)
            for a in ['H_no_beta','H_no_balance','H_distance_matched','H_global_fixed','H_distance']:
                if a in t: abl.append(dict(group=group,classifier=clf,metric=metric,control=a,mean_delta=float((t.H_local-t[a]).mean()),n=len(t)))
write_csv(RUN/'ablation_deltas.csv',pd.DataFrame(abl)); display(pd.DataFrame(abl).query("metric=='macro_f1'").round(5))
# These are descriptive diagnostics: no repeated seed claim, no robustness superiority claim.
# Global fixed control differs in k/kernel/rho/shrink and beta/lambda selection; not a one-factor ablation.


# Notebook cell 18
# CELL19 | MNIST-only descriptive paired comparisons; no dataset-level significance test
# Outer folds overlap in training data and are not independent datasets.
# Do not substitute fold-wise Wilcoxon/Friedman or fold bootstrap for the primary multi-dataset analysis.
rows=[]; foldrows=[]
for clf in MODELS:
    d=MAIN[MAIN.classifier==clf]
    for metric in METRICS[:3]:
        t=d.pivot(index=['dataset','fold'],columns='arm',values=metric)
        for a,b in [('H_local','X'),('H_local','H_distance'),('H_gate','X')]:
            v=t[a]-t[b]
            rows.append(dict(dataset=t.index.get_level_values('dataset')[0],classifier=clf,metric=metric,comparison=a+'-'+b,n_folds=len(v),mean_delta=float(v.mean()),sd_fold_delta=float(v.std(ddof=1)),wins=int((v>1e-12).sum()),ties=int((v.abs()<=1e-12).sum()),losses=int((v< -1e-12).sum())))
            foldrows.extend(dict(dataset=n,fold=int(f),classifier=clf,metric=metric,comparison=a+'-'+b,delta=float(x)) for (n,f),x in v.items())
DESCRIPTIVE=pd.DataFrame(rows)
write_csv(RUN/'mnist_paired_descriptive.csv',DESCRIPTIVE)
write_csv(RUN/'mnist_fold_deltas.csv',pd.DataFrame(foldrows))
# Preserve empty schemas to make the absence of cross-dataset inference explicit.
PAIR=pd.DataFrame(columns=['group','metric','classifier','comparison','n','n_nonzero','statistic','p','rank_biserial','mean_delta','mean_delta_ci_lo','mean_delta_ci_hi','family','p_holm'])
write_csv(RUN/'paired_tests.csv',PAIR)
write_csv(RUN/'friedman_descriptive.csv',pd.DataFrame(columns=['group','metric','classifier','n','statistic','p','rank_X','rank_H_local','rank_H_distance','rank_H_gate','rank_H_fixed']))
display(DESCRIPTIVE.query("metric=='macro_f1'").round(5))
print('MNIST only: no cross-dataset p-values or independent-fold confidence intervals. Merge dataset-level results before inference.')


# Notebook cell 19
# CELL20 | Historical comparison (read-only values from supplied ZIPs, NOT used for tuning)
HISTORICAL=[{'dataset': 'mnist_784', 'classifier': 'RF', 'method': 'H', 'accuracy': 0.9551000000000001, 'balanced_accuracy': 0.9547626296651816, 'macro_f1': 0.9547123370659373}, {'dataset': 'mnist_784', 'classifier': 'RF', 'method': 'X', 'accuracy': 0.95565, 'balanced_accuracy': 0.955276437607275, 'macro_f1': 0.9552549103322641}, {'dataset': 'mnist_784', 'classifier': 'SVM', 'method': 'H', 'accuracy': 0.9686, 'balanced_accuracy': 0.9684412549833115, 'macro_f1': 0.968358592224589}, {'dataset': 'mnist_784', 'classifier': 'SVM', 'method': 'X', 'accuracy': 0.9686, 'balanced_accuracy': 0.9684412549833115, 'macro_f1': 0.968358592224589}, {'dataset': 'mnist_784', 'classifier': 'XGB', 'method': 'H', 'accuracy': 0.9582499999999999, 'balanced_accuracy': 0.957977590971937, 'macro_f1': 0.9579188724125409}, {'dataset': 'mnist_784', 'classifier': 'XGB', 'method': 'X', 'accuracy': 0.9619, 'balanced_accuracy': 0.9616810276050162, 'macro_f1': 0.961663123726864}, {'dataset': 'mnist_784', 'classifier': 'kNN', 'method': 'H', 'accuracy': 0.9545, 'balanced_accuracy': 0.9539378463399011, 'macro_f1': 0.954267595402744}, {'dataset': 'mnist_784', 'classifier': 'kNN', 'method': 'X', 'accuracy': 0.9544499999999999, 'balanced_accuracy': 0.9538877210266179, 'macro_f1': 0.9542166002344812}]
if not SMOKE:
    old=pd.DataFrame(HISTORICAL).rename(columns={'method':'historical_method',**{m:'old_'+m for m in METRICS[:3]}})
    x=DMEAN[DMEAN.arm.isin(['X','H_local'])].copy(); x['historical_method']=x.arm.map({'X':'X','H_local':'H'})
    x=x.merge(old,on=['dataset','classifier','historical_method'],validate='one_to_one')
    matches={m['dataset']:m['historical_data_match'] for m in META}
    x['same_historical_data']=x.dataset.map(matches); x['same_historical_iid_split']=x.dataset.map(lambda n:json.loads((RUN/'checkpoints'/n/'split.json').read_text())['historical_match'])
    for m in METRICS[:3]: x['change_'+m]=x[m]-x['old_'+m]
    write_csv(RUN/'historical_comparison.csv',x)
    # Prior H used LOO and automatic SVM gamma; new H uses cross-fitting and fixed gamma.
    # Historical H vs new H differences are not a controlled one-factor ablation.
    display(x.groupby(['classifier','arm'])[['change_accuracy','change_macro_f1']].mean().round(5))
else: print('Historical comparison skipped in smoke mode.')


# Controlled representation-cost experiment on a prespecified dataset (MNIST; Digits in smoke).
# Timings include ref preprocessing, cross-fit and inductive transform, then a separate SVM fit/predict.
# Global and local use the same rows, 3 CF splits, fixed beta=.5, lambda=1.
# The cost benchmark is descriptive; local/global differ in aggregation as documented.
class RSSWatch:
    def __enter__(self):
        self.proc=psutil.Process(); self.start=self.proc.memory_info().rss; self.peak=self.start; self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.02): self.peak=max(self.peak,self.proc.memory_info().rss)
        self.thread=threading.Thread(target=poll,daemon=True); self.thread.start(); return self
    def __exit__(self,*exc):
        self.peak=max(self.peak,self.proc.memory_info().rss); self.stop.set(); self.thread.join()

def global_only_bank(A,B,y,kclasses):
    m=CoverGamma().fit(A); return global_support(m.transform(B),m.transform(A),y,kclasses,.5)
def scale_features(d,ref,q,arm):
    le,y=fold_labels(d,ref); k=len(le.classes_); _,A,B=partition(d,ref,q); ztr=np.empty((len(ref),k),np.float32)
    c=dict(k=15,beta=.5,rho=0.,lam=1.,id='scale')
    def z(a,b,l):
        if arm=='global': return global_only_bank(a,b,l,k)
        v,_=query_bank(a,b,l,k,{'local':(c,'local')}); return v['local']
    for r,v in label_independent_cf(d,ref,SEED+7100):
        _,a,b=partition(d,ref[r],ref[v]); ztr[v]=z(a,b,y[r]); del a,b
    zq=z(A,B,y); return A,B,y,le,ztr,zq

if RUN_SCALABILITY:
    scale_name='digits_smoke' if SMOKE else 'mnist_784'; d=DATA[scale_name]; sc=[]
    for size in SCALE_SIZES:
        if size>len(d['y']): raise ValueError('Scalability sample exceeds available main sample')
        ids=stratified_ids(d['y'],size,SEED+7000)
        # fixed holdout taken as the first feasible stratified fold; no parameter selection here.
        tr,te=strat_splits(d['y'][ids],d['groups'][ids],min(5,OUTER_FOLDS),SEED+7001,OUTER_MODE=='grouped')[0]; ref,q=ids[tr],ids[te]
        sp=RUN/'checkpoints'/'scalability'/f'{size}.json'; ident=ids_hash(d,ref,q)
        if sp.exists():
            old=json.loads(sp.read_text()); assert old['split']==ident and len(old['rows'])==2; rr=old['rows']
        else:
            rr=[]
            for arm in ('local','global'):
                gc.collect(); start=time.perf_counter()
                with RSSWatch() as watch:
                    A,B,y,le,ztr,zq=scale_features(d,ref,q,arm); repr_s=time.perf_counter()-start
                    r=fit_score('SVM',A,hybrid(A,ztr,1.),hybrid(B,zq,1.),y,le.transform(d['y'][q]),le.classes_)
                rr.append(dict(dataset=scale_name,n=size,arm=arm,representation_s=repr_s,wall_s=time.perf_counter()-start,rss_start_mib=watch.start/2**20,rss_peak_sampled_mib=watch.peak/2**20,rss_increment_mib=(watch.peak-watch.start)/2**20,session=SESSION,**r))
                del A,B,y,le,ztr,zq; gc.collect()
            write_json(sp,dict(split=ident,rows=rr))
        sc.extend(rr); print('[SCALABILITY]',scale_name,size,flush=True)
    SCALE=pd.DataFrame(sc); write_csv(RUN/'scalability.csv',SCALE); display(SCALE[['dataset','n','arm','representation_s','wall_s','rss_peak_sampled_mib']].round(4))
else: print('Optional scalability disabled by configuration.')


# Notebook cell 20
# CELL21 | Export, figures, reproducibility manifest and local backup
for group in GROUPS:
    d=SUMMARY[(SUMMARY.group==group)&(SUMMARY.metric=='macro_f1')&SUMMARY.arm.isin(['H_local','H_distance','H_gate'])]
    if len(d):
        ax=d.pivot(index='classifier',columns='arm',values='delta').mul(100).plot.bar(figsize=(8,4)); ax.axhline(0,color='black',lw=.8); ax.set_ylabel('Macro-F1 difference vs X (pp)'); ax.set_title(group+' (exploratory)'); ax.figure.tight_layout(); ax.figure.savefig(RUN/'figures'/f'{group}_macro_f1.png',dpi=150); plt.close(ax.figure)
README="""LCB-FBCRM experimental development, not an independently confirmed improvement.
MNIST is the deferred member of Original12. This run evaluates MNIST only; it is not a new dataset-level benchmark. Merge main.csv, inner_scores.csv, noise.csv, selections.csv, relation_diagnostics.csv and dataset-level means with the compatible LCB20 run. Verify scientific parameters, environment versions, historical sample/split hashes and no overlapping keys before merging. Recompute the Original12 and Union21 statistics; Selected12 and Extra9 are unchanged. No cross-dataset significance tests are performed here. Do not treat outer folds as independent datasets. All38 prior results remain relevant; no positive result is guaranteed.
Nested CV selects augmentation using inner macro-F1. Preprocessing and anchors refit within each reference partition. Cross-fitted train support excludes query labels and the entire query fold. Query labels are used only to evaluate predictions. Outer IID splits use historical assignments when verified; duplicate-aware grouped mode is a separate sensitivity run. This does not eliminate benchmark-level adaptation from previously viewed results.
The fixed classifier hyperparameters match the historical configuration except SVM gamma is fixed from scaled X per training split and cache is smaller. Smoke mode uses smaller models and datasets. Binary ROC-AUC only. Class-wise recalls are stored per fold. Noise is test-only numeric perturbation, fixed seeds, not repeated independent sampling. Scalability on MNIST compares fixed cross-fitted local/global representation costs and SVM, with sampled RSS (20 ms, not allocator peak). Timing may differ between sessions/hardware. No asymptotic superiority claim: exact Euclidean search remains quadratic in row count. Exact search and global control may be costly on large datasets. Checkpoints avoid recomputation of completed evaluations but do not guarantee a RAM limit.
For validation of the new model freeze notebook/grid, use truly untouched datasets or externally held-out samples; do not repeatedly tune after seeing outer results. The current analysis is exploratory and descriptive. Report losses as well as gains.
"""
(RUN/'README.txt').write_text(README,encoding='utf-8')
# Same numerical result is reused for identical outer arms; do not sum repeated fit_s values.
assert (MAIN.loc[MAIN.arm=='H_gate','lam']>=0).all()
write_json(RUN/'completion.json',dict(complete=True,smoke=SMOKE,datasets=list(DATA),outer_records=len(MAIN),inner_records=len(INNER_RESULTS),noise_records=len(NOISE),groups=GROUPS))
manifest={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RUN.rglob('*')) if p.is_file() and p.name!='sha256_manifest.json' and not p.name.endswith('.tmp')}
write_json(RUN/'sha256_manifest.json',manifest)
print('COMPLETE',RUN); print('Download using backup_checkpoints(download=True)')
backup_checkpoints(download=False)
