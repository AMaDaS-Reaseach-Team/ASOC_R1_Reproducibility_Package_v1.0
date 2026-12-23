import re, unicodedata, subprocess, csv, hashlib, sys
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data')
J=root/'R1 chốt.pdf'; C=root/'[26.11-SMC] 10.1109-SMC63593.2026.11788994.pdf'
# Journal references begin on page 40 or 41; stop at exact heading, not a fixed page.
def extract(path,conf):
    raw=subprocess.check_output(['pdftotext',str(path),'-'],text=True)
    pages=[]
    for i,p in enumerate(raw.split('\f'),1):
        if not p.strip(): continue
        if i==1: p=p[p.index('Abstract'):]
        parts=re.split(r'(?m)^\s*(?:References|R EFERENCES)\s*$',p,maxsplit=1); p=parts[0]
        if conf and i==1:
            p=re.sub(r'(?s)\n1 Faculty.*?\nRough set theory','\nRough set theory',p)
        p=re.sub(r'(?m)^.*(?:Authorized licensed use limited to:|©2026 IEEE).*$','',p)
        p=re.sub(r'(?m)^\s*(?:Thanh Nha Nguyen et al\.|Fuzzy β-Covering Representation Learning|\d+)\s*$','',p)
        p=re.sub(r'(?<=\w)-\n(?=\w)','',p)
        p=unicodedata.normalize('NFKC',p).casefold()
        p=re.sub(r'\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]',' ',p)
        pages.append((i,re.findall(r'[^\W\d_]+',p)))
        if len(parts)>1: break
    return pages
j,c=extract(J,False),extract(C,True)
def compare(a,b,n):
    idx=defaultdict(list)
    for p,w in b:
        for k in range(len(w)-n+1): idx[tuple(w[k:k+n])].append((p,k))
    hits=set(); runs=[]
    for p,w in a:
        for k in range(len(w)-n+1):
            for q,l in idx.get(tuple(w[k:k+n]),[]):
                hits.update((p,t) for t in range(k,k+n))
                v=dict(b)[q]
                if k and l and w[k-1]==v[l-1]: continue
                m=n
                while k+m<len(w) and l+m<len(v) and w[k+m]==v[l+m]: m+=1
                runs.append((p,q,k+1,l+1,m,' '.join(w[k:k+m])))
    return len(hits),sorted(runs,key=lambda x:(-x[4],x[0],x[2]))
N=sum(len(w) for _,w in j); M=sum(len(w) for _,w in c)
print('pages',j[-1][0],c[-1][0],'tokens',N,M)
for n in (5,8,10,12):
    a,r=compare(j,c,n); b,_=compare(c,j,n); print(n,a,b,100*a/N,100*b/M,len(r));
    if n==8:
        with (root/'Textual_Similarity_Matches.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['journal_pdf_page','conference_pdf_page','journal_token_start','conference_token_start','length','normalized_text']);writer.writerows(r)
        print(*r[:20],sep='\n')
for p in (J,C): print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
