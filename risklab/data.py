"""Offline public financial research datasets; no personal inputs or live scoring."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd

CREDIT_URL="https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
FRAUD_URL="https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def fetch(url, limit):
    with urlopen(Request(url,headers={"User-Agent":"FinancialRiskResearch/1.0"}),timeout=120) as r:
        data=r.read(limit+1)
    if len(data)>limit:
        raise ValueError("Dataset exceeds size limit")
    return data


def acquire(output):
    output.mkdir(parents=True,exist_ok=True)
    data=fetch(CREDIT_URL,20_000_000)
    with ZipFile(io.BytesIO(data)) as z:
        books=[i for i in z.infolist() if i.filename.lower().endswith(".xls")]
        if len(books)!=1 or books[0].file_size>20_000_000:
            raise ValueError("Unexpected credit archive")
        credit=pd.read_excel(io.BytesIO(z.read(books[0])),header=1,engine="xlrd")
    credit.columns=[str(c).strip() for c in credit.columns]
    credit=credit.rename(columns={"default payment next month":"target","PAY_0":"PAY_1"})
    if credit.shape!=(30000,25) or "target" not in credit or credit.target.sum()!=6636:
        raise ValueError(f"Unexpected credit data schema {credit.shape}")
    credit.to_csv(output/"credit.csv",index=False)
    fraud_data=fetch(FRAUD_URL,200_000_000)
    fraud=pd.read_csv(io.BytesIO(fraud_data)).rename(columns={"Class":"target"})
    if fraud.shape!=(284807,31) or fraud.target.sum()!=492:
        raise ValueError("Unexpected fraud data")
    fraud.sort_values("Time",kind="stable").to_csv(output/"fraud.csv",index=False)
    meta={"credit":{"source":CREDIT_URL,"reference":"https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients","attribution":"Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository.","rows":len(credit),"positives":int(credit.target.sum()),"sha256":hashlib.sha256(data).hexdigest()},
          "fraud":{"source":FRAUD_URL,"reference":"https://www.openml.org/d/1597","attribution":"ULB Machine Learning Group and Worldline; anonymized credit card transactions, September 2013; TensorFlow tutorial mirror.","rows":len(fraud),"positives":int(fraud.target.sum()),"sha256":hashlib.sha256(fraud_data).hexdigest()},
          "limitations":"Historical benchmark datasets, not current applicants or operational banking data. Raw records are not redistributed."}
    (output/"provenance.json").write_text(json.dumps(meta,indent=2))
    print("DATA_META "+json.dumps(meta))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    acquire(p.parse_args().output)
