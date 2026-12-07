"""
Melatih ulang model CatBoost untuk aplikasi Streamlit (opsional).
Langkah cleaning, split 80:20, dan preprocessing SAMA dengan notebook Kelompok 2.
Cara pakai:  python latih_model.py 46xm-urtu.csv .
Menghasilkan model_catboost.joblib dan metadata.json di folder tujuan.
"""
import warnings; warnings.filterwarnings('ignore')
import json, os, sys, time, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from catboost import CatBoostRegressor
RS=42; OUT=sys.argv[2]; os.makedirs(OUT, exist_ok=True)
df_raw=pd.read_csv(sys.argv[1], low_memory=False)
if len(df_raw)>100_000: df_raw=df_raw.sample(100_000,random_state=RS).reset_index(drop=True)
TARGET="total_charges"; NUM=["length_of_stay"]
CAT=["age_group","gender","type_of_admission","emergency_department_indicator","diagnosis_group",
     "apr_severity_of_illness","apr_risk_of_mortality","apr_medical_surgical","payment_typology_1","hospital_service_area"]
HIGH=["permanent_facility_id","apr_drg_code","ccsr_diagnosis_code"]; FEATURES=NUM+CAT+HIGH
df=df_raw.copy()
for c in ["total_charges","total_costs"]:
    df[c]=pd.to_numeric(df[c].astype(str).str.replace(",","",regex=False),errors="coerce")
df["length_of_stay"]=pd.to_numeric(df["length_of_stay"].astype(str).str.replace("+","",regex=False).str.strip(),errors="coerce")
df=df.rename(columns={"apr_mdc_description":"diagnosis_group"})
for c in HIGH: df[c]=df[c].astype(str).str.replace(r"\.0$","",regex=True)
bad=(~(df[TARGET]>0))|(~(df.length_of_stay>=1))|(~df.gender.isin(["F","M"]))|(df.type_of_admission=="Not Available")|(df.apr_medical_surgical=="Not Applicable")
df=df[~bad]; df=df[~df[FEATURES+[TARGET]].isna().any(axis=1)].copy()
df["log_charges"]=np.log1p(df[TARGET])
df=df[df.total_costs.between(0,200_000,inclusive="right")].reset_index(drop=True)
print("bersih",len(df))
X=df[FEATURES]; Xtr,Xte,ytr,yte,rtr,rte=train_test_split(X,df.log_charges,df[TARGET],test_size=0.2,random_state=RS)
pre=ColumnTransformer([("num","passthrough",NUM),("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=20),CAT),
                       ("high",TargetEncoder(target_type="continuous",random_state=RS),HIGH)])
pipe=Pipeline([("pre",pre),("m",CatBoostRegressor(depth=6,iterations=500,learning_rate=0.1,verbose=0,random_seed=RS,allow_writing_files=False))])
t=time.time(); pipe.fit(Xtr,ytr); print("fit",time.time()-t)
p=pipe.predict(Xte); pr=np.expm1(p)
met={"r2_log":r2_score(yte,p),"mse_log":mean_squared_error(yte,p),"r2_usd":r2_score(rte,pr),"mae_usd":mean_absolute_error(rte,pr),
     "rmse_usd":float(np.sqrt(mean_squared_error(rte,pr))),"mape_pct":mean_absolute_percentage_error(rte,pr)*100,"n_train":len(Xtr),"n_test":len(Xte),"resid_q10":float(np.quantile(yte-p,0.10)),"resid_q90":float(np.quantile(yte-p,0.90))}
print(met)
joblib.dump(pipe, os.path.join(OUT,"model_catboost.joblib"), compress=3)
# metadata untuk dropdown
def first_desc(code, desc):
    return df.groupby(code)[desc].agg(lambda s:s.value_counts().index[0]).to_dict()
meta={"metrics":met,
 "cats":{c:df[c].value_counts().index.tolist() for c in CAT},
 "facility_name":first_desc("permanent_facility_id","facility_name"),
 "facility_area":first_desc("permanent_facility_id","hospital_service_area"),
 "facility_n":df.permanent_facility_id.value_counts().to_dict(),
 "drg_desc":first_desc("apr_drg_code","apr_drg_description"),
 "drg_mdc":first_desc("apr_drg_code","diagnosis_group"),
 "drg_ms":first_desc("apr_drg_code","apr_medical_surgical"),
 "drg_n":df.apr_drg_code.value_counts().to_dict(),
 "ccsr_desc":first_desc("ccsr_diagnosis_code","ccsr_diagnosis_description"),
 "ccsr_n":df.ccsr_diagnosis_code.value_counts().to_dict(),
 "mdc_ccsr":{k:v.value_counts().index.tolist() for k,v in df.groupby("diagnosis_group").ccsr_diagnosis_code},
 "los_max":int(df.length_of_stay.max()),
}
meta={k:({str(a):(int(b) if isinstance(b,(np.integer,)) else b) for a,b in v.items()} if isinstance(v,dict) and k!="metrics" and k!="cats" and k!="mdc_ccsr" else v) for k,v in meta.items()}
json.dump(meta,open(os.path.join(OUT,"metadata.json"),"w"),ensure_ascii=False,indent=1,default=float)
