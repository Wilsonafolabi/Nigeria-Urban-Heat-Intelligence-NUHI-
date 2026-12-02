$ErrorActionPreference="Stop"
$Root=(Get-Location).Path
$Dir=Join-Path $Root "data\processed\forecasting_ready"
$NbDir=Join-Path $Root "notebooks"
if(!(Test-Path $Dir)){throw "Run this from NUHI project root. Missing: $Dir"}
$files=@(Get-ChildItem $Dir -Filter *.csv -File -Recurse)
$need=@("city_key","date","split","target_temperature_2m_mean_next_day","target_temperature_2m_max_next_day")
$matches=@()
foreach($f in $files){
  $h=(Get-Content $f.FullName -TotalCount 1) -split ',' | % {$_.Trim().Trim('"')}
  if(@($need | ? {$_ -notin $h}).Count -eq 0){$matches+= $f}
}
if($matches.Count -eq 0){throw "No CSV with the required forecasting columns was found in $Dir."}

# Several prepared variants may share the same schema. Select the most complete
# dataset by checking actual row count, distinct cities, and date coverage.
# Prefer the canonical forecasting_dataset filename if it is among the best-sized files.
$ranked=@()
foreach($f in $matches){
  $probe = @'
import sys, pandas as pd, json
p=sys.argv[1]
d=pd.read_csv(p, usecols=["city_key","date","split","target_temperature_2m_mean_next_day","target_temperature_2m_max_next_day"])
d["date"]=pd.to_datetime(d["date"],errors="coerce")
print(json.dumps({"path":p,"rows":len(d),"cities":int(d["city_key"].nunique()),"min_date":str(d["date"].min()),"max_date":str(d["date"].max()),"splits":sorted(d["split"].dropna().astype(str).str.lower().unique().tolist())}))
'@
  $probeFile=Join-Path $env:TEMP "probe_nuhi_forecast.py"
  Set-Content -LiteralPath $probeFile -Value $probe -Encoding UTF8
  $json = python $probeFile $f.FullName
  if($LASTEXITCODE -ne 0){throw "Could not inspect candidate CSV: $($f.FullName)"}
  $r=$json | ConvertFrom-Json
  $ranked += [pscustomobject]@{File=$f;Rows=[int]$r.rows;Cities=[int]$r.cities;MinDate=$r.min_date;MaxDate=$r.max_date;Splits=($r.splits -join ',')}
}
$ranked | Sort-Object Rows -Descending | Format-Table Rows,Cities,MinDate,MaxDate,Splits,@{Label="File";Expression={$_.File.Name}} -AutoSize
$ranked = @($ranked | Sort-Object Rows -Descending)
$topRows=$ranked[0].Rows
$top=@($ranked | Where-Object {$_.Rows -eq $topRows})
if($top.Count -gt 1){
  $canonical=@($top | Where-Object {$_.File.BaseName -match '^(forecasting_dataset|forecasting_ready)$'})
  if($canonical.Count -eq 1){$chosen=$canonical[0]}
  else{throw "Top candidate CSVs have the same row count. Review the table above and rename the intended file to forecasting_dataset.csv, then rerun."}
}else{$chosen=$top[0]}
if($chosen.Cities -lt 10){throw "Selected CSV has only $($chosen.Cities) cities; expected the multi-city NUHI dataset."}
if($chosen.MinDate -gt "2010-01-02" -or $chosen.MaxDate -lt "2025-12-30"){throw "Selected CSV date coverage ($($chosen.MinDate) to $($chosen.MaxDate)) does not cover the expected 2010-2025 period."}
$env:NUHI_CSV=$chosen.File.FullName
Write-Host "Selected the most complete matching dataset: $($chosen.File.Name) ($($chosen.Rows) rows, $($chosen.Cities) cities)." -ForegroundColor Green
New-Item -ItemType Directory -Force $NbDir | Out-Null
$py=@'
import os,json
from pathlib import Path
D=os.environ["NUHI_CSV"]
C=[]
def md(x): C.append({"cell_type":"markdown","metadata":{},"source":x.splitlines(True)})
def code(x): C.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":x.splitlines(True)})
md("""# NUHI LSTM Benchmark
30-day city-specific LSTM; next-day 2 m air-temperature mean and maximum. Chronological protocol: initial fit 2010–2019, early stopping 2020–2021, refit 2010–2021, validation 2022–2023, test 2024–2025. ONI excluded. This notebook does not retrain PPO or overwrite LightGBM artifacts. ERA5 is gridded reanalysis, not street-level measurement or land-surface temperature.""")
code("""# 1. Imports and reproducibility
from pathlib import Path
import os,json,random,warnings
import numpy as np,pandas as pd,matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
warnings.filterwarnings('ignore')
SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:',DEVICE)
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))
""")
code(f"""# 2. Paths/config
PROJECT_ROOT=Path.cwd()
DATA_PATH=Path({D!r})
OUT=PROJECT_ROOT/'reports'/'forecasting'/'lstm_benchmark'
MODELS=OUT/'models'
OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
TARGETS=['target_temperature_2m_mean_next_day','target_temperature_2m_max_next_day']
SEQ_LEN=30;HIDDEN=64;LAYERS=2;DROPOUT=.2;BATCH=256;MAX_EPOCHS=80;PATIENCE=10
LR=1e-3;WEIGHT_DECAY=1e-5
assert DATA_PATH.exists(),DATA_PATH
print('Dataset:',DATA_PATH)
""")
code("""# 3. Load
df=pd.read_csv(DATA_PATH)
df['date']=pd.to_datetime(df['date'],errors='coerce')
if 'target_date' in df: df['target_date']=pd.to_datetime(df['target_date'],errors='coerce')
print(df.shape);display(df.head())
""")
code("""# 4. Validate schema and rows
required=['city_key','date','split',*TARGETS]
missing=[c for c in required if c not in df]
assert not missing,f'Missing columns: {missing}'
assert df[required].notna().all().all(),'Null required values'
df['city_key']=df.city_key.astype(str);df['split']=df.split.astype(str).str.lower()
assert not df.duplicated(['city_key','date']).any(),'Duplicate city-date rows'
print('Cities:',df.city_key.nunique());print(df.groupby('split').size());print(df.date.min(),df.date.max())
""")
code("""# 5. Numeric predictors; exclude identifiers, targets, ONI, coordinates and leakage
excluded={'city_key','region','date','target_date','split','latitude','longitude','hourly_observations',*TARGETS}
oni_cols=[c for c in df if 'oni' in c.lower()]
numeric=[c for c in df if c not in excluded and c not in oni_cols and pd.api.types.is_numeric_dtype(df[c])]
assert numeric,'No numeric features found'
cities=pd.get_dummies(df.city_key,prefix='city',dtype=float)
F=pd.concat([df[numeric].astype(float),cities],axis=1)
FEATURES=F.columns.tolist()
print('Feature count:',len(F.columns),'ONI excluded:',oni_cols)
""")
code("""# 6. Build 30-day sequences; no cross-city or date-gap windows
z=df.sort_values(['city_key','date']).copy()
Xframe=F.loc[z.index].reset_index(drop=True)
z=z.reset_index(drop=True)
Yframe=z[TARGETS].astype(float).reset_index(drop=True)
xs=[];ys=[];meta=[]
for city,ix in z.groupby('city_key',sort=False).groups.items():
    ids=list(ix); dates=z.loc[ids,'date'].reset_index(drop=True)
    xx=Xframe.loc[ids].to_numpy(np.float32); yy=Yframe.loc[ids].to_numpy(np.float32)
    for end in range(SEQ_LEN-1,len(ids)):
        start=end-SEQ_LEN+1
        if not (dates.iloc[start:end+1].diff().dropna()==pd.Timedelta(days=1)).all(): continue
        xs.append(xx[start:end+1]);ys.append(yy[end])
        meta.append({'city_key':city,'date':dates.iloc[end],'split':z.loc[ids[end],'split']})
X=np.asarray(xs,np.float32);Y=np.asarray(ys,np.float32);M=pd.DataFrame(meta)
assert len(X)>0 and len(X)==len(Y)==len(M)
print(X.shape,Y.shape);print(M.split.value_counts())
""")
code("""# 7. Date partitions (target date is the date after forecast origin if provided)
yr=M.date.dt.year
train=yr.between(2010,2019);early=yr.between(2020,2021)
refit=yr.between(2010,2021);val=yr.between(2022,2023);test=yr.between(2024,2025)
for n,m in [('train',train),('early',early),('refit',refit),('validation',val),('test',test)]: print(n,int(m.sum()))
assert all(m.any() for m in [train,early,refit,val,test])
""")
code("""# 8. Fit scalers on initial training period only
sx=StandardScaler().fit(X[train].reshape(-1,X.shape[-1]))
sy=StandardScaler().fit(Y[train])
def tx(a): return sx.transform(a.reshape(-1,a.shape[-1])).reshape(a.shape).astype(np.float32)
def ty(a): return sy.transform(a).astype(np.float32)
Xs=tx(X);Ys=ty(Y)
""")
code("""# 9. Dataset/loaders
class SeqDS(Dataset):
    def __init__(self,x,y): self.x=torch.from_numpy(x);self.y=torch.from_numpy(y)
    def __len__(self): return len(self.x)
    def __getitem__(self,i): return self.x[i],self.y[i]
def loader(mask,shuffle=False):
    return DataLoader(SeqDS(Xs[mask],Ys[mask]),batch_size=BATCH,shuffle=shuffle,num_workers=0,pin_memory=DEVICE.type=='cuda')
train_dl=loader(train,True);early_dl=loader(early)
""")
code("""# 10. Model
class LSTMForecast(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.lstm=nn.LSTM(n,HIDDEN,num_layers=LAYERS,batch_first=True,dropout=DROPOUT)
        self.head=nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,2))
    def forward(self,x):
        o,_=self.lstm(x);return self.head(o[:,-1])
def make_model(): return LSTMForecast(X.shape[-1]).to(DEVICE)
model=make_model();loss_fn=nn.HuberLoss()
print(model)
""")
code("""# 11. Train/evaluate epoch helpers
def epoch_run(model,dl,opt=None):
    train_mode=opt is not None;model.train(train_mode);ls=[]
    for xb,yb in dl:
        xb=xb.to(DEVICE);yb=yb.to(DEVICE)
        if train_mode: opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train_mode):
            pred=model(xb);loss=loss_fn(pred,yb)
            if train_mode:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        ls.append(loss.item())
    return float(np.mean(ls))
def fit(model,tr,va):
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    best=float('inf');state=None;stale=0;best_ep=0;hist=[]
    for ep in range(1,MAX_EPOCHS+1):
        a=epoch_run(model,tr,opt);b=epoch_run(model,va)
        hist.append({'epoch':ep,'train_loss':a,'early_stop_loss':b})
        print(f'Epoch {ep}: train={a:.5f} early={b:.5f}')
        if b<best:
            best=b;stale=0;best_ep=ep;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=PATIENCE: break
    model.load_state_dict(state);return model,pd.DataFrame(hist),best_ep
""")
code("""# 12. Initial fit and early stopping
model,history,best_epoch=fit(model,train_dl,early_dl)
print('Selected epoch count:',best_epoch);display(history.tail())
""")
code("""# 13. Refit through 2021 for selected epoch count
refit_dl=loader(refit,True);final_model=make_model()
opt=torch.optim.AdamW(final_model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
for ep in range(best_epoch):
    l=epoch_run(final_model,refit_dl,opt)
    if ep==0 or (ep+1)%5==0: print(f'Refit {ep+1}/{best_epoch}: {l:.5f}')
""")
code("""# 14. Predictions in original temperature units
@torch.no_grad()
def predict(mask):
    final_model.eval();dl=loader(mask);p=[]
    for xb,_ in dl:p.append(final_model(xb.to(DEVICE)).cpu().numpy())
    ps=np.vstack(p);return sy.inverse_transform(ps)
def prediction_frame(mask):
    p=predict(mask);y=Y[mask]
    q=M.loc[mask,['city_key','date','split']].reset_index(drop=True).copy()
    q['actual_mean']=y[:,0];q['predicted_mean']=p[:,0]
    q['actual_max']=y[:,1];q['predicted_max']=p[:,1]
    return q
val_pred=prediction_frame(val);test_pred=prediction_frame(test)
display(test_pred.head())
""")
code("""# 15. Overall metrics
def metrics_for(q,label,a,p):
    y=q[a].to_numpy();v=q[p].to_numpy()
    return {'partition':label,'MAE':mean_absolute_error(y,v),'RMSE':mean_squared_error(y,v)**.5,'R2':r2_score(y,v),'Bias':float(np.mean(v-y))}
metrics=pd.DataFrame([
 metrics_for(val_pred,'validation_mean','actual_mean','predicted_mean'),
 metrics_for(val_pred,'validation_max','actual_max','predicted_max'),
 metrics_for(test_pred,'test_mean','actual_mean','predicted_mean'),
 metrics_for(test_pred,'test_max','actual_max','predicted_max')])
display(metrics)
""")
code("""# 16. Per-city test metrics
rows=[]
for city,g in test_pred.groupby('city_key'):
 rows.append({'city_key':city,'mean_MAE':mean_absolute_error(g.actual_mean,g.predicted_mean),
 'max_MAE':mean_absolute_error(g.actual_max,g.predicted_max),
 'mean_bias':float((g.predicted_mean-g.actual_mean).mean()),
 'max_bias':float((g.predicted_max-g.actual_max).mean()),'n':len(g)})
city_metrics=pd.DataFrame(rows).sort_values('mean_MAE');display(city_metrics)
""")
code("""# 17. Diagnostic plots
fig,ax=plt.subplots(1,2,figsize=(12,5))
for a,actual,pred,title in [(ax[0],'actual_mean','predicted_mean','Mean temperature'),(ax[1],'actual_max','predicted_max','Maximum temperature')]:
 a.scatter(test_pred[actual],test_pred[pred],s=8,alpha=.3);lo=min(a.get_xlim()[0],a.get_ylim()[0]);hi=max(a.get_xlim()[1],a.get_ylim()[1])
 a.plot([lo,hi],[lo,hi],'--');a.set(xlabel='Actual °C',ylabel='Predicted °C',title=title)
plt.tight_layout();plt.show()
history.plot(x='epoch',y=['train_loss','early_stop_loss'],figsize=(8,4));plt.show()
""")
code("""# 18. Save LSTM predictions and metrics to isolated output folder
val_pred.to_csv(OUT/'lstm_validation_predictions.csv',index=False)
test_pred.to_csv(OUT/'lstm_test_predictions.csv',index=False)
metrics.to_csv(OUT/'lstm_metrics.csv',index=False)
city_metrics.to_csv(OUT/'lstm_city_metrics.csv',index=False)
history.to_csv(OUT/'lstm_training_history.csv',index=False)
print('Saved:',OUT)
""")
code("""# 19. Save model and metadata
torch.save({'state_dict':final_model.state_dict(),'input_size':X.shape[-1],
 'features':FEATURES,'targets':TARGETS,'sequence_length':SEQ_LEN,
 'hidden_size':HIDDEN,'layers':LAYERS,'dropout':DROPOUT},MODELS/'nuhi_lstm_model.pt')
metadata={'data_path':str(DATA_PATH),'features':FEATURES,'excluded_oni':oni_cols,
 'targets':TARGETS,'sequence_length':SEQ_LEN,'initial_train':'2010-2019',
 'early_stopping':'2020-2021','refit':'2010-2021','validation':'2022-2023',
 'test':'2024-2025','best_epoch':int(best_epoch),'seed':SEED,'device':str(DEVICE)}
(OUT/'lstm_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('Saved model and metadata.')
""")
code("""# 20. Completion checks and interpretation guardrails
assert (OUT/'lstm_test_predictions.csv').exists()
assert (OUT/'lstm_metrics.csv').exists()
assert (MODELS/'nuhi_lstm_model.pt').exists()
display(metrics[metrics.partition.str.startswith('test')])
print('Complete. Compare to LightGBM only after matching exact feature manifest, dates and evaluation rows.')
print('ERA5 2 m air temperature is not land-surface temperature or street-level sensor data.')
print('This is historical forecasting evaluation, not live deployment. PPO artifacts were not changed.')
""")
nb={'cells':C,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
out=Path('notebooks/NUHI_LSTM_Benchmark.ipynb');out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(nb,indent=2,ensure_ascii=False),encoding='utf-8')
print('Wrote',out.resolve(),'cells=',len(C))
'@
$pyfile=Join-Path $env:TEMP "build_nuhi_lstm_notebook.py"
Set-Content -LiteralPath $pyfile -Value $py -Encoding UTF8
python $pyfile
if($LASTEXITCODE -ne 0){throw "Python notebook generation failed."}
Write-Host "`nNotebook rebuilt: $NbDir\NUHI_LSTM_Benchmark.ipynb" -ForegroundColor Green
Write-Host "Open notebook, restart kernel, then Run All. Existing LightGBM/PPO files are untouched."
