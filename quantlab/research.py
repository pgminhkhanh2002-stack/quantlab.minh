import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error

def synthetic_returns(n=1500,seed=42):
    if not isinstance(n,(int,np.integer)) or n<1:
        raise ValueError('Number of observations must be a positive integer')
    rng=np.random.default_rng(seed); corr=np.array([[1,.5,.2],[.5,1,.3],[.2,.3,1]])
    z=rng.multivariate_normal(np.zeros(3),corr,n); regime=np.where(np.arange(n)%300<100,1.8,.8)
    return pd.DataFrame(np.array([.10,.08,.05])/252+z*np.array([.22,.17,.12])/np.sqrt(252)*regime[:,None],columns=['Asset A','Asset B','Asset C'],index=pd.bdate_range('2020-01-01',periods=n))

def forecast(returns):
    r=pd.Series(returns,dtype=float)
    if len(r)<200 or not np.isfinite(r.to_numpy()).all() or (r<=-1).any():
        raise ValueError('Provide at least 200 finite daily returns greater than -1')
    features=pd.DataFrame({f'vol_{w}':r.rolling(w).std()*np.sqrt(252) for w in [5,10,21,63]})
    features['target']=r.rolling(21).std().shift(-21)*np.sqrt(252)
    d=features.dropna(); split=int(len(d)*.8); train=d.iloc[:split-21]; test=d.iloc[split:]
    if len(train)<50 or len(test)<10: raise ValueError('Need at least 200 daily returns')
    model=RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42,n_jobs=1); model.fit(train.drop(columns='target'),train.target)
    out=pd.DataFrame({'Actual':test.target,'Random forest':model.predict(test.drop(columns='target')),'Rolling baseline':test.vol_21},index=test.index)
    scores=pd.DataFrame({c:{'MAE':mean_absolute_error(out.Actual,out[c]),'RMSE':np.sqrt(mean_squared_error(out.Actual,out[c]))} for c in out.columns[1:]}).T
    return out,scores
