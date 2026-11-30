import numpy as np
from scipy.stats import norm

def black_scholes(s,k,t,r,sigma):
    if min(s,k,t,sigma)<=0: raise ValueError('Positive S, K, T and volatility required')
    d1=(np.log(s/k)+(r+sigma**2/2)*t)/(sigma*np.sqrt(t)); d2=d1-sigma*np.sqrt(t)
    return s*norm.cdf(d1)-k*np.exp(-r*t)*norm.cdf(d2), k*np.exp(-r*t)*norm.cdf(-d2)-s*norm.cdf(-d1)

def simulate(s,mu,sigma,t,steps=252,paths=5000,seed=42):
    if min(s,t,steps,paths)<=0 or sigma<0: raise ValueError('Invalid simulation inputs')
    dt=t/steps; z=np.random.default_rng(seed).standard_normal((steps,paths))
    return s*np.exp(np.vstack([np.zeros(paths),np.cumsum((mu-sigma**2/2)*dt+sigma*np.sqrt(dt)*z,axis=0)]))

def risk(losses,confidence=.95):
    losses=np.asarray(losses); var=np.quantile(losses,confidence)
    return var,losses[losses>=var].mean()
