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

from scipy.linalg import solve_banded
from scipy.optimize import minimize

def monte_carlo(s,k,t,r,sigma,n=50000,seed=42):
    z=np.random.default_rng(seed).standard_normal(n)
    terminal=s*np.exp((r-sigma**2/2)*t+sigma*np.sqrt(t)*z)
    p=np.exp(-r*t)*np.maximum(terminal-k,0)
    return float(p.mean()),float(p.std(ddof=1)/np.sqrt(n))

def finite_difference(s,k,t,r,sigma,m=300,n=300):
    """Implicit Euler, European call, uniform spot grid."""
    top=4*max(s,k); ds=top/m; dt=t/n
    grid=np.linspace(0,top,m+1); v=np.maximum(grid-k,0)
    i=np.arange(1,m); a=.5*(sigma**2*i*i-r*i); b=-sigma**2*i*i-r; c=.5*(sigma**2*i*i+r*i)
    ab=np.zeros((3,m-1)); ab[0,1:]=-dt*c[:-1]; ab[1]=1-dt*b; ab[2,:-1]=-dt*a[1:]
    for j in range(1,n+1):
        boundary=top-k*np.exp(-r*j*dt); rhs=v[1:-1].copy(); rhs[-1]+=dt*c[-1]*boundary
        v[1:-1]=solve_banded((1,1),ab,rhs); v[-1]=boundary
    return float(np.interp(s,grid,v))

def portfolio(returns,r=.04):
    x=np.asarray(returns); mu=x.mean(axis=0)*252; cov=np.cov(x,rowvar=False)*252; n=len(mu)
    def metrics(w):
        ret=w@mu; vol=np.sqrt(max(w@cov@w,1e-16)); return ret,vol,(ret-r)/vol
    res=minimize(lambda w:-metrics(w)[2],np.ones(n)/n,bounds=[(0,1)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP')
    if not res.success: raise RuntimeError(res.message)
    return res.x,metrics(res.x),mu,cov

def expected_shortfall(losses,confidence=.95):
    x=np.sort(np.asarray(losses,dtype=float))[::-1]; mass=(1-confidence)*len(x); k=int(mass)
    return float((x[:k].sum()+(mass-k)*x[min(k,len(x)-1)])/mass)
