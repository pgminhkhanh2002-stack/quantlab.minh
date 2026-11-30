import numpy as np
from scipy.stats import norm

def black_scholes(s,k,t,r,sigma):
    if not np.all(np.isfinite([s,k,t,r,sigma])) or min(s,k,t,sigma)<=0:
        raise ValueError('S, K, T and sigma must be finite and positive; r must be finite')
    d1=(np.log(s/k)+(r+sigma**2/2)*t)/(sigma*np.sqrt(t)); d2=d1-sigma*np.sqrt(t)
    return s*norm.cdf(d1)-k*np.exp(-r*t)*norm.cdf(d2), k*np.exp(-r*t)*norm.cdf(-d2)-s*norm.cdf(-d1)

def simulate(s,mu,sigma,t,steps=252,paths=5000,seed=42):
    if not np.all(np.isfinite([s,mu,sigma,t])) or min(s,t)<=0 or sigma<0 or not isinstance(steps,(int,np.integer)) or not isinstance(paths,(int,np.integer)) or min(steps,paths)<1:
        raise ValueError('Invalid simulation inputs')
    dt=t/steps; z=np.random.default_rng(seed).standard_normal((steps,paths))
    return s*np.exp(np.vstack([np.zeros(paths),np.cumsum((mu-sigma**2/2)*dt+sigma*np.sqrt(dt)*z,axis=0)]))

def risk(losses,confidence=.95):
    losses=_valid_losses(losses,confidence)
    var=float(np.quantile(losses,confidence))
    return var,expected_shortfall(losses,confidence)

from scipy.linalg import solve_banded
from scipy.optimize import minimize

def monte_carlo(s,k,t,r,sigma,n=50000,seed=42):
    if not np.all(np.isfinite([s,k,t,r,sigma])) or min(s,k,t,sigma)<=0 or not isinstance(n,(int,np.integer)) or n<2:
        raise ValueError('Monte Carlo requires finite parameters, positive S, K, T and sigma, and at least 2 paths')
    z=np.random.default_rng(seed).standard_normal(n)
    terminal=s*np.exp((r-sigma**2/2)*t+sigma*np.sqrt(t)*z)
    p=np.exp(-r*t)*np.maximum(terminal-k,0)
    return float(p.mean()),float(p.std(ddof=1)/np.sqrt(n))

def finite_difference(s,k,t,r,sigma,m=300,n=300):
    """Implicit Euler, European call, uniform spot grid."""
    if not np.all(np.isfinite([s,k,t,r,sigma])) or min(s,k,t,sigma)<=0 or not isinstance(m,(int,np.integer)) or not isinstance(n,(int,np.integer)) or m<3 or n<1:
        raise ValueError('Invalid finite difference parameters or grid')
    top=4*max(s,k); ds=top/m; dt=t/n
    grid=np.linspace(0,top,m+1); v=np.maximum(grid-k,0)
    i=np.arange(1,m); a=.5*(sigma**2*i*i-r*i); b=-sigma**2*i*i-r; c=.5*(sigma**2*i*i+r*i)
    ab=np.zeros((3,m-1)); ab[0,1:]=-dt*c[:-1]; ab[1]=1-dt*b; ab[2,:-1]=-dt*a[1:]
    for j in range(1,n+1):
        boundary=top-k*np.exp(-r*j*dt); rhs=v[1:-1].copy(); rhs[-1]+=dt*c[-1]*boundary
        v[1:-1]=solve_banded((1,1),ab,rhs); v[-1]=boundary
    return float(np.interp(s,grid,v))

def portfolio(returns,r=.04):
    x=np.asarray(returns,dtype=float)
    if x.ndim!=2 or x.shape[0]<3 or x.shape[1]<2 or not np.isfinite(x).all() or np.any(x<=-1) or not np.isfinite(r):
        raise ValueError('Provide at least 3 rows and 2 columns of finite daily decimal returns greater than -1')
    mu=x.mean(axis=0)*252; cov=np.cov(x,rowvar=False)*252; n=len(mu)
    def metrics(w):
        ret=w@mu; vol=np.sqrt(max(w@cov@w,1e-16)); return ret,vol,(ret-r)/vol
    res=minimize(lambda w:-metrics(w)[2],np.ones(n)/n,bounds=[(0,1)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP')
    if not res.success: raise RuntimeError(res.message)
    return res.x,metrics(res.x),mu,cov

def _valid_losses(losses,confidence):
    x=np.asarray(losses,dtype=float)
    if x.ndim!=1 or x.size==0 or not np.isfinite(x).all() or not np.isfinite(confidence) or not 0<confidence<1:
        raise ValueError('Losses must be a nonempty finite 1D array and confidence must be between 0 and 1')
    return x

def expected_shortfall(losses,confidence=.95):
    x=np.sort(_valid_losses(losses,confidence))[::-1]
    mass=(1-confidence)*len(x); k=int(mass)
    return float((x[:k].sum()+(mass-k)*x[min(k,len(x)-1)])/mass)
