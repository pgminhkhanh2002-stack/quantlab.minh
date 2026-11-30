import numpy as np
from quantlab.core import *
from quantlab.research import *

def test_parity():
    c,p=black_scholes(100,100,1,.04,.2)
    assert abs(c-p-100+100*np.exp(-.04))<1e-10

def test_pde():
    assert abs(finite_difference(100,100,1,.04,.2)-black_scholes(100,100,1,.04,.2)[0])<.08

def test_mc():
    c,se=monte_carlo(100,100,1,.04,.2)
    assert abs(c-black_scholes(100,100,1,.04,.2)[0])<4*se

def test_sim():
    p=simulate(100,.05,.2,1,10,100)
    assert p.shape==(11,100) and np.all(p>0) and np.all(p[0]==100)

def test_es():
    assert np.isclose(expected_shortfall([1,2,3,4],.5),3.5)

def test_portfolio():
    w,_,_,_=portfolio(synthetic_returns())
    assert np.isclose(w.sum(),1) and min(w)>=0

def test_forecast():
    out,scores=forecast(synthetic_returns().iloc[:,0])
    assert len(out)>0 and np.isfinite(scores).all().all()
