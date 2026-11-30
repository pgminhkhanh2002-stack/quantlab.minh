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

import pytest
from quantlab.core import risk

@pytest.mark.parametrize('bad', [[],[1,float('nan')],[1,float('inf')]])
def test_invalid_losses(bad):
    with pytest.raises(ValueError): expected_shortfall(bad)

@pytest.mark.parametrize('q', [0,1,-.5,float('nan')])
def test_invalid_confidence(q):
    with pytest.raises(ValueError): risk([1,2,3],q)

def test_var_and_es():
    var, es=risk([1,2,3,4],.5)
    assert var==2.5 and es==3.5

def test_invalid_pricing_parameters():
    with pytest.raises(ValueError): black_scholes(float('nan'),100,1,.04,.2)
    with pytest.raises(ValueError): monte_carlo(100,100,1,.04,.2,n=1)
    with pytest.raises(ValueError): finite_difference(100,100,1,.04,.2,m=1)

def test_invalid_portfolio_data():
    with pytest.raises(ValueError): portfolio(np.array([[.01,float('nan')],[.02,.03],[.01,.02]]))

def test_invalid_forecast_data():
    with pytest.raises(ValueError): forecast([.01,float('nan')]*120)

def test_simulation_reproducibility():
    assert np.array_equal(simulate(100,.05,.2,1,steps=10,paths=15,seed=1),simulate(100,.05,.2,1,steps=10,paths=15,seed=1))

def test_finite_difference_grid_refinement():
    exact=black_scholes(100,100,1,.04,.2)[0]
    coarse=finite_difference(100,100,1,.04,.2,m=50,n=50)
    fine=finite_difference(100,100,1,.04,.2,m=300,n=300)
    assert abs(fine-exact)<abs(coarse-exact)
