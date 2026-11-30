import streamlit as st
import numpy as np
import pandas as pd
from quant import black_scholes,simulate,risk
st.set_page_config(page_title='QuantLab',layout='wide')
st.title('QuantLab | Quantitative Finance')
st.caption('Educational model · simulated data · not investment advice')
s=st.sidebar.number_input('Spot price (£)',min_value=1.,value=100.)
k=st.sidebar.number_input('Strike (£)',min_value=1.,value=100.)
t=st.sidebar.slider('Maturity (years)',.1,3.,1.)
sigma=st.sidebar.slider('Annual volatility',.01,1.,.2)
r=st.sidebar.slider('Risk-free rate',-.05,.15,.04)
mu=st.sidebar.slider('Assumed physical drift',-.2,.3,.08)
a,b=st.tabs(['Option pricing','Risk analytics'])
with a:
    call,put=black_scholes(s,k,t,r,sigma)
    p=simulate(s,r,sigma,t,paths=10000); payoff=np.exp(-r*t)*np.maximum(p[-1]-k,0)
    c=st.columns(3); c[0].metric('Black–Scholes call',f'£{call:.3f}'); c[1].metric('Black–Scholes put',f'£{put:.3f}'); c[2].metric('Monte Carlo call',f'£{payoff.mean():.3f}')
    se=payoff.std(ddof=1)/np.sqrt(len(payoff)); st.write(f'Monte Carlo 95% CI: £{payoff.mean()-1.96*se:.3f} – £{payoff.mean()+1.96*se:.3f}')
with b:
    p=simulate(s,mu,sigma,t); v,e=risk(s-p[-1]); c=st.columns(2); c[0].metric('95% VaR per share',f'£{v:.2f}'); c[1].metric('95% Expected Shortfall',f'£{e:.2f}')
    st.line_chart(pd.DataFrame(p[:,:30],index=np.linspace(0,t,len(p))))
    st.caption('Physical-measure GBM scenarios, not forecasts. Risk horizon equals maturity.')
    counts,edges=np.histogram(s-p[-1],bins=40); st.bar_chart(pd.DataFrame({'count':counts},index=(edges[:-1]+edges[1:])/2))
