import streamlit as st
import numpy as np
import pandas as pd
from quantlab.core import black_scholes,simulate,monte_carlo,finite_difference,portfolio,expected_shortfall
from quantlab.research import synthetic_returns,forecast
from quantlab.market import yahoo_returns
st.set_page_config(page_title='QuantLab',page_icon='📈',layout='wide')
st.title('QuantLab / Research terminal')
st.caption('Quantitative finance • reproducible experiments • educational use only')
with st.sidebar:
    st.header('Market assumptions')
    s=st.number_input('Spot (£)',1.,10000.,100.); k=st.number_input('Strike (£)',1.,10000.,100.)
    t=st.slider('Horizon (years)',.1,3.,1.); sigma=st.slider('Annual volatility',.05,.8,.2); r=st.slider('Risk-free rate',-.05,.15,.04); mu=st.slider('Physical drift',-.2,.3,.08)
    seed=st.number_input('Random seed',0,100000,42)
    source=st.radio('Portfolio / ML data', ['Synthetic', 'Yahoo Finance history', 'Upload returns CSV'])
    tickers=st.text_input('Yahoo tickers (comma-separated)', 'AAPL, MSFT, GOOGL') if source=='Yahoo Finance history' else ''
    upload=st.file_uploader('Daily decimal returns CSV',type='csv') if source=='Upload returns CSV' else None
returns=synthetic_returns(seed=seed)
if source=='Yahoo Finance history':
    try:
        @st.cache_data(ttl=3600,show_spinner=False)
        def historical(symbols):
            return yahoo_returns(symbols)
        returns=historical(tuple(tickers.split(',')))
    except Exception as exc:
        st.error(f'Historical data could not be loaded: {exc}'); st.stop()
if source=='Upload returns CSV':
    if upload is None:
        st.info('Upload a CSV with 200+ daily rows and at least two numerical asset-return columns.'); st.stop()
if upload is not None:
    try:
        returns=pd.read_csv(upload).select_dtypes(include='number').dropna()
        if len(returns)<200 or returns.shape[1]<2 or returns.shape[1]>8 or not np.isfinite(returns).all().all() or (returns<=-1).any().any(): raise ValueError('Provide ≥200 rows, ≥2 numeric return columns, finite returns > -1')
    except Exception as exc: st.error(str(exc)); st.stop()
st.info({'Synthetic':'Data: seeded synthetic returns  -  not market observations.', 'Yahoo Finance history':'Data: Yahoo Finance adjusted historical daily close returns  -  not a real-time feed.', 'Upload returns CSV':'Data: user uploaded historical returns.'}[source])
a,b,c,d,e=st.tabs(['Derivatives','Market risk','Portfolio','ML research','Methodology'])
with a:
    call,put=black_scholes(s,k,t,r,sigma); mc,se=monte_carlo(s,k,t,r,sigma,seed=seed); fd=finite_difference(s,k,t,r,sigma)
    for col,label,value in zip(st.columns(4),['Analytic call','Analytic put','Monte Carlo call','PDE call'],[call,put,mc,fd]): col.metric(label,f'£{value:.3f}')
    st.write(f'Monte Carlo 95% confidence interval: £{mc-1.96*se:.3f} to £{mc+1.96*se:.3f}')
    st.dataframe(pd.DataFrame({'Paths':[1000,5000,20000,50000],'Absolute error':[abs(monte_carlo(s,k,t,r,sigma,n,seed)[0]-call) for n in [1000,5000,20000,50000]]}))
    st.line_chart(pd.DataFrame({'Call':[black_scholes(x,k,t,r,sigma)[0] for x in np.linspace(s*.3,s*2,100)]},index=np.linspace(s*.3,s*2,100)))
with b:
    confidence=st.slider('Confidence',.90,.99,.95); p=simulate(s,mu,sigma,t,paths=5000,seed=seed); losses=s-p[-1]; v=np.quantile(losses,confidence); es=expected_shortfall(losses,confidence)
    x,y=st.columns(2); x.metric('VaR per share',f'£{v:.2f}'); y.metric('Expected shortfall',f'£{es:.2f}')
    st.line_chart(pd.DataFrame(p[:,:25],index=np.linspace(0,t,len(p))))
    counts,edges=np.histogram(losses,bins=40); st.bar_chart(pd.DataFrame({'Frequency':counts},index=(edges[1:]+edges[:-1])/2)); st.download_button('Export simulated losses',pd.DataFrame({'loss':losses}).to_csv(index=False),'losses.csv')
with c:
    try:
        w,(ret,vol,sharpe),means,cov=portfolio(returns,r); x,y,z=st.columns(3); x.metric('Annual return',f'{ret:.2%}'); y.metric('Annual volatility',f'{vol:.2%}'); z.metric('Sharpe ratio',f'{sharpe:.2f}')
        st.bar_chart(pd.Series(w,index=returns.columns,name='Weight')); st.line_chart((1+returns).cumprod()); st.caption('In sample long only maximum Sharpe allocation; not an investment recommendation.')
        weights=np.random.default_rng(seed).dirichlet(np.ones(len(w)),2000); cloud=pd.DataFrame({'Volatility':np.sqrt(np.einsum('ij,jk,ik->i',weights,cov,weights)),'Return':weights@means}); st.scatter_chart(cloud,x='Volatility',y='Return'); st.caption('Random feasible portfolios (not the exact efficient frontier).')
    except Exception as exc: st.warning(str(exc))
with d:
    asset=st.selectbox('Asset',returns.columns); out,scores=forecast(returns[asset]); st.line_chart(out); st.dataframe(scores); st.caption('Chronological holdout with 21 day purge; target is next 21 trading days realized volatility. No claim of predictive superiority.'); st.download_button('Export holdout predictions',out.to_csv(),'predictions.csv')
with e:
    st.markdown('### Research assumptions\nEuropean options without dividends; constant rates and volatility. Risk uses physical drift, pricing uses risk-neutral drift. Portfolio moments are annualised using 252 trading days. ML uses only past rolling volatility features. Synthetic experiments do not establish real-world performance.')
