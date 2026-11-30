"""Reproducible command-line pricing benchmark."""
from quantlab.core import black_scholes,monte_carlo,finite_difference
if __name__ == "__main__":
    s,k,t,r,sigma=100,100,1,.04,.2
    analytic,_=black_scholes(s,k,t,r,sigma)
    mc,se=monte_carlo(s,k,t,r,sigma)
    pde=finite_difference(s,k,t,r,sigma)
    print(f"Black–Scholes: {analytic:.6f}")
    print(f"Monte Carlo:   {mc:.6f} (SE {se:.6f})")
    print(f"Implicit PDE:  {pde:.6f}")
