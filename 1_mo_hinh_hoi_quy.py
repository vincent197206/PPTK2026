import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.anova import anova_lm
Y=[1.02,4.48,4.0,3.2,4.2,1.24,3.63,3.13,3.84,3.12,2.87,3.96,4.05,1.18,4.19,1.35,3.02]
D={1:(0,-1,1),2:(0,0,0),3:(0,0,0),4:(0,1,-1),5:(0,0,0),6:(-1,0,1),7:(-1,1,0),8:(-1,0,-1),9:(1,1,0),
   10:(-1,-1,0),11:(1,0,-1),12:(0,0,0),13:(1,-1,0),14:(0,1,1),15:(0,0,0),16:(1,0,1),17:(0,-1,-1)}
df=pd.DataFrame([dict(run=r,x1=D[r][0],x2=D[r][1],x3=D[r][2],Y=Y[r-1]) for r in range(1,18)])
df['Suc_gL']=80+20*df.x1; df['Inoc']=10+2*df.x2; df['T']=32+2*df.x3
df.to_csv('/home/user/work/feng27_17run.csv',index=False)
print(df.to_string(index=False))
models={
 'A_lin2 (x1,x3)':'Y~x1+x3',
 'A2_lin2+int':'Y~x1+x3+x1:x3',
 'B_RSM2 (x1,x3 bac2)':'Y~x1+x3+x1:x3+I(x1**2)+I(x3**2)',
 'B2_RSM2 rut gon (x1,x3,x3^2)':'Y~x1+x3+I(x3**2)',
 'M1_lin3':'Y~x1+x2+x3',
 'M3 (x1,x2,x3,x3^2)':'Y~x1+x2+x3+I(x3**2)',
 'C_full3 bac2 (M2)':'Y~x1+x2+x3+x1:x2+x1:x3+x2:x3+I(x1**2)+I(x2**2)+I(x3**2)',
}
# pure error from replicate groups
def lof(fit,keys):
    g=df.groupby(keys).Y
    sspe=((df.Y-g.transform('mean'))**2).sum(); m=g.ngroups; dfpe=len(df)-m
    sse=fit.ssr; p=int(fit.df_model)+1; dflof=m-p; sslof=sse-sspe
    F=(sslof/dflof)/(sspe/dfpe) if dflof>0 else np.nan
    return sspe,dfpe,sslof,dflof,F,(1-stats.f.cdf(F,dflof,dfpe) if dflof>0 else np.nan)
res={}
for name,f in models.items():
    fit=smf.ols(f,df).fit(); res[name]=fit
    h=fit.get_influence().hat_matrix_diag; press=((fit.resid/(1-h))**2).sum()
    sst=((df.Y-df.Y.mean())**2).sum()
    sw=stats.shapiro(fit.resid); bp=het_breuschpagan(fit.resid,fit.model.exog)
    keys=['x1','x3'] if 'x2' not in f else ['x1','x2','x3']
    L=lof(fit,keys)
    X=fit.model.exog; vif=[variance_inflation_factor(X,i) for i in range(1,X.shape[1])]
    print(f"\n===== {name}: {f}")
    print(pd.DataFrame({'beta':fit.params,'SE':fit.bse,'t':fit.tvalues,'p':fit.pvalues}).round(4).to_string())
    print(f"n={int(fit.nobs)} p={len(fit.params)} SSE={fit.ssr:.4f} SST={sst:.4f} R2={fit.rsquared:.4f} R2adj={fit.rsquared_adj:.4f} PRESS={press:.4f} R2pred={1-press/sst:.4f} RMSE={np.sqrt(fit.mse_resid):.4f} sigma2={fit.mse_resid:.4f}")
    print(f"F={fit.fvalue:.3f} p_F={fit.f_pvalue:.3g}  AIC={fit.aic:.2f} BIC={fit.bic:.2f}")
    print(f"Shapiro W={sw.statistic:.4f} p={sw.pvalue:.4f} | BP LM={bp[0]:.3f} p={bp[1]:.4f} (F={bp[2]:.3f} p={bp[3]:.4f})")
    print(f"LOF: SSpe={L[0]:.4f} dfpe={L[1]} SSlof={L[2]:.4f} dflof={L[3]} F={L[4]:.3f} p={L[5]:.4f}")
    print("VIF:",dict(zip(fit.model.exog_names[1:],np.round(vif,3))))
    print("max|e|=",round(fit.resid.abs().max(),3),"run",int(df.run[fit.resid.abs().idxmax()]))
    if name.startswith('C_'): print("resid:",np.round(fit.resid.values,3).tolist(),"\nfitted:",np.round(fit.fittedvalues.values,3).tolist())
C=res['C_full3 bac2 (M2)']
print("\n== Type I/seq ANOVA full:"); print(anova_lm(C,typ=1).round(4))
print("\n== Type II ANOVA full:"); print(anova_lm(C,typ=2).round(4))
print("\n== Nested F: B_RSM2 (khong x2) vs full (bo x2,x1x2,x2x3,x2^2)")
print(anova_lm(res['B_RSM2 (x1,x3 bac2)'],C))
print("\n== Nested F: A_lin2 vs M1"); print(anova_lm(res['A_lin2 (x1,x3)'],res['M1_lin3']))
print("\n== Nested: B2 vs B"); print(anova_lm(res['B2_RSM2 rut gon (x1,x3,x3^2)'],res['B_RSM2 (x1,x3 bac2)']))
print("== Nested: A_lin2 vs B"); print(anova_lm(res['A_lin2 (x1,x3)'],res['B_RSM2 (x1,x3 bac2)']))
# t-test / one-way ANOVA on raw Y by inoculum level
g=[df.Y[df.x2==k] for k in (-1,0,1)]
print("\n== One-way ANOVA Y ~ inoc level (raw):",stats.f_oneway(*g))
print("Kruskal:",stats.kruskal(*g))
print("Welch t inoc -1 vs +1:",stats.ttest_ind(g[0],g[2],equal_var=False))
print("means by inoc:",[round(x.mean(),3) for x in g])
c=df.Y[(df.x1==0)&(df.x2==0)&(df.x3==0)]
print("\nCenter: n",len(c),"mean",round(c.mean(),4),"SD",round(c.std(ddof=1),4),"CV%",round(100*c.std(ddof=1)/c.mean(),3),"SSpe",round(((c-c.mean())**2).sum(),4))
# stationary point of B
B=res['B_RSM2 (x1,x3 bac2)'].params
b=np.array([B['x1'],B['x3']]); Bm=np.array([[B['I(x1 ** 2)'],B['x1:x3']/2],[B['x1:x3']/2,B['I(x3 ** 2)']]])
xs=-0.5*np.linalg.solve(Bm,b); ys=B['Intercept']+0.5*xs@b
print("\nB stationary coded",xs.round(4),"-> Suc",round(80+20*xs[0],2),"g/L T",round(32+2*xs[1],3),"C; Yhat",round(ys,4),"eig",np.linalg.eigvalsh(Bm).round(4))
Cp=C.params
b=np.array([Cp['x1'],Cp['x2'],Cp['x3']]);Bm=np.array([[Cp['I(x1 ** 2)'],Cp['x1:x2']/2,Cp['x1:x3']/2],[Cp['x1:x2']/2,Cp['I(x2 ** 2)'],Cp['x2:x3']/2],[Cp['x1:x3']/2,Cp['x2:x3']/2,Cp['I(x3 ** 2)']]])
xs=-0.5*np.linalg.solve(Bm,b);print("C stationary coded",xs.round(4),"Yhat",round(Cp['Intercept']+0.5*xs@b,4))
# VIF in raw units, full model
raw=pd.DataFrame({'X1':df.Suc_gL,'X2':df.Inoc,'X3':df['T']})
for a,bb in [('X1','X2'),('X1','X3'),('X2','X3')]: raw[a+bb]=raw[a]*raw[bb]
for a in ['X1','X2','X3']: raw[a+'sq']=raw[a]**2
Xr=sm.add_constant(raw); print("\nVIF raw full:",{c:round(variance_inflation_factor(Xr.values,i),1) for i,c in enumerate(Xr.columns) if i>0})
raw2=raw[['X1','X3','X1X3','X1sq','X3sq']];Xr=sm.add_constant(raw2); print("VIF raw 2var RSM:",{c:round(variance_inflation_factor(Xr.values,i),1) for i,c in enumerate(Xr.columns) if i>0})
# 5-fold CV not needed; LOOCV = PRESS
