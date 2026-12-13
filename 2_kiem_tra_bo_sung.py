import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
df=pd.read_csv('/home/user/work/feng27_17run.csv')
Y=df.Y
print("mean",Y.mean().round(4),"sd",Y.std().round(4),"median",Y.median())
for m in ['linear','lower','higher','midpoint','nearest','hazen','weibull']:
    print(m, np.percentile(Y,[25,75],method=m))
for k in ['x1','x2','x3']: print(k, df.groupby(k).Y.mean().round(3).tolist())
pred=np.array([1.1,4.17,4.17,3.12,4.17,1.0,3.8,3.04,3.68,3.28,3.11,4.17,3.88,1.25,4.17,1.44,2.95])
e=pred-Y; print("r",np.corrcoef(pred,Y)[0,1].round(4),"RMSE",np.sqrt((e**2).mean()).round(4),"MAE",e.abs().mean().round(4),"max%",(e/Y*100).round(1).tolist())
# VIF variants raw
def build(s1,s2,s3):
    r=pd.DataFrame({'X1':s1,'X2':s2,'X3':s3})
    r['X1X2']=r.X1*r.X2;r['X1X3']=r.X1*r.X3;r['X2X3']=r.X2*r.X3
    for a in ['X1','X2','X3']: r[a+'sq']=r[a]**2
    return r
for lab,(a,b,c) in {'g/L,%,C':(df.Suc_gL,df.Inoc,df['T']),'%w/v,%,C':(df.Suc_gL/10,df.Inoc,df['T'])}.items():
    r=build(a,b,c); X=sm.add_constant(r).values
    print(lab,[round(vif(X,i),1) for i in range(1,10)])
    print(lab,'noconst',[round(vif(r.values,i),1) for i in range(9)])
# LOF alt for B with true replicates
fit=smf.ols('Y~x1+x3+x1:x3+I(x1**2)+I(x3**2)',df).fit()
sspe=0.1703; dfpe=4; m=13; dflof=m-6; sslof=fit.ssr-sspe
F=(sslof/dflof)/(sspe/dfpe); print("B LOF vs true reps: SSlof",round(sslof,4),"df",dflof,"F",round(F,3),"p",round(1-stats.f.cdf(F,dflof,dfpe),4))
fit=smf.ols('Y~x1+x3+I(x3**2)',df).fit(); sslof=fit.ssr-sspe; dflof=13-4
F=(sslof/dflof)/(sspe/dfpe); print("B2 LOF vs true reps: F",round(F,3),"p",round(1-stats.f.cdf(F,dflof,dfpe),4))
# 5-fold CV repeated for B, B2, C, M3
import warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(2026)
for f in ['Y~x1+x3','Y~x1+x3+x1:x3+I(x1**2)+I(x3**2)','Y~x1+x3+I(x3**2)','Y~x1+x2+x3+I(x3**2)']:
    sc=[]
    for rep in range(200):
        idx=rng.permutation(17); folds=np.array_split(idx,5); sse=0
        for te in folds:
            tr=np.setdiff1d(idx,te); m=smf.ols(f,df.iloc[tr]).fit()
            sse+=((df.Y.iloc[te]-m.predict(df.iloc[te]))**2).sum()
        sc.append(1-sse/((Y-Y.mean())**2).sum())
    print(f,"5fold R2cv median",round(np.median(sc),3),"IQR",np.percentile(sc,[25,75]).round(3))
# block test: x2 group significance, Type III style using all x2 terms; also x2^2 alone partial F
