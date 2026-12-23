import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from io import StringIO
from dataclasses import dataclass
if Path('runtime/tcl').is_dir():
    os.environ['TCL_LIBRARY']='runtime/tcl/tcl8.6'
    os.environ['TK_LIBRARY']='runtime/tcl/tk8.6'
from concurrent.futures import CancelledError, ThreadPoolExecutor
from queue import SimpleQueue
from statistics import mean
from threading import Event
import numpy as np
from scipy.optimize import curve_fit
from sklearn.model_selection import ShuffleSplit, LeaveOneOut
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib as mpl
from scipy.stats import gaussian_kde, t as student_t
from matplotlib.figure import Figure
mpl.rcParams['svg.fonttype']='none'

def draw_mae(ax,headers,body,unit='K'):
    ax.clear()
    cols=mae_columns(headers)
    values=np.asarray(body)[:,cols]
    xmax=round(values.max())+2
    colors=mpl.colormaps['Set2'].colors
    for i,y in enumerate(values.T):
        color=colors[i%len(colors)]
        if np.ptp(y)>0:
            kde=gaussian_kde(y)
            tail=3*np.sqrt(kde.covariance.item())
            x=np.linspace(y.min()-tail,y.max()+tail,400)
            density=kde(x)
            half=.4*density/density.max()
            ax.fill_between(x,i-half,i+half,color=color)
        q1,med,q3=np.percentile(y,[25,50,75])
        span=1.5*(q3-q1)
        inside=y[(y>=q1-span)&(y<=q3+span)]
        ax.hlines(i,inside.min(),inside.max(),color='#313941',lw=1.4)
        ax.hlines(i,q1,q3,color='#313941',lw=7)
        ax.plot(med,i,'o',mfc='white',mec='#313941',ms=5)
        ax.text(1.015,i,f'{med:.3f}',transform=ax.get_yaxis_transform(),va='center')
    ax.text(1.015,1.02,f'Median ({unit})',transform=ax.transAxes,fontsize=9)
    ax.set_yticks(range(values.shape[1]),[h[4:].rsplit(' (',1)[0] for h in headers[cols]])
    ax.set(xlim=(0,xmax),ylim=(values.shape[1]-.5,-.5),xlabel=f'MAE ({unit})',
           ylabel='Calibration Model',title='Temperature MAE Distribution')
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.3)

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

forms=['a exp(b/T)','a exp(b/T) + c','a exp(b T) + c','a T + b']
defaults=[(518,534,542,560,0),(518,534,650,675,0)]
def offset_for(unit):
    return {'K':0.,'°C':273.15}[unit]

def formulas(unit):
    return [f.replace('/T','/(T+273.15)') if unit=='°C' else f for f in forms]

def read(path,source_unit='K',unit='K',subtract_baseline=False):
    d=np.genfromtxt(path,delimiter=',',encoding='utf-8-sig')
    if d.ndim!=2 or min(d.shape)<3 or d.shape[1]<7:
        raise ValueError('Expected wavelengths down column one and at least six temperatures across row one.')
    d[0,0]=0
    d[0,1:]+=offset_for(source_unit)-offset_for(unit)
    if not np.isfinite(d).all() or min(d[0,1:])<=-offset_for(unit) or np.any(np.diff(d[1:,0])<=0):
        raise ValueError('Use finite numbers, temperatures above absolute zero and increasing wavelengths.')
    if subtract_baseline:
        intensities=d[1:,1:]
        intensities-=intensities.min(axis=0)
    return d[1:,0],d[0,1:],d[1:,1:].T

def read_custom(filename,t,source_unit='K',unit='K'):
    if not filename:
        raise ValueError('Choose a CSV file.')
    with open(filename,encoding='utf-8-sig',newline='') as stream:
        rows=[r for r in csv.reader(stream) if r]
    if not rows or any(len(r)!=2 for r in rows):
        raise ValueError('Expected two columns: temperature and parameter.')
    def numeric(value):
        try: float(value)
        except ValueError: return False
        return True
    if all(v.strip() and not numeric(v) for v in rows[0]):
        rows.pop(0)
    if len(rows)!=len(t):
        raise ValueError(f'Temperature mismatch. Expected {len(t)} rows, found {len(rows)}.')
    values=np.asarray(rows,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Both columns must contain finite numbers.')
    temps=values[:,0]+(offset_for(source_unit)-offset_for(unit))
    # Preserve occurrence order for replicate measurements at the same temperature.
    src=np.argsort(temps,kind='stable')
    dst=np.argsort(t,kind='stable')
    mismatch=np.flatnonzero(~np.isclose(temps[src],t[dst],rtol=0,atol=1e-8))
    if mismatch.size:
        i=mismatch[0]
        raise ValueError(f'Temperature mismatch. Expected {t[dst[i]]:.12g} {unit}, found {temps[src[i]]:.12g} {unit}.')
    aligned=np.empty(len(t))
    aligned[dst]=values[src,1]
    return aligned

def split_indices(t,n,seed):
    if n<1:
        raise ValueError('Enter a positive split count.')
    def sort(i): return i[np.argsort(t[i])]
    for j,(train,test) in enumerate(ShuffleSplit(n_splits=n,test_size=.2,random_state=seed).split(t[2:-2])):
        tr=sort(np.r_[0,1,len(t)-2,len(t)-1,train+2])
        te=sort(test+2)
        yield j,tr,te

@dataclass(frozen=True)
class RunInputs:
    source: Path
    raw: bytes
    n: int
    seed: int
    source_unit: str
    unit: str
    baseline: bool

def export_splits(source,destination,n,seed,source_unit='K',unit='K',subtract_baseline=False,*,raw=None):
    source=Path(source)
    if raw is None: raw=source.read_bytes()
    text=raw.decode('utf-8-sig')
    w,t,spectra=read(StringIO(text),source_unit,unit,subtract_baseline)
    rows=[row for row in csv.reader(StringIO(text)) if row]
    if len(rows)!=len(w)+1 or any(len(row)!=len(t)+1 for row in rows):
        raise ValueError('Expected a rectangular CSV with one temperature header row.')
    if subtract_baseline:
        for row,values in zip(rows[1:],spectra.T):
            row[1:]=list(map(str,values))
    if source_unit!=unit:
        from decimal import Decimal
        delta=Decimal('273.15') if unit=='K' else Decimal('-273.15')
        rows[0][1:]=[str(Decimal(value)+delta) for value in rows[0][1:]]
    encoding='utf-8-sig' if raw.startswith(bytes.fromhex('efbbbf')) else 'utf8'
    newline='\r\n' if '\r\n' in text else '\n'
    base=Path(destination)/f'{source.stem}_splits_{n}_seed_{seed}_{'C' if unit=='°C' else 'K'}'
    folder=None
    for j,tr,te in split_indices(t,n,seed):
        if folder is None:
            folder=base
            suffix=1
            while folder.exists():
                suffix+=1
                folder=base.with_name(f'{base.name}_{suffix}')
            folder.mkdir()
        for subset,indices in [('train',tr),('test',te)]:
            cols=[0,*(indices+1)]
            with (folder/f'split_{j:03d}_{subset}.csv').open('x',encoding=encoding,newline='') as stream:
                writer=csv.writer(stream,lineterminator=newline)
                writer.writerows([row[i] for i in cols] for row in rows)
    return folder

def calibrate(t,y,tr,m,unit='K'):
    x=1/(t+offset_for(unit)) if m<2 else t
    u,v=x[tr],y[tr]
    if len(np.unique(u))<3 or np.ptp(v)==0:
        raise ValueError('Need distinct temperatures and a varying parameter.')
    if m==3:
        a,b=np.polyfit(u,v,1)
        c=''
        fit=a*u+b
        pred=(y-b)/a
    else:
        if m==0:
            if min(y)<=0: raise ValueError('Exponential fit needs positive values.')
            slope,i=np.polyfit(u,np.log(v),1)
            def mono(x,a,b): return a*np.exp(b*x)
            a,b=curve_fit(mono,u,v,p0=[np.exp(i),slope],maxfev=10000)[0]
            c=0.
            fit=mono(u,a,b)
        else:
            # Center and scale the exponent for stable offset fits.
            z=(u-u.mean())/np.ptp(u)
            def offset(z,h,k,c): return h*np.exp(k*z)+c
            candidates=[]
            for k in (-1,1):
                h,c=np.polyfit(np.exp(k*z),v,1)
                try:
                    p=curve_fit(offset,z,v,p0=[h,k,c],maxfev=12000)[0]
                    candidates.append((np.linalg.norm(offset(z,*p)-v),p))
                except (RuntimeError,FloatingPointError): pass
            if not candidates: raise ValueError('Offset fit failed to converge.')
            h,k,c=min(candidates,key=lambda pair:pair[0])[1]
            b=k/np.ptp(u)
            a=h*np.exp(-b*u.mean())
            fit=offset(z,h,k,c)
        log=np.log((y-c)/a)
        pred=b/log-offset_for(unit) if m<2 else log/b
        if not m: c=''
    if not np.isfinite(pred).all(): raise ValueError('Invalid inverse fit.')
    return pred,[a,b,c,r2_score(v,fit)]

def pls_mask(w,bounds):
    if bounds is None:
        return np.ones(w.size,dtype=bool)
    low,high=bounds
    if not w[0]<=low<high<=w[-1]:
        raise ValueError(f'Choose increasing PLS bounds within {w[0]:g}–{w[-1]:g} nm.')
    mask=(w>=low)&(w<=high)
    if not mask.any():
        raise ValueError('No measured wavelengths in the selected PLS interval.')
    return mask

def mae_columns(headers):
    return slice(1,-1 if headers[-1]=='PLS_n_comp' else None)

def mean_row(headers,body):
    means=np.mean(np.asarray(body)[:,mae_columns(headers)],axis=0)
    return ['Mean',*means]+([''] if headers[-1]=='PLS_n_comp' else [])

def fit_pls(X,y,count):
    """Fit on private training arrays, which PLS centers in place."""
    model=PLSRegression(n_components=count,scale=False,copy=False).fit(X,y)
    # Ignore unused columns when PLS stopped early after explaining all of y.
    # Scores at roundoff scale indicate exhausted spectral variation. Using
    # these components can produce huge but finite predictions.
    used=len(model.n_iter_)
    if used>1:
        norms=np.linalg.norm(model.x_scores_[:,:used],axis=0)
        tol=np.finfo(norms.dtype).eps*max(X.shape)*norms.max()
        unstable=np.flatnonzero(norms<=tol)
        if unstable.size:
            raise ValueError(f'Component {unstable[0]+1} has negligible spectral variation.')
    return model

def pls_loo_scores(X,y,limit,cancel=None):
    """Leave-one-out MAE for each prefix of a single-target PLS fit."""
    count=min(limit,len(y)-2,X.shape[1])
    errors=np.empty((len(y),count))
    for train,test in LeaveOneOut().split(X):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        # Advanced indexing gives private copies. PLS centers both arrays
        # using only this fold's training rows, even with scaling disabled.
        model=fit_pls(X[train],y[train],count)
        # PLS extracts components sequentially. Each score times its target
        # loading adds the next component's contribution to the prediction.
        contributions=model.transform(X[test])[0]*model.y_loadings_[0]
        predicted=model.intercept_[0]+np.cumsum(contributions)
        errors[test]=np.abs(predicted-y[test])
    scores=errors.mean(axis=0)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite cross-validation scores.')
    return scores

def mlr_pvalues(reg, X, y):
    """Two-sided OLS slope tests conditional on the fitted temperature predictors."""
    p=np.full(X.shape[1],np.nan)
    rank=reg.rank_
    df=len(y)-rank-1  # intercept
    if df<=0 or rank==0:
        return p
    residual_norm=np.linalg.norm(y-reg.predict(X))
    if residual_norm<=np.finfo(float).eps*max(X.shape)*np.linalg.norm(y):
        return p
    # Centering accounts for the intercept. Use the same rank as LinearRegression.
    _,s,vt=np.linalg.svd(X-X.mean(axis=0),full_matrices=False)
    basis=vt[:rank]
    se=residual_norm/np.sqrt(df)*np.linalg.norm(basis/s[:rank,None],axis=0)
    # A slope is identifiable only if its coordinate lies in the row space.
    null_component=np.eye(X.shape[1])-basis.T@basis
    valid=(np.linalg.norm(null_component,axis=0)<1e-10)&(se>0)
    p[valid]=2*student_t.sf(np.abs(reg.coef_[valid])/se[valid],df)
    return p

def mlr_summary(headers,body):
    for i in range(1,len(headers)-2,2):
        name=headers[i]
        values=[row[i+1] for row in body if np.isfinite(row[i+1])]
        if not values:
            yield f'{name} = N/A',False
            continue
        p=mean(values)
        text=f'{name} = {p:.8g}'
        if len(values)<len(body):
            text+=f' ({len(values)} of {len(body)} splits)'
        if p>0.05:
            text+=f'    the parameter {name} p-value exceeds 0.05'
        yield text,p>0.05

def mlr_coefficients(row):
    # The export pairs each slope with its p-value. Show only slopes in the table.
    return [row[0],*row[1:-2:2],*row[-2:]]

def analyze(data,n,seed,rows,selected,limit,bounds=None,unit='K',use_mlr=True,use_pls=True,custom=(),
            *,cancel=None,progress=None):
    w,t,X=data
    if use_mlr and not selected: raise ValueError('Choose at least one MLR input or disable MLR.')
    if use_pls:
        if limit<1: raise ValueError('Choose a positive PLS component count.')
        spectra=X[:,pls_mask(w,bounds)]
    def area(l,r):
        mask=(w>=l)&(w<=r)
        if mask.sum()<2: raise ValueError(f'Band {l} to {r} needs at least two wavelengths.')
        return np.trapezoid(X[:,mask].T,x=w[mask],axis=0)
    names=[f'LIR{i+1}' for i in range(len(rows))]
    with np.errstate(all='raise',under='ignore'):
        ratios=[area(l,r)/area(s,e) for l,r,s,e,m in rows]
    models=[row[-1] for row in rows]
    reserved={name.casefold() for name in [*names,'All models','MLR','PLS','Split',f'Intercept ({unit})',f'MAE ({unit})']}
    for name,y,model in custom:
        if not name.strip() or name.casefold() in reserved:
            raise ValueError(f'Choose a unique, nonempty parameter name instead of "{name}".')
        reserved.add(name.casefold())
        names.append(name)
        ratios.append(y)
        models.append(model)
    predictions=[]
    cal,mlr,pls,errors=[],[],[],[]
    for j,tr,te in split_indices(t,n,seed):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        if progress is not None:
            progress(j+1)
        def mae(p): return np.mean(abs(p-t[te]))
        features=[]
        for name,y,m in zip(names,ratios,models):
            try:
                with np.errstate(divide='raise',invalid='raise',over='raise'):
                    pred,params=calibrate(t,y,tr,m,unit)
            except Exception as exc:
                raise ValueError(f'Split {j}, {name} cannot be calibrated or inverted. Check data and model. {exc}') from exc
            features.append(pred)
            cal.append([j,name,formulas(unit)[m],*params])
        outputs=dict(zip(names,features))
        if use_mlr:
            F=np.column_stack(features)[:,selected]
            reg=LinearRegression().fit(F[tr],t[tr])
            ml_pred=reg.predict(F)
            lm=mae(ml_pred[te])
            pvalues=mlr_pvalues(reg,F[tr],t[tr])
            mlr.append([j,*[v for pair in zip(reg.coef_,pvalues) for v in pair],reg.intercept_,lm])
            outputs['MLR']=ml_pred
        if use_pls:
            try:
                with np.errstate(divide='raise',invalid='raise',over='raise'):
                    train_X,train_y=spectra[tr],t[tr]
                    scores=pls_loo_scores(train_X,train_y,limit,cancel)
                    k=int(np.argmin(scores))+1
                    pls_pred=fit_pls(train_X,train_y,k).predict(spectra).ravel()
                    if not np.isfinite(pls_pred).all():
                        raise ValueError('Non-finite predictions.')
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                raise ValueError(f'Split {j}, PLS fit failed. Check spectral variation and try fewer components. {exc}') from exc
            pm=mae(pls_pred[te])
            outputs['PLS']=pls_pred
            pls.append([j,k,min(scores),pm,*scores])
        predictions.append((t,tr,te,outputs))
        errors.append([j,*[mae(y[te]) for y in outputs.values()]]+([k] if use_pls else []))
    return [(['Split','Parameter' if custom else 'Ratio',f'Function (T in {unit})','a','b','c','R²'],cal),
            (['Split',*[h for i in selected for h in (names[i],f'{names[i]} p-value')],
              f'Intercept ({unit})',f'MAE ({unit})'] if use_mlr else [],mlr),
            (['Split','Best LV',f'LOO MAE ({unit})',f'Test MAE ({unit})',*[f'CV {i+1} LV ({unit})' for i in range(len(scores))]] if use_pls else [],pls),
            (['Split',*[f'MAE_{s} ({unit})' for s in outputs]]+(['PLS_n_comp'] if use_pls else []),errors)],predictions

def draw_predictions(fig,split,record,choice,unit='K'):
    t,tr,te,outputs=record
    names=list(outputs) if choice=='All models' else [choice]
    cols=1 if len(names)==1 else 2
    rows=(len(names)+cols-1)//cols
    fig.clear()
    for i,name in enumerate(names):
        ax=fig.add_subplot(rows,cols,i+1)
        y=outputs[name]
        lo=min(t.min(),y.min())
        hi=max(t.max(),y.max())
        pad=(hi-lo)*.05
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',color='#85939b',lw=1)
        ax.plot(t[tr],y[tr],'o',color='#1565d8',ms=4,label='Training')
        ax.plot(t[te],y[te],'s',color='#d62232',ms=5,label='Test')
        ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad))
        ax.set_title(f'{name} | Split {split}',fontsize=11)
        ax.grid(alpha=.2)
        ax.legend(loc='upper left',fontsize=8,frameon=False,ncol=2)
    fig.supxlabel(f'Set temperature ({unit})',fontsize=11)
    fig.supylabel(f'Predicted temperature ({unit})',fontsize=11)

def coefficient_shares(rows,split=None):
    weights=np.abs(np.asarray(rows,dtype=float)[:,1:-2:2])
    if split is not None:
        weights=weights[[split]]
    totals=weights.sum(axis=1)
    valid=totals>0
    if not valid.any():
        return None
    return (weights[valid]/totals[valid,None]).mean(axis=0)

def gui():
    if os.name=='nt':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('SpectraSplit.Desktop')
    root=tk.Tk()
    root.title('Spectra-Split')
    if os.name=='nt':
        root.iconbitmap(default=str(Path(__file__).resolve().with_name('Spectra-Split.ico')))
    root.geometry('1050x750')
    style=ttk.Style()
    style.theme_use('clam')
    style.configure('.',font=('Segoe UI',10))
    style.configure('Treeview',rowheight=26,background='white')
    style.configure('TNotebook.Tab',padding=(8,9))
    # Clear Clam's asymmetric selected padding so only the tab colors change.
    style.map('TNotebook.Tab',padding=[],background=[('selected','#165967')],foreground=[('selected','white')])
    bar=tk.Frame(root,bg='#153747',padx=16,pady=12)
    bar.pack(fill='x')
    tk.Label(bar,text='SPECTRA-SPLIT',font=('Segoe UI',16,'bold'),bg='#153747',fg='white').pack(side='left')
    status=tk.StringVar()
    tk.Label(bar,textvariable=status,bg='#153747',fg='#bcebe6').pack(side='left',padx=20)
    run=ttk.Button(bar,text='Run analysis',command=lambda:start())
    run.pack(side='right')
    stop=Event()
    def cancel_run():
        stop.set()
        cancel_button.configure(state='disabled')
        status.set('Cancelling analysis...')
    cancel_button=ttk.Button(bar,text='Cancel',command=cancel_run,state='disabled')
    cancel_button.pack(side='right',padx=6)
    book=ttk.Notebook(root)
    book.pack(fill='both',expand=True,padx=12,pady=12)
    tabs=[]
    for title in ['Data selection & split','LIR calibration','MLR analysis','PLS analysis','Temperature MAE','Predictions']:
        page=ttk.Frame(book,padding=12)
        book.add(page,text=title)
        tabs.append(page)
    custom_page=ttk.Frame(book,padding=12)
    book.insert(tabs[2],custom_page,text='Custom parameter')
    custom_rows=[]
    def line(page):
        f=ttk.Frame(page)
        f.pack(fill='x',pady=4)
        return f
    def label(f,s):
        ttk.Label(f,text=s).pack(side='left',padx=6)
    def button(f,s,fn):
        b=ttk.Button(f,text=s,command=fn)
        b.pack(side='left',padx=4)
        return b
    revision=0
    result=None
    completed=None
    def dirty(*args):
        nonlocal revision
        revision+=1
        stop.set()
        cancel_button.configure(state='disabled')
        status.set('Settings changed   /   Showing last completed analysis' if result
                   else 'Settings changed   /   Run analysis')
    def field(f,title,val,width=8):
        if title: label(f,title)
        v=tk.StringVar(value=val)
        ttk.Entry(f,textvariable=v,width=width).pack(side='left',padx=3,expand=width>30,fill='x')
        v.trace_add('write',dirty)
        return v
    def plot(page):
        fig=Figure(figsize=(7,3),dpi=100,layout='constrained')
        canvas=FigureCanvasTkAgg(fig,page)
        canvas.get_tk_widget().pack(fill='both',expand=True,pady=6)
        return fig,fig.subplots()
    f=line(tabs[0])
    path=field(f,'CSV','',48)
    def browse():
        p=filedialog.askopenfilename(filetypes=[('Spectral CSV','*.csv')])
        if p:
            path.set(p)
            preview()
    button(f,'Browse…',browse)
    button(f,'Preview',lambda:preview())
    def csv_path():
        if not path.get().strip():
            raise ValueError('Select a CSV file to begin.')
        return Path(path.get())
    def capture_inputs():
        source=csv_path()
        return RunInputs(source,source.read_bytes(),int(count.get()),int(seed.get()),
                         source_unit.get(),unit.get(),baseline.get())
    def export_data(inputs=None):
        destination=filedialog.askdirectory(title='Choose a parent folder for the split CSV files')
        if not destination: return
        try:
            inputs=inputs or capture_inputs()
            n=inputs.n
            folder=export_splits(inputs.source,destination,n,inputs.seed,inputs.source_unit,
                                 inputs.unit,inputs.baseline,raw=inputs.raw)
            messagebox.showinfo('Split export',f'Saved {n} training and {n} test CSV files in\n{folder}')
        except Exception as exc:
            messagebox.showerror('Split export',str(exc))
    button(f,'Export all splits?',export_data)
    f=line(tabs[0])
    count=field(f,'Splits',10)
    seed=field(f,'Seed',42)
    label(f,'Test set uses 20% of interior samples. First and last two stay in training.')
    unit=tk.StringVar(value='K')
    source_unit=tk.StringVar(value='K')
    def change_units(*args):
        dirty()
        for _,_,_,combo,_ in rows:
            index=combo.current()
            combo.configure(values=formulas(unit.get()))
            combo.current(index)
        for item in custom_rows:
            combo=item['model']
            index=combo.current()
            combo.configure(values=formulas(unit.get()))
            combo.current(index)
        lir_hint.configure(text=f'Inclusive limits in nm. T in {unit.get()}. Reciprocal fits use absolute temperature.')
        preview()
    f=line(tabs[0])
    for title,var in [('CSV temperatures',source_unit),('Analysis and exports',unit)]:
        label(f,title)
        selector=ttk.Combobox(f,textvariable=var,values=['K','°C'],state='readonly',width=5)
        selector.pack(side='left',padx=4)
        selector.bind('<<ComboboxSelected>>',change_units)
    label(f,'K = Kelvin     °C = Celsius')
    label(line(tabs[0]),'CSV layout   /   Temperatures across row 1, wavelengths in nm down column 1, intensities inside.')
    baseline=tk.BooleanVar(value=False)
    def change_baseline():
        dirty()
        preview()
    ttk.Checkbutton(line(tabs[0]),text='Subtract baseline (minimum of each intensity column)',
                    variable=baseline,command=change_baseline).pack(side='left')
    info=ttk.Label(tabs[0])
    info.pack(anchor='w',pady=6)
    fig,ax=plot(tabs[0])
    wavelengths=None
    def display(data,strict=False):
        nonlocal wavelengths
        w,t,X=data
        wavelengths=w
        custom=validate_custom(t,strict)
        pls_ax.clear()
        pls_ax.plot(w,X.T,color='#27546d',alpha=.28,lw=.8)
        pls_ax.set(xlim=(w[0],w[-1]),xlabel='Wavelength (nm)',ylabel='Intensity')
        redraw_range()
        band_ax.clear()
        band_ax.plot(w,X.T,color='#27546d',alpha=.28,lw=.8)
        band_ax.set(xlim=(w.min(),w.max()),xlabel='Wavelength (nm)',ylabel='Intensity')
        reset_zoom((band_ax.get_xlim(),band_ax.get_ylim()))
        shade()
        ax.clear()
        for y,temp in zip(X,t):
            ax.plot(w,y,color=__import__('matplotlib').colormaps['viridis']((temp-t.min())/max(np.ptp(t),1)),lw=.9)
        ax.set(xlabel='Wavelength (nm)',ylabel='Intensity')
        info.config(text=f'{len(t)} spectra    •    {len(w)} wavelengths    •    {t.min():g} {unit.get()} (purple) to {t.max():g} {unit.get()} (yellow)')
        fig.canvas.draw_idle()
        return custom
    def preview():
        nonlocal wavelengths
        try: display(read(csv_path(),source_unit.get(),unit.get(),baseline.get()))
        except Exception as e:
            ax.clear()
            wavelengths=None
            validate_custom(None)
            pls_ax.clear()
            redraw_range()
            band_ax.clear()
            reset_zoom(None)
            band_fig.canvas.draw_idle()
            fig.canvas.draw_idle()
            info.config(text=str(e))
    rows=[]
    f=line(tabs[1])
    button(f,'+ Add ratio',lambda:add(defaults[0]))
    def remove():
        if len(rows)>1:
            row,check,*_=rows.pop()
            row.destroy()
            check.destroy()
            shade()
            dirty()
    button(f,'Remove last',remove)
    def export_calibration():
        filename=export_path(tabs[1],'csv')
        if not filename: return
        try:
            headers,body=result[0]
            with open(filename,'w',newline='',encoding='utf-8-sig') as stream:
                csv.writer(stream).writerows([headers,*body])
        except OSError as exc:
            messagebox.showerror('Export',str(exc))
    calibration_csv=button(f,'Export CSV',export_calibration)
    lir_hint=ttk.Label(f,text='Inclusive limits in nm. T in K. Reciprocal fits use absolute temperature.')
    lir_hint.pack(side='left',padx=5)
    label(line(tabs[1]),'Ratio         Numerator (from / to)             Denominator (from / to)            Calibration function')
    holder=ttk.Frame(tabs[1])
    holder.pack(fill='x')
    mlr_enabled=tk.BooleanVar(value=True)
    pls_enabled=tk.BooleanVar(value=True)
    muted='#e4e6e8'
    def toggle_analysis():
        dirty()
        for i,flag in enumerate((mlr_enabled,pls_enabled)):
            active=flag.get()
            state='normal' if active else 'disabled'
            page=tabs[i+2]
            frames=page.winfo_children()
            if page==tabs[2]:
                frames.append(summary_box)
            for frame in frames:
                if not isinstance(frame,ttk.Frame) or frame in (toggles[i].master,pie_bar):
                    continue
                for widget in frame.winfo_children():
                    if isinstance(widget,(ttk.Label,ttk.Entry,ttk.Checkbutton)):
                        widget.configure(state=state)
        for _,entry in edges:
            entry.configure(state='normal' if pls_enabled.get() and not full.get() else 'disabled')
        if not result or not result[1][0]: pie_prompt()
        redraw_range()
    toggles=[]
    for page,name,flag in [(tabs[2],'MLR',mlr_enabled),(tabs[3],'PLS',pls_enabled)]:
        check=ttk.Checkbutton(line(page),text=f'Enable {name} analysis',variable=flag,command=toggle_analysis)
        check.pack(side='left',padx=6)
        toggles.append(check)
    label(line(tabs[2]),'Select calibrated temperature predictors for multiple linear regression.')
    choices=line(tabs[2])
    custom_bar=line(custom_page)
    custom_enabled=tk.BooleanVar(value=False)
    def toggle_custom():
        active=custom_enabled.get()
        add_button.configure(state='normal' if active else 'disabled')
        if active and not custom_rows:
            add_custom()
        for item in custom_rows:
            for widget in item['controls']:
                widget.state(['!disabled' if active else 'disabled'])
            if active:
                item['check'].pack(side='left',padx=8)
            else:
                item['check'].pack_forget()
                item['warning'].configure(text='')
        dirty()
        if active: check_files()
    ttk.Checkbutton(custom_bar,text='Enable custom parameters',variable=custom_enabled,
                    command=toggle_custom).pack(side='left',padx=6)
    add_button=button(custom_bar,'+ Add parameter',lambda:add_custom())
    add_button.configure(state='disabled')
    custom_csv=button(custom_bar,'Export all calibrations (CSV)',export_calibration)
    custom_unit=tk.StringVar(value=source_unit.get())
    custom_units=line(custom_page)
    follow_source=True
    def select_custom_unit(event):
        nonlocal follow_source
        follow_source=False
        if custom_enabled.get():
            dirty()
            check_files()
    def default_custom_unit(*args):
        if follow_source and not any(item['file'] for item in custom_rows):
            custom_unit.set(source_unit.get())
    source_unit.trace_add('write',default_custom_unit)
    for title,var,callback in [('Custom CSV temperatures',custom_unit,select_custom_unit),
                               ('Analysis and exports (all tabs)',unit,change_units)]:
        label(custom_units,title)
        selector=ttk.Combobox(custom_units,textvariable=var,values=['K','°C'],state='readonly',width=5)
        selector.pack(side='left',padx=4)
        selector.bind('<<ComboboxSelected>>',callback)
    label(custom_units,'K = Kelvin     °C = Celsius')
    label(line(custom_page),'CSV columns   /   Temperature in the selected custom CSV unit, then parameter value. Optional header.')
    label(line(custom_page),'Use one row per spectrum. Keep repeated temperatures in measurement order. Select predictors on the MLR tab.')
    area=line(custom_page)
    scroller=tk.Canvas(area,height=210,highlightthickness=0,background=style.lookup('TFrame','background'))
    scrollbar=ttk.Scrollbar(area,orient='vertical',command=scroller.yview)
    scrollbar.pack(side='right',fill='y')
    scroller.configure(yscrollcommand=scrollbar.set)
    scroller.pack(fill='x',expand=True)
    items=ttk.Frame(scroller)
    window=scroller.create_window(0,0,anchor='nw',window=items)
    items.bind('<Configure>',lambda e:scroller.configure(scrollregion=scroller.bbox('all')))
    scroller.bind('<Configure>',lambda e:scroller.itemconfigure(window,width=e.width))
    def validate_custom(t,strict=False):
        parameters=[]
        if not custom_enabled.get(): return parameters
        errors=[]
        for item in custom_rows:
            name=item['name'].get().strip()
            warning=item['warning']
            try:
                if t is None: raise ValueError('Preview a valid spectra file first.')
                y=read_custom(item['file'],t,custom_unit.get(),unit.get())
                parameters.append((name,y,item['model'].current()))
                warning.configure(text=f"{Path(item['file']).name}   /   {len(y)} temperatures matched",foreground='#165967')
            except (ValueError,OSError,csv.Error) as exc:
                warning.configure(text=f'Warning: {exc}',foreground='#a32b17')
                errors.append(f'{name}: {exc}')
        if strict and errors:
            book.select(custom_page)
            raise ValueError('\n'.join(errors))
        return parameters
    def check_files():
        try: t=read(csv_path(),source_unit.get(),unit.get())[1]
        except (ValueError,OSError): t=None
        validate_custom(t)
    def add_custom():
        number=1
        while any(r['name'].get()==f'Custom {number}' for r in custom_rows): number+=1
        frame=line(items)
        row=line(frame)
        name=field(row,'Name',f'Custom {number}',19)
        use=tk.BooleanVar(value=False)
        check=ttk.Checkbutton(choices,textvariable=name,variable=use,command=dirty)
        if not mlr_enabled.get(): check.state(['disabled'])
        check.pack(side='left',padx=8)
        def browse_custom():
            filename=filedialog.askopenfilename(filetypes=[('Parameter CSV','*.csv')])
            if filename:
                item['file']=filename
                dirty()
                check_files()
        browse_button=button(row,'Choose CSV?',browse_custom)
        label(row,'Calibration function')
        model=ttk.Combobox(row,values=formulas(unit.get()),width=25,state='readonly')
        model.current(3)
        model.pack(side='left',padx=6)
        model.bind('<<ComboboxSelected>>',dirty)
        def remove_custom():
            custom_rows.remove(item)
            frame.destroy()
            check.destroy()
            if not custom_rows:
                custom_enabled.set(False)
                toggle_custom()
            else: dirty()
        remove_button=button(row,'Remove',remove_custom)
        warning=ttk.Label(frame,text='Choose a CSV file.')
        warning.pack(anchor='w',padx=6)
        item=dict(name=name,file='',model=model,check=check,use=use,warning=warning,
                  controls=[*row.winfo_children()])
        custom_rows.append(item)
        dirty()
        root.after_idle(lambda:scroller.yview_moveto(1))
    label(line(custom_page),'Custom calibration results by split')
    pie_bar=line(tabs[2])
    label(pie_bar,'MLR coefficient shares')
    pie_view=ttk.Combobox(pie_bar,width=20,state='disabled')
    pie_view.pack(side='left',padx=8)
    label(pie_bar,'Percentages use absolute coefficients and exclude the intercept.')
    mlr_results=ttk.Frame(tabs[2])
    mlr_results.pack(fill='both',expand=True)
    mlr_results.columnconfigure((0,1),weight=1,uniform='halves')
    mlr_results.rowconfigure(1,weight=1)
    chart_box=ttk.Frame(mlr_results)
    chart_box.grid(row=0,column=0,rowspan=2,sticky='nsew',padx=(0,6))
    pie_fig,pie_ax=plot(chart_box)
    summary_box=ttk.Frame(mlr_results)
    summary_box.grid(row=0,column=1,sticky='ew',padx=(6,0),pady=(6,0))
    ttk.Label(summary_box,text='Mean p-values across splits').pack(anchor='w',pady=(0,4))
    summary_text=tk.Text(summary_box,height=3,width=40,wrap='word',font=('Segoe UI',10),
                         relief='flat',padx=6,state='disabled')
    summary_scroll=ttk.Scrollbar(summary_box,command=summary_text.yview)
    summary_scroll.pack(side='right',fill='y')
    summary_text.configure(yscrollcommand=summary_scroll.set)
    summary_text.tag_configure('high_p',foreground='#c00000')
    summary_text.pack(fill='x',expand=True)
    def refresh_summary(headers,body):
        summary_text.configure(state='normal')
        summary_text.delete('1.0','end')
        for index,(text,warning) in enumerate(mlr_summary(headers,body)):
            if index:
                summary_text.insert('end','\n',())
            summary_text.insert('end',text,('high_p',) if warning else ())
        summary_text.yview_moveto(0)
        summary_text.configure(state='disabled')
    def pie_prompt():
        pie_fig.set_facecolor('white' if mlr_enabled.get() else muted)
        pie_ax.clear()
        pie_ax.set_axis_off()
        pie_ax.text(.5,.5,'Run analysis to see coefficient shares.' if mlr_enabled.get() else 'MLR is disabled.',
                    transform=pie_ax.transAxes,ha='center',color='#385866' if mlr_enabled.get() else '#70757a')
        pie_fig.canvas.draw_idle()
    pie_prompt()
    def draw_mlr_pie(pie_ax):
        headers,body=result[1]
        index=pie_view.current()
        shares=coefficient_shares(body,None if index==0 else index-1)
        pie_ax.clear()
        pie_ax.set_axis_off()
        if shares is None:
            pie_ax.text(.5,.5,'All coefficients are zero. Shares are undefined.',
                        transform=pie_ax.transAxes,ha='center')
        else:
            colors=['#107e83','#e48b42','#5276bb','#ba5879','#809840','#9266a9']
            wedges,_,_=pie_ax.pie(shares,startangle=90,counterclock=False,
                colors=colors,autopct=lambda pct:f'{pct:.1f}%' if pct>=7 else '',
                pctdistance=.65,wedgeprops={'edgecolor':'white','linewidth':2},
                textprops={'color':'white','weight':'bold','fontsize':11})
            labels=[f'{name}    {share:.1%}' for name,share in zip(headers[1:-2:2],shares)]
            pie_ax.legend(wedges,labels,loc='center left',bbox_to_anchor=(1,.5),
                          frameon=False,ncol=1+len(labels)//9)
    def refresh_pie(*args):
        draw_mlr_pie(pie_ax)
        pie_fig.canvas.draw_idle()
    def export_mlr(kind):
        filename=export_path(tabs[2],kind)
        if not filename: return
        try:
            if kind=='csv':
                headers,body=result[1]
                with open(filename,'w',newline='',encoding='utf-8-sig') as stream:
                    csv.writer(stream).writerows([headers,*body])
            else:
                figure=Figure(figsize=(7,4.5),layout='constrained')
                draw_mlr_pie(figure.subplots())
                figure.suptitle('MLR coefficient shares | '+pie_view.get())
                figure.savefig(filename,format=kind,dpi=300,bbox_inches='tight')
        except Exception as exc:
            messagebox.showerror('Export',str(exc))
    mlr_exports=[button(toggles[0].master,'Export '+kind.upper(),lambda k=kind:export_mlr(k))
                 for kind in ('csv','svg','png')]
    pie_view.bind('<<ComboboxSelected>>',refresh_pie)
    zoom_bar=line(tabs[1])
    band_fig,band_ax=plot(tabs[1])
    graph=band_fig.canvas.get_tk_widget()
    zooming=tk.BooleanVar(value=False)
    origin=None
    full_view=None

    def cancel_drag(event=None):
        nonlocal origin
        origin=None
        graph.delete('zoom_box')

    def set_zoom_mode(active):
        cancel_drag()
        zooming.set(active)
        graph.configure(cursor='crosshair' if active else '')
        zoom_hint.configure(text='Drag a rectangle and release to zoom.' if active else '')

    def exit_zoom(event=None):
        set_zoom_mode(False)

    def reset_zoom(view):
        nonlocal full_view
        full_view=view
        exit_zoom()
        zoom_in.configure(state='normal' if view else 'disabled')
        zoom_out.configure(state='disabled')

    def show_full():
        band_ax.set(xlim=full_view[0],ylim=full_view[1])
        reset_zoom(full_view)
        band_fig.canvas.draw_idle()

    zoom_in=button(zoom_bar,'Zoom in',lambda:set_zoom_mode(True))
    zoom_in.configure(width=12)
    zoom_out=button(zoom_bar,'Zoom out to full spectra',show_full)
    zoom_hint=ttk.Label(zoom_bar)
    zoom_hint.pack(side='left',padx=6)

    def begin_zoom(event):
        nonlocal origin
        if zooming.get() and event.button==1 and event.inaxes is band_ax:
            cancel_drag()
            origin=(event.x,event.y)
            # A native canvas overlay avoids rendering all spectra during motion.
            y=graph.winfo_height()-event.y
            graph.create_rectangle(event.x,y,event.x,y,tags='zoom_box',
                                   outline='#006f79',width=2,fill='#22bbaa',stipple='gray25')

    def endpoint(event):
        box=band_ax.bbox
        return (max(box.x0,min(event.x,box.x1)),max(box.y0,min(event.y,box.y1)))

    def move_zoom(event):
        if origin is None: return
        x,y=endpoint(event)
        h=graph.winfo_height()
        graph.coords('zoom_box',origin[0],h-origin[1],x,h-y)

    def finish_zoom(event):
        if origin is None or event.button!=1: return
        x0,y0=origin
        x1,y1=endpoint(event)
        if min(abs(x1-x0),abs(y1-y0))<5:
            cancel_drag()
            return
        exit_zoom()
        limits=band_ax.transData.inverted().transform([(x0,y0),(x1,y1)])
        band_ax.set(xlim=sorted(limits[:,0]),ylim=sorted(limits[:,1]))
        zoom_out.configure(state='normal')
        band_fig.canvas.draw_idle()

    band_fig.canvas.mpl_connect('button_press_event',begin_zoom)
    band_fig.canvas.mpl_connect('motion_notify_event',move_zoom)
    band_fig.canvas.mpl_connect('button_release_event',finish_zoom)
    band_fig.canvas.mpl_connect('resize_event',cancel_drag)
    graph.bind('<Escape>',exit_zoom,add='+')
    zoom_in.bind('<Escape>',exit_zoom,add='+')
    def shade(*args):
        for patch in list(band_ax.patches): patch.remove()
        if band_ax.legend_: band_ax.legend_.remove()
        bands={}
        for i,(_,_,fields,_,_) in enumerate(rows,1):
            for role,pair in [('num',fields[:2]),('den',fields[2:])]:
                try: lo,hi=[float(v.get()) for v in pair]
                except ValueError: continue
                if np.isfinite([lo,hi]).all() and lo<hi:
                    bands.setdefault((lo,hi),[]).append(f'LIR{i} {role}')
        for j,((lo,hi),roles) in enumerate(bands.items()):
            band_ax.axvspan(lo,hi,color=mpl.colormaps['tab10'](j%10),alpha=.28,
                            label=f'{lo:g}-{hi:g} nm   '+', '.join(roles))
        if bands: band_ax.legend(fontsize=8,loc='upper right',ncol=1+len(bands)//5)
        band_fig.canvas.draw_idle()
    def add(values):
        i=len(rows)
        name=f'LIR{i+1}'
        row=line(holder)
        label(row,name)
        vs=[field(row,' / ' if j==2 else '',v,10) for j,v in enumerate(values[:4])]
        combo=ttk.Combobox(row,values=formulas(unit.get()),state='readonly',width=27)
        combo.current(values[4])
        combo.pack(side='left',padx=12)
        combo.bind('<<ComboboxSelected>>',dirty)
        use=tk.BooleanVar(value=True)
        check=ttk.Checkbutton(choices,text=name,variable=use,command=dirty)
        if not mlr_enabled.get(): check.configure(state="disabled")
        check.pack(side='left',padx=8)
        rows.append((row,check,vs,combo,use))
        for v in vs: v.trace_add("write",shade)
        shade()
        dirty()
    for r in defaults: add(r)
    controls=line(tabs[3])
    limit=field(controls,'Maximum components',8)
    full=tk.BooleanVar(value=True)
    full_box=ttk.Checkbutton(controls,text='Full range',variable=full)
    full_box.pack(side='left',padx=12)
    edges=[]
    for title in ('From (nm)','To (nm)'):
        label(controls,title)
        v=tk.StringVar()
        entry=ttk.Entry(controls,textvariable=v,width=10,state='disabled')
        entry.pack(side='left')
        edges.append((v,entry))
    summary=ttk.Label(controls)
    summary.pack(side='left',padx=8)
    pls_fig,pls_ax=plot(tabs[3])
    def bounds():
        if full.get(): return None
        try: return tuple(float(v.get()) for v,_ in edges)
        except ValueError: raise ValueError('Enter both PLS bounds in nm.')
    def redraw_range():
        for patch in list(pls_ax.patches): patch.remove()
        w=wavelengths
        if w is None:
            summary.config(text='Load spectra first')
        else:
            if full.get():
                for (v,_),x in zip(edges,(w[0],w[-1])):
                    v.set(str(x))
            try:
                interval=bounds()
                mask=pls_mask(w,interval)
                lo,hi=interval or (w[0],w[-1])
                pls_ax.axvspan(lo,hi,color='#009688',alpha=.19)
                summary.config(text=f'{mask.sum()} wavelengths',foreground='#165967')
            except ValueError as exc:
                summary.config(text=str(exc),foreground='#a33625')
        active=pls_enabled.get()
        background='white' if active else muted
        ink='#262626' if active else '#898e93'
        pls_fig.set_facecolor(background)
        pls_ax.set_facecolor(background)
        pls_ax.tick_params(colors=ink)
        for artist in (*pls_ax.spines.values(),pls_ax.xaxis.label,pls_ax.yaxis.label):
            artist.set_color(ink)
        for curve in pls_ax.lines:
            curve.set_color('#27546d' if active else '#90959a')
        for patch in pls_ax.patches:
            patch.set_facecolor('#009688' if active else '#aaafb4')
        if not active:
            summary.configure(text='PLS is disabled.',foreground='#80858a')
        pls_fig.canvas.draw_idle()
    def change_range(*args):
        if not full.get():
            dirty()
            redraw_range()
    def toggle_range():
        for _,entry in edges:
            entry.configure(state='disabled' if full.get() else 'normal')
        dirty()
        redraw_range()
    full_box.configure(command=toggle_range)
    for v,_ in edges: v.trace_add('write',change_range)
    label(line(tabs[3]),'Lowest training leave-one-out MAE wins. Scroll right for CV scores by latent variable count. Each fold is centered separately.')
    def export_path(tab,kind):
        title=book.tab(tab,'text')
        return filedialog.asksaveasfilename(initialfile=f'{title}.{kind}',
            defaultextension='.'+kind,filetypes=[(kind.upper(),'*.'+kind)])
    def save(kind):
        p=export_path(tabs[4],kind)
        if not p: return
        try:
            if kind=='png':
                fig=Figure(figsize=(8,5),layout='constrained')
                draw_mae(fig.subplots(),*result[-1],completed.unit)
                fig.savefig(p,format='png',dpi=300,bbox_inches='tight')
            elif kind=='svg': violin.savefig(p,format='svg',bbox_inches='tight')
            else:
                with open(p,'w',newline='',encoding='utf-8-sig') as file:
                    header,body=result[-1]
                    csv.writer(file).writerows([header,*body,mean_row(header,body)])
        except Exception as e: messagebox.showerror('Export',str(e))
    f=line(tabs[4])
    exports=[button(f,'Export '+k.upper(),lambda k=k:save(k)) for k in ('csv','svg','png')]
    exports.append(button(f,'Export analyzed splits (CSV)',lambda:export_data(completed)))
    exports.extend([calibration_csv,custom_csv])
    exports.extend(mlr_exports)
    predictions=[]
    f=line(tabs[5])
    label(f,'Split')
    split_box=ttk.Combobox(f,width=7,state='disabled')
    split_box.pack(side='left')
    label(f,'View')
    view=ttk.Combobox(f,width=15,state='disabled')
    view.pack(side='left')
    chart=Figure(figsize=(9,5),layout='constrained')
    canvas=FigureCanvasTkAgg(chart,tabs[5])
    canvas.get_tk_widget().pack(fill='both',expand=True)
    chart.text(.5,.5,'Run analysis to compare predicted and set temperatures.',ha='center')
    def refresh_predictions(*args):
        j=split_box.current()
        if j>=0:
            draw_predictions(chart,j,predictions[j],view.get(),completed.unit)
            canvas.draw_idle()
    def export_predictions(kind='svg'):
        j=split_box.current()
        choice=view.get()
        path=export_path(tabs[5],kind)
        if not path: return
        try:
            n=len(predictions[j][-1]) if choice=='All models' else 1
            fig=Figure(figsize=(10 if n>1 else 6,3.8*((n+1)//2)),layout='constrained')
            draw_predictions(fig,j,predictions[j],choice,completed.unit)
            fig.savefig(path,format=kind,dpi=300,bbox_inches='tight')
        except Exception as e: messagebox.showerror('Export',str(e))
    for selector in (view,split_box):
        selector.bind('<<ComboboxSelected>>',refresh_predictions)
    for kind in ('svg','png'):
        exports.append(button(f,'Export '+kind.upper(),lambda k=kind:export_predictions(k)))
    label(f,'Dashed line shows perfect agreement.')
    for b in exports: b.config(state='disabled')
    tables=[]
    for page in [*tabs[1:5],custom_page]:
        if page==tabs[2]:
            box=ttk.Frame(mlr_results)
            box.grid(row=1,column=1,sticky='nsew',padx=(6,0),pady=6)
        else:
            box=ttk.Frame(page)
            box.pack(fill='both',expand=False,pady=8)
        table=ttk.Treeview(box,show='headings',height=4 if page in tabs[1:3] else 6)
        for orient,side,fill in [('horizontal','bottom','x'),('vertical','right','y')]:
            axis='x' if fill=='x' else 'y'
            scroll=ttk.Scrollbar(box,orient=orient,command=getattr(table,axis+'view'))
            scroll.pack(side=side,fill=fill)
            table.configure(**{axis+'scrollcommand':scroll.set})
        table.pack(fill='both',expand=True)
        tables.append(table)
    custom_table=tables.pop()
    violin,va=plot(tabs[4])
    pool=ThreadPoolExecutor(1)
    def close():
        stop.set()
        pool.shutdown(wait=False,cancel_futures=True)
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    def start():
        dirty()
        version=revision
        try:
            inputs=capture_inputs()
            data=read(StringIO(inputs.raw.decode('utf-8-sig')),inputs.source_unit,inputs.unit,inputs.baseline)
            custom=display(data,strict=True)
            specs=[(*[float(v.get()) for v in vs],c.current()) for _,_,vs,c,_ in rows]
            sel=[i for i,r in enumerate(rows) if r[-1].get()]
            if custom:
                sel.extend(len(rows)+i for i,item in enumerate(custom_rows) if item['use'].get())
            n=inputs.n
            progress=SimpleQueue()
            stop.clear()
            job=pool.submit(analyze,data,n,inputs.seed,specs,sel,
                            int(limit.get()) if pls_enabled.get() else None,
                            bounds() if pls_enabled.get() else None,inputs.unit,mlr_enabled.get(),pls_enabled.get(),custom,
                            cancel=stop,progress=progress.put)
        except Exception as e:
            messagebox.showerror('Check settings',str(e))
            return
        run.config(state='disabled')
        cancel_button.configure(state='normal')
        activity='Validating PLS' if pls_enabled.get() else 'Fitting models'
        status.set(activity+'...')
        def finish():
            nonlocal result,predictions,completed
            if not job.done():
                if not stop.is_set() and not progress.empty():
                    while not progress.empty():
                        current=progress.get_nowait()
                    status.set(f'{activity}   /   Split {current} of {n}')
                root.after(100,finish)
                return
            run.config(state='normal')
            cancel_button.configure(state='disabled')
            if revision!=version: return
            if stop.is_set():
                status.set('Analysis cancelled')
                return
            try:
                result,predictions=job.result()
                completed=inputs
                refresh_summary(*result[1])
                has_mlr=bool(result[1][0])
                if has_mlr:
                    pie_fig.set_facecolor('white')
                    pie_view.configure(values=['Mean across splits',*[f'Split {i}' for i in range(len(predictions))]],state='readonly')
                    pie_view.current(0)
                    refresh_pie()
                else:
                    pie_view.configure(state='disabled',values=())
                    pie_view.set('')
                    pie_prompt()
                split_box.configure(values=list(range(len(predictions))),state='readonly')
                view.configure(values=['All models',*predictions[0][-1]],state='readonly')
                split_box.current(0)
                view.current(0)
                refresh_predictions()
                custom_names={name for name,_,_ in custom}
                custom_results=(result[0][0],[r for r in result[0][1] if r[1] in custom_names])
                for table,(headers,body) in zip([*tables,custom_table],[*result,custom_results]):
                    table.delete(*table.get_children())
                    if table is tables[-1] and headers[-1]=='PLS_n_comp':
                        headers=headers[:-1]
                        body=[row[:-1] for row in body]
                    if table is tables[1] and headers:
                        headers=mlr_coefficients(headers)
                        body=map(mlr_coefficients,body)
                    table.configure(columns=list(range(len(headers))))
                    for column,h in enumerate(headers):
                        table.heading(column,text=h)
                        table.column(column,width=205 if h.startswith('Function') else 115,minwidth=90,anchor='center')
                    if table is tables[-1]:
                        table.tag_configure('mean',background='#d0eee9',font=('Segoe UI',10,'bold'))
                        table.insert('','end',tags=('mean',),values=[
                            f'{v:.8g}' if isinstance(v,float) else v for v in mean_row(headers,body)])
                        table.yview_moveto(0)
                    for row in body:
                        table.insert('','end',values=[f'{x:.8g}' if isinstance(x,float) else x for x in row])
                headers,body=result[-1]
                draw_mae(va,headers,body,completed.unit)
                violin.canvas.draw_idle()
                for b in exports:
                    b.config(state='disabled' if b in mlr_exports and not has_mlr else 'normal')
                status.set(f'Complete   /   {len(body)} splits')
                book.select(tabs[4])
            except Exception as e:
                status.set('Run failed   /   Previous results may be outdated')
                messagebox.showerror('Analysis',str(e))
        finish()
    status.set('Review settings and run analysis')
    preview()
    root.mainloop()

if __name__=='__main__': gui()
