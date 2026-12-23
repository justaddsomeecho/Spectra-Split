from pathlib import Path
import shutil,sys,subprocess
src=Path(sys.base_prefix)
out=Path('Spectra-Split')
rt=out/'runtime'
rt.mkdir(parents=True,exist_ok=True)
for p in [src/'pythonw.exe',src/'python.exe',src/'LICENSE.txt',*src.glob('*.dll')]:
    shutil.copy(p,rt)
def copy(p):
    shutil.copytree(p,rt/p.relative_to(src),dirs_exist_ok=True,ignore=shutil.ignore_patterns('site-packages','__pycache__','tests','test','idlelib','ensurepip'))
for name in ['DLLs','Lib','tcl']:
    copy(src/name)
for p in (src/'Lib/site-packages').iterdir():
    if p.name.lower().split('-')[0].split('.')[0] in 'numpy scipy sklearn scikit_learn threadpoolctl joblib matplotlib mpl_toolkits pillow pil contourpy cycler fonttools kiwisolver packaging pyparsing dateutil python_dateutil six narwhals'.split():
        if p.is_dir(): copy(p)
        else: shutil.copy(p,rt/p.relative_to(src))
if Path('Sheet1.csv').exists(): shutil.copy('Sheet1.csv',out)
shutil.copy('Spectra-Split.ico',out)
subprocess.run([r'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe','/target:winexe','/win32icon:Spectra-Split.ico',f'/out:{out}/Spectra-Split.exe','Launcher.cs'],check=True)
if Path('app.py').exists(): shutil.copy('app.py',out)

