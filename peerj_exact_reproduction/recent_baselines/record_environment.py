from pathlib import Path
import importlib.metadata as md,platform,json
BASE=Path(__file__).resolve().parent
names=['anndata','numpy','pandas','scanpy','scikit-learn','scikit-misc','scipy','torch','rpy2','matplotlib','h5py','Pillow','tqdm','umap-learn']
versions={name:md.version(name) for name in names}
(BASE/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),packages=versions),indent=2))
(BASE/'requirements_actual_versions.txt').write_text('# Python '+platform.python_version()+'\n'+'\n'.join(name+'=='+version for name,version in versions.items())+'\n')
print('ACTUAL INSTALLED ENVIRONMENT RECORDED')
