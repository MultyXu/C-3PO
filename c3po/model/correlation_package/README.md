# Correlation package setup 

First, build the cuda package with 
```zsh
python setup.py build
```

Then, install it in the current python site-package
```zsh
pip install --no-build-isolation --nodeps . 
```