pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install psutil
pip install flash-attn==2.7.4.post1 --no-build-isolation --use-pep517

pip install -e .

# Register repo root so alphaapollo.research is importable from installed scripts.
# pyproject.toml maps package-dir to alphaapollo/core/generation (for the verl package),
# so alphaapollo.research is not on sys.path for installed entry points without this.
python -c "import site; open(site.getsitepackages()[0]+'/alphaapollo-research.pth','w').write('$(pwd)\n')"

pip install vllm==0.8.5
pip install peft==0.15.2
pip install ray==2.47.1
pip install multiprocess==0.70.16 fire gymnasium gym rdkit colorlog
pip install botocore
