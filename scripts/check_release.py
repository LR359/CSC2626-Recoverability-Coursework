#!/usr/bin/env python3
"""Offline release acceptance checks. Fails on mismatches; no private data fallback."""
from pathlib import Path
import subprocess,sys,os,json,hashlib,ast
ROOT=Path(__file__).resolve().parents[1]
def main():
 env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
 for p in ROOT.rglob('*.py'):
  if '.git' not in p.parts and '.venv' not in p.parts:ast.parse(p.read_text(),filename=str(p))
 manifest=json.loads((ROOT/'examples/ASSET_HASHES.json').read_text())
 for name,digest in manifest.items():assert hashlib.sha256((ROOT/'examples'/name).read_bytes()).hexdigest()==digest,name
 for args in [['scripts/coursework.py','quickstart'],['-m','pytest','tests/data_processing','-q','-p','no:cacheprovider'],['scripts/coursework.py','reproduce','--study','all'],['scripts/reproduce_additional.py']]:
  subprocess.run([sys.executable,'-B',*args],cwd=ROOT,env=env,check=True)
 print('PASS: source syntax, frozen assets, components, interfaces and report results. Model checks are a separate learning-environment gate.')
if __name__=='__main__':main()
