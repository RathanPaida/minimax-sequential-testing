"""Run all aggregate validation from the archive. Work on a copy to retain original timings."""
from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parents[1]
if not __debug__: raise RuntimeError("Assertions must remain enabled.")
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
for task in ['bench','audit','transport','billing','uncertainty','exhibits','sensitivity','caps','decision','verify_added','limit','verify_limit','frame','frame_archive','profile_limit','new_tables']:
    print('Running',task,flush=True)
    subprocess.run([sys.executable,str(root/'validation'/(task+'.py'))],check=True,cwd=root,env=env)
print('Completed all validation checks.')
