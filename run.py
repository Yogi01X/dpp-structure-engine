import sys,json,subprocess
from pathlib import Path
a,b=json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
dest=Path(sys.argv[2]);dest.mkdir(exist_ok=False)
for label,x,y in [('control',a,a),('variant',a,b)]:
    result=subprocess.run([sys.executable,'-m','dpp_engine.cli','compare',x,y,'--svg',str(dest/(label+'.svg'))],capture_output=True,text=True,encoding='utf8',env=dict(__import__('os').environ,PYTHONIOENCODING='utf8'))
    if result.returncode: raise SystemExit(result.stderr)
    (dest/(label+'.txt')).write_text(result.stdout,encoding='utf8')
    print(result.stdout)
