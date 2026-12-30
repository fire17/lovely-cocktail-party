"""Sequential lifecycle probes. The disposable child only sleeps. No capture or model load."""
import hashlib,os,sys,signal,time,subprocess,json,tempfile
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
guard=ROOT/'resource_guard.py'
command=[sys.executable,'-B',str(guard)]
child="""import os,sys,subprocess,time,signal
from pathlib import Path
p=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(12)'])
Path(sys.argv[1]).write_text(str(p.pid))
time.sleep(.37 if sys.argv[2] in ('exit','failure') else 14)
sys.exit(5 if sys.argv[2]=='failure' else 0)
"""
multi_child="""import os,sys,subprocess,time,signal
from pathlib import Path
pids=[]
for _ in range(5):
    p=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(12)'])
    pids.append(str(p.pid))
Path(sys.argv[1]).write_text('\\n'.join(pids))
time.sleep(14)
"""
def check(root,mode):
    pid=root/'nested'
    stats=root/'stats.json'
    pid.unlink(missing_ok=True)
    stats.unlink(missing_ok=True)
    limit=.7 if mode=='timeout' else 4
    p=subprocess.Popen(command+['--seconds',str(limit),'--report',str(stats),'--',sys.executable,'-c',child,str(pid),mode])
    try:
        for i in range(80):
            if pid.is_file() and pid.read_text().strip():break
            if p.poll() is not None:raise RuntimeError('job rejected')
            time.sleep(.025)
        nested=int(pid.read_text())
        if mode=='cancel':
            probe=subprocess.run(command+['--',sys.executable,'-c','pass'])
            assert probe.returncode==73,probe
            p.send_signal(signal.SIGINT)
        if mode=='terminate':p.terminate()
        code=p.wait(timeout=7)
        r=json.loads(stats.read_text())
        assert not r['left'] and not r.get('unconfirmed') and code==dict(exit=0,failure=5,cancel=130,terminate=143,timeout=125)[mode],(code,r)
        for _ in range(20):
            if not psutil.pid_exists(nested):break
            time.sleep(.05)
        assert not psutil.pid_exists(nested)
        return dict(mode=mode,status=code,reason=r['reason'],child_gone=True)
    finally:
        if p.poll() is None:p.terminate();p.wait(timeout=3)

def check_cancel_tree(root):
    pids_file=root/'multi_nested'
    stats=root/'multi_stats.json'
    pids_file.unlink(missing_ok=True)
    stats.unlink(missing_ok=True)
    p=subprocess.Popen(command+['--seconds','4','--report',str(stats),'--',sys.executable,'-c',multi_child,str(pids_file)])
    try:
        for _ in range(120):
            if pids_file.is_file() and len(pids_file.read_text().splitlines())==5:break
            if p.poll() is not None:raise RuntimeError('multi-child job rejected')
            time.sleep(.025)
        nested=[int(x) for x in pids_file.read_text().splitlines()]
        assert len(nested)==5,nested
        t0=time.monotonic()
        p.send_signal(signal.SIGINT)
        code=p.wait(timeout=7)
        cleanup_s=round(time.monotonic()-t0,3)
        r=json.loads(stats.read_text())
        assert code==130 and not r['left'] and not r.get('unconfirmed'),(code,r)
        assert cleanup_s<2.0,cleanup_s
        for _ in range(20):
            if not any(psutil.pid_exists(pid) for pid in nested):break
            time.sleep(.05)
        assert not any(psutil.pid_exists(pid) for pid in nested)
        return dict(mode='cancel_tree',status=code,reason=r['reason'],children=len(nested),cleanup_s=cleanup_s,all_gone=True)
    finally:
        if p.poll() is None:p.terminate();p.wait(timeout=3)

def check_busy_build(root):
    archive=ROOT/'core/libvl_portable.a'
    before=None
    if archive.exists():
        st=archive.stat()
        before=(st.st_mtime_ns,hashlib.sha256(archive.read_bytes()).hexdigest())
    holder=subprocess.Popen(command+['--seconds','6','--',sys.executable,'-c','import time;time.sleep(4)'])
    try:
        time.sleep(.25)
        assert holder.poll() is None
        env={**os.environ,'PYTHON_BIN':sys.executable}
        env.pop('VL_GUARD_PID',None)
        res=subprocess.run(['sh',str(ROOT/'build.sh')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=15)
        assert res.returncode==73,(res.returncode,res.stderr)
        if before is not None:
            st=archive.stat()
            after=(st.st_mtime_ns,hashlib.sha256(archive.read_bytes()).hexdigest())
            assert after==before,(before,after)
        return dict(mode='busy_build',status=res.returncode,archive_untouched=(before is not None))
    finally:
        if holder.poll() is None:holder.terminate();holder.wait(timeout=5)

def check_bootstrap_and_native_import(root):
    missing_lib=root/'no_such_libvoice.so'
    stats_ok=root/'boot_ok.json'
    stats_to=root/'boot_to.json'
    env={**os.environ,'VOICE_LIB':str(missing_lib)}
    env.pop('VL_GUARD_PID',None)
    ok=subprocess.run(command+['--build','--bootstrap','--seconds','4','--report',str(stats_ok),'--',sys.executable,'-c','import time;time.sleep(.25)'],env=env,capture_output=True,text=True,timeout=10)
    assert ok.returncode==0,(ok.returncode,ok.stderr)
    r_ok=json.loads(stats_ok.read_text())
    assert not r_ok['left'] and not r_ok.get('unconfirmed'),r_ok
    to=subprocess.run(command+['--build','--bootstrap','--seconds','.5','--report',str(stats_to),'--',sys.executable,'-c','import time;time.sleep(4)'],env=env,capture_output=True,text=True,timeout=10)
    assert to.returncode==125,(to.returncode,to.stderr)
    probe_code=(
        "import builtins,os,sys,json\n"
        "os.environ.pop('OMP_NUM_THREADS',None)\n"
        "os.environ.pop('OPENBLAS_NUM_THREADS',None)\n"
        "order=[]\n"
        "orig=builtins.__import__\n"
        "def hook(name,*a,**k):\n"
        "    if name in ('resource_guard','numpy') and name not in order: order.append(name)\n"
        "    return orig(name,*a,**k)\n"
        "builtins.__import__=hook\n"
        "import native\n"
        "builtins.__import__=orig\n"
        "print(json.dumps({"
        "'order':order,"
        "'omp':os.environ.get('OMP_NUM_THREADS'),"
        "'openblas':os.environ.get('OPENBLAS_NUM_THREADS'),"
        "'has_engines':'engines' in sys.modules,"
        "'has_ort':'onnxruntime' in sys.modules,"
        "'has_sherpa':'sherpa_onnx' in sys.modules,"
        "'rank_ok':callable(native.rank)}))\n"
    )
    ni=subprocess.run(command+['--seconds','15','--',sys.executable,'-B','-c',probe_code],cwd=ROOT,capture_output=True,text=True,timeout=20)
    assert ni.returncode==0,(ni.returncode,ni.stderr)
    info=json.loads(ni.stdout.strip().splitlines()[-1])
    assert info['order']==['resource_guard','numpy'],info
    assert info['omp']=='1' and info['openblas']=='1' and info['rank_ok'],info
    assert not info['has_engines'] and not info['has_ort'] and not info['has_sherpa'],info
    return dict(mode='bootstrap_and_native_import',bootstrap_ok=ok.returncode,bootstrap_timeout=to.returncode,native_import=info)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        results=[check(root,mode)for mode in ('exit','failure','timeout','terminate','cancel')]
        results.append(check_cancel_tree(root))
        results.append(check_busy_build(root))
        results.append(check_bootstrap_and_native_import(root))
        print(json.dumps(results,indent=2))
