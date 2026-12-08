"""Keep simulation progression alive, honor STOP, and retry faults with backoff."""
import argparse,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
from skills_controls import atomic_json
from train_skills import RunLock
from progression import validate_config

def retry_delay(failures):return min(300,30*2**min(max(failures-1,0),4))

def lock_path(run):return run.with_name('.'+run.name+'.supervisor.lock')

def child_command(run,config=None):
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('train_progression.py')),
         '--run-dir',str(run),'--respect-stop']
    if not (run/'progression.json').exists():
        if config is None:raise ValueError('New progression needs --config')
        cmd+=['--config',str(config)]
    return cmd

def stop_process(process,grace=90):
    if process.poll() is not None:return
    process.terminate()
    try:process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        if os.name!='nt':os.killpg(process.pid,signal.SIGKILL)
        else:process.kill()
        process.wait()

def supervise(run,config=None,stall_seconds=1800):
    run=Path(run).resolve();config=Path(config).resolve() if config else None
    run.parent.mkdir(parents=True,exist_ok=True)
    halted=[False];process=None;failures=0;attempt=0
    def stop(signum=None,*_):
        halted[0]=True
        # systemd sends SIGTERM during reboot: save and exit, but allow boot resume.
        # Explicit UI stops already create STOP; Ctrl+C is also a persistent user stop.
        if signum==signal.SIGINT and run.exists():(run/'STOP').touch()
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    def stopping():return halted[0] or (run/'STOP').exists()
    def publish(phase,**extra):
        if run.exists():
            try:atomic_json(run/'supervisor_status.json',dict(phase=phase,updated=time.time(),attempt=attempt,failures=failures,**extra))
            except OSError:pass # Preserve the supervisor during a full/read-only disk fault.
    def wait_retry(reason,code=None):
        delay=retry_delay(failures);retry_at=time.time()+delay
        print(f'{reason} (exit {code}); retry in {delay}s. STOP cancels retries.',flush=True)
        while not stopping() and time.time()<retry_at:
            publish('retry_wait',reason=reason,exit_code=code,retry_at=retry_at)
            time.sleep(min(1,max(0,retry_at-time.time())))
    with RunLock(lock_path(run)):
        try:
            while not stopping():
                attempt+=1;started=time.time();reason='Trainer exited';timed_out=False
                try:
                    import shutil
                    if shutil.disk_usage(run.parent).free<512*1024*1024:
                        raise OSError('Less than 512 MiB free; waiting for storage before starting trainer')
                    process=subprocess.Popen(child_command(run,config),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        start_new_session=os.name!='nt',creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                except (OSError,ValueError) as error:
                    failures+=1;wait_retry('Cannot launch trainer: '+str(error));continue
                # Wait for initial run creation before writing its log.
                def logs(proc):
                    with proc.stdout:
                        for line in iter(proc.stdout.readline,b''):
                            if run.exists():
                                try:
                                    path=run/'worker.log'
                                    if path.exists() and path.stat().st_size>10_000_000:os.replace(path,run/'worker.previous.log')
                                    with path.open('ab') as f:f.write(line)
                                except OSError:pass
                            else:sys.stdout.buffer.write(line);sys.stdout.flush()
                thread=threading.Thread(target=logs,args=(process,),daemon=True);thread.start()
                while process.poll() is None:
                    if stopping():
                        # File request allows the trainer to save before escalation.
                        if (run/'STOP').exists():
                            try:process.wait(timeout=90)
                            except subprocess.TimeoutExpired:stop_process(process,30)
                        else:stop_process(process)
                        break
                    heartbeat=run/'heartbeat'
                    try:last=max(started,heartbeat.stat().st_mtime)
                    except OSError:last=started
                    if time.time()-last>stall_seconds:
                        reason='No trainer heartbeat; restarting from committed checkpoint';timed_out=True
                        stop_process(process);break
                    publish('running',pid=process.pid,last_heartbeat=last)
                    time.sleep(1)
                thread.join(timeout=5)
                if stopping():break
                manifest=run/'progression.json'
                try:continuous=validate_config(json.loads(manifest.read_text())['config'])['continuous']
                except (OSError,ValueError,KeyError):continuous=True
                if process.returncode==0 and not timed_out and not continuous:break
                # A long successful session resets crash backoff; repeated startup faults slow down.
                failures=1 if time.time()-started>600 else failures+1
                wait_retry(reason,process.returncode)
        finally:
            if process is not None and process.poll() is None:stop_process(process)
            publish('stopped',reason='User stop or bounded training completed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--config',type=Path);p.add_argument('--stall-seconds',type=int,default=1800)
    a=p.parse_args()
    if a.stall_seconds<60:p.error('Watchdog interval must be at least 60 seconds')
    supervise(a.run_dir,a.config,a.stall_seconds)

if __name__=='__main__':main()
