"""Reattach the detached 92-episode trial to a new, GPU-3-aware dispatcher.

Only an idle supervisor with zero children is eligible. No worker, model
service, process group or tmux session is signalled.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import ch4_pitch92 as p
from ch4_live92 import require, read, head, write, sha

ROOT=p.BASE/'ch4_pitch92_a8b3820_20261224a'
PREVIOUS='18a1ab7be13f90298eaa8531e36bd6f003f7d178'
PEER_SHA='f692dca470607906f71524d26b152544031b4451'


def process(pid):
    folder=Path('/proc')/str(pid)
    require(pid>1 and folder.stat().st_uid==os.getuid(),'wrong owner')
    fields=(folder/'stat').read_text().rsplit(') ',1)[1].split()
    return int(fields[19]),int(fields[1]),fields[0]


def inspect(pid,ticks,rows,prior,quiet):
    q=read(ROOT/'queue.json')
    s=read(ROOT/'progress.json')
    require(s['pid']==pid and s['supervisor']==PREVIOUS and q['rows']==rows
            and q['references']==prior and q['policy']==s['policy']==p.COMMIT
            and q['hook']==p.PITCH and q['hook_sha256']==p.PITCH_SHA
            and sha(ROOT/'roster.csv')==p.b.ROSTER and not s['issues']
            and s['verified']==0 and s['pending']==91 and len(s['workers'])==1,
            '92-episode state changed')
    uid,worker=next(iter(s['workers'].items()))
    path=Path(worker['path'])
    trial=read(path/'trial.json')
    require(trial['uid']==uid==rows[0]['episode_uid'] and worker['gpu']==trial['gpu']==1
            and trial['commit']==p.COMMIT and trial['pid']==int((ROOT/'first.pid').read_text())
            and path==p.attempt_dir(ROOT,rows[0])/'attempt_01'
            and p.running(trial['pid'],path) and process(trial['pid'])[1]==1
            and not (path/'exit.json').exists() and not p.terminal_evidence(path/'run')
            and list((ROOT/'episodes').glob('*/attempt_[0-9][0-9]'))==[path],
            'not the independent live trial')
    folder=Path('/proc')/str(pid)
    require(process(pid)[0]==ticks and head((folder/'cwd').resolve())==PREVIOUS and
            (folder/'cmdline').read_bytes().split(b'\0')[:-1]==list(map(os.fsencode,[
                p.b.PY,'-Bu','scripts/ch4_receive3.py','--pid','1273905','--ticks','561863716'])) and
            (folder/'fd/1').resolve()==ROOT/'receive3.log' and
            any(f.resolve()==ROOT/'scheduler.lock' for f in (folder/'fd').iterdir())
            and not any(f.read_text().strip() for f in (folder/'task').glob('*/children'))
            and not (ROOT/'drain').exists(),'supervisor not isolated')
    if quiet:
        require(0<=time.time()-s['updated']<13 and (folder/'wchan').read_text().strip()=='do_select'
                and process(pid)[0]==ticks,'not in idle poll')
    return dict(uid=uid,trial=trial['pid'],trial_ticks=process(trial['pid'])[0],steps=worker['steps'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--ticks',type=int,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    require(Path.cwd()==p.HERE and sys.executable==p.b.PY and
            read(p.PEER/'queue.json')['supervisor']==PEER_SHA and
            read(p.PEER/'queue.json')['requested']=='finish_both_lend_first_released_gpu3_to_pitch92'
            and read(ROOT/'adopted_gpu3.json')['pid']==args.pid
            and p.transfer_proof(p.PEER,ROOT)
            and not (ROOT/'adopted_fit3.json').exists(),'wrong context')
    rows,prior=p.inventory()
    p.assert_policy()
    snapshot=inspect(args.pid,args.ticks,rows,prior,False)
    print('retaining',snapshot,'admission',p.resources(),flush=True)
    if args.check:return
    for _ in range(15):
        if time.time()-read(ROOT/'progress.json')['updated']<10:break
        time.sleep(1)
    snapshot=inspect(args.pid,args.ticks,rows,prior,True)
    os.kill(args.pid,signal.SIGTERM)
    for _ in range(100):
        if not Path('/proc',str(args.pid)).exists():break
        time.sleep(.1)
    require(process(snapshot['trial'])[0]==snapshot['trial_ticks'],'trial changed')
    write(ROOT/'adopted_fit3.json',dict(t=time.time(),old_pid=args.pid,old_ticks=args.ticks,
          previous=PREVIOUS,supervisor=head(p.HERE),pid=os.getpid(),inflight=snapshot,peer=str(p.PEER)))
    p.supervise(ROOT,rows,prior)


if __name__=='__main__':main()
