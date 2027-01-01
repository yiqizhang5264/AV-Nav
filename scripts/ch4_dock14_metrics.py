"""Offline adjudication of complete natural terminals. No policy imports."""
def pair_flags(row, comparison, executed, approval):
    r=comparison
    lost=r['B']==1 and r['C']==0
    failed_stop=executed[-1]==0 and not r['C']
    return dict(historical_success=int(row['main_success']),matched=row['matched'],
        group=row['tier'],historical_flip=int(row['main_success'])!=r['C'],
        false_stop=failed_stop,regressed_to_stop=lost and failed_stop,
        timeout=not r['C'] and executed[-1]!=0,
        terminal_owner=('passive_or_native' if not approval else 'active') if executed[-1]==0 else 'budget',
        joint_fork_rescue=bool(r['aligned_dock_fork'] and r['C']>r['B']),
        joint_fork_loss=bool(r['aligned_dock_fork'] and lost))


def summarize(pairs,group):
    seq=[r for r in pairs if r['group']==group]
    n=len(seq)
    def delta(d):return sum(int(r['C']-r['B']==d) for r in seq)
    def total(key):return sum(int(r[key]) for r in seq)
    return dict(n=n,completed_B_success=total('B'),completed_C_success=total('C'),
        joint=total('joint_C'),gain=delta(1),loss=delta(-1),
        fork_aligned_gain=total('joint_fork_rescue'),fork_aligned_loss=total('joint_fork_loss'),
        changed_vs_archive=total('historical_flip'),C_failed_with_STOP=total('false_stop'),
        lost_to_STOP=total('regressed_to_stop'),C_timeout=total('timeout'),
        mean_saved=total('saved')/n if n else None,
        spl_pp=sum(v['spl_pp'] for v in seq)/n if n else None)


def allow(g,free,used,main_stable,queues):
    # No racing a higher-priority start. Add back only personally owned vision memory.
    if not main_stable or g==2:return False
    total=free+used
    if total<21504 or free<15104+max(0,6400-used):return False
    concurrent=0
    for stage,devices,allowed,threshold,preferred,age in queues:
        if stage in ('complete','interrupted','needs_audit','check_required'):continue
        if g in devices:
            if stage!='running' or age<180:return False
            concurrent+=1
        elif not devices and g in allowed and preferred in (None,g) and total>=threshold:
            return False
    # No extra slot alongside multiple secondary queues.
    return concurrent<=1 and (not concurrent or total>=22528)
