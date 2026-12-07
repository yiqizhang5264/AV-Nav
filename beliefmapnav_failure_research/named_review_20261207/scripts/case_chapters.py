"""Render one review per filename, preserving measured events and unresolved alternatives."""
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
BRANCH={"no_STOP":"500 步预算用尽，末动作非 STOP","frontier_current_floor_empty":"本层前沿为空分支发出 STOP",
        "frontier_all_floors_empty":"打印所有楼层无前沿并发出 STOP","navigate_xy_at_most_0.6":"对象导航平距 ≤0.6 m 直接 STOP",
        "navigate_xy_change_below_0.1":"对象平距在 (0.6,1) m，距缓存值变化 <0.1 m，直接 STOP"}
ACT={0:"停",1:"前进",2:"左转",3:"右转",4:"抬头",5:"低头"}


def read(path):
    with (gzip.open(path,"rt",encoding="utf8") if path.suffix==".gz" else path.open(encoding="utf8")) as f:return json.load(f)


def records(path):
    with (gzip.open(path,"rt",encoding="utf8") if path.suffix==".gz" else path.open(encoding="utf8")) as f:return list(map(json.loads,f))


def span(runs,cap=4):
    text="、".join(str(a) if a==b else f"{a}–{b}" for a,b in runs[:cap])
    return (text+(f" 等 {len(runs)} 段" if len(runs)>cap else "")) if runs else "无"


def semantic(o):
    checks=[s for s in o["selected"] if s["historical"] is not None]
    vis=[s for s in checks if s["historical"]["target_pixels"]>0]
    if vis:
        best=max(vis,key=lambda s:s["historical"]["target_pixels"])
        parts="，".join(f"#{i['id']} {i['name']} {i['px']} 像素（深度中位 {i['depth_median']:.2f} m）" for i in best["replay_instances"])
        return (f"在 {len(checks)}/{len(o['selected'])} 个通过联合核验的锚点中，有 {len(vis)} 个看见合法实例。"
                f"最强已认证锚点 t{best['t']}，{parts}；当步模式 {best['mode']}，stdout L{best['source_line']}。")
    return (f"定步长及事件抽样共 {o['screened']} 帧；{len(checks)}/{len(o['selected'])} 个锚点通过几何、身份与图像联合核验。"
            f"认证锚点未见合法实例。采样重放中有 {o['sample_visible_rendered']} 帧含合法实例像素，未通过锚点核验的结果只作重放参考。")


def premise(u,r,n,g):
    scene,ep=u.split(":"); q=n["note"]
    if u=="XB4GS9ShBRE:57":return "文件名把任务写成 chair；数据集、主索引和原日志均为 toilet。掠过椅子无法解释这集的评估失败。"
    if "豆豆椅" in q:return "该场景此类别有五个合法实例，#253 为豆袋，#317–320 为餐椅。各集的可见实例见下；同类点云和目标导航均未留下阳性。只有检测器在认证帧的响应能进一步支持对具体实例的漏检判断。"
    if u in ["bxsVRursffK:81","bxsVRursffK:83"]:return ("已验证局部链条。对象点云保留过合法马桶 #219，近程撤销后，后来的正确选点被 2 m 空间门拦截。"
        +("原版定向补录第 77 步登记，第 78、79 步再命中，动作前缀与原轨迹一致。" if ep=="81" else "第 140 步撤销，第 143 步选点归属经语义网格确认。单次放行切到目标导航，t144 新增 4,957 点但 9,326 点全被清空，两条闭环均失败。"))
    if u in ["bxsVRursffK:16","bxsVRursffK:82"]:return "日志表明曾进入目标导航。终步选点的水平投影靠近楼下马桶 #446 的中心；高度混淆可解释停车规则与任务几何的分歧。终步选点的历史来源尚未认证，不能将其确定为该实例或唯一地图错误。"
    if n["label"]=="bad_stop_true_positive":
        return ("文件无人工备注，以实际终止分支和可执行动作核验。" if not q else "协议以机体到合法视点的测地距离和实际 STOP 判定，镜头里看见目标或身体靠近物体表面均不足以判成功。")+(" 本集初距 4.692 m，t153 一度增至 15.089 m，后又进圈；实测有绕行，客厅归属及全程是否可避免仍需房间真值。" if u=="wcojb4TFT35:69" else "")
    if scene=="wcojb4TFT35" and ep not in ["81"]:return "提前停车来自本层前沿为空；评分器在此分支之前已退出。历史轨迹能定位是否曾过合法站位。未保存终步过滤前后全集，无法进一步确认探索穷尽、前沿被过滤或换层遗漏。"
    if u in ["cvZr5TUy5C5:35","cvZr5TUy5C5:39"]:return "曾生成对象点云、进入目标导航并撤销候选，因此“全程都因遮挡没看见”不足以解释记录。局部遮挡及附近缺乏可选前沿的因果作用仍待带遮挡物身份和候选全集的分支比较。"
    if "太近" in q or "近没有识别" in q:return "未出现候选处理打印。真实实例的像素面积与深度见下；非 toilet 的近距点云拒写发生在掩码生成之后，现有记录不能把框缺失和小于 1 m 的建云过滤合并。"
    if "紫色" in q:return "02 面板紫色为上楼梯栅格，黄色圆圈可标记上／下楼梯端点。颜色来自楼层几何图，不能单凭该圈判断当前局部目标。" + ({"35":" 该集有 146 步 climb_stair，身体高度跨度不足 0.01 m。","65":" 该集有 486 步处于普通探索，没有 climb_stair；围绕楼梯接近的解释与模式日志不符。","47":" 终止来自本层无前沿，接近黄色圆圈不是 STOP 的直接代码条件。"}[ep])
    if "地图" in q or "俯视" in q or "抬起" in q:return "检查真实抬头／低头动作、楼梯模式与分层地图切换。俯仰持续时间、面板变化和原生机体位移分别列在下文；楼梯模式占用也可能妨碍目标导航。原图缺少同时刻其它楼层尚可用的前沿清单。"
    if "frontier" in q:return "存在连续相反转向；下列同一时间窗逐帧反推已选前沿位置。未绘出、被覆盖或跨两张面板不一致的点不计，前沿换点对整集失败的净效应未测。"
    if u=="p53SfW6mjZe:18":return f"原图 t90、t499 可见大块黑色缺失表面。原轨迹的 {g['motion']['forward']} 次前进中 {len(g['motion']['forward_below_1cm'])} 次净位移低于 1 cm。执行层确有严重无进展；尚缺受阻机体位置、导航网格边缘和缺失表面三者的空间配准。"
    if u=="p53SfW6mjZe:85":return "目标导航持续 t362–488，末段已回到探索。历史日志足以区分已被准入的 TV 候选与末步实际控制模式；候选是否全程属于同一物理电视仍待认证。"
    if u=="mv2HUxq3B53:8":return "在合法位置附近度过末段，但没有发出 STOP；视频末尾运动结束与策略主动停车不同。首次近程撤销时单改 STOP 即可成功。"
    if u=="mv2HUxq3B53:22":return "真实发生目标导航和反复转向。首次近程撤销时仍在合法圈外；目标类云持续出现，不能简化为始终没有识别电视。"
    if u in ["qyAac8rV8Zk:39","qyAac8rV8Zk:57","p53SfW6mjZe:42","mv2HUxq3B53:34","mv2HUxq3B53:83","TEEsavR23oF:79"]:return "历史有目标候选处理信号，但没有类云非空打印，也未进入目标导航。应区分框、复核、掩码贴边和有效深度点写入。原日志没有给出每个被剔除框的完整数值与实例归属。"
    if ("房间" in q or "room" in q or "门" in q or "客厅" in q):return "房间类别显色、目标类云、前沿候选和前沿收益是四个不同量。下列房间面板读数和定姿态朝向实验检验可观察部分；没有逐房间人工边界和每一步备选路线成本，无法仅凭邻接关系判定先搜哪个房间会成功。"
    return "对照候选处理、类云非空、撤销、实际导航模式和停车合法性，区分有感知线索、目标获准接管、仍需改变站位三件事。当前选点的真实实例身份仅在另行认证的窗口有证据。"


def cases():
    m=read(HERE/"media_index.json");data=read(HERE/"trace/episodes.json.gz");pan=read(HERE/"trace/panels.json")
    exp=read(HERE/"trace/exposures.json")["detail"]; rooms=read(HERE/"trace/room.json");matches=read(HERE/"trace/cohort.json.gz")["matches"]
    gs={r["uid"]:r for r in records(HERE/"geometry/run_01_episodes.jsonl.gz")}
    sem={r["uid"]:r for r in records(HERE/"semantic/observations.jsonl.gz")}
    detections=records(HERE/"semantic/detections.jsonl.gz")
    forks={r["uid"]:r for r in records(HERE/"semantic/forks.jsonl.gz")}
    tests=records(HERE/"semantic/dino_pairs.jsonl.gz")
    view_tests=records(HERE/"semantic/dino_view_pairs.jsonl.gz")
    corrected=read(HERE/"semantic/geometry02.json")["results"]
    rev={r["uid"]:r for r in records(HERE/"geometry/revocations.jsonl.gz")}
    for record in corrected:
        if not record["all_anchor_geometry_verified"]:continue
        for a in sem[record['uid']]['selected']:
            if a['aligned'] and a['historical'] is None and sem[record['uid']]['mapping']['aligned']:
                a['historical']={'target_pixels':sum(i['px'] for i in a['replay_instances'])}
    pages=[]
    for u in sorted(m,key=lambda k:(m[k]["label"],k.split(":")[0],int(k.split(":")[1]))):
        n,r,g,o=m[u],data[u],gs[u],sem[u];ev=r["event_runs"];ct=r["event_steps"]; last=r["frames"]-1
        folder=r["image"].split("/")[-1];key=u.replace(":","_")
        lines=[f"### {u} · {r['goal']}",f"原文件 `{n['filename']}`。{premise(u,r,n,g)}",
               f"**决策链。** 初始合法视点距离 {r['initial']:.3f} m；最近 t{r['min_t']} 为 {r['min_d']:.3f} m。"
               f"候选处理 {ct.get('detected_candidate_print',0)} 步（t {span(ev.get('detected_candidate_print',[]))}），类云非空 {ct.get('map_post_true',0)} 步，"
               f"显式 VQA 拒绝 {ct.get('vqa_reject',0)} 步，目标导航 {r['mode_counts'].get('navigate',0)} 步（t {span(r['mode_runs'].get('navigate',[]))}），"
               f"显式撤销 t {span(ev.get('goal_invalidation',[]))}。终步 t{last} 为 {r['last_mode']}／{ACT[r['last_action']]}，{BRANCH[r['terminal']]}；"
               f"动作前距合法视点 {r['end']:.4f} m"+(f"，内部目标平距 {r['rho']:.3f} m" if r['rho'] is not None else "")+"。",semantic(o)]
        if ev.get("map_true_and_stair"):
            lines.append(f"t {span(ev['map_true_and_stair'])}，同一决策周期已打印目标类云非空，但实际动作模式是接近或攀爬楼梯。这个窗口能把信息流定位到对象证据与控制优先级的交接；云中点当时的真实实例另需认证。")
        det=[d for d in detections if d["uid"]==u and d["branch"]=="observation"]
        if det:
            hits=[str(d["t"]) for d in det if d["legal_instance_hits"]]
            lines.append(f"**同姿态检测复测。** {len(det)} 个认证阳性锚点中 {len(hits)} 个取得与合法实例框 IoU≥0.5 的保留框"+(f"（t {', '.join(hits)}）" if hits else "")+"。输入为通过历史外观核验的模拟器 RGB。")
        cts=[v for v in tests if v['uid']==u and not v['original_yolo_kept']]
        newly=[]; sub=[]
        for v in cts:
            options={a['prompt']:a['hits'] for a in v['results']}
            if options.get(v['base']+' .') and not options.get(v['base']):newly.append(v['t'])
            if 253 in options.get('bean bag chair .',[]) and 253 not in options.get('chair .',[]):sub.append(v['t'])
        if cts:
            lines.append(f"同图 DINO 回退对照覆盖 {len(cts)} 帧，原任务类仅补词尾分隔符后新命中合法实例的步 {newly}。"
                         +(f"固定正确格式后，增加豆袋子类词才命中 #253 的步 {sub}。" if "豆豆椅" in n['note'] else ""))
        v=forks[u]; opts=v['branches']; base=opts['original']['pixels']; best=opts[v['best']]
        if v['evidence_eligible']:
            lines.append(f"**定姿态换视角。** t{v['t']} 的原生前缀，原朝向合法目标 {base} 像素，实测最多为 {best['pixels']} 像素（{v['best']}）。"
                         +("保持身体位置后视野得到改善。 " if best['pixels']>base else "此次离散转向没有增加可见面积。 ")
                         +("若在这一步追加动作并 STOP，所需动作将超出原预算；像素结果仅作诊断。" if v['t']+len(best['actions'])+1>500 else "取得新观测后的导航成功与否未由此实验决定。"))
            responses={}
            for chk in (j for j in view_tests if j['uid']==u):
                hits=chk['baseline_hits'] if chk['original_yolo_kept'] else next(a['hits'] for a in chk['results'] if a['prompt']==chk['base']+' .')
                responses[chk['branch']]=hits
            if 'original' in responses and v['best'] in responses:
                lines.append(f"固定输入格式修正后的检测链，原朝向命中的合法 ID {responses['original']}；真值选定朝向 {v['best']} 命中的合法 ID {responses[v['best']]}。")
        else:
            lines.append(f"t{v['t']} 的换视角分支未满足来源认证条件，未用于该集视角因果归因。")
        if n["note"] and ("俯视" in n["note"] or "地图" in n["note"] or "抬起" in n["note"] or "紫色" in n["note"]):
            p=exp[u];pitch="、".join("t"+str(t)+ACT[a] for t,a,_,_ in r['pitch'])
            lines.append(f"**姿态与楼层。** {pitch or '未发出俯仰动作'}。累计未抵消俯仰指令的最长连续决策区间 {p['longest']}，"
                         f"含 stair 的模式 {p['stair_steps']} 步，机体高度跨度 {r['height_range']:.3f} m，单步最大水平位移 {g['motion']['max_horizontal_m']:.3f} m。")
            if u in pan['floor_mask_changes']:
                t,j,mode,prev,lf=pan['floor_mask_changes'][u][0]
                lines.append(f"固定坐标系中，抽样灰色栅格并集的最大变化比例 {j:.1%} 在 t{t}（{prev}→{mode}，L{lf}）。这项测量受分层切换、绘图和已探索范围变化影响。")
        if u in pan['focus']:
            w=pan['oscillation'][u]; e=[x for x in w['edges'] if x['reversal']]
            lines.append(f"**前沿。** t{w['start']}–{w['start']+11} 共 {w['reversals']} 次相邻左右反转，其中 {len(e)} 对可在两张图上同时定位黄圈，"
                         f"{sum(x['delta_m']>.5 for x in e)} 对换点超过 0.5 m。")
        if u in rooms:
            k={'toilet':3,'sofa':0,'bed':7}.get(r['goal'])
            rows=[(v['t'],v['panel']) for v in rooms[u] if v['panel'] and v['panel']['selected'] is not None]
            if k is not None:
                alternatives=[t for t,v in rows if v['selected']!=k and k in v['other']]
                lines.append(f"**房间面板。** 9 个预定普通探索步中 {len(rows)} 个可读出已选前沿邻近主色；其中 {sum(v['selected']==k for _,v in rows)} 个与该目标常见房间的主色一致。"
                             f"已选邻域非该色且另一可读前沿邻近该色的抽样步为 {alternatives}。色盘读数不等于房间真值或规划收益。")
        recover=[]
        first=g["first_legal_stop"]
        if first:recover.append(f"沿原动作到 t{first['t']} 改为 STOP 即成功（SPL {first['spl']:.3f}，合法位置区间 {span(first['intervals'])}）")
        else:recover.append("原轨迹全部决策前均在圈外，仅改变 STOP 时刻无法恢复")
        if "stop_test" in r:
            tr=r["stop_test"];recover.append(f"首次计数撤销 t{tr['step']} 的原生 STOP 结果为 {tr['stop']['success']}，距离 {tr['pre_stop_distance_m']:.3f} m")
            z=rev[u]['controls'];recover.append(f"同一步继续追上一目标点的平面控制对照成功={z['former_aim_servo']['success']}，有界特权接近成功={z['bounded_oracle']['success']}")
        if "branches" in g:
            b=g['branches']['oracle_stop_or_approach']; aim=g['terminal_goal']['annotated_centers_with_legal_views']
            recover.append(f"终步目标 XY 最近的同类中心为 #{aim['nearest_to_aim_object_id']}（水平 {aim['aim_nearest_xz_m']:.3f} m）。"
                           f"7 动作限定的原生分支{'成功，执行 '+''.join(ACT[a]+' ' for a in b['actions_after_prefix']).strip() if g['oracle_found'] else '未找到成功路径'}，盲目前进一步再停的结果为 {g['branches']['blind_forward_stop']['success']}")
            if u in ["bxsVRursffK:16","bxsVRursffK:82","wcojb4TFT35:22"]:
                recover.append("扩大动作范围后的特权路径已成功，见正文的延伸实验")
        if u in ['XB4GS9ShBRE:23','bxsVRursffK:51','bxsVRursffK:95']:
            lines.append({'XB4GS9ShBRE:23':"**下游条件干预。** t350 普通 chair 修正后获得 #142 框，MobileSAM IoU 0.9825，本地 Qwen 定向复核答 yes；云最近点约 0.859 m，五个抽样种子均被 1 m 非 toilet 规则拒写。",'bxsVRursffK:51':"**下游条件干预。** t200 显式映射子类后，豆袋掩码 IoU 0.718；如果跳过复核，五个种子均能写入 5,000 点，最近点约 1.98 m。但本地 Qwen 用原 chair 问句答 no，所以真正的下一道障碍是复核。",'bxsVRursffK:95':"**下游条件干预。** t70 显式映射子类后，豆袋掩码 IoU 0.814。本地 Qwen 用原 chair 问句答 yes，五个种子均能写入 5,000 点，最近点约 1.79 m。该帧的候选取得证据，后续策略是否走近且适时停车仍未知。"}[u])
        lines.append("**可恢复性。** "+"。".join(recover)+"。")
        match=matches.get(u)
        lines.append(f"**证据定位。** 原日志 L{r['stdout_span'][0]}–{r['stdout_span'][1]}，终止依据 L{r['terminal_branch_lf'] or r['terminal_lf']}，图目录 `merge_images/{folder}/`。"
                     +(f"同场景、目标和版本的成功对照 {match['uid']}（初距差 {abs(match['initial']-r['initial']):.2f} m）。" if match else "无同场景、类别、版本的成功匹配。")
                     +f" [关键帧](../../runs/named-review-20261207-frames/{key}.jpg)")
        pages.append("\n\n".join(lines))
    return "\n\n".join(pages)
