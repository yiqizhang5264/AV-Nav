"""Assemble the Chinese report from frozen records, with auditable coverage checks."""
from pathlib import Path
from case_chapters import cases, HERE, read
import argparse


def main():
    a=argparse.ArgumentParser();a.add_argument("destination",type=Path)
    out=a.parse_args().destination
    narrative=(HERE/"review_text.md").read_text(encoding="utf-8").strip()
    method=(HERE/"literature_and_method.md").read_text(encoding="utf-8")
    method=method[method.index("## 截至检索日"):method.index("## 复算位置")].strip()
    method=method.replace("\n## ","\n### ")
    method=method.replace("## 截至检索日","### 截至检索日",1)
    sem=(HERE/"semantic/semantic_results.md").read_text(encoding="utf-8").strip()
    appendix=cases()
    toc=("\n\n[动作干预与逐集几何](geometry/geometry_results.md) · "
         "[感知重放与服务契约](semantic/semantic_results.md) · "
         "[方法与文献对照](literature_and_method.md) · "
         "[原文件及每段视频的完整散列](media_index.json)\n\n")
    head,body=narrative.split("\n",1)
    reproducibility="""## 7. 如何复查任意一集

服务器研究根为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/`，本轮新增原始运行位于 `experiments/named_review_20261207/`。本地根为 `D:/zyq/AV_nav/beliefmapnav_failure_research/named_review_20261207/`。完整记录以 UID 为键，步骤均从 0 计。所有原 stdout、评估目录、视频与源码保留原状。

|从哪个问题开始|证据与运行位置|
|---|---|
|文件名、视频帧和原始图是否同一集？|[完整文件清单](media_index.json) 有原名、标准导出名、原 JPG 绝对目录、帧数、字节数与 SHA-256。原导出器和 `verified.jsonl` 在用户给出的本地视频根目录。|
|当步做了什么？|[逐集状态及 LF 行号](trace/episodes.json.gz)，完整每步模式、动作与事件取服务器 `diagnostics/module_events_02/timeline.jsonl.gz`。导航网格与原配置按 [几何报告](geometry/geometry_results.md) 重放，`geometry/run_01/poses.jsonl.gz` 保留每步 XYZ、动作和合法距离。|
|当时看到了哪个实例，距离多远？|[语义锚点](semantic/observations.jsonl.gz)、[几何补核](semantic/geometry02.json)、[实际换朝向](semantic/forks.jsonl.gz)。原生渲染图和实例掩码只存服务器 `semantic/run02/frames/`、`semantic/fork02/frames/`。|
|是模型未输出框，还是框在下游丢失？|[同视角检测](semantic/detections.jsonl.gz)、[仅改词尾的实际客户端请求](semantic/dino_pairs.jsonl.gz)、[换视角检测](semantic/view_detections.jsonl.gz)、[实验参数与局限](semantic/semantic_results.md)。|
|前沿是不在、变了，还是强制换层？|[已选前沿与灰阶几何图](trace/panels.json)、[房间色盘条件](trace/room.json)、[相同状态下的旧有前沿审查](../diagnostics/aa_frontier_followup.md)。|
|干预能否真正改变结局？|[末步决策](geometry/run_01_episodes.jsonl.gz)、[撤销步分支](geometry/revocations.jsonl.gz)、[下楼与同层实例分支](geometry/terminal_instances_01.json)、[完整的正负对照](motion_stop_result.json)。|

**复算顺序。** 本地运行 `scripts/named_audit.py inventory VIDEO_ROOT NEW_JSON`。服务器使用 `scripts/named_audit.py scan RESEARCH_ROOT SERVER_VIDEO_ROOT NEW_JSON EMPTY_OUTPUT`，再运行 `scripts/panel_checks.py`、`scripts/room_frontiers.py` 和 `scripts/exposure.py`。它们都接受显式输入与输出路径。Habitat-Sim 和模型只在服务器运行；原生动作、采样、种子、调用脚本和散列见各实验记录。新建输出目录，避免覆盖历史检查。完整分析的文字可用 `python scripts/assemble_report.py NEW_REPORT.md` 重新生成。

**未结问题。** 未认证的历史帧、未保存的逐帧 DINO 原始返回、历史三维云源点、全部前沿未过滤集合或所有房间 GT，均未通过猜测补齐。可见性检验和末端动作实验不构成新算法的持续在线运行。冻结修复后的相同感知服务、再做非特权在线配对和独立场景检验，是将这份归因报告转为第四章性能结论的必要步骤。
"""
    doc=head+toc+body+"\n\n## 6. 第四章选题与创新性检验\n\n"+method+"\n\n"+reproducibility
    # Include the scope and outcome of supplementary downstream tests in the complete report.
    doc+="\n\n## 补充实验原始审查摘要\n\n"+sem[sem.index("\n")+1:].strip().replace("](./","](")
    # This section was authored in the semantic subdirectory. Preserve its relative references.
    import re
    last=doc.index("## 补充实验原始审查摘要")
    doc=doc[:last]+re.sub(r"\]\((?!https?://|#)([^)]+)\)",lambda m:"](semantic/"+m[1]+")",doc[last:])
    doc+="\n\n## 附录：全部 92 个 Episode 的独立证据条目\n\n每个标题使用数据集 UID，检索原文件名或 UID 即可定位。所有 `关键帧` 链接指向从对应原 JPG 取出的图组；图中标签使用决策步。相机／检测的语义重放与原 JPG 的作用已在正文区分。\n\n"+appendix+"\n"
    labels=read(HERE/"media_index.json")
    assert len(labels)==92 and appendix.count("### ")==len(labels)
    assert all(doc.count("### "+u+" ·")==1 and doc.count("`"+r["filename"]+"`")==1 for u,r in labels.items())
    with out.open("x",encoding="utf-8",newline="\n") as f:f.write(doc)


if __name__=="__main__":main()
