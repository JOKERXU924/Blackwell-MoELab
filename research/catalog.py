"""Render a local, dependency-free bilingual index from the staged records."""
from pathlib import Path
from html import escape
import csv
import statistics

ROOT = Path(__file__).resolve().parent
names = """早期缓存与预取 | Cache & prefetch
计时基线 | Timing
算子消融 | Operators
注意力和投影 | Attention
权重转换 | Export
原生服务 | Native serving
插件计数 | Plugin
分组专家 | Grouped experts
专家并行 | EP
跨卡传输 | NIXL
调度与缓存 | Scheduling
专家压缩 | W8A16
推测解码 | Speculation
统一评测 | Evaluation
独立复核 | Audit
误差定位 | Numerical diagnosis
引擎回退 | Fallback
双卡误差 | Rank parity
传输释放 | Transfer lifecycle
对齐重放 | Aligned replay
拒绝记录 | Negative controls
高负载传输 | PD load
通信消融 | Communication
投影候选 | Projection
首次分叉 | First divergence
服务目标 | PD SLO
稳定归约 | Reduction
图捕获 | Graphs
到达率扫描 | Capacity
独立消融 | Ablations""".splitlines()


def table(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def link(p, name):
    return f'<a href="{escape(p)}">{escape(name)}</a>'


def chart(rows, limit):
    return ''.join(f'<div class="bar"><span>{escape(k)}</span><meter min="0" max="{limit}" value="{val}"></meter><b>{val:,.2f}</b></div>' for k,val in rows)


def render():
    phases = [0, *range(5, 34)]
    assert len(phases) == len(names)
    cards = []
    for n, label in zip(phases, names):
        path = ROOT / "history" / f"p{n:02}"
        def group(files):
            return " ".join(link(x.relative_to(ROOT).as_posix(), x.relative_to(path).as_posix())
                            for x in files)
        files = sorted(x for x in path.rglob("*") if x.is_file())
        data = [x for x in files if "source" not in x.relative_to(path).parts]
        src = [x for x in files if x not in data]
        title = "Early" if n == 0 else f"P{n:02}"
        cards.append(f'<article><h3>{title} · {label}</h3>{group(data)}' +
                     (f'<details><summary>历史源码 / Source ({len(src)})</summary>{group(src)}</details>' if src else '') + '</article>')
    rss = table("exports/results/rss.csv")
    memory = [(name,statistics.median(int(x["hwm_kib"]) / 1024 for x in rss if x["name"].startswith(key)))
              for name,key in [("Original ×3","old"),("64 MiB ×3","s64"),("Matched ×1","matched"),("16 MiB ×1","s16")]]
    cap = [(r["arm"],float(r["capacity"])) for r in table("history/p33/capacity.csv")]
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blackwell-MoELab · 研究索引</title>
<style>
body{font:16px/1.55 system-ui;background:#f2f5f8;color:#152b43;max-width:1160px;margin:auto;padding:4vw}
h1{font-size:clamp(29px,5vw,56px);letter-spacing:-.04em;margin:.2em 0}section,article{background:white;border:1px solid #dde5ed;border-radius:14px;padding:18px;min-width:0}
small{color:#156456;letter-spacing:.08em;font-weight:bold}main,.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,325px),1fr));gap:12px}
h3{margin:0 0 10px}a{display:inline-block;text-decoration:none;color:#165fa1;background:#eef5fc;padding:4px 9px;border-radius:6px;margin:3px;overflow-wrap:anywhere;max-width:92%;font-size:14px}
a:hover{text-decoration:underline}input{width:92%;padding:14px;border-radius:10px;border:1px solid #aac1cf;font-size:16px;margin:10px 0 20px}
.bar{display:grid;grid-template-columns:110px 1fr 74px;align-items:center;gap:8px;font-variant-numeric:tabular-nums}b{text-align:right}meter{width:100%}summary{cursor:pointer;color:#526879;margin-top:8px}
</style><small>BLACKWELL-MOELAB / RTX 5090</small><h1>研究记录与复现入口</h1>
<p>本轮复测 · Fresh runs　单卡专家和 CPU 权重转换。其余图表及下方索引为历史证据，未统一重跑。</p>
<p><a href="README.zh-CN.md">复现说明</a><a href="README.md">English</a><a href="exports/results/rss.csv">RSS</a><a href="experts/results/stages.jsonl">MoE 逐阶段</a><a href="experts/results/all_diff.json">16 层 logits</a><a href="manifest.csv">SHA256</a></p>
<div class="charts"><section><h3>P08 · 峰值 RSS 中位数 / MiB</h3>""" + chart(memory,5600) + """
<p>独立子进程。Matched 额外加载原版依赖，单次值仅作诊断。未计为 GPU 显存收益。</p></section>
<section><h3>P33 · 各方案最高通过档位 / req/s</h3>""" + chart(cap,16) + """
<p>历史结果。容量通过不保证所有请求满足 SLO。<a href="history/p33/capacity.csv">原表</a></p></section></div>
<h2>历史资料 / Archive</h2><input type="search" placeholder="按阶段、主题或文件名筛选 / Filter" aria-label="筛选" oninput="for(const a of document.querySelectorAll('article'))a.hidden=!a.textContent.toLowerCase().includes(this.value.toLowerCase())">
<main>""" + "".join(cards) + "</main></html>\n"


if __name__ == "__main__":
    (ROOT / "index.html").write_text(render(), encoding="utf8", newline="\n")
