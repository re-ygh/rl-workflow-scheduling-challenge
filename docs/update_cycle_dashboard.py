"""Refresh the offline Persian dashboard from completed experiment metadata."""
import json
import re
from html import escape
from pathlib import Path


METRICS = {"makespan_s": "زمان", "energy_j": "انرژی", "cost_cents": "هزینه",
           "sla_tardiness_s": "دیرکرد"}
START = "<!-- cycle dashboard start -->"
END = "<!-- cycle dashboard end -->"
ROAD = '<section id="road">'
CSS = """/* cycle styles */
.cycle .bar{grid-template-columns:65px 1fr 102px;gap:9px}
.cycle th:first-child{width:26%;overflow-wrap:anywhere}
.cycle .track{height:19px}
.cycle small{display:block}
.cycle tr[aria-current=true] th{color:var(--teal);font-weight:800}
.cycle .line{flex-wrap:wrap}
nav{flex-wrap:wrap}
@media screen and (max-width:520px){
.cycle .bar{grid-template-columns:48px 1fr 85px}
.cycle table{font-size:11px}
.cycle td{overflow-wrap:anywhere}
}
@media print{.cycle article{padding:16px}.cycle .note{margin-block-start:10px}}
/* end cycle styles */"""


def fa(value):
    return str(value).translate(str.maketrans("0123456789.-", "۰۱۲۳۴۵۶۷۸۹٫−"))


def number(value, signed=False):
    if value is None:
        return "—"
    places = 2 if abs(value) >= .01 else 4
    s = f"{abs(value):.{places}f}".rstrip("0").rstrip(".")
    if value and s == "0":
        s = "&lt;۰٫۰۰۰۱"
    sign = "−" if value < 0 else "+" if signed and value else ""
    return f'<bdi dir="ltr">{sign}{fa(s)}</bdi>'


def cell(value):
    cls = "" if not value else "plus" if value > 0 else "minus"
    return f'<td class="{cls}">{number(value, True)}</td>'


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def render(path, meta, latest):
    stats = load(path.parent / "summary.json")
    primary = meta["primary"]
    focus = stats[primary]
    labels = {k: escape(meta["labels"].get(k, k)) for k in stats}
    cost = focus["cost_cents"]
    n = cost["wins"] + cost["ties"] + cost["losses"]
    rows, bars = [], []
    for key, arm in stats.items():
        if key == "full":
            continue
        cells = "".join(cell(arm[m]["mean_pct"]) for m in METRICS)
        rows.append(f'<tr aria-current="{str(key == primary).lower()}"><th scope="row">'
                    f'{labels[key]}</th>{cells}</tr>')
    for key, title in METRICS.items():
        counts = [focus[key][k] for k in ("wins", "ties", "losses")]
        if sum(counts) != n:
            raise ValueError(f"Unmatched metric count in {path}")
        chart = "".join(f'<i class="{cls}" style="width:{100*c/n:.6f}%"></i>'
                        for cls, c in zip(("", "flat", "loss"), counts))
        values = " / ".join(map(fa, counts))
        bars.append(f'<div class="bar"><span>{title}</span><div class="track" aria-hidden="true">'
                    f'{chart}</div><strong>{values}</strong></div>')
    base = "experiments/" + escape(path.parent.parent.name)
    links = "".join(f'<a href="{base}/results/{file}">{title}</a>' for file, title in (
        ("runs.csv", "اجرای هر روش"), ("verification.json", "بازپخش مستقل"),
        ("decisions.csv", "تصمیم‌ها"), ("gains.csv", "تغییرات هر گراف"), ("summary.json", "خلاصه")))
    idx = int(meta["number"])
    heading = "آخرین آزمایش" if latest else "آزمایش"
    confidence = "بازهٔ ۹۵٪ برای هزینه در دسترس نیست."
    if cost["low"] is not None:
        confidence = (f'بازهٔ ۹۵٪ کاهش هزینه از {number(cost["low"])} تا {number(cost["high"])} درصد است.')
    if idx == 59:
        effect = load(path.parent / "strata.json")["vs_full"][primary]["cost_cents"]
        confidence = (f'بازهٔ طبقه‌بندی‌شدهٔ ۹۵٪ از {number(effect["low"])} تا {number(effect["high"])} درصد است. '
                      'پس از اصلاح هولم، کاهش زمان، انرژی و هزینه معنادار بود. برای دیرکرد شواهد کافی نبود.')
        links += f'<a href="{base}/results/strata.json">آزمون آماری</a>'
    if (path.parent / "terminal_audit.json").exists():
        links += f'<a href="{base}/results/terminal_audit.json">صحت پیش‌بینی‌ها</a>'
    omitted = [f'{METRICS[m]} در {fa(focus[m]["zero_baselines"])} گراف' for m in METRICS
               if focus[m]["zero_baselines"]]
    note = " درصدهای با مبنای صفر حذف شدند. " + "، ".join(omitted) if omitted else ""
    method = labels[primary]
    titles = "".join(f"<th>{title}</th>" for title in METRICS.values())
    return f"""<section class="cycle" id="cycle-{idx}">
<div class="heading"><div><div class="eyebrow">{heading} {fa(idx)} &nbsp; / &nbsp; دادهٔ توسعه</div>
<h2>{escape(meta['title'])}</h2></div><span class="tag blue">{fa(n)} گراف</span></div>
<div class="fork"><div><h3>{method}</h3><p>{escape(meta['verdict'])}</p></div>
<div><h2>{fa(focus['joint'])} از {fa(n)} گراف</h2><small>کاهش هزینه بدون افزایش زمان، انرژی یا دیرکرد در همان گراف</small></div></div>
<article style="margin-top:16px"><h3>میانگین درصد کاهش نسبت به مدل فعلی ۴۸</h3>
<p class="sub">هر گراف وزن مساوی دارد. عدد منفی یعنی عملکرد بدتر. خط تیره یعنی درصد قابل محاسبه نیست.</p>
<table aria-label="درصد تغییر در آزمایش {fa(idx)}"><thead><tr><th>روش</th>{titles}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="sub">برای {method}، میانهٔ کاهش هزینه {number(cost['median_pct'])} درصد بود. {confidence}{note}</p></article>
<div class="split even"><article><h3>نتیجهٔ {method} در هر معیار</h3>
<div class="key"><span style="--color:var(--bar)">بهتر</span><span style="--color:#95a7b6">برابر</span><span style="--color:var(--red)">بدتر</span></div>
{''.join(bars)}</article>
<article><h3>اثر روی تصمیم و زمان اجرا</h3>
<p>در مسیر {method}، انتخاب در {fa(focus['changes'])} وضعیت با انتخاب مدل فعلی در همان وضعیت فرق داشت.</p>
<div class="note">هر تصمیم به‌طور متوسط {number(focus['ms'])} میلی‌ثانیه زمان برد. این عدد برای مدل فعلی {number(stats['full']['ms'])} میلی‌ثانیه بود. در مجموع {fa(focus['steps'])} گام فرضی اجرا شد.</div></article></div>
<div class="note blue"><strong>پیشنهاد پس از آزمایش {fa(idx)}</strong><br>{escape(meta['next'])}</div>
<footer>شواهد<a href="{base}.md">گزارش {fa(idx)}</a>{links}</footer>
</section>"""


def refresh(docs):
    source = docs / "status.html"
    html = source.read_text(encoding="utf-8")
    records = {}
    for path in (docs / "experiments").glob("[0-9]*-*/results/dashboard.json"):
        idx = int(path.parent.parent.name.split("-")[0])
        if idx < 53:
            continue
        meta = load(path)
        if idx in records or int(meta["number"]) != idx:
            raise ValueError(f"Check experiment number for {path}")
        records[idx] = path, meta
    if not records:
        raise ValueError("No cycle metadata found")
    last = max(records)
    latest = records[last][1]
    pages = [render(*records[i], i == last) for i in sorted(records, reverse=True)]
    if START in html:
        html = html[:html.index(START)] + html[html.index(END) + len(END):].lstrip()
    if ROAD not in html:
        raise ValueError("Dashboard roadmap missing")
    html = re.sub(r"/\* cycle styles \*/.*?/\* end cycle styles \*/\n", "", html, flags=re.S)
    html = html.replace("</style>", CSS + "\n</style>", 1)
    html = re.sub(r'<a href="#cycle-\d+">[^<]*</a>', "", html)
    html = html.replace('<a href="#road">', f'<a href="#cycle-{last}">آزمایش {fa(last)}</a><a href="#road">', 1)
    html = re.sub(r'۴۷ تا \d+</title>', f'۴۷ تا {fa(last)}</title>', html)
    date = escape(latest.get("date_fa", "۲۲ آذر ۱۴۰۵"))
    hero = (f'رایانش توزیع‌شده &nbsp; / &nbsp; {date} &nbsp; / &nbsp; تا آزمایش {fa(last)}</div>\n'
            f'<h1>زمان‌بندی‌ها معتبرند.<br><strong>{escape(latest["title"])}</strong></h1>\n'
            f'<p>{escape(latest["verdict"])}</p></div>')
    html = re.sub(r'رایانش توزیع‌شده &nbsp;.*?</p></div>', lambda _: hero, html, count=1, flags=re.S)
    todo = ('<div class="todo now"><span class="num">۱</span><div><h3>گام بعدی پیشنهادی</h3>'
            f'<p>{escape(latest["next"])}</p></div></div>')
    html = re.sub(r'<div class="todo now">.*?</div></div>', lambda _: todo, html, count=1)
    html = re.sub(r'۴۹ تا \d+ به‌روز', f'۴۹ تا {fa(last)} به‌روز', html)
    html = html.replace("۰۴ &nbsp; / &nbsp; مسیر تا تحویل", "مسیر تا تحویل")
    html = html.replace(ROAD, "\n".join([START, *pages, END, ROAD]))
    source.write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    refresh(Path(__file__).resolve().parent)
