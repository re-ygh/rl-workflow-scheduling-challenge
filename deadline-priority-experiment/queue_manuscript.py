"""Build the research manuscript and defense PDFs from replayed CSVs (ReportLab)."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

PRESSURE = "--pressure" in sys.argv
ROOT = Path(__file__).resolve().parent / ("pressure-results" if PRESSURE else "queue-results")
OUTPUT = ROOT / "delivery"
GROUPS = ["S1","S2","S3","CyberShake","Inspiral","Montage"]
METRICS = ["makespan_s","energy_j","cost_cents","sla_tardiness_s"]
LABELS = ["Time (s)","Energy (J)","Cost (cent)","Late (s)"]
SHORT = ["Makespan","Energy","Cost","Tardiness"]
ARMS = ["prior_interval","no_displacement","no_forecast","fixed_weights","untrained"]
NAMES = ["Previous interval","No displacement","No forecasts","Fixed weights","Untrained"]

def read(name):
    with (ROOT/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def num(n):
    n=float(n)
    return f"{n:,.2f}" if abs(n)<10000 else f"{n:,.0f}"

class Document:
    def __init__(self,path,slides=False):
        self.slides=slides
        self.size=(960,540) if slides else A4
        self.w,self.h=self.size
        self.c=Canvas(str(path),pagesize=self.size,invariant=1)
        self.c.setTitle("Ready queue displacement in workflow scheduling")
        self.n=0
        self.margin=52 if slides else 43
        self.width=self.w-2*self.margin

    def page(self,title):
        if self.n: self.c.showPage()
        self.n+=1
        self.y=self.h-44
        self.c.setFillColor(HexColor("#166258"))
        self.c.setFont("Helvetica-Bold",10)
        self.c.drawString(self.margin,self.y,"DISTRIBUTED SYSTEMS   /   RESEARCH CHALLENGE 02")
        self.y-=28
        self.par(title,33 if self.slides else 23,bold=True)
        self.c.setStrokeColor(HexColor("#9fbeb8"))
        self.c.line(self.margin,32,self.w-self.margin,32)
        self.c.setFont("Helvetica",9)
        self.c.drawString(self.margin,18,"Ready queue displacement   |   December 2026")
        self.c.drawRightString(self.w-self.margin,18,str(self.n))

    def par(self,text,size=None,bold=False):
        size=size or (21 if self.slides else 11.8)
        style=ParagraphStyle("body",fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=size,leading=size*1.36,textColor=HexColor("#182d32"))
        item=Paragraph(escape(text),style)
        _,h=item.wrap(self.width,1000)
        self.y-=h
        if self.y<40: raise ValueError(f"Page {self.n} overflow: {text[:60]}")
        item.drawOn(self.c,self.margin,self.y)
        self.y-=10

    def heading(self,text):
        self.par(text,16,bold=True)

    def table(self,headers,rows,widths=None):
        from reportlab.platypus import Table,TableStyle
        widths=widths or [1/len(headers)]*len(headers)
        tab=Table([headers]+list(rows),colWidths=[self.width*x for x in widths])
        tab.setStyle(TableStyle([("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("TEXTCOLOR",(0,0),(-1,0),HexColor("#ffffff")),("BACKGROUND",(0,0),(-1,0),HexColor("#19594f")),
            ("FONTSIZE",(0,0),(-1,-1),16 if self.slides else 9.4),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#f0f5f3"),HexColor("#ffffff")]),
            ("ALIGN",(1,0),(-1,-1),"RIGHT"),("TOPPADDING",(0,0),(-1,-1),7 if self.slides else 3),
            ("BOTTOMPADDING",(0,0),(-1,-1),7 if self.slides else 3)]))
        _,h=tab.wrap(self.width,1000)
        self.y-=h
        if self.y<40: raise ValueError(f"Table overflow {self.n}")
        tab.drawOn(self.c,self.margin,self.y)
        self.y-=14

    def close(self):
        self.c.save()


def main():
    OUTPUT.mkdir(exist_ok=True)
    group={(r["group"],r["metric"]):r for r in read("groups.csv")}
    stats={(r["comparator"],r["metric"]):r for r in read("paired.csv")}
    coverage=read("action_coverage.csv")
    audit=read("displacement_audit.csv")
    child=read("child_probes.csv")
    seen=[r for r in child if r["observed"]=="True"]
    rival=read("rival_probes.csv")
    runtime=read("runtime.csv")
    hardware=json.loads((ROOT/"hardware.json").read_text())
    bounds={r["group"]:r for r in read("bounds.csv") if r["reference"]=="paper"}
    sums=lambda rows,k:sum(float(r[k]) for r in rows)
    improvements=sum(float(r["gain_vs_prior_interval"])>0 for r in group.values())
    passes=sum(float(r["gain_vs_published"])>5 for r in group.values())
    pairs=int(sums(coverage,"total_pairs"))
    decisions=int(sums(coverage,"decisions"))
    flips=int(sums(audit,"choices_changed"))
    mae=lambda data,a,b:mean(abs(float(r[a])-float(r[b])) for r in data)
    dev=list(csv.DictReader((ROOT.parent/"queue-pilot/metrics.csv").open()))
    def cell(g,m,key): return float(group[g,m][key])
    def effects(ref): return [[g]+[f"{cell(g,m,'gain_vs_'+ref):+.2f}%" for m in METRICS] for g in GROUPS]
    full=[r for r in runtime if r["variant"]=="full"]
    paper=Document(OUTPUT/"manuscript.pdf")
    title = "Deadline exposure and rival displacement in workflow scheduling" if PRESSURE else "Ready queue displacement in learned workflow scheduling"
    paper.page(title)
    paper.heading("Abstract")
    if PRESSURE:
        paper.par(f"We ask whether an actor can improve workflow scheduling by pricing both the VM reservation imposed on an urgent rival and the ready deadlines crossed by a slower placement. A four-graph development sweep selected the initial penalty before the 45-run benchmark. The full policy lowered {improvements}/24 group means relative to the previous interval-reward actor. Group tardiness fell 94.86% on S3 and 99.28% on CyberShake, but rose 258.40% on S2 and 513.90% on Inspiral. None of the four synthetic paired comparisons reached Holm-adjusted significance. A linear relaxation places joint time-energy-cost improvement below 5% against the printed means in every group.")
    else:
        paper.par(f"Scheduling a ready task changes both its descendants' release times and the choices available to other tasks that are ready now. We test whether an actor benefits from a per-placement estimate of the deadline delay imposed on its most urgent ready competitor. The method scores the complete task-machine product and trains separately on each workflow. Across 45 replayed schedules it lowers {improvements} of 24 group means relative to the previous interval-reward actor. Removing the feature from the trained scores changes {flips:,} of {decisions:,} decisions. A capacity and energy relaxation bounds the room for simultaneous improvement under the released machine profiles.")
    paper.heading("Research question")
    paper.par("Does an estimate of the opportunity cost of occupying a free machine improve a policy that already sees immediate placement costs and predicted effects on direct children? The independent variable is a learned input for displaced work. The primary engineering comparator uses the previous branch's full interval-reward policy. A freshly retrained removal control isolates the additional input under the current runtime.")
    if PRESSURE:
        paper.par("This follow-up also prices the gap between a pair's finish and the earliest feasible finish, weighted by ready deadlines crossed. The retrained flat-gap control isolates the value of this modulation from the stronger preference for short work. The follow-up was motivated by the first study's official outcomes and evaluated on the same official workflows.")
    paper.heading("Scope of the claim")
    paper.par(f"The six reporting groups contain 30 independent synthetic DAGs and three fixed scientific topologies. Results describe instance-specific optimization after 20 episodes. The strict printed threshold is cleared in {passes} of 24 cells. The grading comparator requires verified DAQ-TORL schedules evaluated with the same deadlines. The archive contains the published group means.")
    paper.par("Reproducibility. The branch research/ready-queue-displacement contains training code, checkpoints, replay CSVs, per-decision scores, diagnostic forks and the development sweep. Study 03 settings are recorded in c4ecfdc. Study 04 settings and the fresh development sweep are recorded in 3072d79.",10)
    paper.page("Scheduling model and related work")
    paper.par("At an event, every task whose parents have completed can reserve any free VM. The selected placement starts after both VM availability and incoming transfers permit it. A reservation occupies the machine until completion. Computation takes task MI divided by VM MIPS. On different machines the transfer takes 8 times the edge size in kB divided by 1000 times the link bandwidth in Mbps.")
    paper.par("Makespan is the last finish. Energy charges all VMs idle power over makespan and adds active-minus-idle power over execution. Cost charges the VM's rate over execution time. Tardiness sums max(0, finish minus supplied due date) over tasks. These four outcomes use the independent course evaluator.")
    paper.heading("How the mechanism differs")
    for p in [
        "DAQ-TORL [1] represents joint task-resource actions and filters candidates before Q scoring. Our actor receives a forecast for every feasible pair, including the cost that placing one task may impose on another ready task.",
        "PEFT [2] estimates downstream completion using an optimistic cost table. Our added feature prices interference between two simultaneously ready tasks, which may have no dependency edge.",
        "Abrishami et al. [3] propagate deadlines along partial critical paths. We use inherited effective deadlines to identify a competing task and ask how placing another job changes its earliest completion.",
        "Decima [4] distributes a time-based objective across event intervals. We retain the team's interval decomposition so that retraining with a disabled feature isolates the representation change.",
        "Jayanetti et al. [5] optimize energy and time for precedence-constrained work. Here the evaluation also prices money and task-level lateness, exposing trade-offs hidden by a single reward.",
        "Abels et al. [6] condition value estimates on objective preferences. Our actor derives preferences from live workflow state. A retrained equal-weight control tests their contribution."]:
        paper.par(p,10.7)
    paper.page("A forecast for competing ready tasks")
    paper.par("Let F(i,j) be the simulator's projected finish for ready task i on free VM j at event time t. Effective deadlines propagate backward through the DAG. Each parent inherits the minimum of its own due date and each child's effective deadline less that child's fastest duration. For candidate (i,j), select rival r with the earliest effective deadline among all other ready tasks. Resolve ties by the simulator's ready order.")
    paper.par("The rival's current best finish B is min over k of F(r,k). After reserving j, estimate its best finish A as the smaller of its best remaining alternative and F(i,j) + F(r,j) - t. The second term assumes the rival's entire current finish offset must be paid again after j becomes free. This can overstate delay when an incoming transfer can overlap that wait. A currently busy VM may also become available. The fork diagnostic measures both effects.")
    paper.par("Define displacement D = max(0,A - d_r) - max(0,B - d_r), using the rival's effective deadline d_r. D is zero with one ready task. A single free machine gives an infinite alternative. The actor receives log(1 + D / s), where s is the median fastest task duration, floored at one second. D has units of seconds. It estimates immediate rival delay under a restrictive service assumption, without reading future episode outcomes.")
    paper.heading("Decision and training algorithm")
    for i,p in enumerate(["Enumerate all ready task and free VM pairs and compute immediate projections.",
        "Project direct-child finish, child tardiness and occupancy penalty for each placement. Find the two earliest effective deadlines so each candidate excludes itself as rival.",
        "Form a feature row per pair. Compute four scores from learned linear heads. Compute state weights as 0.05 + 0.80 times a four-way softmax. Their weighted sum is the actor logit.",
        "During training sample from the pair softmax. Accumulate normalized changes in the four objectives, including tardiness accrued between events. Update actor and critic using discounted returns.",
        "Freeze parameters after episode 20. Execute the highest-logit pair and export the schedule and scores."],1):
        paper.par(f"{i}. {p}",10.5)
    paper.par("For R ready tasks and V free VMs the added feature takes O(R log R + RV) time and O(RV) temporary storage. The child forecast also processes relevant dependency edges and possible destination VMs. Final inference makes zero hypothetical simulator calls.",10.5)
    paper.page("Development and evaluation protocol")
    paper.par("Four independently generated layered development DAGs use 60, 120, 90 and 160 tasks and seeds 8101 through 8104. Their communication multipliers are 1, 60, 10 and 4. Each setting receives 20 episodes per DAG. The selection score averages the four ratios of development group means, using the disabled-feature control as denominator. One configuration is shared by all official runs.")
    baseline=[mean(float(r[m]) for r in dev if r["arm"]=="g0.96-p0") for m in METRICS]
    dt=[]
    for arm in dict.fromkeys(r["arm"] for r in dev):
        ratios=[mean(float(r[m]) for r in dev if r["arm"]==arm)/b for m,b in zip(METRICS,baseline)]
        dt.append([arm]+[f"{r:.3f}" for r in ratios+[mean(ratios)]])
    paper.table(["Setting","Time","Energy","Cost","Late","Mean"],dt,[.24,.15,.15,.15,.15,.16])
    paper.par("The selected initialization puts coefficient -4 on displacement in the tardiness head. Training can move or reverse it. Discount is 0.96 per decision, batch size is 64, and actor/gate and critic update rates are 0.008 and 0.03. Every full and ablated actor receives the same 20-episode budget. The untrained control uses the same parameter initialization and zero updates.")
    paper.par("S1, S2 and S3 contain ten independent DAGs each with 500, 750 and 1000 tasks. They use 5, 7 and 5 VMs. CyberShake, Inspiral and Montage each use a fixed 1000-task topology, seven VMs and five training seeds. The synthetic seeds are 42 + 1000(k-1) and the scientific seeds run from 42 to 4042 in steps of 1000. All final actions use deterministic argmax.")
    paper.par("For each metric, match by DAG and seed. Bootstrap the 30 synthetic blocks 10,000 times, preserving group sizes. Report two-sided Wilcoxon signed-rank tests, rank-biserial effects and Holm correction across four outcomes per comparator. Scientific seed repeats describe variability on each topology. Group-wise percent gain uses the ratio of group means. The paired analysis averages individual percent gains and can differ sharply for small denominators.")
    if PRESSURE:
        paper.page("Adding deadline exposure to the finish gap")
        paper.par("The first study measured the delay imposed on one rival. Several tasks can become overdue during the same machine reservation. To represent that pressure, sort the effective deadlines of all distinct ready tasks. Let b be the minimum projected finish across all feasible pairs, and let f be the finish of the current candidate.")
        paper.par("The exposure fraction q counts ready deadlines in (b, f] divided by the ready-task count. Append log(1 + (f-b)/s) times (1+q) to the actor features. A common initialization of -4 on all four heads favors small gaps. Training updates the heads and their state mixer. All pairs stay eligible. Binary searches add O(R log R + RV log R) time and O(RV) storage per event. No inference rollouts are needed.")
        paper.par("Four fresh development DAGs with 75, 125, 105 and 155 tasks use seeds 9011 through 9014 and communication multipliers 2, 80, 8 and 20. Every setting trains 20 episodes. A zero initial coefficient remains trainable. The same ratio-of-means rule selected the penalty shown below. The earlier pilot on page 4 selected the retained rival module.")
        pdata=list(csv.DictReader((ROOT.parent/"pressure-pilot/metrics.csv").open()))
        def devmean(k,m):
            return mean(float(r[m]) for r in pdata if int(r["coefficient"])==k)
        pt=[]
        for k in [0,4,16,48]:
            ratios=[devmean(k,m)/devmean(0,m) for m in METRICS]
            pt.append([str(k)]+[f"{v:.3f}" for v in ratios+[mean(ratios)]])
        paper.table(["Initial penalty","Time","Energy","Cost","Late","Mean"],pt)
        paper.par("Flat-gap retraining sets q to zero while keeping the coefficient, training schedule, rival displacement and child projections. The no-displacement arm removes both new inputs. The no-forecast arm additionally removes direct-child projections. Their encoders and actors are exactly those of the earlier trained removal controls, so these two controls share their runs.")
        modulation=read("modulation_audit.csv")
        paper.par(f"At deterministic inference the deadline fraction changes {int(sums(modulation,'choices_changed')):,} of {decisions:,} argmax decisions when its contribution alone is removed. It increases the gap feature on {int(sums(modulation,'modulated_pairs')):,} pairs. The retrained comparison below allows the other parameters to adapt.",10)
        raw=[r for r in read("paired.csv") if r["comparator"]=="flat_gap"]
        paper.table(["Full vs flat gap","Wins","Ties","Losses","Holm p"],[[SHORT[i],r["wins"],r["ties"],r["losses"],f"{float(r['holm_p']):.3g}"] for i,r in enumerate(raw)])
        phase=read("paired_vs_first_study.csv")
        paper.par("Against the first displacement model the full follow-up wins " + ", ".join(f"{r['wins']}/30 for {SHORT[i].lower()}" for i,r in enumerate(phase)) + ". Paired estimates, effects and uncertainty intervals for this secondary comparison are included in paired_vs_first_study.csv.",10)
    paper.page("Replayed physical outcomes")
    paper.par("The first table gives means across ten DAGs per synthetic group or five seeds per scientific topology. The second gives sample standard deviations in the same units. Lower values are favorable in every column.")
    for key in ["full","full_sd"]:
        paper.heading("Group means" if key=="full" else "Within-group standard deviations")
        paper.table(["Group"]+LABELS,[[g]+[num(cell(g,m,key)) for m in METRICS] for g in GROUPS],[.18,.2,.23,.2,.19])
    paper.heading("Gain relative to the previous interval actor")
    paper.table(["Group"]+SHORT,effects("prior_interval"),[.21,.19,.19,.19,.22])
    paper.par("Positive percentages indicate lower resource use or lateness. The previous actor's 45 interval schedules were independently replayed in the preceding branch review. This study also retrains its closest structural control on the current hardware.",10)
    paper.page("Paired comparisons and ablation")
    paper.par("In the table below each entry is the number of synthetic DAGs won by the full agent out of 30. The no-displacement arm keeps the child forecast. The no-forecast arm disables both the rival estimate and the action-conditioned child projections and retains static DAG/deadline inputs. The fixed arm trains with equal preferences. Every control schedule passes independent replay.")
    paper.table(["Comparator"]+SHORT,[[name]+[stats[arm,m]["wins"] for m in METRICS] for arm,name in zip(ARMS,NAMES)],[.29,.18,.17,.16,.2])
    paper.heading("Full policy versus the previous interval parameters")
    tab=[]
    for m,label in zip(METRICS,SHORT):
        r=stats["prior_interval",m]
        tab.append([label,f"{float(r['mean_percent_improvement']):+.1f}",f"{float(r['median_percent_improvement']):+.1f}",
                    f"[{float(r['percent_ci_low']):+.1f}, {float(r['percent_ci_high']):+.1f}]",
                    f"{float(r['rank_biserial']):+.2f}",f"{float(r['holm_p']):.3g}"])
    paper.table(["Metric","Mean %","Median %","95% CI on mean","Effect","Holm p"],tab,[.18,.14,.15,.26,.13,.14])
    significant=[SHORT[i] for i,m in enumerate(METRICS) if float(stats["prior_interval",m]["holm_p"])<.05 and float(stats["prior_interval",m]["raw_ci_low"])>0]
    paper.par("Synthetic endpoints with an improvement-direction raw interval and Holm p below 0.05: "+(", ".join(significant) if significant else "none")+". The paired.csv file contains raw-unit intervals, ties, losses and corrected tests for every control. Correction is within each comparator, so comparisons across controls remain exploratory.")
    paper.par("An ablation estimates the effect of training with a component available. An inference-time removal asks a different question about the current coefficients. Both are reported because a component can change decisions frequently while the retrained policy learns compensating behavior.")
    sg=next(r for r in read("paired.csv") if r["comparator"]=="untrained" and r["metric"]=="sla_tardiness_s")
    paper.par(f"Relative to its own initialized control the full actor reduces total tardiness on {sg['wins']} synthetic DAGs, ties on {sg['ties']}, and loses on {sg['losses']}. The Holm-adjusted p-value is {float(sg['holm_p']):.3g}. This comparison measures the incremental effect of learning on a deliberately informed initialization.",10.5)
    if PRESSURE:
        chance=[stats["uniform_chance",m] for m in METRICS]
        paper.par("Against uniform feasible-pair sampling, the trained actor wins " + ", ".join(f"{r['wins']}/30 on {SHORT[i].lower()}" for i,r in enumerate(chance)) + ". This additional behavioral control measures performance against chance. The initialized control above isolates the effect of training more closely.",10.5)
    paper.page("Forecast accuracy and decision authority")
    paper.par(f"The independent trace audit verified the complete ordered Cartesian product at all {decisions:,} decisions and all {pairs:,} pair scores. Recomputing logits from checkpoints recovered the chosen action at every event. Setting all newly introduced queue-feature contributions to zero at inference changed {flips:,} choices ({100*flips/decisions:.2f}%). {int(sums(audit,'positive_pairs')):,} pair estimates had positive displacement.")
    paper.table(["Quantity","Result"],[
        ["Rival fork observations",str(len(rival))],["Rival displacement MAE (seconds)",num(mae(rival,"forecast_s","observed_s"))],
        ["Observed child targets / attempts",f"{len(seen)} / {len(child)}"],
        ["Child maximum finish-delay MAE (seconds)",num(mae(seen,"full_s","reference_s"))],
        ["Simple child estimate MAE on same targets",num(mae(seen,"simple_s","reference_s"))],
        ["Offline fork steps across both diagnostics",num(sums(child,"fork_steps")+sums(rival,"fork_steps"))]
        ],[.72,.28])
    paper.par("For one run per group, rival probes sample every 25th decision with at least two ready tasks. Each probes the chosen pair and a maximum-predicted-displacement alternative when distinct. A simulator fork takes the candidate, then serves the rival on its earliest-finishing feasible VM. The target subtracts baseline effective-deadline overrun from the rival's observed effective-deadline overrun. These targeted probes deliberately emphasize high predictions. They measure accuracy under that continuation rule.")
    paper.par("Direct-child probes use six progress milestones per sampled run and an earliest-finish continuation capped at 32 assignments. Targets still unassigned at the cap are censored. Conditional error can favor easy-to-observe children. Each estimate is deterministic. The probes characterize error empirically and do not provide calibrated predictive intervals.")
    paper.heading("Adaptive preferences")
    paper.table(["Median per-run weight range"]+SHORT,[["Full actor"]+[f"{median(float(r['range_'+k]) for r in coverage):.3f}" for k in "MECL"]],[.34,.17,.16,.16,.17])
    paper.page("Physical limits and the DAQ comparison")
    paper.par("Could any scheduler reduce time, energy and cost together by five percent? For each workflow introduce makespan T and busy times h_j between zero and T. Total processed work requires sum_j MIPS_j h_j = total MI. Enforce T at least the maximum of the capacity bound and the fastest-VM critical path. Relax indivisibility, contention and communication. This feasible set contains every valid schedule.")
    paper.par("Minimize a shared multiplier z on the three group reference means. Constrain average T, average energy and average cost using the official linear formulas in T and h. Every feasible real schedule induces a point in this relaxation, so 100(1 - z*) is an optimistic upper bound on simultaneous percentage gain. Adding tardiness can only restrict the original problem further.")
    paper.table(["Group","Makespan floor (s)","Paper 95% time (s)","Joint gain ceiling"],[
        [g,num(bounds[g]["makespan_floor_s"]),num(bounds[g]["makespan_target_s"]),f"{float(bounds[g]['max_simultaneous_gain_pct']):.2f}%"] for g in GROUPS],[.20,.26,.27,.27])
    paper.heading("Measured gains against printed DAQ means")
    paper.table(["Group"]+SHORT,effects("published"),[.21,.19,.19,.19,.22])
    paper.par(f"Only {passes}/24 cells clear the strict threshold against rounded published aggregates. All six joint ceilings are below five percent for those references. This certificate concerns the supplied VM profiles and printed reference values. A same-evaluator DAQ rerun can change the denominators. Paired DAQ significance cannot be inferred from group means.",10.7)
    paper.page("Reproduction and research limitations")
    paper.par(f"The full cohort used {int(sums(full,'train_steps')):,} training decisions and {int(sums(full,'gradient_updates')):,} gradient updates. Summed full-cohort training time was {sums(full,'train_s')/3600:.2f} worker-hours. Median inference was {median(float(r['inference_s']) for r in full):.2f} s per run. Median per-run mean and 95th-percentile scoring latencies were {median(float(r['score_ms_mean']) for r in full):.3f} and {median(float(r['score_ms_p95']) for r in full):.3f} ms. The actor has {full[0]['selection_parameters']} selection and {full[0]['critic_parameters']} critic parameters. These latency measurements exclude replay and diagnostic forks.")
    paper.par(f"Platform {hardware['platform']}, CPU {hardware['processor']}, {hardware['logical_cpus']} logical CPUs, {hardware['workers']} workers, Python {hardware['python']} and NumPy {hardware['numpy']}. Runtime.csv records measured costs for every control. Individual worker times overlap. Models, schedules and raw decision traces are provided for deterministic verification.")
    paper.par("The development generator covers only four graphs. The official DAGs already informed earlier work, so held-out generalization remains open. The rival forecast uses a single competing task and excludes newly freed machines. Effective deadlines are internal urgency signals. Reported tardiness always uses the official deadlines. The study establishes a mechanism and empirical trade-offs. A first-in-literature or publication claim requires broader review.")
    paper.heading("References")
    for s in ["[1] Momenzadeh & Khaledian. DAQ-TORL. Future Generation Computer Systems 189, 108881. doi.org/10.1016/j.future.2026.108881",
        "[2] Arabnejad & Barbosa. List Scheduling Algorithm for Heterogeneous Systems by an Optimistic Cost Table. IEEE TPDS. doi.org/10.1109/TPDS.2013.57",
        "[3] Abrishami, Naghibzadeh & Epema. Deadline-Constrained Workflow Scheduling Algorithms for Infrastructure as a Service Clouds. FGCS. doi.org/10.1016/j.future.2012.05.004",
        "[4] Mao et al. Learning Scheduling Algorithms for Data Processing Clusters. SIGCOMM 2019. doi.org/10.1145/3341302.3342080",
        "[5] Jayanetti, Halgamuge & Buyya. Deep Reinforcement Learning for Energy and Time Optimized Scheduling of Precedence-Constrained Tasks in Edge-Cloud Computing Environments. FGCS. doi.org/10.1016/j.future.2022.06.012",
        "[6] Abels et al. Dynamic Weights in Multi-Objective Deep Reinforcement Learning. ICML 2019. proceedings.mlr.press/v97/abels19a.html"]:
        paper.par(s,9.6)
    if PRESSURE:
        paper.page("Prospective replication on new seeded workflows")
        with (ROOT.parent/"pressure-replication/metrics.csv").open() as f:
            rep=list(csv.DictReader(f))
        a=[r for r in rep if r["arm"]=="prior_interval"]
        b=[r for r in rep if r["arm"]=="exposure"]
        assert len(a)==len(b)==8 and [r["seed"] for r in a]==[r["seed"] for r in b]
        paper.par("The design was fixed in commit b33f179 before running the comparison. Eight fresh layered DAGs use seeds 15011 to 15018 and 80 to 170 tasks. Both algorithms train for 20 episodes on each instance. Projected weights, discount and initialization are inherited from the official run. This probes repeatability on unseen inputs under the same development generator and instance-specific training protocol.")
        rep_table=[]
        for m,label in zip(METRICS,SHORT):
            base=mean(float(r[m]) for r in a)
            new=mean(float(r[m]) for r in b)
            wins=sum(float(x[m])<float(y[m]) for x,y in zip(b,a))
            rep_table.append([label,num(base),num(new),f"{100*(1-new/base):+.2f}%",str(wins)+"/8"])
        paper.table(["Outcome","Prior mean","Exposure mean","Gain","Wins"],rep_table,[.2,.24,.24,.18,.14])
        paper.par("Means use seconds for makespan and total tardiness, joules for energy and cents for cost. Tardiness was zero for both methods on six workflows. Seed 15014 improved from 280,247 to 122,093 seconds, while seed 15017 regressed from 73,124 to 104,366 seconds. Those two cases account for the entire mean tardiness effect. These eight pairs are a separate exploratory replication and do not enter the official 30-block hypothesis tests. The possibility of different behavior on other workflow generators remains open.")
        paper.heading("Training and assessment decisions")
        paper.par("The branch preserves the two pilot sets, the first official study and the follow-up. All endpoints, including regressions and untrained controls, are reported. The same four-objective normalized reward is used in all interval-trained arms. Selection on the development DAGs gives no guarantee of ranking the methods correctly on the larger official graphs.")
        paper.par("A useful follow-up would vary deadline tightness on a separate test population. Here the official release fixes it. Neither the replicated result nor a comparison with the rounded paper values establishes top-tier DAQ superiority. The supplied student ZIP contains the paper, simulator, fixed inputs and deadlines; the external paired reference remains unavailable.")
    paper.page("Four outcomes across the six workflow groups")
    paper.par("Each panel plots the physical group means from the independently replayed schedules. Logarithmic axes retain detail across synthetic and scientific workloads with very different durations. The tables report the corresponding dispersion and signed effect sizes.")
    fig=ROOT/"outcomes.png"
    paper.c.drawImage(str(fig),paper.margin,paper.y-290,width=paper.width,height=290,preserveAspectRatio=True,anchor="c")
    paper.y-=302
    if PRESSURE:
        paper.par("Tardiness fell on 5/10 S1, 4/10 S2 and 8/10 S3 instances. All five CyberShake seeds improved and all five Inspiral seeds regressed. On S2 repeat 10, tardiness rose from 386,827 to 4,098,653 seconds. Large tails explain why a count of wins can disagree with a group mean.",10.5)
    paper.par("Read each pair of bars within its group. The 30 synthetic DAGs supply the independent matched observations for inference. The five repeats per scientific topology quantify training-seed variability on a fixed workflow.")
    paper.heading("Conclusion")
    best=max(group.values(),key=lambda r:float(r["gain_vs_prior_interval"]))
    worst=min(group.values(),key=lambda r:float(r["gain_vs_prior_interval"]))
    def endpoint(r):
        return f"{r['group']} {SHORT[METRICS.index(r['metric'])].lower()} ({num(r['prior_interval'])} to {num(r['full'])})"
    paper.par(f"The largest proportional improvement over the previous actor occurs in {endpoint(best)}. The largest regression occurs in {endpoint(worst)}. The method improves {improvements} of the 24 group outcomes. An operating policy therefore needs an explicit choice of acceptable trade-offs. Per-group variability and the ablations are more informative than a single pooled score.",10.5)
    if PRESSURE:
        improved=[SHORT[i].lower() for i,m in enumerate(METRICS) if float(stats["flat_gap",m]["holm_p"])<.05 and float(stats["flat_gap",m]["raw_ci_low"])>0]
        paper.par("For the incremental deadline modulation over a matched flat-gap actor, synthetic endpoints with positive raw intervals and adjusted significance are " + (", ".join(improved) if improved else "absent in this experiment") + ". The comparison limits how much of the gain can be attributed to the exposure fraction itself.",10.5)
    paper.close()
    slides=Document(OUTPUT/"defense.pdf",slides=True)
    slides.page("What does one VM reservation cost another ready task?")
    slides.par("A learned scheduler can see the finish time of every feasible placement. The decision also changes the choices left to the next task.",22)
    slides.par(f"Across 45 replayed runs, the added feature changed {flips:,} greedy decisions when removed from the trained scores. The four physical outcomes moved in different directions.")
    slides.page("A two-task counterfactual")
    slides.table(["Ready task","VM A finish","VM B finish","Effective deadline"],[["Selected i","3","9","0"],["Rival r","4","5","3"]])
    slides.par("At time zero, reserving A moves the rival's best forecast from 4 to 5. Its predicted overrun rises from 1 to 2 seconds. Reserving B leaves A available. The learned actor scores both choices.")
    slides.page("The actor evaluates every feasible pair")
    slides.par("Compute child forecasts and displacement for each ready task and free VM. Four learned scoring heads represent time, energy, cost and lateness. State-dependent weights mix their outputs.")
    slides.par("Sample during 20 training episodes, then freeze the actor and select the highest score. The independent simulator executes and replays every assignment.")
    slides.page("Pilot selection and matched controls")
    slides.table(["Setting","Time","Energy","Cost","Late","Mean"],dt,[.24,.15,.15,.15,.15,.16])
    slides.par("Normalized development means. The official run uses discount 0.96 and initial displacement coefficient -4. Controls retrain with fixed weights, disabled forecasts, or disabled displacement. A fourth control skips training.")
    if PRESSURE:
        slides.page("How many ready deadlines does a finish gap cross?")
        slides.par("Compare each projected finish with the earliest finish at the event. Count the ready effective deadlines between them. Scale the log finish-gap feature by one plus that fraction.")
        slides.par("A fresh four-graph development sweep selected an initial coefficient of -4. Flat-gap retraining sets the fraction to zero. This tests whether the exposure count adds information beyond a preference for short placements.")
    slides.page("Official gains against the previous interval actor")
    slides.table(["Group"]+SHORT,effects("prior_interval"))
    slides.par("Positive values indicate lower group means. Each scientific row averages five seeds on one topology.",13)
    slides.page("Which changes survive paired testing?")
    slides.table(["Metric","Mean %","Median %","95% CI","Effect","Holm p"],tab)
    slides.par("The independent units are the 30 synthetic DAGs. Percent gain may be unstable for small reference lateness. Inspect raw-unit intervals in the accompanying data.")
    slides.page("What the counterfactuals predict")
    slides.par(f"{len(rival)} sampled rival probes had mean absolute error {num(mae(rival,'forecast_s','observed_s'))} s. Predicted extra lateness can be too large when transfers overlap waiting or another VM becomes free.")
    slides.par(f"Child targets were observed in {len(seen)} of {len(child)} probes. Complete trace replay verified {pairs:,} candidate scores across {decisions:,} decisions.")
    slides.page("How much room do the VM profiles allow?")
    slides.table(["Group","Maximum joint gain vs printed means"],[[g,f"{float(bounds[g]['max_simultaneous_gain_pct']):.2f}%"] for g in GROUPS],[.35,.65])
    slides.par("Fractional work and optimistic communication give the scheduler extra freedom. Even this relaxation cannot achieve a 5% joint improvement on the printed time, energy and cost values.",14)
    slides.page("Live replay and interpretation")
    slides.par("Load the released checkpoint. Recreate one schedule through the full event loop. Compare every assignment to the submitted CSV and read the four physical metrics.")
    slides.par("The defensible claim combines a tested mechanism, replayable comparisons and a feasibility bound. A verified DAQ-TORL schedule set is still required to evaluate the official external award criterion.")
    slides.close()

if __name__=="__main__":
    main()



