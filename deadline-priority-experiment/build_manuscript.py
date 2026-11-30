"""Typeset the reproducible research manuscript from audited results."""
import argparse
import json
from pathlib import Path

from analyze import GROUPS, LABELS, METRICS, VARIANTS, rows
from run import DEFAULT

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties

INK = "#19273b"
MUTED = "#4d5e71"
ACCENT = "#14645f"
RULE = "#cddbdc"
PALE = "#eaf3f2"


class Page:
    def __init__(self, pdf, number, label, title=None):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        self.y = 0.91
        self.text(0.10, 0.957, "DISTRIBUTED SYSTEMS  /  RESEARCH CHALLENGE 02", 8, ACCENT, bold=True)
        self.text(0.90, 0.957, label.upper(), 8, MUTED, right=True)
        self.line(0.936)
        self.line(0.053)
        self.text(0.10, 0.038, "Occupancy-aware child forecasts", 8, MUTED)
        self.text(0.90, 0.038, f"{number:02d} / 09", 8, MUTED, right=True)
        if title:
            self.text(0.10, self.y, title, 23, bold=True)
            self.y -= 0.065

    def text(self, x, y, value, size=10.5, color=INK, bold=False, right=False, mono=False):
        return self.fig.text(x, y, str(value), ha="right" if right else "left", va="top",
                             fontsize=size, color=color, weight="bold" if bold else "normal",
                             family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    def line(self, y):
        self.fig.add_artist(plt.Line2D([0.10, 0.90], [y, y], color=RULE, linewidth=0.7))

    def section(self, text):
        self.y -= 0.007
        self.text(0.10, self.y, text, 12, ACCENT, bold=True)
        self.y -= 0.030

    def paragraph(self, text, size=10.5):
        renderer = self.fig.canvas.get_renderer()
        font = FontProperties(family="DejaVu Sans", size=size)
        width = 0.79 * self.fig.bbox.width
        lines = []
        line = ""
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            if line and renderer.get_text_width_height_descent(candidate, font, ismath=False)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        for line in lines:
            self.text(0.10, self.y, line, size)
            self.y -= 0.0165 * size / 10.5
        self.y -= 0.012

    def code(self, lines):
        for line in lines:
            self.text(0.115, self.y, line, 9.3, mono=True)
            self.y -= 0.017
        self.y -= 0.008

    def equation(self, text):
        self.text(0.12, self.y, text, 11.5)
        self.y -= 0.037

    def table(self, header, data, offsets):
        self.fig.add_artist(plt.Rectangle((0.10, self.y - 0.022), 0.80, 0.025, color=PALE))
        for x, value in zip(offsets, header):
            self.text(x, self.y - 0.004, value, 8.0, ACCENT, bold=True)
        self.y -= 0.029
        for row in data:
            for x, value in zip(offsets, row):
                self.text(x, self.y, value, 8.1)
            self.y -= 0.0215
        self.line(self.y + 0.004)
        self.y -= 0.011

    def graphic(self, path, height):
        ax = self.fig.add_axes([0.093, self.y - height, 0.814, height])
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
        self.y -= height + 0.012

    def done(self):
        if self.y < 0.065:
            raise ValueError(f"Page layout extends below text area ({self.y:.3f})")
        # Text width is checked against the right margin using final glyph metrics.
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        right = self.fig.bbox.width * 0.915
        for artist in self.fig.texts:
            if artist.get_window_extent(renderer).x1 > right:
                raise ValueError(f"Text extends past the right margin: {artist.get_text()}")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def f(value, decimals=2):
    return f"{float(value):,.{decimals}f}"


def scaled(value, unit):
    number = float(value) / unit
    if number >= 1000:
        return f"{number:,.0f}"
    return f"{number:.3g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--pdf", type=Path, default=DEFAULT.parent / "manuscript.pdf")
    args = parser.parse_args()
    out = args.output
    finding = json.loads((out / "findings.json").read_text(encoding="utf-8"))
    hardware = json.loads((out / "hardware.json").read_text(encoding="utf-8"))
    groups = rows(out / "group_metrics.csv")
    tests = rows(out / "ablation_paired_stats.csv")
    runtime = rows(out / "runtime_summary.csv")
    summary = {(r["variant"], r["group"], r["metric"]): r for r in groups}
    test = {(r["comparator"], r["metric"]): r for r in tests}
    elapsed = {r["variant"]: r for r in runtime}
    figs = out / "figures"
    selected = [r for r in groups if r["variant"] == "full"]
    worst = min(selected, key=lambda r: float(r["paper_improvement_pct"]))
    top = max(selected, key=lambda r: float(r["paper_improvement_pct"]))
    simple_tardy = test["simple_forecast", "sla_tardiness_s"]
    untrained = [r for r in tests if r["comparator"] == "untrained"]
    full_runtime = elapsed["full"]
    metric_name = dict(zip(METRICS, ("makespan", "energy", "cost", "tardiness")))
    positive = finding["paper_positive_cells"]
    above = finding["paper_top_cells"]

    staging_pdf = args.pdf.with_suffix(".tmp.pdf")
    with PdfPages(staging_pdf, metadata={
        "Title": "Occupancy-aware child forecasts for event-driven workflow scheduling",
        "Subject": "Distributed Systems Research Challenge 02",
    }) as pdf:
        p = Page(pdf, 1, "Abstract and introduction")
        for line in ("Occupancy-aware child forecasts", "for event-driven workflow scheduling"):
            p.text(0.10, p.y, line, 22, bold=True)
            p.y -= 0.043
        p.paragraph("A full-action reinforcement-learning experiment for heterogeneous fog–cloud workflows.", 11)
        p.section("Abstract")
        p.paragraph("We investigate whether a discrete-action reinforcement-learning scheduler benefits from predicting "
                    "how current VM reservations affect downstream children. At each event the actor scores every "
                    "feasible ready-task and free-VM pair using an analytic, action-conditioned child forecast. "
                    "A learned state-dependent mixer varies the contributions of four objective heads.")
        p.paragraph(f"On 33 released DAGs and 45 primary runs, the independent validator accepted all schedules. "
                    f"The action audit covered {finding['decisions']:,} decisions and {finding['pairs']:,} scored pairs. "
                    f"The full policy improved {positive} of 24 cells relative to rounded published DAQ-TORL means. "
                    "The matched internal controls and the bounded forecast diagnostic show where the design helps "
                    "and where its assumptions break down. The released comparator data support a descriptive group "
                    "comparison. A verified paired DAQ-TORL comparison requires matched baseline runs.")
        p.section("Scheduling problem")
        p.paragraph("An assignment determines when a task finishes, where its output resides, and when the VM can "
                    "accept another assignment. For a simple example, a cloud VM finishes parent A at time 4, with "
                    "a six-second transfer to a fog VM. A fog placement finishes A at time 6 with zero same-VM "
                    "transfer. For the same fog destination, child B can start at 10 or 6 seconds, respectively, "
                    "assuming its other dependencies and the machine are ready.")
        p.section("Research questions")
        p.paragraph("Does including current VM occupancy improve the direct-child completion estimate under a "
                    "bounded continuation? Does that extra information improve complete schedules relative to the "
                    "simpler forecast? Does a learned preference mixer improve on fixed preferences, and does "
                    "the trained actor improve on its initialized policy?")
        p.section("Contribution")
        p.paragraph("The proposed mechanism compares immediate-ready and occupancy-aware child estimates for "
                    "each candidate placement. The resulting reservation penalty is an explicit, auditable "
                    "policy input. An otherwise matched ablation tests the reservation term directly.")
        p.done()

        p = Page(pdf, 2, "Related work", "Related methods")
        for title, description in (
            ("[1] HEFT and CPOP",
             "Topcuoglu et al. rank tasks and select heterogeneous processors using predicted finish times. "
             "We use a static longest-descendant computation as a feature. Placement remains a joint "
             "decision, and the added predictor estimates what happens to each direct child."),
            ("[2] Decima",
             "Mao et al. use graph representations and reinforcement learning to schedule cluster DAGs, "
             "targeting job completion time. We study a fixed fog–cloud workflow and four physical metrics, "
             "and compute an explicit downstream timing estimate for each task–VM candidate."),
            ("[3] Dynamic weights in multi-objective RL",
             "Abels et al. condition a multi-objective Q-network on changing externally specified weights. "
             "Our mixer produces weights from the current workflow state and accumulated outcomes. "
             "The fitness signal uses the same normalized physical outcomes for all trained variants."),
            ("[4] Actor–critic workflow scheduling",
             "Koslovski et al. apply actor–critic learning to select a combination of queueing policies. "
             "Our action is a single feasible task–VM pair. The separate child predictor can be audited "
             "directly through forecast and counterfactual records."),
            ("[5] Graph-based edge–cloud scheduling",
             "Zhu et al. use graph task embeddings and proximal policy optimization for online edge–cloud "
             "scheduling. We use compact physical projections and isolate the effect of adding "
             "observed VM availability to a per-placement analytic predictor."),
            ("[6] DAQ-TORL",
             "Momenzadeh and Khaledian let a Q-network choose a joint placement after urgency-aware "
             "resource filtering and task-balanced retention. The challenge requires full coverage. "
             "Our actor scores every feasible pair and receives the explicit child forecast before selection."),
        ):
            p.section(title)
            p.paragraph(description)
        p.paragraph("These comparisons identify an implementable mechanism and a falsifiable test. They establish "
                    "scope relative to the reviewed methods. A claim of field-wide priority would require a "
                    "broader literature search.", 9.5)
        p.done()

        p = Page(pdf, 3, "Benchmark", "Environment and evaluation")
        p.paragraph("Each directed acyclic graph contains tasks and data dependencies. At a decision event, a "
                    "task is ready when all parents have completed. The available machines are the currently free "
                    "VMs. A selected VM is reserved until the task completes, including any wait for data "
                    "transfer. Decisions at the same simulated time are possible when multiple assignments fit.")
        p.equation(r"$\mathcal{A}_t = R_t \times V_t^{\rm free}, \qquad p_{ij}=MI_i/MIPS_j$")
        p.paragraph("A transfer on the same VM takes zero time. A cross-VM transfer takes eight times the "
                    "edge size in KB divided by 1,000 times the link bandwidth in Mbps. No propagation term "
                    "is added. The supplied calibrated CSV fixes each due date for every evaluated policy.")
        p.section("Physical outcomes")
        p.equation(r"$M=\max_i F_i,\quad E=\sum_j[P^{\rm active}_jH_j+P^{\rm idle}_j(M-H_j)]$")
        p.equation(r"$C=\sum_i c_{\mathrm{VM}(i)}p_{i,\mathrm{VM}(i)},\qquad L=\sum_i\max(0,F_i-d_i)$")
        p.paragraph("Here F is completion time, H is VM execution busy time, c is price in cents per second, "
                    "and d is the fixed due date. Tardiness is a soft penalty. All reported outcomes use "
                    "the supplied replay evaluator and original units.")
        p.section("Evaluation units")
        p.table(("Group", "Tasks / VMs", "Reporting unit", "Runs"), [
            ("S1", "500 / 5", "Independent DAG", 10), ("S2", "750 / 7", "Independent DAG", 10),
            ("S3", "1,000 / 5", "Independent DAG", 10), ("CyberShake", "1,000 / 7", "Fixed topology, five seeds", 5),
            ("Inspiral", "1,000 / 7", "Fixed topology, five seeds", 5), ("Montage", "1,000 / 7", "Fixed topology, five seeds", 5),
        ], (0.11, 0.30, 0.50, 0.83))
        p.paragraph("Development used two separately generated 30- and 120-task layered DAGs. The official "
                    "runs use instance-specific optimization, 20 complete training episodes, and deterministic "
                    "inference. Synthetic repeat k uses seed 42 + 1,000(k−1). Each Pegasus topology uses "
                    "42, 1042, 2042, 3042, and 4042. The fixed-topology repeats are descriptive.")
        p.done()

        p = Page(pdf, 4, "Future estimator", "Counterfactual child completion")
        p.paragraph("Consider candidate a = (i, j), assigning ready task i to free VM j. For each direct "
                    "child k, we compute what its input arrival would be under a for every candidate "
                    "destination v. The other parents' contribution B includes the current time, known "
                    "completion times plus transfer for assigned parents, and current time plus fastest "
                    "execution for unassigned parents.")
        p.equation(r"$A_{kv}(a)=\max\{B_{kv}^{(-i)},\,F_i(a)+\tau_{ik}(j,v)\}$")
        p.paragraph("The horizon is one outgoing dependency edge. The estimated completion minimizes "
                    "over destination VMs. Availability U is the current reservation end, with j updated "
                    "to finish time F under the candidate. For a direct child, receipt of i's output "
                    "already implies i has completed. The informative reservation term is therefore "
                    "often the occupancy of another destination that would otherwise be attractive.")
        p.equation(r"$\hat F_k(a)=\min_v[\max\{A_{kv}(a),\,U_v(a)\}+p_{kv}]$")
        p.equation(r"$\hat F_k^{\,0}(a)=\min_v[A_{kv}(a)+p_{kv}]$")
        p.paragraph("For each candidate, the three derived inputs are the latest predicted child "
                    "completion relative to the current time, mean predicted child tardiness, and "
                    "largest occupancy penalty across those children. A leaf has three zero values. "
                    "The simpler forecast uses the same parent-arrival model and sets the last input to zero.")
        p.section("Assumptions and uncertainty")
        p.paragraph("The forecast places each child independently. It omits future competing reservations, "
                    "joint sibling assignments, and delays that the other unassigned parents may experience. "
                    "It is an optimistic proxy, with no online uncertainty calibration. We measure its error "
                    "against a 32-decision cloned continuation using minimum projected finish time and "
                    "deterministic ties. A sample is censored when all target children have yet to be "
                    "assigned at the cap. Observed errors are reported separately from censored cases.")
        p.section("Computational cost")
        p.paragraph("With N tasks, E edges and V VMs, the static transfer cache costs O(E V²) time and "
                    "space. A decision scans edge indices and computes other-parent arrivals for the "
                    "relevant incoming edges. If D edges leave ready tasks and F VMs are free, the "
                    "dominant forecast work is O(D F V) after those parent maxima. The actor scores the "
                    "complete O(|R| F) set. The primary policy uses zero simulated fork transitions.")
        p.done()

        p = Page(pdf, 5, "Learning algorithm", "Full-action categorical policy")
        p.paragraph("Each row x has ten features. Seven are available immediately: relative finish time, "
                    "incremental energy, cost, immediate tardiness, signed log slack, normalized "
                    "descendant computation length, and start delay. The final three are the forecast "
                    "features. The actor projects each row through four trainable heads W.")
        p.equation(r"$w(s)=0.05\mathbf{1}+0.80\,\mathrm{softmax}(g(s)B),\quad z(s,a)=x(s,a)^\top Ww(s)$")
        p.paragraph("The state vector g contains a bias, progress, free-VM fraction, ready-queue pressure, "
                    "deadline pressure, and accumulated tardiness, cost, and energy per assignment. "
                    "The mixture has a 0.05 floor per objective and sums to one. Initialization biases "
                    "heads toward the corresponding cost signal and favors critical or urgent tasks. "
                    "All head coefficients and the adaptive mixer subsequently learn from rewards.")
        p.section("Reward and update")
        p.paragraph("The reward is the negative mean normalized increment in the four outcomes. The "
                    "increment in makespan is the extension of the greatest assigned finish. Energy adds "
                    "the idle power of all VMs times that extension, plus the incremental active-over-idle "
                    "execution energy. Cost and tardiness add one task's contribution. The undiscounted "
                    "increments telescope to the four replay totals. Scales use static task and VM "
                    "statistics. Training discounts later decisions with gamma 0.96.")
        p.paragraph("The actor samples from the categorical softmax over all logits. The update uses "
                    "log-probability gradients, discounted Monte Carlo returns, and an eight-parameter "
                    "linear state-value baseline. Advantages are scaled within the episode and clipped. "
                    "Adam uses shuffled batches of 64 cached gradients per episode, with step sizes "
                    "0.008 for actor and mixer and 0.03 for the value baseline.")
        p.section("Pseudocode")
        p.code([
            "TRAIN(instance, seed): initialize heads, mixer, and critic",
            "  REPEAT 20 episodes:",
            "    reset benchmark; while assignments remain:",
            "      enumerate ready × free and forecast children for every pair",
            "      mix four heads and sample from the full categorical actor",
            "      execute the sample; store reward, state, and actor gradient",
            "    form discounted returns; update actor, mixer, and critic",
            "INFER(checkpoint): repeat with argmax; save schedule and trace",
        ])
        p.done()

        p = Page(pdf, 6, "Primary results", "All six reporting groups")
        p.paragraph("Each table cell shows the full policy's mean ± sample SD in a compact scale. The "
                    "percentage chart compares means against DAQ-TORL Tables 9–10 after conversion into "
                    "replay units. Positive values favor the full policy.")
        units = (1e3, 1e6, 1e3, 1e3)
        table = []
        for group in GROUPS:
            values = [summary["full", group, m] for m in METRICS]
            table.append([group, *[f"{scaled(r['mean'], u)} ± {scaled(r['sd'], u)}"
                                   for r, u in zip(values, units)]])
        p.table(("Group", "Time (ks)", "Energy (MJ)", "Cost (k¢)", "Tardiness (ks)"),
                table, (0.11, 0.285, 0.44, 0.60, 0.75))
        p.graphic(figs / "paper-comparison.png", 0.39)
        p.paragraph(f"{positive} of 24 descriptive cells favored the proposed policy and {above} were "
                    "more than 5% lower. The largest percentage change favoring the full actor was "
                    f"{float(top['paper_improvement_pct']):+.1f}% ({top['group']} {metric_name[top['metric']]}). "
                    f"The lowest was {float(worst['paper_improvement_pct']):+.1f}% "
                    f"({worst['group']} {metric_name[worst['metric']]}). The published comparator uses "
                    "rounded aggregate outcomes. The exact same-evaluator paired DAQ-TORL analysis "
                    "requires verified benchmark schedules from the comparator.")
        p.done()

        p = Page(pdf, 7, "Ablations", "Matched controls")
        p.paragraph("No forecast sets all three forecast inputs to zero. Fixed weights uses a uniform "
                    "mixture. The simpler predictor ignores VM availability in the child's projected "
                    "finish. These three actors are independently retrained at 20 episodes. The "
                    "behavioral control runs the initialized full actor deterministically at zero episodes.")
        p.graphic(figs / "ablation-comparison.png", 0.36)
        p.paragraph("The chart shows percentage change in group means, with positive values favoring "
                    "the full actor. The table shows matched synthetic tests. The signed-rank test uses "
                    "raw reference-minus-full differences with Holm adjustment within each contrast.", 9.7)
        table = []
        names = ("No forecast", "Fixed weights", "Simpler forecast", "Untrained")
        for variant, name in zip(VARIANTS[1:], names):
            table.append([name, *[f"{float(test[variant, m]['holm_p']):.3g}" for m in METRICS]])
        p.table(("Comparator", "Makespan", "Energy", "Cost", "Tardiness"), table,
                (0.11, 0.34, 0.50, 0.65, 0.79))
        p.paragraph("The machine-readable results include mean and median improvements, 10,000-resample "
                    "95% paired bootstrap intervals stratified by synthetic group, rank-biserial "
                    "effects, and win/tie/loss counts. Percentages omit zero references and report "
                    "their eligible count. The raw analysis retains every matched DAG.", 9.7)
        p.done()

        p = Page(pdf, 8, "Diagnostics and compute", "Decision evidence and runtime")
        p.paragraph(f"The trace audit found {finding['decisions']:,} decisions and {finding['pairs']:,} "
                    f"candidate scores, matching the complete feasible sets. The largest set contained "
                    f"{finding['max_pairs']:,} pairs. Every executed pair matched the first maximum logit. "
                    "The median within-run weight ranges (max minus min) were " +
                    ", ".join(f"{k} {finding['median_weight_ranges'][k]:.3f}" for k in "MECL") + ".")
        p.paragraph(f"Occupancy increased the predicted completion delay on "
                    f"{finding['occupancy_positive_pairs']:,} candidate pairs. With the trained "
                    "parameters and visited states held fixed, zeroing all forecast inputs would change "
                    f"{finding['full_actor_forecast_zeroed_choice_changes']:,} choices. This is a local "
                    "attribution check alongside the retrained ablation.", 9.5)
        p.graphic(figs / "behavior-and-forecasts.png", 0.241)
        forecast = finding["forecast_errors"]
        p.paragraph(f"The independent diagnostic used {finding['diagnostic_forks']} cloned branches and "
                    f"{finding['diagnostic_steps']:,} hypothetical transitions. All target children were "
                    f"assigned within the budget on {finding['diagnostic_observed']} branches. "
                    "For observed branches, the occupancy-aware and simpler pooled MAEs were "
                    f"{f(forecast['full_s']['mae'])} s and {f(forecast['simple_s']['mae'])} s. "
                    f"The occupancy-aware signed error p10–p90 interval was "
                    f"[{f(forecast['full_s']['error_p10_p90'][0])}, "
                    f"{f(forecast['full_s']['error_p10_p90'][1])}] s. The predictors differed on "
                    f"{finding['diagnostic_observed_prediction_changes']} observed targets. This is "
                    "a continuation-specific diagnostic.")
        p.section("Measured work")
        p.table(("Variant", "Train seconds*", "Updates", "Median inference (s)", "Scoring (ms)"),
                [
                    [name, f(elapsed[v]["total_train_s"], 1),
                     f(elapsed[v]["total_gradient_updates"], 0), f(elapsed[v]["median_inference_s"], 3),
                     f(elapsed[v]["median_run_mean_score_ms"], 3)]
                    for v, name in zip(VARIANTS, ("Full", *names))
                ], (0.11, 0.30, 0.465, 0.59, 0.79))
        p.paragraph(f"*Training seconds sum per-run elapsed times on a {hardware['logical_cpus']}-logical-CPU "
                    "Windows host using CPU only. Parallel workers share the host, so the sum is distinct "
                    "from overall wall time. Scoring is the median across runs of mean per-decision "
                    "feature and actor latency. The full actor used "
                    f"{int(float(full_runtime['total_train_steps'])):,} training steps and zero online forks.", 9.5)
        p.done()

        p = Page(pdf, 9, "Discussion and references", "Interpretation and limitations")
        goes = "lower" if float(simple_tardy["mean_raw_improvement"]) > 0 else "higher"
        p.paragraph("The core comparison is the full actor against the simpler predictor. On the 30 "
                    f"synthetic workflows, the full actor's average tardiness was {goes} by "
                    f"{f(abs(float(simple_tardy['mean_raw_improvement'])))} seconds "
                    f"(Holm p = {float(simple_tardy['holm_p']):.3g}). Against its initialized policy, "
                    "the trained actor's synthetic win counts in M/E/C/L order were "
                    + "/".join(r["wins"] for r in untrained) + " out of 30 per outcome.")
        if all(float(r["holm_p"]) >= 0.05 for r in tests):
            p.paragraph("None of the matched internal contrasts reached the 0.05 Holm-adjusted "
                        "threshold. The experiment therefore leaves the schedule-quality benefit unresolved.")
        p.paragraph("A better child forecast can still yield a worse schedule. Local child timing can "
                    "conflict with work outside that child's neighborhood, and the actor can give the "
                    "forecast little weight. The immediate tardiness penalty can also favor other jobs "
                    "when a task is already badly late. Testing a critical-chain risk target and comparing "
                    "normalized recommendation changes would help isolate these effects.")
        p.paragraph("The evaluation covers fixed per-instance optimization and three scientific topologies. "
                    "It does not measure transfer to unseen workflows or VM changes. Forecast errors "
                    "depend on a bounded earliest-finish continuation and omit censored cases. The source "
                    "includes exact seeds, commands, artifact paths, and independent replay outputs. The "
                    "student release and public paper material supplied no verified per-run DAQ-TORL outcomes.")
        p.section("References")
        references = [
            "[1] H. Topcuoglu, S. Hariri, and M.-Y. Wu. Performance-effective and low-complexity task "
            "scheduling for heterogeneous computing. IEEE TPDS 13(3), 260–274, 2002. doi:10.1109/71.993206.",
            "[2] H. Mao et al. Learning scheduling algorithms for data processing clusters. ACM SIGCOMM, "
            "2019. doi:10.1145/3341302.3342080.",
            "[3] A. Abels et al. Dynamic weights in multi-objective deep reinforcement learning. ICML, "
            "PMLR 97, 11–20, 2019. proceedings.mlr.press/v97/abels19a.html.",
            "[4] G. P. Koslovski, K. Pereira, and P. R. Albuquerque. DAG-based workflows scheduling using "
            "actor–critic deep reinforcement learning. FGCS 150, 354–363, 2024. doi:10.1016/j.future.2023.09.018.",
            "[5] K. Zhu, Z. Zhang, S. Zeadally, and F. Sun. Learning to optimize workflow scheduling for an "
            "edge–cloud computing environment. IEEE TCC 12(3), 897–912, 2024. doi:10.1109/TCC.2024.3408006.",
            "[6] S. Momenzadeh and N. Khaledian. DAQ-TORL: Graph-aware reinforcement learning for "
            "SLA-constrained workflow scheduling in fog–cloud systems. FGCS 189, 108881, 2027. "
            "doi:10.1016/j.future.2026.108881.",
        ]
        for reference in references:
            p.paragraph(reference, 9.4)
        p.done()
    staging_pdf.replace(args.pdf)


if __name__ == "__main__":
    main()
