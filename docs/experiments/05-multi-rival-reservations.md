# آزمون پیش‌بینی اثر رزرو ماشین بر چند وظیفه

تاریخ ۴ دسامبر ۲۰۲۶. مقایسه با سیاست پاداش بازه‌ای در ce69451 و مدل قرارگیری موعدها در 642db28. فرضیه این است که استفاده از زمان آزاد شدن ماشین‌های مشغول و همپوشانی انتقال با رزرو، برآورد تأخیر رقیب را دقیق‌تر می‌کند. جمع اثر روی چند رقیب ممکن است تفاوت تصمیم‌ها را بهتر نشان دهد. هر جفت مجاز به سیاست یادگرفته‌شده داده می‌شود. شبیه‌ساز و تعریف چهار معیار رسمی ثابت‌اند.

هشت گردش‌کار توسعه با بذرهای 19101 تا 19108 و اندازه‌های 60، 120، 180، 240 تولید می‌شوند. موعدهای توسعه با ضرایب 0.90، 1.05 و 1.15 بر زمان پایان مرجع زودترین اتمام ساخته می‌شوند. هر مدل ۲۰ دور آموزش می‌بیند. در مرحله توسعه نسخه‌های یک، چهار و هشت رقیب آزموده می‌شوند. انتخاب از میان نسخه‌های جدید بر اساس میانگین هندسی نسبت میانگین چهار معیار به مرجع بازه‌ای است. ۱۲ گردش‌کار با بذرهای 19201 تا 19212 آزمون جدید همان مولدند. نتایج به تعمیم میان مولدهای مستقل تعمیم داده نمی‌شوند. مسیر نتایج خام local-runs/multi-rival-development و local-runs/multi-rival-holdout است.

از مسیر deadline-priority-experiment اجرا شود.

```powershell
python -B multi_rival_trial.py
```


در توسعه، نسخهٔ یک‌رقیبی با ضریب ۴ نسبت هندسی ۱٫۰۰۰۰۱ داشت و بهترین نسخهٔ تازه بود. مدل قدیمی قرارگیری موعدها به ۱٫۰۴۲۳۹ رسید. تنظیم (۱، ۴) پیش از خواندن نتایج رسمی انتخاب شد. در ۱۲ گردش‌کار آزمون، کاهش میانگین چهار معیار در مقایسه با پاداش بازه‌ای به‌ترتیب ۵٫۸۱٪، ۳٫۲۳٪، ۰٫۲۰٪ و ۶۴٫۴۶٪ بود. در مقایسه با مدل قرارگیری موعدها، کاهش‌ها ۳٫۲۲٪، ۱٫۷۸٪، ۰٫۱۶٪ و ۳۳٫۹۵٪ بودند. این اعداد توصیفی‌اند. مسیر خلاصهٔ داده‌ها multi-rival-results است. برای بازتولید مرحلهٔ دوم از python -B multi_rival_trial.py --holdout single استفاده شود.

## Implementation and official protocol

For rival r and machine j, derive its input availability A(r,j) from realized parent placements and deterministic transfers. Before a reservation, the rival could finish at min_j [max(t, A(r,j), V(j)) + P(r,j)] if all other reservations stay as currently known. Replace V(j) with the selected pair's finish on the reserved machine and recompute the minimum. The increase in effective-deadline overrun is the forecast. Select the first k effective deadlines excluding the selected task, then sum the individual overrun increases. Rival estimates are marginal and can assume the same available machine, so the sum is not a joint schedule. The full actor keeps the existing child and deadline-gap features and scores every feasible action. The central ablation retrains with the reservation feature zeroed for every pair. The two prior comparators use the exact archived official schedules.

Run the frozen study, then the independent replay and forecast audits.

```powershell
python -B multi_rival_benchmark.py --output local-runs/multi-rival-frozen --count 1 --penalty 4
python -B multi_rival_report.py --output local-runs/multi-rival-frozen --count 1 --penalty 4
python -B multi_rival_probes.py --output local-runs/multi-rival-frozen
python -B -m benchmark.batch_validate --schedules local-runs/multi-rival-frozen/ablations/no_reservation --output local-runs/multi-rival-frozen/no_reservation_metrics.csv
```

The Windows benchmark runner applies its frozen settings inside every spawned worker. Early initialization checks in a separate output directory identified scheduling results from workers that inherited the previous actor. The corrected run uses a separate configuration-checked output and excludes those records. The sole training budget is exactly 20 episodes.

## Official results and failure diagnosis

All 45 final schedules passed independent benchmark replay. The reservation actor improved 10 of 24 group means over the deadline-exposure actor and 11 of 24 over the interval actor. None of the four pooled 30-DAG comparisons reached Holm-adjusted significance against either archived comparator. Mean Inspiral tardiness fell 37.11% relative to exposure. CyberShake had zero tardiness at all five seeds. S2 and Montage performed worse in mean tardiness. The prior submission stays the primary submission.

The S2 repeat 10 regression from the original follow-up was substantially reduced, from 4,098,653 to 241,330 seconds. The largest reduction came from already-ready tasks waiting for placement, from 2,874,881 to 152,931 seconds. Other S2 runs regressed and explain the poorer group mean. For Montage seed 1042 tardiness rose from 2,456 to 28,282 seconds. About 21,556 seconds had accrued before tasks were ready and 6,296 while ready tasks awaited placement. Time from assignment to start contributed about one second. This breakdown locates where lateness accumulated. It cannot by itself establish why the learned policy created that dependency backlog.

In the held-out small-graph test the 33.95% group-mean tardiness gain over the exposure actor consisted of two wins, seven ties and three losses. The reported 64.46% gain over the older interval actor consisted of ten wins and two losses. These samples originate from one generator. The official dataset has also informed earlier research on this project.

[Official comparisons](../../deadline-priority-experiment/multi-rival-results/groups.csv) · [Paired tests](../../deadline-priority-experiment/multi-rival-results/paired.csv) · [Tardiness breakdown](../../deadline-priority-experiment/multi-rival-results/tardiness_components.csv)

## Mechanism evidence and conclusion

The retrained zero-feature control passed replay on all 45 schedules. Reservation forecasting reduced total tardiness on 22 of 30 matched synthetic workflows compared with that control. Holm-adjusted p was 0.146 for tardiness. No endpoint met the corrected 0.05 threshold. The audit recovered 2,382,577 scores and 37,500 selected pairs from saved checkpoints with full action coverage. Removing the reservation term at inference changed 263 selections. There were 249,150 positive forecasts.

Across 491 targeted simulator-fork probes on one workflow and seed per group, the harmonized absolute prediction error averaged 985.60 seconds for the previous feature and 254.44 seconds for the new forecast, a 74.18% reduction. The harmonized comparison subtracts the same currently-free earliest-finish reference from both methods. A fork takes the proposed assignment and then places the rival on its earliest-finishing VM available at the next assignment event. This continuation is a diagnostic policy. Probe selection targets high predictions and chosen pairs on the learned trajectories. The direct forecast can still be optimistic because it allows waiting for a machine. The error reduction applies to this probe protocol. It gives a tighter research claim than generalizing the held-out mean gain to all workflow families.

A research follow-up can test whether predicting blocked descendant release in addition to ready rival delay improves the cases where most late time accumulates before readiness. Retain the fixed course simulator and compare on a distinct workflow generator with a frozen protocol. A verified DAQ-TORL execution reference is still required to assess the course excellence tier.

[Group effects](../../deadline-priority-experiment/multi-rival-results/official_comparison.png) · [Forecast probes](../../deadline-priority-experiment/multi-rival-results/reservation_probes.csv) · [Coverage audit](../../deadline-priority-experiment/multi-rival-results/reservation_audit.csv) · [Retrained control](../../deadline-priority-experiment/multi-rival-results/paired_ablation.csv) · [Schedules, models and per-run records](../../deadline-priority-experiment/multi-rival-results/schedules_and_checkpoints.zip)
