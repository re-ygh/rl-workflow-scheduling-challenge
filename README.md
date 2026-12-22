# RL Workflow Scheduling Challenge

A university research project exploring reinforcement-learning-based workflow scheduling across makespan, energy, cost and tardiness. The Persian report below documents benchmarks, experimental results and limitations, including post-hoc method selection and pending paired statistical validation.

[Engineering portfolio](https://rezayaghoubi.site/)

## فارسی | Persian documentation

این مخزن برای Research Challenge 02 درس مبانی رایانش توزیع‌شده است. زمان‌بند رویدادمحور در هر تصمیم یک جفت «کار آماده، ماشین آزاد» را انتخاب می‌کند. چهار معیار خروجی، زمان اتمام، انرژی، هزینه و دیرکرد کل کارها هستند. [صورت تمرین](docs/course/RL_Research_Challenge.pdf) · [پروتکل ارزیابی](docs/course/BENCHMARK_PROTOCOL.md)

## آخرین نتیجه

| بررسی | نتیجه |
|---|---|
| اعتبار بستهٔ ترکیبی آزمایش‌های ۴۸ و ۴۹ | **۴۵ از ۴۵** زمان‌بندی معتبر روی ۳۳ گراف |
| مقایسه با میانگین چاپی DAQ‑TORL | **۲۴ از ۲۴** میانگین بهتر در شش گروه |
| آستانهٔ سخت‌گیرانهٔ «بیش از ۵٪» | **۶ از ۲۴**، همگی در دیرکرد |
| مقایسهٔ آماری جفتی با DAQ‑TORL | در انتظار خروجی تک‌اجرای مرجع با ارزیاب مشترک |

بستهٔ ترکیبی با انتخاب روش برای هر گروه پس از مشاهدهٔ نتایج ساخته شد. نسخهٔ ثابت آزمایش ۴۸ در **۱۸ از ۲۴** و قاعدهٔ ۴۹ به‌تنهایی در **۱۶ از ۲۴** خانه بهتر از میانگین چاپی‌اند. [وضعیت و کارهای باقی‌مانده](docs/PROJECT_STATUS.md) · [جدول اعداد](docs/experiments/49-cost-floor/combined/scorecard.csv) · [منشأ زمان‌بندی‌ها](docs/experiments/49-cost-floor/combined/sources.csv)

![بهبود درصدی چهار معیار برای شش گروه. همهٔ مقادیر مثبت‌اند و فقط ستون دیرکرد در هر شش گروه از ۵ درصد عبور می‌کند.](docs/figures/combined-scorecard.png)

## نمونهٔ زمان‌بندی

![خط زمانی ۱۰۰۰ کار روی ماشین‌های مجازی Montage از اجرای بذر ۴۲ در آزمایش ۴۹. کارهای دیرکرددار با رنگ نارنجی مشخص‌اند.](docs/figures/montage-schedule.png)

نمونهٔ بالا یک خروجی واقعی بستهٔ ترکیبی است. در این اجرا، ۹۶۷ کار به‌موقع و ۳۳ کار دیرتر از موعد تمام شدند. زمان اتمام ۳۱۶٫۱۵۱ ثانیه و دیرکرد تجمعی ۳۰٫۳۹۹ ثانیه بود. دیرکرد، مجموع تأخیر تک‌تک کارهاست. [ZIP زمان‌بندی‌ها](docs/experiments/49-cost-floor/combined/schedules.zip) · [جدول تک‌اجراها](docs/experiments/49-cost-floor/combined/validated_metrics.csv)

## اجرا و بازپخش

آزمون‌ها و اجرای نمونه از پوشهٔ کد، با Python 3.10 تا 3.12:

```powershell
cd deadline-priority-experiment
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B smoke_test.py
```

برای بازپخش بستهٔ ترکیبی با ارزیاب رسمی، از همان پوشه اجرا کنید:

```powershell
$replay = Join-Path ([System.IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
Expand-Archive -LiteralPath ../docs/experiments/49-cost-floor/combined/schedules.zip -DestinationPath $replay
python -B -m benchmark.batch_validate --schedules $replay --output "$replay/validated_metrics.csv"
```

## راهنمای مخزن

| مسیر | محتوا |
|---|---|
| [وضعیت تحویل](docs/PROJECT_STATUS.md) و [پیشرفت پروژه](docs/PROGRESS.md) | پاس‌شده‌ها، موارد باز و تاریخچهٔ تغییرات |
| [فهرست آزمایش‌ها](docs/experiments/README.md) | روش‌ها، دستورها و شواهد آزمایش‌ها |
| [آزمایش ۴۸](docs/experiments/48-opportunity.md) · [۴۹](docs/experiments/49-cost-floor.md) · [۵۰](docs/experiments/50-reward-timing-actor.md) | بازیگر تطبیقی، جست‌وجوی کف هزینه و آزمون زمان ثبت پاداش دیرکرد |
| [مرجع درس](docs/COURSE_REFERENCE.md) و [ممیزی موعد Montage](docs/MONTAGE_DEADLINE_COMPARISON.md) | حدود مقایسه با DAQ‑TORL و بازسازی موعدهای کالیبره |
| [شبیه‌ساز](deadline-priority-experiment/benchmark/) · [داده‌ها](deadline-priority-experiment/data/) · [موعدها](deadline-priority-experiment/deadlines/) | اجزای بنچمارک و [هش فایل‌های انتشار](docs/course/RELEASE_SHA256.csv) |
| [مقاله‌های مرتبط](docs/papers/README.md) و [مسیر پژوهش](docs/RESEARCH_ROADMAP.md) | منابع و سابقهٔ تصمیم‌های پژوهشی |
| [نسخهٔ پایه](deadline-priority-experiment/START_HERE.md) و [پژوهش مواجهه با دیرکرد](deadline-priority-experiment/pressure-results/README.md) | خروجی‌های پیشین، [اسلاید دفاع](deadline-priority-experiment/pressure-results/delivery/defense.pdf) و [راهنمای بازتولید](docs/REPRODUCE_QUEUE.md) |
