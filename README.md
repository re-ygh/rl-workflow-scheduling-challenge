# پروژهٔ زمان‌بندی گردش کار با یادگیری تقویتی

این پوشه مربوط به Research Challenge 02 درس مبانی رایانش توزیع‌شده است. مسئله، انتخاب هم‌زمان کار و ماشین برای یک گراف وابستگی، با هدف کاهش زمان اتمام، انرژی، هزینه و دیرکرد است.

| مسیر | محتوا |
|---|---|
| [وضعیت پروژه و خروجی‌های منتخب](docs/PROJECT_STATUS.md) | نتیجهٔ فعلی، وضعیت هر بخش و مسیر شاخه‌های GitHub |
| [فهرست آزمایش‌ها](docs/experiments/README.md) | گزارش‌ها، دستورهای بازتولید و شواهد آزمایش‌های ۰۱ تا ۲۳ |
| [پیشرفت پروژه](docs/PROGRESS.md) | وضعیت فعلی، تغییرات و تصمیم‌های ثبت‌شده |
| [صورت و پروتکل پروژه](docs/course/) | نسخهٔ خواندنی PDF استاد، قواعد ارزیابی و فهرست داده‌ها |
| [مقاله‌ها و یادداشت مطالعه](docs/papers/README.md) | منابع رسمی، لینک دسترسی و کاربرد هر مقاله در پروژه |
| [مسیر پژوهش](docs/RESEARCH_ROADMAP.md) | مقایسهٔ روش‌های مرتبط و کارهای مقاله |
| [آخرین آزمایش Montage](docs/experiments/23-montage-joint-allocation.md) | بهینه‌سازی مشترک بذر ۴۲، مقایسهٔ چهار معیار و شواهد خام |
| [ممیزی موعدهای Montage](docs/MONTAGE_DEADLINE_COMPARISON.md) | بازسازی موعدهای minimum-EFT و حدود مقایسهٔ دیرکرد با مقاله |
| [کد و خروجی‌های آزمایش اول](deadline-priority-experiment/README.md) | دستورهای بازتولید، کد، مدل‌ها، زمان‌بندی‌ها و لاگ‌ها |
| [شبیه‌ساز](deadline-priority-experiment/benchmark/) و [داده‌ها](deadline-priority-experiment/data/) | فایل‌های اصلی استاد به همراه [موعدها](deadline-priority-experiment/deadlines/) و [هش‌های انتشار](docs/course/RELEASE_SHA256.csv) |
| [نسخهٔ پایهٔ هم‌تیمی](deadline-priority-experiment/START_HERE.md) | پیاده‌سازی، [گزارش](deadline-priority-experiment/manuscript.pdf)، [اسلایدها](deadline-priority-experiment/research-defense.pptx) و [نتایج](deadline-priority-experiment/submission/RESULTS.md) |

مسیر پژوهش کارهای باقی‌مانده و ترتیب اجرا را مشخص می‌کند.

برای نصب نسخه‌های ثبت‌شدهٔ وابستگی‌ها از Python 3.10 تا 3.12 استفاده کنید:

```powershell
cd deadline-priority-experiment
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B demo.py
```

دو ZIP اولیه در نسخهٔ محلی نگه داشته شده‌اند. فایل‌های مورد نیاز برای اجرای کد، بازپخش زمان‌بندی‌ها و خواندن گزارش‌ها در مسیرهای بالا آماده‌اند.

## Deadline exposure and ready queue displacement

The deadline-exposure submission is in [pressure-results](deadline-priority-experiment/pressure-results). Open the [English manuscript](deadline-priority-experiment/pressure-results/delivery/manuscript.pdf), [defense slides](deadline-priority-experiment/pressure-results/delivery/defense.pdf), [12-minute defense guide](docs/DEFENSE_QUEUE.md) and [reproduction guide](docs/REPRODUCE_QUEUE.md). The submission includes the prior displacement study, matched controls, parameter sweeps and independently replayed schedules. The [course reference inventory](docs/COURSE_REFERENCE.md) explains the scope of the DAQ comparison.

