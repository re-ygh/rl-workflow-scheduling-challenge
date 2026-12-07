# وضعیت پروژه و خروجی‌های منتخب

به‌روزرسانی ۷ دسامبر ۲۰۲۶، روی شاخهٔ `experiment/eacr-single-run-20261207`.

## وضعیت هر بخش

| بخش | وضعیت و مدرک |
|---|---|
| بنچمارک و بازپخش | ورودی‌ها، موعدها و ارزیاب رسمی درس در مخزن موجودند. دستور بازپخش و حدود مقایسه با DAQ-TORL در [مرجع درس](COURSE_REFERENCE.md) ثبت شده‌اند. |
| تحلیل دیرکرد | ممیزی Montage هر ۱٬۰۰۰ موعد را از minimum-EFT بازسازی کرد. مقایسه با میانگین چاپی دیرکرد توصیفی است و زمان‌بندی‌های تک‌اجرای نویسندگان برای مقایسهٔ جفتی در دسترس نبودند. [ممیزی موعدها](MONTAGE_DEADLINE_COMPARISON.md) |
| سیاست آموزش‌دیدهٔ جدید Montage | یک پیکربندی ثابت در هر پنج بذر رسمی از چهار میانگین چاپی عبور کرد. میانگین هزینه ۳٬۴۳۱٫۱۱۸ سنت، زمان ۳۱۸٫۱۶۴ ثانیه، انرژی ۳۶۳٬۳۷۲٫۴۳ ژول و دیرکرد ۳۶٫۸۹۷ ثانیه بود. دو بذر سیاست تازهٔ بهتر از نقطهٔ شروع مشترک پیدا کردند. [پنج نتیجه و شواهد رسمی](experiments/44-montage-frozen-policy-search.md) |
| انتقال سیاست ثابت Montage | روی پنج گروه دیگر، ۴۰ برنامه روی ۳۲ توپولوژی بازپخش شدند. ۱۲ معیار از ۲۰ معیار بهتر از میانگین مقاله بودند. هیچ گروهی هر چهار حد را پاس نکرد و دیرکرد در S1، S2، S3 و Inspiral شکاف اصلی بود. [جدول انتقال و تحلیل دیرکرد](experiments/45-montage-frozen-transfer.md) |
| مدل یادگیری تقویتی EACR | پنج اجرای مستقل با وزن تقلید ۰٫۰۲۵ روی Montage همان چهار معیار minimum-EFT را دادند. هزینهٔ هر پنج اجرا ۳٬۴۸۶٫۳۲ سنت و دیرکرد صفر بود. [آزمایش پنج بذر](experiments/12-eacr-montage-five-seeds.md) |
| بنچمارک گسترده و حذف اجزا | گزارش EACR از بازپخش ۴۵ زمان‌بندی و تکمیل ۷۲ اجرای کنترلی خبر می‌دهد. شواهد خامِ کامل این بخش زیر `local-runs` و خارج از Git هستند. گزارش و کد بازتولید در [آزمایش ۰۶](experiments/06-counterfactual-regret.md) و [راهنمای EACR](../deadline-priority-experiment/README_EACR.md) آمده‌اند. |
| بهینه‌سازی آفلاین Montage | کمترین هزینهٔ معتبر ثبت‌شده برای بذر ۴۲ اکنون ۳٬۴۳۸٫۱۸۸ سنت است، یعنی ۰٫۸۱۲ سنت کمتر از میانگین چاپی. دیرکرد صفر و زمان و انرژی به‌ترتیب ۷٫۱۱٪ و ۵٫۲۵٪ بهتر از میانگین چاپی‌اند. نتیجه از تعمیر آفلاین یک زمان‌بندی به دست آمد. [آزمایش ۳۴ و شواهد](experiments/34-montage-generic-repair.md) · [گواه ناسازگاری دو هدف پنج‌درصدی](experiments/26-montage-time-cost-certificate.md) |
| کنترل هزینهٔ برخط | پیش‌نگری ثابت روی ۳۳ ورودی درس ۲۴ هزینهٔ کمتر، ۹ تساوی و هیچ افزایش دیرکرد داشت. میانهٔ کاهش هزینه ۰٫۰۳۵۹۰٪ بود. [مقایسهٔ بازپخش‌شده](experiments/36-lookahead-official-replay.md) · [۴۷٫۱۳٪ کاهش گام روی پنل ۹ورودی](experiments/38-official-screening.md) |
| مقاله و ارائه | نسخهٔ تحویلِ مواجهه با دیرکرد و اسلایدها موجودند. خروجی تک‌بذر آفلاین در گزارش آزمایش ثبت شده و نتیجهٔ سیاست یادگرفته‌شده یا نتیجهٔ پنج‌بذری آن روش محسوب نمی‌شود. [مقاله](../deadline-priority-experiment/pressure-results/delivery/manuscript.pdf) · [اسلایدها](../deadline-priority-experiment/pressure-results/delivery/defense.pdf) · [راهنمای بازتولید](REPRODUCE_QUEUE.md) |

## خروجی‌های منتخب بذر ۴۲

| خروجی | هزینه، سنت | زمان اتمام، ثانیه | انرژی، ژول | دیرکرد، ثانیه |
|---|---:|---:|---:|---:|
| [کم‌هزینه‌ترین خروجی معتبر آزمایش ۳۴](experiments/34-montage-generic-repair/verified-results/qualified-89.csv) | **3,438.1884** | 301.5065 | 349,586.55 | 0 |
| [اولین خروجی زیر هدف آزمایش ۳۱](experiments/31-montage-deadline-repair/swap-results/proposal-2.csv) | 3,438.1963 | 301.5453 | 349,618.72 | 0 |
| [زمان و انرژی کمتر در آزمایش ۲۷](experiments/27-montage-early-continuation/results/Montage_1000__seed42_early_continuation.csv) | 3,439.3686 | 300.6248 | 348,839.69 | 0 |
| [کم‌هزینه‌ترین خروجی بایگانی‌شدهٔ آزمایش ۲۳](experiments/23-montage-joint-allocation/results/Montage_1000__seed42_lowest_cost.csv) | 3,440.1546 | 301.1089 | 349,258.87 | 0 |
| [کمترین زمان و انرژی میان خروجی‌های آزمایش ۲۳](experiments/23-montage-joint-allocation/results/Montage_1000__seed42_fastest.csv) | 3,446.9704 | **300.5372** | **348,699.49** | 0 |
| [پیشنهاد ارزان آزمایش ۱۹ با انرژی خارج از سقف](experiments/19-montage-cost-aware-suffix/results/Montage_1000__seed42_lowest_cost_trial.csv) | 3,432.2708 | 308.3641 | 355,264.48 | 0 |
| میانگین مقاله | 3,439 | 324.622 | 369,000 | 214 |

مسیرهای بازپخش مستقل و مقایسه در [راستی‌آزمایی آزمایش ۲۳](experiments/23-montage-joint-allocation/verification.json) و [جدول مقایسه با آزمایش ۲۲](experiments/23-montage-joint-allocation/results/comparison.csv) آمده‌اند.

دور پایانی همان زمان‌بندی آزمایش ۳۴ را بایت‌به‌بایت بازتولید کرد. [بازپخش مستقل، آزمون‌ها و پرامپت بعدی](experiments/40-supervisor-final-reproduction.md)

## نقشهٔ شاخه‌های GitHub

| شاخه | کاربرد |
|---|---|
| `main` | شاخهٔ پیش‌فرض مخزن |
| `experiment/eacr-single-run-20261207` | مسیر فعال و یکپارچهٔ آزمایش‌های Montage و مستندات این صفحه |
| `aradrp-rl-workflow-scheduling-challenge` | آزمایش زمان‌بندی پاداش دیرکرد و [درخواست ادغام ۱](https://github.com/re-ygh/rl-workflow-scheduling-challenge/pull/1) |
| `research/ready-queue-displacement` | پژوهش صف آماده و مواجهه با دیرکرد |
| `research/multi-rival-reservations` | پژوهش رزرو ماشین برای چند کار |
| `research/counterfactual-regret` | پیاده‌سازی و گزارش EACR و [درخواست ادغام ۲](https://github.com/re-ygh/rl-workflow-scheduling-challenge/pull/2) |

در تاریخ ثبت این صفحه، HEAD هر چهار شاخهٔ پژوهشی در تاریخچهٔ شاخهٔ فعال قرار دارد. درخواست‌های ادغام ۱ و ۲ به `main` باز هستند. [مقایسهٔ شاخهٔ فعال با main](https://github.com/re-ygh/rl-workflow-scheduling-challenge/compare/main...experiment/eacr-single-run-20261207) · [فهرست آزمایش‌ها](experiments/README.md)
