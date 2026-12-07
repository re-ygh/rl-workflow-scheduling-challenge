# بازآزمایی مستقل آزمایش ۲۳

۷ دسامبر ۲۰۲۶. این آزمون، بدون تغییر روش و با هدف بررسی پایداری نتیجهٔ حل زمان‌محدود، روی کد `34c4e3ef4676f06968529f71751263010c6d1dae` اجرا شد. همان نمونهٔ Montage هزارکار، موعدهای درس و بذر ۴۲ استفاده شدند. آموزش RL صفر بود. در اجرای اصلی، هشت حل با سقف ۱۲ ثانیه و در کنترل هدف، شش حل با سقف ۱۸ ثانیه انجام شدند. محیط Python 3.13.17، NumPy 2.2.6 و SciPy 1.16.3 بود. هش ورودی‌ها در [خلاصهٔ خام](summary.json) آمده است.

از `deadline-priority-experiment` اجرا شد.

```powershell
python -X utf8 -B -c "import runpy; runpy.run_path('../docs/experiments/23-montage-joint-allocation/joint.py', run_name='__main__')" --out ../docs/experiments/23-montage-joint-allocation/reproduction
python -X utf8 -B -c "import runpy; runpy.run_path('../docs/experiments/23-montage-joint-allocation/joint.py', run_name='__main__')" --target-only --out ../docs/experiments/23-montage-joint-allocation/reproduction-target
python -B -m benchmark.replay data/Montage_1000.json deadlines/Montage_1000.csv ../docs/experiments/23-montage-joint-allocation/supervisor-rerun/Montage_1000__seed42_lowest_cost.csv
```

| نتیجه | هزینه، سنت | زمان اتمام، ثانیه | انرژی، ژول | دیرکرد، ثانیه |
|---|---:|---:|---:|---:|
| کم‌هزینه‌ترین خروجی ثبت‌شدهٔ آزمایش ۲۳ | 3440.15457065 | 301.10892389 | 349258.87456097 | 0 |
| کم‌هزینه‌ترین خروجی بازآزمایی با ۱٬۰۰۰ تخصیص معتبر | 3440.14885087 | 301.05946976 | 349217.81423388 | 0 |

هر هشت حل اصلی خروجی معتبر داشتند. بازآزمایی ۹۲٫۴۳ ثانیه طول کشید. زمان و انرژی پایین آمدند و هزینه ۰٫۰۰۵۷۲ سنت کم شد. بهترین جواب اکنون ۱٫۱۴۸۸۵ سنت بالاتر از میانگین چاپی است. کنترل هدف در هر شش مورد وضعیت عدم امکان داد. این وضعیت به محدودیت‌های مدل و پنجرهٔ آزمایش مربوط است. تغییر بهترین جواب در بازآزمایی نشان داد مقایسهٔ مدل جدید به کنترل هم‌بودجه در همان محیط نیاز دارد.

[تلاش‌ها](trials.csv) · [کنترل هدف](target/trials.csv) · [چهار معیار](comparison.csv) · [زمان‌بندی برگزیده](Montage_1000__seed42_lowest_cost.csv) · [بازپخش رسمی مستقل](official-replay.json) · [هش فایل‌ها](SHA256SUMS.csv)

**پرامپت دور بعد.** در آزمایش ۲۴، کران محافظه‌کارانهٔ انتقال به کار ادغام را با قید دقیق برای هر کار جایگزین کن. هر دو مدل را روی پنجره، پیشوند و سقف حل یکسان اجرا کن. نتیجهٔ بازپخش را هم با کنترل هم‌بودجه و هم با هزینهٔ 3440.14885087 بسنج. هر چهار معیار و وضعیت حل را حفظ کن.
