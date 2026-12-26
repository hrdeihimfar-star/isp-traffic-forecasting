# راهنمای ثبت پروژهٔ پیش‌بینی ترافیک در GitHub

این راهنما برای Windows و PowerShell نوشته شده است. Git تاریخچهٔ پروژه را روی رایانه نگه می‌دارد و GitHub یک نسخهٔ راه‌دور از آن را میزبانی می‌کند. اگر فقط Git محلی می‌خواهید، پس از اولین commit توقف کنید.

## ۱. آماده‌سازی پوشه و دسترسی

بستهٔ ISP_Git_Ready.zip را در مسیر کوتاهی مانند D:\Research باز کنید. پوشهٔ اصلی همان جایی است که README.md و پوشه‌های زیر را می‌بینید. ZIP بیرونی را داخل مخزن نگذارید. از پوشهٔ اصلی پژوهش نسخهٔ پشتیبان مستقل داشته باشید.

```text
ISP-Forecasting/
  ISP/                          V1 code, data, audit
  Adaptive_ISP_Forecasting_V2/   V2 code, data, protocol
  archives/v1/                  6 RAR files
  archives/v2/                  4 RAR volumes
  provenance/main_full_h6/      locked.json
  paper/                        revised Word and PDF
  Figures/                      plots and tables
  revision_audit.py             analysis script
  Revision_Audit.xlsx           saved audit
  Frontier.pdf                  saved plot
  SHA256SUMS.txt                integrity manifest
```

در github.com/new یک مخزن با نام isp-traffic-forecasting و سطح دسترسی Private بسازید. گزینه‌های افزودن README، مجوز و gitignore را انتخاب نکنید. نام حساب یا سازمان خود را جای YOUR-USERNAME بنویسید. اگر مقررات دانشگاه یا مجوز داده‌ها ذخیره روی GitHub را منع می‌کند، فقط از Git محلی یا سرور مجاز دانشگاه استفاده کنید.

## ۲. نصب و بررسی

Git را از git-scm.com/download/win و در صورت نیاز 7-Zip را از 7-zip.org نصب کنید. در پوشهٔ اصلی، PowerShell باز کنید. مسیر را متناسب با محل استخراج تغییر دهید.

```powershell
Set-Location 'D:\Research\ISP-Forecasting'
git --version
Get-ChildItem -Force
python verify.py
```

برنامهٔ بررسی با Python 3 اجرا می‌شود و وابستگی خارجی ندارد. اگر نام فرمان در ویندوز py است، از py -3 verify.py استفاده کنید. اگر فایل مفقود بود یا هش متفاوت بود، پیش از ادامه نسخهٔ اصلی را بررسی کنید. کنترل هش، جای تست استخراج RAR را نمی‌گیرد.

## ۳. اولین ثبت محلی

نام و ایمیل نمونه را تغییر دهید. این تنظیمات فقط برای همین مخزن است. اگر مایل نیستید ایمیل شخصی در تاریخچه باشد، از نشانی noreply حساب GitHub استفاده کنید.

```powershell
git init -b main
git config user.name "YOUR NAME"
git config user.email "YOUR-EMAIL"
git add -- .
git status --short
git diff --cached --stat
git ls-files archives
git ls-files provenance
```

باید ده فایل RAR و یک قفل H6 ببینید. مطمئن شوید رمز، توکن، دادهٔ غیرمجاز، پیش‌نویس محرمانه و پوشهٔ محیط مجازی در فهرست نیست. برای کنار گذاشتن یک فایل پیش از اولین ثبت، از git rm --cached -- PATH استفاده و مسیرش را به .gitignore اضافه کنید. اگر خود فایل جزو فهرست هش است، نسخهٔ بسته را تغییر ندهید و ابتدا سیاست نگهداری آن را تعیین کنید.

```powershell
git commit -m "Archive V1 and V2 experiments and revised manuscript"
git status
```

## ۴. ارسال به GitHub

دستورهای زیر برای یک مخزن راه‌دور خالی هستند. در اولین ارسال، ورود مرورگری Git Credential Manager را تکمیل کنید. رمز حساب یا توکن را در URL، فایل یا دستور ذخیره نکنید.

```powershell
git remote add origin https://github.com/YOUR-USERNAME/isp-traffic-forecasting.git
git remote -v
git push -u origin main
git tag -a v2.0.0 -m "Research snapshot: V1 and V2; H6 lock preserved"
git push origin v2.0.0
```

برچسب فقط این نسخهٔ پژوهش را مشخص می‌کند؛ به معنی قفل شدن H1 یا H24 یا تأیید مستقل نتایج نیست. در GitHub، شاخهٔ main، برچسب و پوشه‌های archives و paper را کنترل کنید.

## ۵. کنترل نسخهٔ دریافت‌شده

از یک پوشهٔ دیگر، پروژه را دوباره دریافت کنید. این کار را در مسیر خالی و جدا از آزمایش اصلی انجام دهید.

```powershell
Set-Location 'D:\Research'
git clone --branch v2.0.0 https://github.com/YOUR-USERNAME/isp-traffic-forecasting.git ISP-check
Set-Location ISP-check
python verify.py
git status --short
```

بعد از بررسی موفق، خروجی دستور آخر باید خالی باشد. قرار گرفتن در وضعیت detached HEAD پس از دریافت یک برچسب طبیعی است. برای توسعه ابتدا git switch main را اجرا کنید.

## ۶. بازیابی آزمایش‌ها بدون آموزش مجدد

از این مرحله به بعد فقط برای بازسازی پوشه‌های کاری است. در 7-Zip گزینهٔ Test را برای آرشیوهای مستقل و بخش اول هر مجموعهٔ چندقسمتی اجرا کنید. همهٔ قسمت‌های هر مجموعه باید در یک پوشه باشند. در صورت خطا ادامه ندهید. دستورهای زیر را از ریشهٔ نسخهٔ تازه بزنید؛ در پوشه‌های دارای نتایج قبلی استخراج نکنید.

```powershell
$z = 'C:\Program Files\7-Zip\7z.exe'
if (Test-Path '.\ISP\results') { throw 'V1 destination exists' }
if (Test-Path '.\results_v2') { throw 'V2 destination exists' }
Get-ChildItem .\archives\v1\*.rar | Where-Object {
  $_.Name -notmatch '\.part[2-9]\.rar$'
} | ForEach-Object {
  & $z x $_.FullName '-o.\ISP\results' -aos
  if ($LASTEXITCODE -ne 0) { throw 'V1 extraction failed' }
}
& $z x '.\archives\v2\results_v2.part1.rar' '-o.' -aos
if ($LASTEXITCODE -ne 0) { throw 'V2 extraction failed' }
python verify.py --restored
```

برای H24 فقط part1 و برای V2 نیز فقط part1 را باز کنید. خود آرشیو V2 شامل پوشهٔ results_v2 است. آن را داخل پوشه‌ای با همین نام استخراج نکنید. مسیرهای درست:

```text
ISP/results/main_full_h6_cpu/seed_11/D.pt
results_v2/main_full_h6/locked.json
results_v2/main_full_h24/all_seeds.csv
```

اسکریپت revision_audit.py از ریشه، results_v2 را می‌خواند؛ ولی run_v2.py به‌طور پیش‌فرض زیر پوشهٔ کد V2 خروجی می‌نویسد. این دو مسیر را اشتباه نگیرید. راهنمای هر نسخه در README_FA.md همان پوشه است. برای بازسازی ممیزی، علاوه بر وابستگی‌های پژوهش، XlsxWriter لازم است. اجرای اسکریپت ممیزی فایل‌های Frontier.pdf و Revision_Audit.xlsx را بازنویسی می‌کند؛ برای این کار فقط از یک کپی کاری مستقل استفاده کنید. نیازی به اجرای مجدد آموزش یا freeze نیست.

## ۷. ضمیمهٔ بزرگ و نسخه‌های بعدی

فایل ISP_Revision_Supplement.zip بیش از ۱۰۰ MiB است و عمداً داخل مخزن نیست. برای نگهداری کنار همان نسخه، در صفحهٔ GitHub به Releases و سپس Draft a new release بروید. برچسب موجود v2.0.0 را انتخاب کنید، فایل ZIP اصلی را به بخش فایل‌های پیوست اضافه و Publish release را بزنید. این پیوست با clone دریافت نمی‌شود. هش فایل اصلی در SUPPLEMENT.sha256 آمده است. آن را با نتیجهٔ زیر مقایسه کنید:

```powershell
Get-FileHash 'D:\Downloads\ISP_Revision_Supplement.zip' -Algorithm SHA256
```

آرشیوهای فعلی هرکدام حداکثر ۵۰ MiB هستند و به Git LFS نیاز ندارند. از git push استفاده کنید نه بارگذاری تحت وب. برای نتایج حجیم بعدی از Release یا مخزن دادهٔ مجاز استفاده کنید و فقط نشانی، هش و مشخصات اجرا را ثبت کنید. فایل‌های قبلی را جایگزین نکنید؛ Git نسخه‌های باینری قدیمی را در تاریخچه نگه می‌دارد.

## ۸. روال روزمره و رفع خطا

برای تغییرات جدید از شاخهٔ جدا استفاده کنید. مثال زیر فرض می‌کند فایل راهنمای پروژه را تغییر داده‌اید. سپس در GitHub یک Pull Request به main باز کنید.

```powershell
git switch main
git pull --ff-only
git switch -c docs/update-guide
git add -- README.md
git diff --cached
git commit -m "Clarify experiment restoration"
git push -u origin docs/update-guide
```

اگر origin از قبل وجود دارد، نشانی آن را با git remote -v بررسی و فقط در صورت اشتباه با git remote set-url origin URL اصلاح کنید. اگر push به دلیل تاریخچهٔ متفاوت رد شد، از force استفاده نکنید؛ ابتدا تاریخچه را بررسی یا مخزن خالی جدید بسازید. اگر فایل بزرگ قبلاً commit شده باشد، افزودن آن به gitignore به‌تنهایی مشکل را حل نمی‌کند. پیش از هر اصلاح تاریخچه، نسخهٔ پشتیبان بگیرید.

برای انتشار عمومی، مجوز بازنشر داده‌ها، وزن‌ها، مقاله، نام نویسندگان، شناسه‌های مؤسسات و مسیرهای موجود در گزارش‌ها را بررسی کنید. خصوصی بودن مخزن جایگزین مجوز نیست. برای داوری ناشناس از یک مخزن مستقل و پالایش‌شده بدون تاریخچهٔ خصوصی استفاده کنید.
