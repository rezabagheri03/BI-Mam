---
dir: rtl
lang: fa
---

<div dir="rtl">

# راهنمای استقرار BI-Mam

**نسخه:** ۲.۰
**آخرین به‌روزرسانی:** ۲۰۲۶-۰۶-۲۰
**هدف:** ویندوز ۱۱ بومی + NVIDIA RTX 5070 (۱۲GB VRAM, Blackwell)

---

## فهرست مطالب

1. [نمای کلی](#۱-نمای-کلی)
2. [نیازمندی‌های سیستم](#۲-نیازمندی‌های-سیستم)
3. [شروع سریع (۵ مرحله)](#۳-شروع-سریع-۵-مرحله)
4. [راه‌اندازی تفصیلی](#۴-راه‌اندازی-تفصیلی)
5. [دانلود مجموعه‌داده‌ها](#۵-دانلود-مجموعه‌داده‌ها)
6. [اجرای پایپلاین](#۶-اجرای-پایپلاین)
7. [آموزش مدل‌ها](#۷-آموزش-مدل‌ها)
8. [ارزیابی](#۸-ارزیابی)
9. [استفاده از API](#۹-استفاده-از-api)
۱۰. [بهینه‌سازی ۱۲GB VRAM](#۱۲gb-vram-بهینه‌سازی)
۱۱. [عیب‌یابی](#عیب‌یابی)
۱۲. [امنیت و حفاظت از اطلاعات بیمار](#امنیت-و-حفاظت-از-اطلاعات-بیمار)

---

## ۱. نمای کلی

BI-Mam یک پایپلاین هوش مصنوعی کاملاً محلی و حفاظت‌کننده حریم خصوصی برای تولید گزارش ماموگرافی و دسته‌بندی BI-RADS است. این سیستم تصاویر DICOM ماموگرافی را پردازش می‌کند و گزارش‌های بالینی ساختاریافته با کمیت‌سازی عدم قطعیت و مسیریابی ایمنی تولید می‌کند.

**چیزی که BI-Mam را متمایز می‌کند:**
- **۱۰۰٪ محلی** — هیچ فراخوانی API خارجی، تمام داده‌های بیمار روی دستگاه شما می‌ماند
- **چند مدلی** — پشتیبانی از MedGemma (4B)، LLaVA-Med (7B) و Qwen2.5-VL (7B)
- **اولویت ایمنی** — BI-RADS 5 همیشه بررسی فوری را فعال می‌کند، پیش‌بینی هم‌شکل با عدم قطعیت کالیبره‌شده
- **آماده تحقیقاتی** — ردیابی MLflow، تضمین ارزیابی تک‌بار، پشتیبانی از مجموعه چالش

**مراحل پایپلاین:**
```
تصاویر DICOM → ارزیابی کیفیت → تحلیل چند رزولوشن → تولید گزارش RAG + VLM → دسته‌بندی BI-RADS → پیش‌بینی هم‌شکل → مسیریابی ایمنی
```

---

## ۲. نیازمندی‌های سیستم

### سخت‌افزار حداقل

| جزء | حداقل | توصیه‌شده |
|-----|-------|----------|
| **GPU** | NVIDIA RTX 5070 (12GB VRAM) | RTX 4090 (24GB) یا A6000 (48GB) |
| **RAM** | 32 GB | 64 GB |
| **ذخیره‌سازی** | 500 GB SSD | 1 TB NVMe SSD |
| **CPU** | 8 هسته (Intel i7 / AMD Ryzen 7) | 16 هسته (Intel i9 / AMD Ryzen 9) |

### نرم‌افزار

| نرم‌افزار | نسخه | هدف |
|----------|------|-----|
| **ویندوز ۱۱** | 22H2 یا بالاتر | سیستم عامل |
| **پایتون** | 3.11.x (دقیق) | محیط اجرا |
| **CUDA** | 12.8+ | محاسبات GPU |
| **PyTorch** | 2.6+ nightly | چارچوب یادگیری عمیق |
| **Ollama** | 0.1.0+ | سرویس‌دهی VLM محلی |
| **Git** | آخرین نسخه | کنترل نسخه |

> **⚠️ مهم:** RTX 5070 (معماری Blackwell) نیاز به **CUDA 12.8+** و **PyTorch 2.6+ nightly** دارد. نسخه‌های پایدار PyTorch از Blackwell پشتیبانی نمی‌کنند.

---

## ۳. شروع سریع (۵ مرحله)

```powershell
# ۱. وارد پروژه شوید
cd E:\Projects\BI-Mam\New folder\BI-Mam

# ۲. محیط مجازی ایجاد کنید
python -m venv .venv
.venv\Scripts\Activate.ps1

# ۳. PyTorch نصب کنید (Blackwell/RTX 5070)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# ۴. سایر وابستگی‌ها را نصب کنید
pip install -r requirements.txt

# ۵. بررسی صحت
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
pytest tests/ -v -m "not gpu" --tb=short
```

---

## ۴. راه‌اندازی تفصیلی

### مرحله ۱: نصب پیش‌نیازها

**۱.۱ پایتون 3.11.x**
- از [python.org](https://www.python.org/downloads/release/python-3119/) دانلود کنید
- در هنگام نصب تیک بزنید:
  - ✅ **Add Python to PATH**
  - ✅ **Disable path length limit**

**۱.۲ Git برای ویندوز**
- از [git-scm.com](https://git-scm.com/download/win) دانلود کنید

**۱.۳ CUDA 12.8 Toolkit**
- از [NVIDIA](https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64) دانلود کنید
- Windows 11 → exe (local) → نصب با تنظیمات **Express**
- بررسی: `nvcc --version` باید CUDA 12.8+ را نشان دهد

**۱.۴ ابزارهای ساخت Visual C++**
- از [Microsoft](https://visualstudio.microsoft.com/visual-cpp-build-tools/) دانلود کنید
- بارکاری **"Desktop development with C++"** را نصب کنید

**۱.۵ Ollama برای ویندوز**
- از [ollama.com](https://ollama.com/download/windows) دانلود و نصب کنید
- بررسی: `ollama --version`

### مرحله ۲: ایجاد محیط پایتون

```powershell
cd E:\Projects\BI-Mam\New folder\BI-Mam
python -m venv .venv
.venv\Scripts\Activate.ps1

# اگر خطای سیاست اجرا دریافت کردید:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

python -m pip install --upgrade pip setuptools wheel
```

### مرحله ۳: نصب PyTorch برای RTX 5070

```powershell
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

**خروجی مورد انتظار:**
```
CUDA: True, GPU: NVIDIA GeForce RTX 5070
```

### مرحله ۴: نصب تمام وابستگی‌ها

```powershell
pip install -r requirements.txt
```

**اگر `faiss-gpu` شکست خورد:**
```powershell
pip uninstall faiss-gpu -y
pip install faiss-cpu
```

### مرحله ۵: پیکربندی محیط

```powershell
copy .env.example .env
```

فایل `.env` را ویرایش کنید. مقادیر پیش‌فرض برای اکثر راه‌اندازی‌ها کار می‌کنند.

### مرحله ۶: راه‌اندازی Ollama و دانلود مدل‌ها

```powershell
# ترمینال ۱: شروع سرویس Ollama
ollama serve
```

در یک **پنجره جدید PowerShell**:
```powershell
python scripts/setup_ollama.py
```

---

## ۵. دانلود مجموعه‌داده‌ها

| مجموعه‌داده | دسترسی | اندازه | توضیح |
|------------|--------|--------|-------|
| **DMID** | دسترسی آزاد (Figshare) | ~۲ GB | مجموعه داده ماموگرافی دهلی |
| **VinDr-Mammo** | PhysioNet (نیاز به اعتبارسنجی) | ~۳۰ GB | مجموعه داده ماموگرافی ویتنامی |

### DMID (دسترسی آزاد)

```powershell
python scripts/download_datasets.py --dataset dmid
python scripts/preprocess_data.py --dataset dmid
```

### VinDr-Mammo (نیاز به اعتبارسنجی)

1. در [physionet.org](https://physionet.org/) ثبت‌نام کنید
2. آموزش CITI را تکمیل کنید
3. مجموعه‌داده را دانلود کنید
4. فایل‌های DICOM را در `data/raw/vindr_mammo/` قرار دهید
5. اجرا کنید:
```powershell
python scripts/preprocess_data.py --dataset vindr_mammo
```

### حالت دمو (بدون نیاز به داده)

```powershell
python tests/fixtures/sample_dicom/generate.py
```

---

## ۶. اجرای پایپلاین

### ساخت ایندکس RAG

```powershell
$env:EMBEDDING_DEVICE="cpu"
python scripts/build_rag_index.py --dataset dmid
```

### شروع API

```powershell
# ترمینال ۱: MLflow (اختیاری)
mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --default-artifact-root ./mlflow/artifacts --host 0.0.0.0 --port 5000

# ترمینال ۲: API
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### تست API

```powershell
# بررسی سلامت
curl http://localhost:8000/health

# لیست مدل‌ها
curl http://localhost:8000/models

# پردازش فایل DICOM
curl -X POST "http://localhost:8000/process" -F "dicom_file=@tests/fixtures/sample_dicom/test_cc_right.dcm"
```

### اجرای تست‌ها

```powershell
pytest tests/ -v -m "not gpu" --tb=short
```

---

## ۷. آموزش مدل‌ها

```powershell
# آموزش تمام مدل‌ها × ۳ بذر
python scripts/train_all_models.py --dataset dmid
```

**زمان تخمینی آموزش روی RTX 5070:**
- MedGemma 4B: ~۳-۴ ساعت در هر بذر
- LLaVA-Med 7B / Qwen2.5-VL 7B: ~۶-۸ ساعت در هر بذر

**کنترل‌های آموزش:**
- خودکار در `src/stage3/checkpoints/` ذخیره می‌شود
- در صورت قطع، با `RESUME_FROM_CHECKPOINT=1` ادامه دهید
- بهترین نقطه کنترل (بر اساس macro F1 اعتبارسنجی) خودکار انتخاب می‌شود

---

## ۸. ارزیابی

```powershell
# کالیبراسیون پیش‌بینی هم‌شکل
python scripts/calibrate_conformal.py --dataset dmid

# ارزیابی کامل
python scripts/evaluate_all.py --dataset dmid

# ارزیابی مجموعه چالش (برای توسعه تکراری)
python -c "from src.evaluation import EvaluationProtocol; ep = EvaluationProtocol(); ep.run_challenge_evaluation('medgemma_4b', 'dmid')"
```

---

## ۹. استفاده از API

### نقاط پایانی

| نقطه پایانی | متد | توضیح |
|------------|-----|-------|
| `/health` | GET | بررسی سلامت |
| `/models` | GET | لیست مدل‌های موجود |
| `/process` | POST | پردازش تصاویر DICOM و برگرداندن گزارش |
| `/calibrate` | POST | کالیبراسیون پیش‌بینی هم‌شکل |

### تصمیمات مسیریابی

| تصمیم | معنی |
|-------|------|
| `auto_proceed` | تک کلاس خوش‌خیم — نیاز به بررسی انسانی نیست |
| `radiologist_review_recommended` | ۲ یا کمتر کلاس — بررسی توصیه می‌شود |
| `radiologist_review_required` | بیش از ۲ کلاس — بررسی انسانی لازم است |
| `urgent_human_review` | BI-RADS 4C یا 5 — بررسی فوری |

---

## ۱۰. بهینه‌سازی ۱۲GB VRAM

بهینه‌سازی‌های زیر **از قبل در کد فعال** هستند:

| بهینه‌سازی | محل | اثر |
|-----------|-----|-----|
| Gradient checkpointing | `configs/training.yaml` | حافظه آموزش را ~۴۰٪ کاهش می‌دهد |
| بارگذاری ترتیبی مدل | `src/pipeline.py` | فقط یک مدل در GPU |
| کوانتیزاسیون ۴ بیتی | `configs/training.yaml` | حافظه مدل را ~۷۵٪ کاهش می‌دهد |
| FAISS روی CPU | `requirements.txt` | امبدینگ روی CPU محاسبه می‌شود |
| اندازه بذر ۱ | `configs/training.yaml` | حداقل حافظه در هر گام |

### نکات مدیریت حافظه

```powershell
# اگر OOM دریافت کردید، مدل‌های بلااستفاده را متوقف کنید:
ollama stop medgemma:4b

# کش PyTorch را پاک کنید:
python -c "import torch; torch.cuda.empty_cache()"

# نظارت بر حافظه GPU:
nvidia-smi -l 1
```

---

## ۱۱. عیب‌یابی

### "CUDA not available"

```powershell
nvcc --version
pip uninstall torch torchvision torchaudio -y
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

### "Ollama connection refused"

```powershell
ollama serve
```

### "bitsandbytes compilation failed"

```powershell
pip install bitsandbytes-windows
# یا: کد به طور خودکار به torch.optim.AdamW بازمی‌گردد
```

### "FAISS import error"

```powershell
pip uninstall faiss-gpu -y
pip install faiss-cpu
```

### "ModuleNotFoundError: No module named 'src'"

```powershell
$env:PYTHONPATH = "$env:PYTHONPATH;E:\Projects\BI-Mam\New folder\BI-Mam\src"
```

### "CUDA out of memory"

```powershell
ollama stop medgemma:4b
python -c "import torch; torch.cuda.empty_cache()"
```

---

## ۱۲. امنیت و حفاظت از اطلاعات بیمار

- **۱۰۰٪ پردازش محلی** — هیچ داده‌ای دستگاه شما را ترک نمی‌کند
- **بدون فراخوانی API خارجی** — تمام مدل‌ها به صورت محلی اجرا می‌شوند
- **پاکسازی خودکار فایل‌های موقت** — حتی در صورت خرابی
- **بدون شناسه بیمار در لاگ‌ها**

### قبل از استقرار

1. `API_ADMIN_TOKEN` را به یک رشته تصادفی امن تغییر دهید
2. اطمینان حاصل کنید فایروال شبکه دسترسی خارجی به پورت‌های 8000 و 5000 را مسدود می‌کند
3. HTTPS را فعال کنید
4. به طور منظم `data/temp/` را بررسی کنید

---

## مراحل بعدی

1. ✅ بررسی کنید `curl http://localhost:8000/health` سلامت را برمی‌گرداند
2. ✅ مجموعه‌داده DMID را دانلود کنید
3. ✅ برای VinDr-Mammo در PhysioNet ثبت‌نام کنید
4. ✅ آموزش را اجرا کنید: `python scripts/train_all_models.py`
5. ✅ ارزیابی را اجرا کنید: `python scripts/evaluate_all.py`

برای تحلیل محدودیت‌ها، `KNOWN_LIMITATIONS_FA.md` را ببینید.
برای جزئیات پیاده‌سازی، `IMPLEMENTATION_SUMMARY.md` را ببینید.

</div>