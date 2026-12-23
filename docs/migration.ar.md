# نقل وميض إلى الشجرة المعتمدة بعد P5 — مطابقة النسخة المرجعية

[English](migration.md)

**الحالة:** خط أساس P5.0 للتوثيق فقط، 23 ديسمبر 2026. يسجّل هذا الدليل جرد الشجرة المتتبّعة ومطابقتها مع شجرة P5 المعتمدة. لا ينقل أي ملف ولا يعيد تسميته ولا يحذفه ولا يستخرج شيئًا، ولا يبدأ P5.1، ولا يجيز التنظيف أو تغييرات الاحتفاظ. لا يُضاف في هذه الخطوة إلا `docs/migration.md` و`docs/migration.ar.md`.

## 1. خط الأساس للجرد ومقارنة الشجرة

| العنصر | القيمة المسجّلة |
|---|---|
| فرع العمل | `p1-resume-sft-protection` |
| خط الأساس للخريطة | `a936b305d9696ed167c4f1f914fcdb9e051db4cb` |
| رأس البدء المنشور | `7f62b85306bd200a184e523c83d62bc801a2fdab` |
| التزام ما قبل الجرد المصحّح | `ce38052830bd17aa9f4471a28972dbf4ff0e3121` |
| الملفات المتتبّعة عند خط الأساس ورأس البدء | 76 |
| الملفات المتتبّعة عند التزام ما قبل الجرد المصحّح | 76 (78 بعد إضافة الدليلين في هذا الالتزام) |
| فهرس الشجرة المعتمدة | 263 مدخلًا أصليًا + 29 مدخلًا مضافًا = 292 مدخلًا، تشمل المجلدات والأمثلة والمسارات المشروطة؛ وليست حصة ملفات في Git |

يقع بين خط الأساس للخريطة ورأس البدء المنشور ستة التزامات P4-R1، لكل منها أب مباشر واحد بالترتيب: `6632c6f` (استعادة تغطية الاسترداد P4.0)، و`ac03bb6` (مواءمة إقرارات التحكم ومخرجات سطر الأوامر)، و`f1e5f7d` (حفظ طلبات الإيقاف وتقييد القبول وتسوية الأوامر المتنافسة)، و`aafa6ad` (جدولة تحقق مشتركة محليّة لكل حقبة)، و`1512059` (تمرير فاصل التحقق إلى كعب اختبار جدولة الاسترداد)، و`7f62b85` (إعادة محاولة استبدال ويندوز الذري عند تعارض المشاركة المؤقت). ويتبعها التزاما P4-R2: `8646e98` (ربط إعادات الاستئناف بالعملية الأصلية) و`ce38052` (تطبيق مهلة الأمر عبر تنافس الأقفال إلى القبول).

نتائج `git diff --name-status -M`:

- خط الأساس للخريطة ← رأس البدء: 11 مسارًا معدّلًا، 0 إضافة، 0 حذف، 0 إعادة تسمية؛ 76 ملفًا متتبّعًا في اللقطتين.
- رأس البدء ← التزام ما قبل الجرد المصحّح: 5 مسارات معدّلة، 0 إضافة، 0 حذف، 0 إعادة تسمية؛ 76 ملفًا متتبّعًا في اللقطتين. المسارات الخمسة هي `README.md` و`scripts/training_session.py` و`trainer/session_manager.py` و`trainer/test_p4_control.py` و`trainer/test_p4_sessions.py`.
- عدد الشجرة المصحّحة: 76 ملفًا متتبّعًا قبل زوج التوثيق + دليلان جديدان = 78 ملفًا متتبّعًا بعد هذا الالتزام. يشمل عدد الفهرس المعتمد 292 مدخلًا المجلدات والأمثلة والمسارات المشروطة، لذا لا يجوز مقارنته بعدد ملفات Git أو فرضه حصةً لها.

### حالة العمل المحلية المفحوصة منفصلة

التغييرات المجهّزة (staged): لا شيء. تغييرات المسارات المتتبّعة غير المجهّزة: لا شيء عند التزام ما قبل الجرد المصحّح. الملفات غير المتتبّعة: ملف رقعة محلي واحد غير ذي صلة، محفوظ خارج التجهيز وغير مضاف إلى Git. فئات محلية مهملة موجودة: مخرجات قديمة، ونقاط استئناف قديمة، وبيئة بايثون الافتراضية، وذاكرات بايثون المؤقتة. مجلدا `runs/` و`.local/` المُداران غير موجودين. لم يقرأ الفحص الذي يقتصر على البيانات الوصفية لمجلدات المخرجات ونقاط الاستئناف والبيئة أي محتوى خاص وتخطّى نقاط إعادة التحليل (0 متخطّى)؛ وتبقى الأعداد والأحجام الدقيقة في تقرير التسليم للمشغّل لا في Git العام. لم يُنشأ مجلد عمل آخر ولا التزام جرد خاص. وبقي فرعا main دون مساس.

## 2. الملفات المعدّلة السلوك (قد تبقى الأسماء كما هي)

تختلف هذه المسارات الـ11 بين خط الأساس للخريطة والتزام ما قبل الجرد المصحّح. يجب أن تحتفظ بأهدافها المعتمدة ومتطلبات التوافق حتى حيث يبقى اسم المسار كما هو.

| المسار | السلوك المعدّل منذ خط الأساس | متطلب التوافق | التعامل |
|---|---|---|---|
| `README.md` | اكتسب توثيق الجلسات المُدارة عقد هوية عملية إعادة الاستئناف في R2.1 ومهلة القبول في R2.2 باللغتين (2,020 ← 2,027 ← 2,029 سطرًا). | إبقاء قسمي اللغة متكافئين؛ ويختصر P5.10 لاحقًا صفحتَي البداية ويقسّم الأدلة الموضوعية. | صفحتا بداية مختصرتان وفهارس وأدلة موضوعية في P5.10 |
| `scripts/training_session.py` | مهلة رتيبة واحدة عبر تنافس الأقفال والقبول وحلّ التكرار وانتظار الإقرار؛ حمولة خروج 14 عند ما قبل القبول؛ قواعد المهلة الصفرية وغير المتناهية؛ `--runs-root` المخصّص في الاسترجاع؛ هوية عملية الاستئناف وحلّ الإعادة/النتيجة. | الحفاظ على أوامر CLI ومرادفاتها ورموز الخروج 0/1/2/8/12/13/14 وحقول JSON والاسترجاع وسلوك ويندوز؛ ويبقى المدخل رفيعًا. | فصل التنفيذ عن المدخل |
| `trainer/session_manager.py` | حجز إعادة التشغيل الدائم وتسوية واحدة؛ قفل تحكم وقفل بدء محدودان بالمهلة؛ حلّ سباق قبول المعرّف المتكرّر؛ إعادة محاولة استبدال ويندوز الذري النهائي؛ أولوية قناة التحكم/الإيقاف وتسوية الإغلاق. | الحفاظ على مخططات الطلب/الإقرار وملفات الأقفال وهوية المحاولة وعقود المهلة وغير المحسوم وملكية حالة الجلسة؛ وإبقاء الاستيراد الآمن بمكتبة بايثون القياسية فقط. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/test_p4_control.py` | أضيفت تغطية حجز إعادة التشغيل وحدّ مهلة التحكم وأولوية قناة التحكم والأوامر المتنافسة (19 ← 21 حالة). | الحفاظ على كل حالة وسلوك؛ تحديث أهداف الاستيراد/التعديل مع نقل الشيفرة؛ إعادة التشغيل على ويندوز. | توزيع المسؤوليات (إلى tests/unit) |
| `trainer/test_p4_recovery.py` | استعيدت تغطية تماسك المرجع وجدولة الحفظ ورفض المرجع المشوّه (8 حالات). | الحفاظ على أسماء الحالات/السلوك وخطاطيف المدرّب القائمة على runpy. | توزيع المسؤوليات |
| `trainer/test_p4_sessions.py` | أضيفت اختبارات إعادة محاولة/حجز/تزامن الاستئناف وR2.2 لتنافس الأقفال وسباق التكرار والمهلة الصفرية/غير المتناهية وأولوية الإيقاف و`--runs-root` المخصّص (10 ← 21 حالة). | الحفاظ على الحواجز الحتمية واسترجاع عمليات الأبناء وفحوص حمولات CLI الدقيقة؛ تحديث نقاط الاستيراد/التعديل مع النقل. | توزيع المسؤوليات (إلى tests/integration) |
| `trainer/test_p4_validation.py` | أضيفت تغطية جدولة التحقق والتكافؤ ورفض/تداخل بيانات التحقق المستقلة وإعادة محاولة الاستبدال الذري على ويندوز (14 حالة). | الحفاظ على عدد الحالات/السلوك وتشغيل المدرّب عبر runpy/subprocess. | توزيع المسؤوليات |
| `trainer/train_full_sft.py` | ربط جدولة التحقق والهوية المجمّدة وفحوص أساس SFT/المجزّئ وخطاطيف الاستئناف ومسار استبدال النص الذري على ويندوز. | الحفاظ على خيارات/إعدادات CLI ومفاتيح نقاط الحفظ وتكافؤ الاستئناف والاستدعاء المستقل عن مجلد العمل عبر مدخل التوافق. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/train_pretrain.py` | خطاطيف جدولة التحقق/الهوية المجمّدة وسلوك حلقة التدريب المشتركة وتكامل الاستئناف/الحفظ. | الحفاظ على خيارات/إعدادات CLI ومفاتيح نقاط الحفظ وتكافؤ الاستئناف والاستدعاء المستقل عن مجلد العمل عبر مدخل التوافق. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/trainer_utils.py` | إعادة محاولة استبدال ويندوز الذري والتحقق من المرجع/الالتزام وهوية المجزّئ والتحقق من حالة العشوائية/المحسّن ومساعدات جدولة الحفظ وأمان الاكتمال/الاختيار. | إعادة تصدير كل رمز مستورد أو مُستبدَل في الاختبارات حتى تُرحَّل المستدعيات والاختبارات؛ الحفاظ على مفاتيح النموذج وهوية المجزّئ والاختيار الموثّق. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/validation.py` | فحوص قبول/تداخل التحقق المستقل والمجموعات الحتمية وأهداف CE السببية وقاعدة التقييم المشتركة محليّة الحقبة وتنفيذ التحقق. | إبقاء التحقق اختياريًا فقط ورفض المحجوز والهوية المجمّدة؛ تحديث الاستيرادات المتأخرة مع النقل. | توزيع المسؤوليات مع مدخل توافق |

## 3. مطابقة جميع مسارات المصدر المتتبّعة الـ76

كل مسار مصدر متتبّع مذكور أدناه. نُسخت الأهداف من القسم السابع في الشجرة المعتمدة؛ والمسارات تحت `wameed/` و`tests/` و`data/` و`assets/` وجهات مخططة (لا تُنشأ ملفات أو حزم جديدة في P5.0)، والهدف المنتهي بشرطة مثل `docs/` هدف مجلد لا ملف جديد. والتعاملات التي تتضمن مدخل توافق تُبقي المسار القديم مؤقتًا حتى ترحل المستدعيات والاختبارات؛ والصفوف المحددة كأمثلة إدخال أو قديمة أمثلة مشروطة لا بيانات تدريب افتراضية؛ والتعاملات المعلَّمة لـ P5.10 أو P6 محجوزة ولا تُنشأ الآن؛ والمواد المحلية (`runs/` و`.local/` و`out/` و`checkpoints/` و`venv/`) تبقى خارج Git ولا وجهة متتبّعة لها.

### 3.1 ملفات الجذر والصور والوثائق — 13 مسارًا

| مسار المصدر | الدور | الوجهة/الوجهات المعتمدة | متطلب التوافق | التعامل |
|---|---|---|---|---|
| `.gitignore` | استبعاد الجلسات المُدارة والبيئة المحلية والمخرجات المحلية/الخاصة والذاكرات. | `.gitignore` | إبقاء القواعد التي تمنع دخول الجلسات المحلية والأوزان والبيئة والذاكرات إلى Git. | يبقى في مكانه |
| `COMPARISON.md` | تقرير مقارنة تاريخي. | `docs/history/COMPARISON.md`<br>`docs/history/COMPARISON.ar.md` | حفظ المحتوى الأصلي والنسبة والتاريخ؛ إنشاء الزوج الإنجليزي/العربي دون إعادة كتابة التاريخ. | نقل مع حفظ مرجع التقرير الأصلي وتاريخه |
| `FINAL_REPORT.md` | تقرير تجربة تاريخي. | `docs/history/FINAL_REPORT.md`<br>`docs/history/FINAL_REPORT.ar.md` | حفظ المحتوى الأصلي والنسبة والتاريخ؛ إنشاء الزوج الإنجليزي/العربي. | نقل مع حفظ مرجع التقرير الأصلي وتاريخه |
| `LICENSE` | رخصة المشروع. | `LICENSE` | حفظ الشروط القانونية والإشعارات. | يبقى في مكانه |
| `NOTICE.md` | إشعارات الحقوق والنسب. | `NOTICE.md` | حفظ كل إشعارات النسب والقانون. | يبقى في مكانه |
| `README.md` | دليل بداية واستخدام عربي/إنجليزي طويل (2,029 سطرًا عند التزام ما قبل الجرد المصحّح). | `README.md`<br>`README.ar.md`<br>`docs/README.md`<br>`docs/README.ar.md`<br>`docs/` | إبقاء الإشعارات القانونية والمحتوى العربي/الإنجليزي المتكافئ؛ يختصر P5.10 صفحات الجذر ويقسّم الأدلة الموضوعية؛ مسارات الموضوعات محجوزة ولا تُنشأ الآن. | صفحتا بداية مختصرتان وفهارس وأدلة موضوعية في P5.10 |
| `docs/P1_W01_W02_NOTES.md` | ملاحظات حماية P1 التاريخية. | `docs/history/P1_W01_W02_NOTES.md`<br>`docs/history/P1_W01_W02_NOTES.ar.md` | حفظ المرجع والتاريخ الأصليين؛ ترجمتها كوثيقة تاريخية مزدوجة. | نقل مع حفظ مرجع التقرير الأصلي وتاريخه |
| `eval_llm.py` | مدخل استدلال CLI القديم. | `wameed/evaluation/inference.py`<br>`eval_llm.py` | الحفاظ على اكتشاف CLI/إعداداته الافتراضية وسلوك المخرجات ومعالجة التوقف والتحقق من ميزانية التوليد دون اتصال. | فصل التنفيذ عن المدخل |
| `images/gpt3_config.png` | صورة توثيق مرجعية. | `images/gpt3_config.png` | إبقاء الصورة والإحالات الحالية صالحة. | يبقى في مكانه |
| `images/logo.png` | صورة شعار المشروع. | `images/logo.png` | إبقاء الصورة والإحالات الحالية صالحة. | يبقى في مكانه |
| `images/logo2.png` | صورة شعار بديلة. | `images/logo2.png` | إبقاء الصورة والإحالات الحالية صالحة. | يبقى في مكانه |
| `images/rope_ppl.png` | صورة رسم مرجعية. | `images/rope_ppl.png` | إبقاء الصورة والإحالات الحالية صالحة. | يبقى في مكانه |
| `requirements.txt` | مدخل تثبيت الاعتماديات المتوافق. | `requirements.txt` | إبقاء توافق التثبيت حتى تُعتمد تغييرات الحزم منفصلة. | يبقى في مكانه |

### 3.2 النموذج والمجزّئ والبيانات — 33 مسارًا

| مسار المصدر | الدور | الوجهة/الوجهات المعتمدة | متطلب التوافق | التعامل |
|---|---|---|---|---|
| `dataset/__init__.py` | مدخل استيراد حزمة البيانات القديمة. | `wameed/data/__init__.py` | الحفاظ على استيراد الحزمة القديمة حتى ترحل المستدعيات. | نقل مع مدخل توافق |
| `dataset/arabic_extra.py` | أمثلة عربية مرجعية مؤلَّفة. | `wameed/data/legacy/arabic_extra.py` | حفظ المحتوى/المصدر؛ إبقاؤه خارج مسار التدريب الافتراضي. | نقل |
| `dataset/build_arabic_corpus.py` | باني متن عربي اصطناعي قديم. | `wameed/data/legacy/build_arabic_corpus.py` | حفظ السلوك القديم الصريح ومنع استخدامه في التدريب الافتراضي. | نقل |
| `dataset/build_real_corpus.py` | باني متن التدريب المسبق الحقيقي. | `wameed/data/build/pretrain.py` | حفظ قواعد البناء الحتمية والمصدر ومسار الاستدعاء القديم ما دام مستخدمًا. | نقل مع مدخل توافق |
| `dataset/build_sft_corpus.py` | باني متن الضبط الموجّه. | `wameed/data/build/sft.py` | حفظ بناء SFT الحتمي وقواعد المساعد فقط ومسار الاستدعاء القديم ما دام مستخدمًا. | نقل مع مدخل توافق |
| `dataset/eval_understanding.jsonl` | أسئلة معيار الفهم النهائية المحجوزة. | `data/evaluation/eval_understanding.jsonl` | حفظ المحتوى والهوية؛ عدم استخدامه للتدريب أو الضبط؛ نقله مع مصادره. | نقل |
| `dataset/eval_understanding.provenance.jsonl` | مصادر أسئلة التقييم النهائية. | `data/evaluation/eval_understanding.provenance.jsonl` | حفظ تطابق ترتيب السطور مع ملف المعيار. | نقل |
| `dataset/extract_weather_qa.py` | استخراج أسئلة وأجوبة الطقس. | `wameed/data/sources/weather.py` | حفظ قواعد الاستخراج ونسبة المصدر والمخرجات الحتمية. | نقل |
| `dataset/fetch_gutenberg_en.py` | موصّل مصدر Gutenberg الإنجليزي. | `wameed/data/sources/gutenberg.py` | حفظ سجل المصدر والرخصة وسلوك الجلب الحتمي. | نقل |
| `dataset/fetch_wikipedia_ar.py` | موصّل ويكيبيديا العربية. | `wameed/data/sources/wikipedia.py` | الدمج بحسب اللغة دون تغيير السجلات أو النسبة. | دمج بحسب اللغة |
| `dataset/fetch_wikipedia_en.py` | موصّل ويكيبيديا الإنجليزية. | `wameed/data/sources/wikipedia.py` | الدمج بحسب اللغة دون تغيير السجلات أو النسبة. | دمج بحسب اللغة |
| `dataset/live_check_samples.py` | تدقيق عيّنات المصادر الحية عند الطلب. | `wameed/data/audit/live_sources.py` | حفظ سلوك الشبكة الاختياري وتنسيق دليل التدقيق. | نقل |
| `dataset/lm_dataset.py` | أصناف البيانات وتنسيق المحادثات والتقنيع وحرّاس تقسيم التدريب. | `wameed/tokenization/prompts.py`<br>`wameed/data/datasets/pretrain.py`<br>`wameed/data/datasets/sft.py`<br>`wameed/data/datasets/preferences.py`<br>`wameed/data/datasets/agent.py`<br>`wameed/data/audit/overlap.py` | إعادة تصدير `PretrainDataset` و`SFTDataset` و`DPODataset` و`RLAIFDataset` و`AgentRLDataset` و`assert_training_split` ومساعدات التنسيق حتى ترحل المدرّبات والاختبارات وCLI؛ حفظ تقنيع المساعد وتكافؤ التنسيق. | توزيع المسؤوليات مع مدخل توافق |
| `dataset/pretrain_real_arabic.jsonl` | متن التدريب المسبق العربي الحقيقي. | `data/pretrain/pretrain_real_arabic.jsonl` | حفظ بايتات الملف وترتيب السطور ودور المصدر؛ ليس اصطناعيًا. | نقل |
| `dataset/pretrain_t2t_mini.jsonl` | متن تجريبي اصطناعي قديم للتدريب المسبق. | `data/legacy/pretrain_t2t_mini.jsonl` | إبقاؤه مستبعدًا من التدريب الافتراضي وحفظ بايتاته. | نقل |
| `dataset/pronoun_scenarios.py` | بيانات سيناريوهات الضمائر. | `wameed/data/build/pronouns.py` | حفظ السيناريوهات والترتيب الحتمي. | نقل |
| `dataset/sft_audit.json` | نتيجة تدقيق SFT تاريخية. | `data/audits/sft_audit.json` | حفظ محتوى التدقيق التاريخي وهويته. | نقل |
| `dataset/sft_real_arabic.jsonl` | متن تعليمات/ردود SFT العربي الحقيقي. | `data/sft/sft_real_arabic.jsonl` | حفظ البايتات وترتيب السطور ودلالات أهداف المساعد. | نقل |
| `dataset/sft_real_arabic.provenance.jsonl` | مصادر سطور متن SFT. | `data/sft/sft_real_arabic.provenance.jsonl` | حفظ تطابق ترتيب السطور مع `sft_real_arabic.jsonl`. | نقل |
| `dataset/sft_wameed_brand.jsonl` | أمثلة إدخال هوية وميض. | `data/inputs/sft_wameed_brand.jsonl` | حفظ المحتوى والمصدر؛ مثال إدخال فقط. | نقل |
| `dataset/sft_weather_qa.jsonl` | أمثلة إدخال أسئلة الطقس. | `data/inputs/sft_weather_qa.jsonl` | حفظ المحتوى والمصدر؛ مثال إدخال فقط. | نقل |
| `dataset/slice_real_arabic.py` | مساعد استخراج/تقطيع نص عربي من الويب. | `wameed/data/sources/arabic_web.py` | حفظ قواعد استخراج المصدر والنسبة. | نقل |
| `dataset/test_sft_corpus.py` | اختبارات انحدار متن/بيانات SFT (11 حالة). | `tests/regression/test_sft_corpus.py` | حفظ الحالات الـ11 وسلوكها؛ تحديث `sys.path` وارتباط `scripts.eval_understanding` في النقل نفسه. | نقل |
| `dataset/understanding_data.py` | باني تقسيمات التقييم وفتحات الحقائق. | `wameed/data/build/splits.py` | حفظ التقسيم المحجوز وسلوك تطبيع الإجابات. | نقل |
| `dataset/verify_real_corpus.py` | مدقّق متن التدريب المسبق. | `wameed/data/audit/pretrain.py` | حفظ قواعد التدقيق ومسار الاستدعاء القديم ما دام مستخدمًا. | نقل مع مدخل توافق |
| `dataset/verify_sft_corpus.py` | مدقّق متن SFT. | `wameed/data/audit/sft.py` | حفظ قواعد التدقيق ومسار الاستدعاء القديم ما دام مستخدمًا. | نقل مع مدخل توافق |
| `dataset/wameed_tokenizer.json` | مرجع JSON للمجزّئ (له بصمة blob نفسها لـ `model/tokenizer.json` عند خط الأساس). | `assets/tokenizers/arabic/tokenizer.json` | حفظ محتوى JSON وبصمة الهوية؛ وتبقى هوية الجلسة التاريخية بحاجة إلى تحقق قبل دمج المسارين. | مرجع موحّد |
| `dataset/wameed_tokenizer.txt` | مرجع نصي تاريخي للمجزّئ. | `assets/tokenizers/legacy/wameed_tokenizer.txt` | حفظ البايتات التاريخية وحالة المرجع. | نقل |
| `model/__init__.py` | مدخل استيراد حزمة النموذج القديمة. | `wameed/model/__init__.py` | الحفاظ على الاستيرادات القديمة حتى ترحل المستدعيات. | نقل مع مدخل توافق |
| `model/model_lora.py` | محوّلات LoRA ومساعدات التحميل/الحفظ/الدمج. | `wameed/model/lora.py` | حفظ تسمية مفاتيح LoRA وسلوك الدمج والاستيرادات القديمة. | نقل مع مدخل توافق |
| `model/model_wameed.py` | إعداد ومكوّنات وكتل MoE ونموذج Wameed ورأس السببية. | `wameed/model/config.py`<br>`wameed/model/layers.py`<br>`wameed/model/transformer.py`<br>`wameed/model/causal_lm.py`<br>`wameed/model/generation.py` | حفظ `WameedConfig` و`WameedModel` و`WameedForCausalLM` وكل أسماء/أشكال مفاتيح state-dict وسلوك التوليد؛ يبقى مدخل الاستيراد القديم حتى يُتحقق من النقل. | توزيع المسؤوليات مع مدخل توافق |
| `model/tokenizer.json` | مرجع JSON للمجزّئ وقت التشغيل (له بصمة blob نفسها لـ `dataset/wameed_tokenizer.json` عند خط الأساس). | `assets/tokenizers/arabic/tokenizer.json` | حفظ محتوى المجزّئ والرموز الخاصة وبصمة الهوية؛ عدم افتراض الهوية التاريخية من البصمة المشتركة وحدها. | مرجع موحّد |
| `model/tokenizer_config.json` | إعدادات المجزّئ وقالب المحادثة. | `assets/tokenizers/arabic/tokenizer_config.json` | حفظ قالب المحادثة والرموز الخاصة وسلوك حلّ رموز التوقف. | نقل |

### 3.3 أوامر التشغيل — 7 مسارات

| مسار المصدر | الدور | الوجهة/الوجهات المعتمدة | متطلب التوافق | التعامل |
|---|---|---|---|---|
| `scripts/chat_api.py` | مدخل CLI لعميل المحادثة. | `wameed/config/runtime.py`<br>`wameed/serving/client.py`<br>`scripts/chat_api.py` | حفظ إعدادات CLI الافتراضية وتنسيق الطلب ورموز التوقف وسلوك العميل. | فصل التنفيذ عن المدخل |
| `scripts/convert_model.py` | مدخل CLI لتحويل/تصدير النموذج. | `wameed/export/transformers.py`<br>`scripts/convert_model.py` | حفظ أنماط التحويل وتخطيط مفاتيح الأوزان وتصدير المجزّئ والتحقق في CLI. | فصل التنفيذ عن المدخل |
| `scripts/eval_toolcall.py` | مدخل CLI لتقييم استدعاء الأدوات. | `wameed/evaluation/tool_calls.py`<br>`scripts/eval_toolcall.py` | حفظ المحلّل والسلوك دون اتصال وتكافؤ التنسيق ودلالات التقييم. | فصل التنفيذ عن المدخل |
| `scripts/eval_understanding.py` | مدخل CLI لتقييم الفهم. | `wameed/evaluation/understanding.py`<br>`scripts/eval_understanding.py` | حفظ نمطي التوليد/التقييم واكتشاف المسارات وتكافؤ التنسيق وترتيب `sys.path`/الاستيراد. | فصل التنفيذ عن المدخل |
| `scripts/serve_openai_api.py` | مدخل CLI لخدمة متوافقة مع OpenAI. | `wameed/config/runtime.py`<br>`wameed/serving/api.py`<br>`scripts/serve_openai_api.py` | حفظ بنية الطلب/البث وسلوك التوقف والمحلّل والاستخدام دون منفذ. | فصل التنفيذ عن المدخل |
| `scripts/training_session.py` | مدخل CLI وتنسيق الجلسات المُدارة. | `wameed/runtime/sessions/control.py`<br>`wameed/runtime/sessions/worker.py`<br>`wameed/config/training.py`<br>`wameed/config/paths.py`<br>`scripts/training_session.py` | حفظ كل الأوامر/الخيارات/المرادفات ومخرجات JSON ورموز الخروج 0/1/2/8/12/13/14 والاسترجاع مع `--runs-root` المخصّص والتحقق من المهلة وسلوك ويندوز؛ إبقاء السكربت رفيعًا. | فصل التنفيذ عن المدخل |
| `scripts/web_demo.py` | مدخل CLI للعرض المحلي. | `wameed/serving/web_demo.py`<br>`scripts/web_demo.py` | حفظ سلوك الواجهة/المحادثة وتنسيق الطلب وخيارات CLI. | فصل التنفيذ عن المدخل |

### 3.4 التدريب والجلسات — 14 مسارًا

| مسار المصدر | الدور | الوجهة/الوجهات المعتمدة | متطلب التوافق | التعامل |
|---|---|---|---|---|
| `trainer/rollout_engine.py` | محرك توليد المسارات/التدريب. | `wameed/training/advanced/rollout.py` | حفظ واجهات التوليد ومسار الاستيراد القديم حتى ترحل المدرّبات المتقدمة. | نقل مع مدخل توافق |
| `trainer/runtime_resolution.py` | حلّ النموذج/الإعداد والتحميل الموثّق والتنسيق والرموز الخاصة ورموز التوقف. | `wameed/runtime/loading/resolution.py`<br>`wameed/runtime/loading/model_loader.py`<br>`wameed/tokenization/prompts.py`<br>`wameed/tokenization/special_tokens.py`<br>`wameed/config/runtime.py` | حفظ قواعد الاكتشاف/السجل الموثّق وفحوص هوية المجزّئ وتكافؤ التنسيق والمستهلكين؛ إبقاء مسار الاستيراد القديم للسكربتات والاختبارات. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/session_manager.py` | حالة الجلسة المُدارة وقناة التحكم والأقفال والبدء والتقدم والقياسات ومساعدات الذرّي/الأقفال. | `wameed/runtime/sessions/session.py`<br>`wameed/runtime/sessions/state.py`<br>`wameed/runtime/sessions/registry.py`<br>`wameed/runtime/sessions/control.py`<br>`wameed/runtime/sessions/worker.py`<br>`wameed/runtime/sessions/progress.py`<br>`wameed/runtime/sessions/metrics.py`<br>`wameed/config/paths.py`<br>`wameed/storage/atomic.py`<br>`wameed/storage/locks.py`<br>`wameed/storage/integrity.py` | حفظ مخططات run/status/request/ack وعقود `run.json`/`writer.json` وأقفال الكاتب/البدء/التحكم وحجز إعادة التشغيل وتسويتها وحدود المهلة وأولوية الإيقاف وحمولات الخروج 13/14 وأمان الاستيراد بمكتبة بايثون القياسية فقط؛ إبقاء وحدة التوافق والرموز المُستبدَلة. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/train_agent.py` | مدرّب الوكيل متعدد الأدوار. | `wameed/training/advanced/agent.py` | حفظ توافق CLI/الاستيراد وسلوك التدريب الحالي. | نقل مع مدخل توافق |
| `trainer/train_distillation.py` | مدرّب تقطير المعرفة. | `wameed/training/advanced/distillation.py` | حفظ توافق CLI/الاستيراد وسلوك التدريب الحالي. | نقل مع مدخل توافق |
| `trainer/train_dpo.py` | مدرّب التفضيلات DPO. | `wameed/training/advanced/dpo.py` | حفظ توافق CLI/الاستيراد وسلوك التدريب الحالي. | نقل مع مدخل توافق |
| `trainer/train_full_sft.py` | مدخل مدرّب SFT الكامل والتحقق من البيانات/الأساس وحلقة التدريب وخطاطيف الاستئناف/التحقق. | `wameed/training/engine.py`<br>`wameed/training/context.py`<br>`wameed/training/optimization.py`<br>`wameed/training/schedules.py`<br>`wameed/training/strategies/full_sft.py`<br>`wameed/config/training.py` | حفظ خيارات/إعدادات CLI وبوابات الأساس/المجزّئ ومفاتيح نقاط الحفظ وجداول الحفظ/التحقق وتكافؤ الاستئناف والاستدعاء القديم من مجلد العمل. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/train_grpo.py` | مدرّب GRPO. | `wameed/training/advanced/grpo.py` | حفظ توافق CLI/الاستيراد وسلوك التدريب الحالي. | نقل مع مدخل توافق |
| `trainer/train_lora.py` | مدرّب LoRA. | `wameed/training/advanced/lora.py` | حفظ توافق CLI/الاستيراد وسلوك المحوّلات. | نقل مع مدخل توافق |
| `trainer/train_ppo.py` | مدرّب PPO. | `wameed/training/advanced/ppo.py` | حفظ توافق CLI/الاستيراد وسلوك التدريب الحالي. | نقل مع مدخل توافق |
| `trainer/train_pretrain.py` | مدخل التدريب المسبق وإعداد البيانات وحلقة التدريب وخطاطيف الاستئناف/التحقق. | `wameed/training/engine.py`<br>`wameed/training/context.py`<br>`wameed/training/optimization.py`<br>`wameed/training/schedules.py`<br>`wameed/training/strategies/pretrain.py`<br>`wameed/config/training.py` | حفظ خيارات/إعدادات CLI ومفاتيح نقاط الحفظ وجداول الحفظ/التحقق وتكافؤ الاستئناف والاستدعاء القديم من مجلد العمل. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/train_tokenizer.py` | مدخل مدرّب المجزّئ. | `wameed/tokenization/train.py`<br>`scripts/train_tokenizer.py` | حفظ سلوك CLI/الاستيراد وهوية مخرجات المجزّئ. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/trainer_utils.py` | أدوات مشتركة: الجدولة/العينات/التوزيع وأمان نقاط الحفظ والتحميل وهوية المجزّئ والأقفال/الإدخال الذري والعشوائية/المحسّن وسجلات الاكتمال. | `wameed/training/schedules.py`<br>`wameed/training/sampling.py`<br>`wameed/training/distributed.py`<br>`wameed/training/advanced/rewards.py`<br>`wameed/runtime/checkpoints/schema.py`<br>`wameed/runtime/checkpoints/ownership.py`<br>`wameed/runtime/checkpoints/writer.py`<br>`wameed/runtime/checkpoints/commit.py`<br>`wameed/runtime/checkpoints/reader.py`<br>`wameed/runtime/checkpoints/validation.py`<br>`wameed/runtime/checkpoints/optimizer.py`<br>`wameed/runtime/checkpoints/random_state.py`<br>`wameed/runtime/checkpoints/resume.py`<br>`wameed/runtime/checkpoints/completion.py`<br>`wameed/runtime/checkpoints/retention.py`<br>`wameed/runtime/checkpoints/legacy.py`<br>`wameed/runtime/loading/resolution.py`<br>`wameed/runtime/loading/model_loader.py`<br>`wameed/tokenization/identity.py`<br>`wameed/storage/atomic.py`<br>`wameed/storage/locks.py`<br>`wameed/storage/integrity.py` | حفظ مفاتيح النموذج/state-dict وهوية المجزّئ والاختيار الموثّق للجيل وذرّية زوج الجيل وإعادات الاستبدال على ويندوز وملكية الأقفال وسجلات الاكتمال وكل الرموز المُستبدَلة في الاختبارات (`commit_generation` و`get_lr` و`_release_lock` و`_assert_pair_consistent` و`resolve_weight_path` وغيرها) حتى ترحل المستدعيات والاختبارات. | توزيع المسؤوليات مع مدخل توافق |
| `trainer/validation.py` | فحوص بيانات التحقق المستقلة ومجموعات التحقق وCE السببية والجدولة والمقيّم. | `wameed/training/validation.py`<br>`wameed/data/datasets/sft.py`<br>`wameed/data/audit/overlap.py` | حفظ رفض المحجوز وحدود التداخل بالتطابق التام وأهداف SFT للمساعد فقط والتقييم الحتمي والاستيرادات المتأخرة؛ إبقاء وحدة التوافق. | توزيع المسؤوليات مع مدخل توافق |

### 3.5 اختبارات المدرّبات والتشغيل — 9 مسارات

| مسار المصدر | الدور | الوجهة/الوجهات المعتمدة | متطلب التوافق | التعامل |
|---|---|---|---|---|
| `trainer/test_p1_protections.py` | اختبارات اعتماد أساس SFT ورفض الاستئناف والحماية (52 حالة مُجمّعة؛ صنف مساعد غير مُجمّع). | `tests/integration/test_sft_base.py`<br>`tests/regression/test_resume_integrity.py` | حفظ كل الحالات وخطاطيف المدرّب عبر runpy/subprocess ومتغيّرات بيئة الصندوق الرملي؛ تحديث أهداف الاستيراد/التعديل في التغيير نفسه. | توزيع المسؤوليات |
| `trainer/test_p3_runtime.py` | اختبارات حلّ وقت التشغيل وتكافؤ التنسيق والمستهلكين وإنهاء/بث API (32 حالة). | `tests/unit/test_runtime_resolution.py`<br>`tests/integration/test_clients.py` | حفظ كل الحالات وفحوص الاكتشاف عبر `__import__` وتوقعات API دون منفذ. | توزيع المسؤوليات |
| `trainer/test_p4_control.py` | اختبارات انتقالات التحكم وأولوية القناة والأقفال وحجز إعادة التشغيل والمهل (21 حالة). | `tests/unit/test_session_control.py` | حفظ كل الحالات بما فيها تغطية R2.1/R2.2 للتزامن/المهلة ونقاط تعديل `write_ack`/`RunLock`. | نقل |
| `trainer/test_p4_progress.py` | اختبارات العدادات والعرض والمعلومات القديمة والطباعة الآمنة (5 حالات). | `tests/unit/test_progress.py` | حفظ أرقام/عرض التقدم الدقيقة وفحوص الإخراج الآمن لـ ASCII. | نقل |
| `trainer/test_p4_recovery.py` | اختبارات تماسك المرجع وجدولة الحفظ ورفض المرجع المشوّه (8 حالات). | `tests/unit/test_schedules.py`<br>`tests/integration/test_recovery.py` | حفظ كل الحالات وخطاطيف حقن المدرّب عبر runpy. | توزيع المسؤوليات |
| `trainer/test_p4_resume.py` | اختبارات تكافؤ الاستئناف المُدار وإعادة التشغيل ومطابقة العدادات (7 حالات). | `tests/integration/test_resume_parity.py` | حفظ كل الحالات ومشغّل CLI عبر subprocess وتنظيف عمليات ويندوز. | نقل |
| `trainer/test_p4_sessions.py` | اختبارات دورة حياة CLI للجلسات المُدارة والتحكم/الاسترجاع وهوية عملية الاستئناف ومهلة القبول (21 حالة). | `tests/integration/test_managed_sessions.py` | حفظ كل الحالات والحواجز الحتمية ونقاط تعديل غلاف البدء واسترجاع عمليات الأبناء. | نقل |
| `trainer/test_p4_validation.py` | اختبارات خسارة/جدولة/هوية بيانات التحقق والاستبدال الذري على ويندوز (14 حالة). | `tests/unit/test_validation_loss.py`<br>`tests/integration/test_validation.py` | حفظ كل الحالات وفحوص تكافؤ البيانات/المدرّب وانحدار إعادة المحاولة على ويندوز. | توزيع المسؤوليات |
| `trainer/test_review_corrections.py` | اختبارات انحدار الملكية واختيار الجيل وسلامة الاستئناف وهوية المجزّئ وتكافؤ التنسيق والمداخل وربط الوجهات والنشر والبدء الدافئ (82 حالة). | `tests/regression/test_ownership.py`<br>`tests/regression/test_generation_selection.py`<br>`tests/regression/test_resume_integrity.py`<br>`tests/regression/test_tokenizer_identity.py`<br>`tests/regression/test_prompt_parity.py`<br>`tests/regression/test_runtime_entrypoints.py`<br>`tests/regression/test_destination_binding.py`<br>`tests/regression/test_publication.py`<br>`tests/regression/test_warm_start.py` | حفظ كل الحالات وخطاطيف المصدر/runpy/subprocess والسمات المعدّلة في الاختبارات وعقود النموذج/المجزّئ/الجيل. | توزيع المسؤوليات |

## 4. الاعتماديات والارتباطات الخفية والتكرار في المصدر

قياسات التزام ما قبل الجرد المصحّح (`ce380528`):

- **اللغة والدورات:** 51 ملف بايثون؛ يحلّل الاستيراد الساكن (بما فيه الاستيرادات النسبية والمتأخرة) 0 دورة اعتماد. يستورد `trainer/session_manager.py` مكتبة بايثون القياسية فقط وآمن للاستيراد دون torch. يستورد `trainer/trainer_utils.py` في المستوى الأعلى torch وnumpy وtransformers و`model.model_wameed`. ويستورد `trainer/runtime_resolution.py` torch وtransformers والنموذج وtrainer_utils. وتستورد السكربتات والمدرّبات والاختبارات `model/model_wameed.py` و`model/model_lora.py` مباشرة.
- **اتجاهات الاعتماد الحالية:** تستورد المدرّبات `model.model_wameed` و`dataset.lm_dataset` و`trainer.trainer_utils` و`trainer.session_manager` و`trainer.validation`؛ ويستورد `scripts/training_session.py` في المستوى الأعلى `trainer.session_manager` ويستورد متأخرًا `trainer.trainer_utils` و`trainer.validation` و`dataset.lm_dataset`؛ ويضيف `scripts/eval_understanding.py` مجلد `dataset` إلى `sys.path` قبل استيراد `trainer.runtime_resolution`؛ ويستورد `dataset/test_sft_corpus.py` السكربت `scripts.eval_understanding`؛ ويستورد `trainer/validation.py` متأخرًا `dataset.lm_dataset` و`trainer.trainer_utils` ويستخدم `__import__('hashlib')`؛ وتستورد المدرّبات `datasets` قبل torch كحل مؤقت لتعارض DLL في ويندوز.
- **ارتباطات المسارات وCLI والعمليات:** يحلّ `scripts/training_session.py` قيمة `ROOT` من `__file__` ويستدعي `git rev-parse HEAD` في ذلك الجذر؛ ويضبط `trainer/session_manager.py` قيمة `REPO_ROOT` من `__file__` ويبدأ `trainer/train_pretrain.py` أو `trainer/train_full_sft.py` مع `cwd=REPO_ROOT`؛ وتعتمد المدرّبات افتراضيًا على مسارات نسبية `../dataset/pretrain_real_arabic.jsonl` و`../dataset/sft_real_arabic.jsonl` و`../dataset/wameed_tokenizer.json` و`../model` و`../out` يحلّها CLI نسبةً إلى جذر المستودع، لذا يجب أن يستمر الاستدعاء من مجلد `trainer/` القديم.
- **تعديل الاختبارات والخطاطيف الخفية:** تعدّل الاختبارات رموزًا عالمية وسمات وحدات (`trainer.session_manager.write_ack` و`spawn_trainer` و`RunLock.acquire`؛ `trainer.trainer_utils.commit_generation` و`get_lr` و`_release_lock` و`_assert_pair_consistent`؛ `lm_dataset.random.random`؛ `builtins.input`)، وتشغّل المدرّبات بـ `runpy.run_path(..., run_name='__main__')`، وتفحص `sys.modules`، وتبدأ CLIs/أغلفة أبناء، وتستخدم بيئات صندوقية (`P1_*` و`P4*` و`I3_*` و`WAMEED_P1_SANDBOX`). نقل رمز دون إبقاء سطح الاستيراد/التعديل يكسر هذه الاختبارات؛ يجب تحديث الاختبارات وواجهات التمرير في التغيير القابل للمراجعة نفسه.
- **الوحدات الكبيرة المقيسة:** `trainer/trainer_utils.py` بطول 2,717 سطرًا (أكبر الدوال: `load_resume_strict` 218 سطرًا، `commit_generation` 160، `VerifiedSelection` 113، `validate_committed_loaded` 107، `_validate_param_trace` 90، `publish_final_output` 85، `make_pair_payloads` 79)؛ و`trainer/session_manager.py` بطول 2,061 سطرًا والصنف `ManagedSession` يمتد 887 سطرًا (L1025–L1911)؛ و`scripts/training_session.py` 966 سطرًا؛ و`trainer/runtime_resolution.py` 726 سطرًا؛ و`trainer/train_full_sft.py` 600 سطر؛ و`trainer/train_pretrain.py` 458 سطرًا؛ و`dataset/lm_dataset.py` 396 سطرًا؛ و`model/model_wameed.py` 316 سطرًا.
- **المنطق المكرّر:** دالة `train_epoch` بطول 135 سطرًا في `trainer/train_pretrain.py` (L46–L180) و135 سطرًا في `trainer/train_full_sft.py` (L44–L178)؛ وجسمَا الدالتين متطابقان نصيًا (تشابه 1.0) عند التزام التصحيح. ويعرّف كل من `trainer_utils.py` و`session_manager.py` الدالة `sha256_file` ومساعدات منفصلة لإعادة محاولة الاستبدال الذري/fsync على ويندوز (`_replace_with_retry`/`write_atomic_text` و`atomic_replace`/`_fsync_file`). ومنطق الأقفال موجود في `session_manager.RunLock` و`trainer_utils._acquire_lock`/`_release_lock`. وحدات الاختبار الكبيرة: `test_review_corrections.py` 5,320 سطرًا/82 حالة، و`test_p4_sessions.py` 1,664/21، و`test_p4_validation.py` 1,411/14، و`test_p4_resume.py` 1,178/7، و`test_p1_protections.py` 873/52 مُجمّعة، و`test_p4_control.py` 775/21، و`test_p4_recovery.py` 532/8، و`test_p3_runtime.py` 510/32.

## 5. الأصناف/الاستراتيجيات الصغيرة مقابل الدوال النقية، والتقسيم المقترح

**القرار المعتمد:** الشجرة الموحّدة وأهداف القسم السابع في وثيقة المعمارية هي مرجع الوجهة؛ وتسمح بدمج الوحدات الصغيرة المتماسكة عند التنفيذ وتشترط فحوص اتجاه الاستيراد والتوافق. **اقتراح فقط (غير معتمد ولم يبدأ هنا):** التصنيف والتقسيم التالي توصية لمراجعة لاحقة، بمسؤولية واحدة لكل تغيير.

- **مالكو الحالة/الأصناف:** `ManagedSession` (دورة حياة الجلسة والإيقاف المؤقت/الاستئناف وتسوية التحكم والتقدم/القياسات)، و`RunLock` و`_ControlLock` (ملكية القفل/السياق)، و`SessionError`/`AdmissionExpired`/`_ControlLockDeadline`/`StopTraining`/`PausedResume` (أنواع أخطاء/إشارات صغيرة)، و`VerifiedSelection`/`RecordResult`/`ResumeError` (سجلات اختيار نقاط الحفظ والتحقق)، و`SkipBatchSampler` و`LMForRewardModel` (محوّلات تدريب صغيرة)، و`WameedConfig`/`WameedModel`/`WameedForCausalLM` ومساعدات LoRA (كائنات النموذج). العقد المقترح للاستراتيجية: أساس `TrainingStrategy` مع `PretrainingStrategy` و`FullSFTStrategy`؛ ويملك `TrainingEngine` حلقة الدفعات ويملك `TrainingContext` حالة المحاولة؛ وتبقى المدرّبات المتقدمة مستقلة حتى يثبت توافق دورة عملها.
- **مرشحات الدوال النقية:** التحقق من المسار/معرّف التشغيل/معرّف الطلب؛ مساعدات التجزئة/البصمات؛ مساعدات JSON والملفات الذرية؛ هوية المجزّئ؛ مساعدات الجدولة (`get_lr` و`expected_update_attempts` و`next_epoch_save_step` وقاعدة استحقاق التحقق المشتركة)؛ مساعدات العينات/التخطي؛ التحقق من العشوائية/المحسّن والتقاطها/استعادتها؛ التحقق من مرجع/حمولة نقطة الحفظ؛ مساعدات عدادات/عرض التقدم؛ تطبيع وتداخل التحقق المستقل. تُفصل الدوال النقية عن مالِكي الحالة ليتشارك المدرّبان تنفيذًا واحدًا دون حالة جلسة قابلة للتغيير.
- **المراحل المقترحة (تُراجَع كل واحدة منفصلة):**
  1. توحيد بدائيات التخزين والدوال النقية (`atomic.py` و`locks.py` و`integrity.py` والتجزئة والتحقق من المسار/المعرّف) مع إعادة التصدير القديمة؛ إبقاء ملفات الأقفال ودلالات إعادة المحاولة على ويندوز دون تغيير.
  2. استخراج حلقة التدريب المشتركة إلى `wameed/training/engine.py` والاستراتيجيتين؛ عدم حذف أي مدخل توافق؛ حفظ مفاتيح النموذج وصيغ نقاط الحفظ وإعدادات CLI وتكافؤ الاستئناف.
  3. تقسيم حالة نقاط الحفظ إلى `wameed/runtime/checkpoints/*` مع إبقاء أسماء التمرير وخطاطيف الاختبار في `trainer_utils`؛ حفظ الاختيار الموثّق للجيل وذرّية الزوج وسجلات الاكتمال.
  4. تقسيم الجلسات/التحكم/العامل/التقدم/القياسات وتنسيق CLI إلى `wameed/runtime/sessions/*` والإعداد؛ إبقاء مخططات الطلب/الإقرار وحجز إعادة التشغيل وعقود المهلة/الخروج واستيرادات التوافق.
  5. فصل النموذج/المجزّئ/التنسيق/البيانات إلى `wameed/model/` و`wameed/tokenization/` و`wameed/data/`؛ إبقاء واجهات `model/` و`dataset/` وملفات المجزّئ حتى تُحل هوية المجزّئ التاريخية.
  6. نقل تنفيذ التقييم/الخدمة/التصدير/التحميل خلف مداخل رفيعة في `scripts/` و`eval_llm.py`؛ حفظ اختبارات CLI/المستهلك/API والاستدعاء عبر المجلدات في ويندوز.
  7. نقل الاختبارات حسب السلوك إلى `tests/` وإضافة حرّاس المعمارية/الاستيراد/التوافق؛ ثم معالجة تقسيم التوثيق المعتمد في P5.10 بعد P5.9. ويبقى التنظيف/الاحتفاظ موافقةً منفصلة لاحقة.

## 6. خط الأساس السلوكي للمجموعات العشر وكيف يُفحص السلوك الحرج بعد النقل

الأعداد الأصلية هي الحالات قبل P4-R1/R2؛ والأعداد المصحّحة على `ce380528`. ونجحت تشغيلات P4-R2 المركزة على التزام التصحيح: control 21 وsessions 21؛ ونجحت مجموعات P4 الست كلها (control 21 وprogress 5 وrecovery 8 وresume 7 وsessions 21 وvalidation 14).

| المجموعة | الحالات الأصلية | الحالات المصحّحة | مسارات الاختبار المعتمدة | السلوك الحرج المفحوص |
|---|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | `tests/integration/test_sft_base.py`، `tests/regression/test_resume_integrity.py` | اعتماد أساس SFT ورفض/سلامة الاستئناف ومفاتيح نقاط الحفظ ونشر الزوج. |
| `dataset/test_sft_corpus.py` | 11 | 11 | `tests/regression/test_sft_corpus.py` | مصدر المتن والتقسيمات المحجوزة وتقنيع المساعد وحرّاس البيانات. |
| `trainer/test_p3_runtime.py` | 32 | 32 | `tests/unit/test_runtime_resolution.py`، `tests/integration/test_clients.py` | الحلّ وتكافؤ المجزّئ/التنسيق/التوقف ومداخل المستهلكين وواجهات API دون منفذ. |
| `trainer/test_review_corrections.py` | 82 | 82 | `tests/regression/test_ownership.py`، `tests/regression/test_generation_selection.py`، `tests/regression/test_resume_integrity.py`، `tests/regression/test_tokenizer_identity.py`، `tests/regression/test_prompt_parity.py`، `tests/regression/test_runtime_entrypoints.py`، `tests/regression/test_destination_binding.py`، `tests/regression/test_publication.py`، `tests/regression/test_warm_start.py` | الملكية/الأقفال واختيار الجيل والاستئناف/العشوائية/المحسّن وهوية المجزّئ وتكافؤ التنسيق ومداخل CLI والوجهات والنشر والبدء الدافئ. |
| `trainer/test_p4_recovery.py` | 8 | 8 | `tests/unit/test_schedules.py`، `tests/integration/test_recovery.py` | تماسك المرجع وجدولة الحفظ ورفض المرجع المشوّه. |
| `trainer/test_p4_sessions.py` | 10 | 21 | `tests/integration/test_managed_sessions.py` | CLI/التحكم/الاسترجاع وهوية عملية الاستئناف وتنافس الأقفال/مهلة القبول وأولوية الإيقاف. |
| `trainer/test_p4_progress.py` | 5 | 5 | `tests/unit/test_progress.py` | العدادات والعرض والمعلومات القديمة والطباعة الآمنة. |
| `trainer/test_p4_control.py` | 19 | 21 | `tests/unit/test_session_control.py` | انتقالات التحكم وأولوية القناة وأقفال الكاتب/البدء وحجز إعادة التشغيل وحدود المهلة. |
| `trainer/test_p4_resume.py` | 7 | 7 | `tests/integration/test_resume_parity.py` | تكافؤ الاستئناف والعدادات وهوية الخطة ورفض تعدد الرتب. |
| `trainer/test_p4_validation.py` | 14 | 14 | `tests/unit/test_validation_loss.py`، `tests/integration/test_validation.py` | جدولة/تكافؤ التحقق ورفض/تداخل البيانات وCE السببية وإعادة محاولة الاستبدال الذري على ويندوز. |
| **المجموع** | **240** | **253** | | |

**قواعد التحقق بعد كل نقل لاحق:** شغّل كل مجموعة منفصلة من جذر المستودع باستخدام `venv\Scripts\python.exe -B` مع تفريغ متغيّرات الجلسات المُدارة الموروثة (`WAMEED_MANAGED_*` و`WAMEED_RUN_ID` و`WAMEED_ATTEMPT_ID` و`WAMEED_RUNS_ROOT` و`WAMEED_SESSION_STAGE` و`WORLD_SIZE` و`RANK` و`LOCAL_RANK`) ومتغيّرات الصندوق الرملي للاختبار؛ واشترط الخروج 0 ودون تخطٍّ أو إضعاف للفحوص وأعداد حالات مطابقة أو متزايدة بشكل قابل للتتبّع. أعد تشغيل اختبارات التزامن/المهلة الجديدة ثلاث مرات متتالية على ويندوز باعتبار تشغيل المجموعة الكاملة أول مرة، وسجّل كل نتيجة. وأبقِ كل مرتكز حرج: مفاتيح state-dict وهوية المجزّئ (test_review_corrections Item2/3/4/8/9/10/11 وtest_p3_runtime وtest_p4_recovery)؛ الاختيار الموثّق للجيل وسلامة زوج نقاط الحفظ (p1 وreview Item1/3/8/9/10/11 وp4 recovery/resume)؛ مخططات التحكم وملفات الأقفال وحجز إعادة التشغيل وأولوية الإيقاف وعقود الخروج 13/14 (p4 control/sessions)؛ جدولة التحقق المشتركة وحدود التحقق المستقل (p4 recovery/validation)؛ إعادة محاولة الاستبدال على ويندوز والاستدعاء القديم عبر مجلدات العمل (p4 validation/sessions/control)؛ مداخل CLI وحرّاس متن البيانات (p3 وreview Item5/6 وp4 sessions وsft corpus). واحفظ نقاط التعديل المرئية للاختبارات المذكورة في القسم 4 حتى تُحدَّث الاختبارات في التغيير نفسه.

## 7. قرارات المالك غير المحسومة والمخاطر المفتوحة والاصطلاحات

- **تقسيم توثيق P5.10 لاحق:** تبقى صفحات البداية في الجذر طويلة حتى اكتمال P5.9؛ زوج `README` المختصر والفهارس والأدلة الموضوعية تحت `docs/` محجوزة ولا تُنشأ هنا. لا يُضاف في P5.0 إلا زوج دليل النقل باللغتين. الإنجليزية تستخدم `.md`؛ والعربية فصحى عامة بلاحقة `.ar.md`؛ وكل صفحة تبدّل اللغة في أعلاها وتتبع روابطها الداخلية لغة الصفحة. تُحفظ `LICENSE` و`NOTICE.md` والنسب ومراجع التقارير التاريخية وتواريخها.
- **بيانات التحقق في P6:** `data/validation/` وزوج README فيه محجوزان لـ P6؛ ولا تُختلق بيانات تحقق ولا تُنقل الآن. ويبقى `data/evaluation/eval_understanding.jsonl` محجوزًا ولا يُستخدم للتدريب أو الضبط.
- **هوية المجزّئ:** يشترك `dataset/wameed_tokenizer.json` و`model/tokenizer.json` في بصمة blob واحدة (`c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3`) عند خط الأساس؛ وهذا لا يثبت أي مجزّئ استخدمته جلسة تاريخية. تحقّق من الهوية التاريخية قبل دمج أو إزالة أي مسار؛ ولا تستنتجها.
- **فشل الاستئناف التاريخي على ويندوز:** لم يُثبَّت سببه الجذري نهائيًا من الأدلة المتاحة. تغطي الاختبارات الحالية إعادة المحاولة عند تعارض المشاركة المؤقت وملكية الأقفال والاستئناف عبر العمليات والتنظيف، لكن نجاحها لا يثبت سبب الحادثة الأصلية؛ فتعامل معه كمخاطرة مفتوحة أثناء النقل.
- **المواد المحلية والتنظيف:** `runs/` و`.local/` و`out/` و`checkpoints/` و`venv/` محلية/مهملة ولم تُنقل أو تُنظّف أو تُلتزم. لا توجد موافقة حذف أو احتفاظ؛ ويجب مراجعة مسارات الجلسات التاريخية وأي أرشيف/نسخة احتياطية خارجية قبل الأرشفة أو الإزالة. الأعداد والأحجام المحلية الدقيقة في تقرير التسليم للمشغّل لا في Git العام.
- **مرونة التنفيذ:** يسمح القسم الثالث في وثيقة المعمارية بدمج الوحدات الصغيرة المتماسكة وإضافة ملفات `__init__.py` للحزم عند الحاجة الفعلية؛ وهذه قرارات مراجعة لكل تغيير ولا يحسمها هذا الجرد. يجب ربط أي ملف جديد أو غير متتبّع قبل نقله؛ وغيابه من قائمة الـ76 لا يبرّر حذفه.

## 8. سجل تحقق P5.0

فُحص هذا التغيير التوثيقي فقط برمجيًا قبل الالتزام: تسرد خريطتا اللغتين مسارات المصدر الـ76 نفسها ومجموعات الأهداف المعتمدة نفسها (مطابقة للقسم السابع في وثيقة المعمارية، بما فيه هدف المجلد `docs/`)؛ وكل رابط Markdown يحلّ محليًا؛ ولا مسارات جهاز أو أسماء ملفات خاصة أو سجلات خام أو بيانات اعتماد أو بيانات محلية أو مخرجات مولّدة مجهّزة؛ ولا يُضاف إلا `docs/migration.md` و`docs/migration.ar.md` مع سلامة المسافات ودون بصمة التزام ذاتية. لا نقل لأي ملف مصدر ولا عمل P5.1؛ وتشغّل البوابة النهائية المجموعات العشر كلها وإعادات اختبارات التزامن/المهلة بعد هذا الالتزام.
