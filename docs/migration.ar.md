# نقل وميض إلى الشجرة المعتمدة بعد P5 — مطابقة النسخة المرجعية

[English](migration.md)

**الحالة:** خط أساس P5.0 للجرد (23 ديسمبر 2026)، مصحّح وموسَّع في توثيق P5.1 (23 ديسمبر 2026)، وموسَّع في توثيق تنفيذ P5.2 (24 ديسمبر 2026)، وموسَّع في توثيق تنفيذ P5.3 (24 ديسمبر 2026)، وموسَّع في توثيق تنفيذ P5.4 (24 ديسمبر 2026)، وموسَّع في توثيق تخزين P5.5 (25 ديسمبر 2026)، وموسَّع في توثيق P5.6.1 (25 ديسمبر 2026). يسجّل هذا الدليل جرد الشجرة المتتبّعة ومطابقتها مع شجرة P5 المعتمدة؛ ويقترن بعقد المعمارية في [architecture.ar.md](architecture.ar.md). تبقى لقطتا P5.0 وP5.1 أدناه تاريخيتين؛ وتُسجَّل تغييرات تنفيذ P5.2 وملاحظات المطابقة والتحقق منفصلة في القسم 10، وتُسجَّل تغييرات تنفيذ P5.3 وملاحظات المطابقة والتحقق منفصلة في القسم 11؛ ولا يغيّر أيٌّ منهما خريطة الـ76 صفًا أو سجل P5.2 التاريخي. أضاف P5.0 زوج النقل `docs/migration.md` و`docs/migration.ar.md` فقط؛ ويضيف P5.1 زوج المعمارية ويصحّح الملاحظات المعلَّمة أدناه دون تغيير لقطة جرد P5.0؛ وتضيف P5.2 مسارات الحزمة والاستراتيجية والسياق والاختبار المحدودة المذكورة في القسم 10 دون نقل أي مسار قديم أو إعادة تسميته أو حذفه، ودون تغيير اعتماديات التشغيل، ودون إجازة التنظيف أو تغييرات الاحتفاظ، ودون بدء P5.3؛ وتضيف P5.3 وحدتَي محرك التدريب المشترك وتعدّل المسارات الأربعة المذكورة في القسم 11 دون نقل أي مسار قديم أو إعادة تسميته أو حذفه، ودون تغيير اعتماديات التشغيل، ودون إجازة التنظيف أو تغييرات الاحتفاظ، ودون بدء P5.4. ويسجّل P5.4 تنظيم الاختبارات تحت `tests/` والتحقق من التوافق في القسم 12 دون تغيير شيفرة الإنتاج أو اعتماديات التشغيل أو التنظيف/الاحتفاظ أو بدء P5.5. وتضيف P5.5 وحدات بدائل التخزين وإصلاحات الأقفال المسجّلة في القسم 13 ووحدتَي اختبار التخزين المركزتين دون نقل أي مسار قديم أو إعادة تسميته أو حذفه، ودون تغيير تخطيطات الأقفال/نقاط الحفظ أو المخططات أو الاعتماديات أو شيفرة التقييم أو التنظيف أو الاحتفاظ، ودون بدء P5.6. وتصلح P5.6.1 سباق بدء/استئناف التشغيل وتنقل سلوك الجلسة المُدارة النشط خلف وحدات الجلسات المعتمدة المسجّلة في القسم 14، مع إبقاء سطح التوافق القديم وواجهة سطر الأوامر دون نقل مسارات قديمة أو تغيير المخططات أو الاعتماديات أو التقييم أو التنظيف أو الاحتفاظ أو بدء P5.6.2.

## 1. خط الأساس للجرد ومقارنة الشجرة

| العنصر | القيمة المسجّلة |
|---|---|
| فرع العمل | `p1-resume-sft-protection` |
| خط الأساس للخريطة | `a936b305d9696ed167c4f1f914fcdb9e051db4cb` |
| رأس البدء المنشور | `7f62b85306bd200a184e523c83d62bc801a2fdab` |
| التزام ما قبل الجرد المصحّح | `ce38052830bd17aa9f4471a28972dbf4ff0e3121` |
| الملفات المتتبّعة عند خط الأساس ورأس البدء | 76 |
| الملفات المتتبّعة عند التزام ما قبل الجرد المصحّح | 76 (78 بعد إضافة الدليلين في هذا الالتزام) |
| الملفات المتتبّعة عند التزام P5.0 ورأس بدء P5.1 | 78 (76 مسار مصدر/بيانات مع دليلَي النقل) |
| فهرس الشجرة المعتمدة | 263 مدخلًا أصليًا + 29 مدخلًا مضافًا = 292 مدخلًا، تشمل المجلدات والأمثلة والمسارات المشروطة؛ وليست حصة ملفات في Git |

يقع بين خط الأساس للخريطة ورأس البدء المنشور ستة التزامات P4-R1، لكل منها أب مباشر واحد بالترتيب: `6632c6f` (استعادة تغطية الاسترداد P4.0)، و`ac03bb6` (مواءمة إقرارات التحكم ومخرجات سطر الأوامر)، و`f1e5f7d` (حفظ طلبات الإيقاف وتقييد القبول وتسوية الأوامر المتنافسة)، و`aafa6ad` (جدولة تحقق مشتركة محليّة لكل حقبة)، و`1512059` (تمرير فاصل التحقق إلى كعب اختبار جدولة الاسترداد)، و`7f62b85` (إعادة محاولة استبدال ويندوز الذري عند تعارض المشاركة المؤقت). ويتبعها التزاما P4-R2: `8646e98` (ربط إعادات الاستئناف بالعملية الأصلية) و`ce38052` (تطبيق مهلة الأمر عبر تنافس الأقفال إلى القبول).

نتائج `git diff --name-status -M`:

- خط الأساس للخريطة ← رأس البدء: 11 مسارًا معدّلًا، 0 إضافة، 0 حذف، 0 إعادة تسمية؛ 76 ملفًا متتبّعًا في اللقطتين.
- رأس البدء ← التزام ما قبل الجرد المصحّح: 5 مسارات معدّلة، 0 إضافة، 0 حذف، 0 إعادة تسمية؛ 76 ملفًا متتبّعًا في اللقطتين. المسارات الخمسة هي `README.md` و`scripts/training_session.py` و`trainer/session_manager.py` و`trainer/test_p4_control.py` و`trainer/test_p4_sessions.py`.
- عدد الشجرة المصحّحة: 76 ملفًا متتبّعًا قبل زوج التوثيق + دليلان جديدان = 78 ملفًا متتبّعًا بعد هذا الالتزام. يشمل عدد الفهرس المعتمد 292 مدخلًا المجلدات والأمثلة والمسارات المشروطة، لذا لا يجوز مقارنته بعدد ملفات Git أو فرضه حصةً لها.

### حالة العمل المحلية المفحوصة منفصلة

التغييرات المجهّزة (staged): لا شيء. تغييرات المسارات المتتبّعة غير المجهّزة: لا شيء عند التزام ما قبل الجرد المصحّح. الملفات غير المتتبّعة: ملف رقعة محلي واحد غير ذي صلة، محفوظ خارج التجهيز وغير مضاف إلى Git. فئات محلية مهملة موجودة: مخرجات قديمة، ونقاط استئناف قديمة، وبيئة بايثون الافتراضية، وذاكرات بايثون المؤقتة. مجلدا `runs/` و`.local/` المُداران غير موجودين. وعند التزام P5.0 ورأس بدء P5.1 `d4cb6dcc1908d1474b34919d57daff677d4e612c` يكون `.local/` غائبًا عن قواعد التجاهل المتتبّعة: `git check-ignore --no-index -v .local` يخرج بالرمز 1 دون مخرجات، والمجلد نفسه غير موجود. لم يقرأ الفحص الذي يقتصر على البيانات الوصفية لمجلدات المخرجات ونقاط الاستئناف والبيئة أي محتوى خاص وتخطّى نقاط إعادة التحليل (0 متخطّى)؛ وتبقى الأعداد والأحجام الدقيقة في تقرير التسليم للمشغّل لا في Git العام. لم يُنشأ مجلد عمل آخر ولا التزام جرد خاص. وبقي فرعا main دون مساس.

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

تُسجَّل تغييرات P5.1 اللاحقة منفصلة في القسم 6 ولا تغيّر هذه اللقطة التاريخية: عدّلت P5.1 البندان 1 و2 لاحقًا `scripts/training_session.py` و`trainer/session_manager.py` و`trainer/test_p4_sessions.py` و`trainer/test_p4_control.py` و`README.md`.

تُسجَّل تغييرات P5.2 اللاحقة منفصلة في القسم 10 ولا تغيّر هذه اللقطة التاريخية: عدّلت البنود 1–5 `trainer/session_manager.py` و`trainer/train_pretrain.py` و`trainer/train_full_sft.py` و`trainer/test_p4_control.py` و`trainer/test_p4_sessions.py` و`trainer/test_p4_resume.py` و`trainer/test_p4_recovery.py` و`tests/architecture/test_imports.py`، وأضافت المسارات المتتبّعة العشرة المذكورة في القسم 10؛ ولم يُنقل أي مسار متتبّع ولم يُعد تسميته ولم يُحذف.

## 3. مطابقة جميع مسارات المصدر المتتبّعة الـ76

كل مسار مصدر متتبّع مذكور أدناه. نُسخت الأهداف من القسم السابع في الشجرة المعتمدة؛ والمسارات تحت `wameed/` و`tests/` و`data/` و`assets/` وجهات مخططة (لم تُنشأ ملفات أو حزم جديدة في P5.0 أو P5.1؛ وإضافات P5.2 المحدّدة مذكورة في القسم 10 ولا تغيّر خريطة الـ76 صفًا)، والهدف المنتهي بشرطة مثل `docs/` هدف مجلد لا ملف جديد. والتعاملات التي تتضمن مدخل توافق تُبقي المسار القديم مؤقتًا حتى ترحل المستدعيات والاختبارات؛ والصفوف المحددة كأمثلة إدخال أو قديمة أمثلة مشروطة لا بيانات تدريب افتراضية؛ والتعاملات المعلَّمة لـ P5.10 أو P6 محجوزة ولا تُنشأ الآن؛ والمواد المحلية (`out/` و`checkpoints/` و`runs/` و`venv/` و`.local/`) تبقى خارج Git ولا وجهة متتبّعة لها، وعند رأس البدء لا يغطي `.local/` قواعد التجاهل المتتبّعة (القسم 7).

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

قياسات رأس بدء P5.1 `d4cb6dcc1908d1474b34919d57daff677d4e612c` (ملفات المصدر مطابقة لـ `ce38052830bd17aa9f4471a28972dbf4ff0e3121` مع زوج توثيق P5.0)، بفك ترميز الملفات المتتبّعة UTF-8 والعدّ بـ `str.splitlines()` بحيث يُحتسب السطر الأخير غير المنتهي. الجداول الكاملة للقياسات وحدود المراجعة في [architecture.ar.md](architecture.ar.md): 51 ملف بايثون، و13 ملفًا غير اختباري يتجاوز 400 سطر، و8 ملفات اختبار تتجاوز 500 سطر.

- **اللغة والدورات:** 51 ملف بايثون؛ يحلّل الاستيراد الساكن (بما فيه الاستيرادات النسبية والمتأخرة) 0 دورة اعتماد. يستورد `trainer/session_manager.py` مكتبة بايثون القياسية فقط وآمن للاستيراد دون torch. يستورد `trainer/trainer_utils.py` في المستوى الأعلى torch وnumpy وtransformers و`model.model_wameed`. ويستورد `trainer/runtime_resolution.py` torch وtransformers والنموذج وtrainer_utils. وتستورد السكربتات والمدرّبات والاختبارات `model/model_wameed.py` و`model/model_lora.py` مباشرة.
- **اتجاهات الاعتماد الحالية:** تستورد المدرّبات `model.model_wameed` و`dataset.lm_dataset` و`trainer.trainer_utils` و`trainer.session_manager` و`trainer.validation`؛ ويستورد `scripts/training_session.py` في المستوى الأعلى `trainer.session_manager` ويستورد متأخرًا `trainer.trainer_utils` و`trainer.validation` و`dataset.lm_dataset`؛ ويضيف `scripts/eval_understanding.py` مجلد `dataset` إلى `sys.path` قبل استيراد `trainer.runtime_resolution`؛ ويستورد `dataset/test_sft_corpus.py` السكربت `scripts.eval_understanding`؛ ويستورد `trainer/validation.py` متأخرًا `dataset.lm_dataset` و`trainer.trainer_utils` ويستخدم `__import__('hashlib')`؛ وتستورد المدرّبات `datasets` قبل torch كحل مؤقت لتعارض DLL في ويندوز.
- **ارتباطات المسارات وCLI والعمليات:** يحلّ `scripts/training_session.py` قيمة `ROOT` من `__file__` ويستدعي `git rev-parse HEAD` في ذلك الجذر؛ ويضبط `trainer/session_manager.py` قيمة `REPO_ROOT` من `__file__` ويبدأ `trainer/train_pretrain.py` أو `trainer/train_full_sft.py` مع `cwd=REPO_ROOT`؛ وتعتمد المدرّبات افتراضيًا على مسارات نسبية `../dataset/pretrain_real_arabic.jsonl` و`../dataset/sft_real_arabic.jsonl` و`../dataset/wameed_tokenizer.json` و`../model` و`../out` يحلّها CLI نسبةً إلى جذر المستودع، لذا يجب أن يستمر الاستدعاء من مجلد `trainer/` القديم.
- **تعديل الاختبارات والخطاطيف الخفية:** تعدّل الاختبارات رموزًا عالمية وسمات وحدات (`trainer.session_manager.write_ack` و`spawn_trainer` و`RunLock.acquire`؛ `trainer.trainer_utils.commit_generation` و`get_lr` و`_release_lock` و`_assert_pair_consistent`؛ `lm_dataset.random.random`؛ `builtins.input`)، وتشغّل المدرّبات بـ `runpy.run_path(..., run_name='__main__')`، وتفحص `sys.modules`، وتبدأ CLIs/أغلفة أبناء، وتستخدم بيئات صندوقية (`P1_*` و`P4*` و`I3_*` و`WAMEED_P1_SANDBOX`). نقل رمز دون إبقاء سطح الاستيراد/التعديل يكسر هذه الاختبارات؛ يجب تحديث الاختبارات وواجهات التمرير في التغيير القابل للمراجعة نفسه.
- **الوحدات الكبيرة المقيسة:** `trainer/trainer_utils.py` بطول 2,718 سطرًا (أكبر الدوال: `load_resume_strict` 218 سطرًا، `commit_generation` 160، والصنف `VerifiedSelection` 113 عند L552–L664، `validate_committed_loaded` 107، `_validate_param_trace` 90، `publish_final_output` 85، `make_pair_payloads` 79)؛ و`trainer/session_manager.py` بطول 2,061 سطرًا والصنف `ManagedSession` يمتد 887 سطرًا (L1025–L1911)؛ و`scripts/training_session.py` 966 سطرًا؛ و`trainer/runtime_resolution.py` 726 سطرًا؛ و`trainer/train_full_sft.py` 601 سطر؛ و`trainer/train_pretrain.py` 459 سطرًا؛ و`dataset/lm_dataset.py` 396 سطرًا؛ و`model/model_wameed.py` 316 سطرًا. المطابقة: تعود أرقام 2,717 / 600 / 458 السابقة إلى العدّ بالأسطر المنتهية بفاصل؛ و12 ملف بايثون متتبّعًا يفتقر إلى فاصل سطر أخير (`dataset/__init__.py` و`eval_llm.py` و`model/__init__.py` و`model/model_wameed.py` و`trainer/train_distillation.py` و`trainer/train_dpo.py` و`trainer/train_full_sft.py` و`trainer/train_grpo.py` و`trainer/train_lora.py` و`trainer/train_ppo.py` و`trainer/train_pretrain.py` و`trainer/trainer_utils.py`)، و`splitlines()` يعطي 2,718 / 601 / 459. وتتفق بقية الأرقام السابقة.
- **المنطق المكرّر:** دالة `train_epoch` بطول 135 سطرًا في `trainer/train_pretrain.py` (L46–L180) و135 سطرًا في `trainer/train_full_sft.py` (L44–L178)؛ وجسمَا الدالتين متطابقان نصيًا (تشابه 1.0) عند التزام التصحيح ورأس البدء. ويعرّف كل من `trainer_utils.py` و`session_manager.py` الدالة `sha256_file` ومساعدات منفصلة لإعادة محاولة الاستبدال الذري/fsync على ويندوز (`_replace_with_retry`/`write_atomic_text` و`atomic_replace`/`_fsync_file`). ومنطق الأقفال موجود في `session_manager.RunLock` و`trainer_utils._acquire_lock`/`_release_lock`. وحدات الاختبار الكبيرة: `test_review_corrections.py` 5,320 سطرًا/82 حالة، و`test_p4_sessions.py` 1,664/21، و`test_p4_validation.py` 1,411/14، و`test_p4_resume.py` 1,178/7، و`test_p1_protections.py` 873/52 مُجمّعة، و`test_p4_control.py` 775/21، و`test_p4_recovery.py` 532/8، و`test_p3_runtime.py` 510/32.

## 5. الأصناف/الاستراتيجيات الصغيرة مقابل الدوال النقية، والتقسيم المقترح

**القرار المعتمد:** الشجرة الموحّدة وأهداف القسم السابع في وثيقة المعمارية هي مرجع الوجهة؛ وتسمح بدمج الوحدات الصغيرة المتماسكة عند التنفيذ وتشترط فحوص اتجاه الاستيراد والتوافق. **اقتراح فقط (غير معتمد ولم يبدأ هنا):** التصنيف والتقسيم التالي توصية لمراجعة لاحقة، بمسؤولية واحدة لكل تغيير؛ وعقد الملكية والاعتماد معرَّف في [architecture.ar.md](architecture.ar.md).

- **مالكو الحالة/الأصناف:** `ManagedSession` (دورة حياة الجلسة والإيقاف المؤقت/الاستئناف وتسوية التحكم والتقدم/القياسات)، و`RunLock` و`_ControlLock` (ملكية القفل/السياق)، و`SessionError`/`AdmissionExpired`/`_ControlLockDeadline`/`StopTraining`/`PausedResume` (أنواع أخطاء/إشارات صغيرة)، و`VerifiedSelection` (صنف ثابت مثبَّت بالتجزئة يختار زوج (وزن، استئناف) واحدًا موثّقًا؛ 113 سطرًا، L552–L664)، و`RecordResult` (صنف سجل، 13 سطرًا)، و`ResumeError` (صنف استثناء، 7 أسطر)، و`SkipBatchSampler` و`LMForRewardModel` (محوّلات تدريب صغيرة)، و`WameedConfig`/`WameedModel`/`WameedForCausalLM` ومساعدات LoRA (كائنات النموذج). العقد المقترح للاستراتيجية: أساس `TrainingStrategy` مع `PretrainingStrategy` و`FullSFTStrategy`؛ ويملك `TrainingEngine` حلقة الدفعات ويملك `TrainingContext` حالة المحاولة؛ وتبقى المدرّبات المتقدمة مستقلة حتى يثبت توافق دورة عملها.
- **الحسابات النقية مقابل التأثيرات:** تُفصل الحسابات النقية — التحقق من المسار/معرّف التشغيل/معرّف الطلب، ومساعدات البصمات على القيم، ومساعدات الجدولة (`get_lr` و`expected_update_attempts` و`next_epoch_save_step` وقاعدة استحقاق التحقق المشتركة)، ومساعدات العينات/التخطي، والتحقق من مرجع/حمولة نقطة الحفظ، ومساعدات عدادات/عرض التقدم، وتطبيع وتداخل التحقق المستقل — عن مالِكي الحالة وعن التأثيرات: قراءة/كتابة الملفات ومساعدات JSON والملفات الذرية، وبصمات الملفات، وملكية الأقفال، والتحكم في العمليات، وتغيير التقاط/استعادة حالة العشوائية، واستعادة/تغيير حالة المحسّن. هذه التأثيرات ليست دوالًا نقية. وفصل المساعدات النقية يتيح للمدرّبين مشاركة تنفيذ واحد دون مشاركة حالة جلسة قابلة للتغيير.
- **المراحل المقترحة (تُراجَع كل واحدة منفصلة):**
  1. توحيد بدائيات التخزين والدوال النقية (`atomic.py` و`locks.py` و`integrity.py` والتجزئة النقية والتحقق من المسار/المعرّف) مع إعادة التصدير القديمة؛ إبقاء ملفات الأقفال ودلالات إعادة المحاولة على ويندوز دون تغيير؛ وفصل الحسابات النقية عن تأثيرات الملفات والعمليات والعشوائية والمحسّن.
  2. استخراج حلقة التدريب المشتركة إلى `wameed/training/engine.py` وحالة المحاولة إلى `context.py` والاستراتيجيتين؛ عدم حذف أي مدخل توافق؛ حفظ مفاتيح النموذج وصيغ نقاط الحفظ وإعدادات CLI وتكافؤ الاستئناف.
  3. تقسيم حالة نقاط الحفظ إلى `wameed/runtime/checkpoints/*` مع إبقاء أسماء التمرير وخطاطيف الاختبار في `trainer_utils`؛ حفظ الاختيار الموثّق للجيل وذرّية الزوج وسجلات الاكتمال.
  4. تقسيم الجلسات/التحكم/العامل/التقدم/القياسات وتنسيق CLI إلى `wameed/runtime/sessions/*` والإعداد؛ إبقاء مخططات الطلب/الإقرار وحجز إعادة التشغيل وعقود المهلة/الخروج واستيرادات التوافق.
  5. فصل النموذج/المجزّئ/التنسيق/البيانات إلى `wameed/model/` و`wameed/tokenization/` و`wameed/data/`؛ إبقاء واجهات `model/` و`dataset/` وملفات المجزّئ حتى تُحل هوية المجزّئ التاريخية.
  6. نقل تنفيذ التقييم/الخدمة/التصدير/التحميل خلف مداخل رفيعة في `scripts/` و`eval_llm.py`؛ حفظ اختبارات CLI/المستهلك/API والاستدعاء عبر المجلدات في ويندوز.
  7. نقل الاختبارات حسب السلوك إلى `tests/` وإضافة حرّاس المعمارية/الاستيراد/التوافق؛ ثم معالجة تقسيم التوثيق المعتمد في P5.10 بعد P5.9. ويبقى التنظيف/الاحتفاظ موافقةً منفصلة لاحقة.

## 6. خط الأساس السلوكي للمجموعات العشر وكيف يُفحص السلوك الحرج بعد النقل

الأعمدة التاريخية موسومة بالتزامها: `قبل P4-R1` هو `a936b305d9696ed167c4f1f914fcdb9e051db4cb` (222 حالة)، و`بعد P4-R1` هو `7f62b85306bd200a184e523c83d62bc801a2fdab` (240)، و`بعد P4-R2` هو `ce38052830bd17aa9f4471a28972dbf4ff0e3121` (253)، والتزام توثيق P5.0 `d4cb6dcc1908d1474b34919d57daff677d4e612c` دون تغيير عند 253. ونجحت تشغيلات P4-R2 المركزة على التزام التصحيح: control 21 وsessions 21؛ ونجحت مجموعات P4 الست كلها (control 21 وprogress 5 وrecovery 8 وresume 7 وsessions 21 وvalidation 14). وتُسجَّل إضافات P5.1 اللاحقة منفصلة أدناه ولا تغيّر هذه الأعمدة التاريخية.

| المجموعة | قبل P4-R1 (`a936b305`) | بعد P4-R1 (`7f62b853`) | بعد P4-R2 (`ce380528`) | مسارات الاختبار المعتمدة | السلوك الحرج المفحوص |
|---|---|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | 52 | `tests/integration/test_sft_base.py`، `tests/regression/test_resume_integrity.py` | اعتماد أساس SFT ورفض/سلامة الاستئناف ومفاتيح نقاط الحفظ ونشر الزوج. |
| `dataset/test_sft_corpus.py` | 11 | 11 | 11 | `tests/regression/test_sft_corpus.py` | مصدر المتن والتقسيمات المحجوزة وتقنيع المساعد وحرّاس البيانات. |
| `trainer/test_p3_runtime.py` | 32 | 32 | 32 | `tests/unit/test_runtime_resolution.py`، `tests/integration/test_clients.py` | الحلّ وتكافؤ المجزّئ/التنسيق/التوقف ومداخل المستهلكين وواجهات API دون منفذ. |
| `trainer/test_review_corrections.py` | 82 | 82 | 82 | `tests/regression/test_ownership.py`، `tests/regression/test_generation_selection.py`، `tests/regression/test_resume_integrity.py`، `tests/regression/test_tokenizer_identity.py`، `tests/regression/test_prompt_parity.py`، `tests/regression/test_runtime_entrypoints.py`، `tests/regression/test_destination_binding.py`، `tests/regression/test_publication.py`، `tests/regression/test_warm_start.py` | الملكية/الأقفال واختيار الجيل والاستئناف/العشوائية/المحسّن وهوية المجزّئ وتكافؤ التنسيق ومداخل CLI والوجهات والنشر والبدء الدافئ. |
| `trainer/test_p4_recovery.py` | 8 | 8 | 8 | `tests/unit/test_schedules.py`، `tests/integration/test_recovery.py` | تماسك المرجع وجدولة الحفظ ورفض المرجع المشوّه. |
| `trainer/test_p4_sessions.py` | 7 | 10 | 21 | `tests/integration/test_managed_sessions.py` | CLI/التحكم/الاسترجاع وهوية عملية الاستئناف وتنافس الأقفال/مهلة القبول وأولوية الإيقاف. |
| `trainer/test_p4_progress.py` | 5 | 5 | 5 | `tests/unit/test_progress.py` | العدادات والعرض والمعلومات القديمة والطباعة الآمنة. |
| `trainer/test_p4_control.py` | 8 | 19 | 21 | `tests/unit/test_session_control.py` | انتقالات التحكم وأولوية القناة وأقفال الكاتب/البدء وحجز إعادة التشغيل وحدود المهلة. |
| `trainer/test_p4_resume.py` | 7 | 7 | 7 | `tests/integration/test_resume_parity.py` | تكافؤ الاستئناف والعدادات وهوية الخطة ورفض تعدد الرتب. |
| `trainer/test_p4_validation.py` | 10 | 14 | 14 | `tests/unit/test_validation_loss.py`، `tests/integration/test_validation.py` | جدولة/تكافؤ التحقق ورفض/تداخل البيانات وCE السببية وإعادة محاولة الاستبدال الذري على ويندوز. |
| **المجموع** | **222** | **240** | **253** | | |

**إضافات P5.1 اللاحقة (منفصلة عن الأعمدة التاريخية):** أضاف البند 1 (`1ac2fbf`) 5 حالات إلى `trainer/test_p4_sessions.py` (21 ← 26)، وأضاف البند 2 (`32e4ca9`) حالتين إلى `trainer/test_p4_control.py` (21 ← 23)؛ فيصبح مجموع المجموعات العشر 260. وتُتحقَّق هذه الإضافات في البوابة النهائية لـ P5.1 ولا تُنسب بأثر رجعي إلى الالتزامات التاريخية.

**إضافات P5.2 اللاحقة (منفصلة عن الأعمدة التاريخية):** أضافت الالتزامات الخمسة بين `3ace9824` و`12d4312` 5 حالات إلى المجموعات السلوكية العشر (resume 7 ← 8 وcontrol 23 ← 26 وsessions 26 ← 27) و34 حالة عبر المجموعات الـ14 المذكورة كلها (مجموع المجموعات العشر 260 ← 265؛ واستيرادات المعمارية 11 ← 16؛ ومجموعتا تكامل جديدتان: تكافؤ الاستئناف 7 وأساس SFT 17). التفاصيل وملاحظات المطابقة وجدول أعداد المجموعات الـ14 الكامل في القسم 10؛ والأعمدة التاريخية أعلاه دون تغيير.

**قواعد التحقق بعد كل نقل لاحق:** شغّل كل مجموعة منفصلة من جذر المستودع باستخدام `venv\Scripts\python.exe -B` مع تفريغ متغيّرات الجلسات المُدارة الموروثة (`WAMEED_MANAGED_*` و`WAMEED_RUN_ID` و`WAMEED_ATTEMPT_ID` و`WAMEED_RUNS_ROOT` و`WAMEED_SESSION_STAGE` و`WORLD_SIZE` و`RANK` و`LOCAL_RANK`) ومتغيّرات الصندوق الرملي للاختبار؛ واشترط الخروج 0 ودون تخطٍّ أو إضعاف للفحوص وأعداد حالات مطابقة أو متزايدة بشكل قابل للتتبّع. أعد تشغيل اختبارات التزامن/المهلة الجديدة ثلاث مرات متتالية على ويندوز باعتبار تشغيل المجموعة الكاملة أول مرة، وسجّل كل نتيجة. وأبقِ كل مرتكز حرج: مفاتيح state-dict وهوية المجزّئ (test_review_corrections Item2/3/4/8/9/10/11 وtest_p3_runtime وtest_p4_recovery)؛ الاختيار الموثّق للجيل وسلامة زوج نقاط الحفظ (p1 وreview Item1/3/8/9/10/11 وp4 recovery/resume)؛ مخططات التحكم وملفات الأقفال وحجز إعادة التشغيل وأولوية الإيقاف وعقود الخروج 13/14 (p4 control/sessions)؛ جدولة التحقق المشتركة وحدود التحقق المستقل (p4 recovery/validation)؛ إعادة محاولة الاستبدال على ويندوز والاستدعاء القديم عبر مجلدات العمل (p4 validation/sessions/control)؛ مداخل CLI وحرّاس متن البيانات (p3 وreview Item5/6 وp4 sessions وsft corpus). واحفظ نقاط التعديل المرئية للاختبارات المذكورة في القسم 4 حتى تُحدَّث الاختبارات في التغيير نفسه.

## 7. قرارات المالك غير المحسومة والمخاطر المفتوحة والاصطلاحات

- **تقسيم توثيق P5.10 معتمد بعد P5.9:** تبقى صفحات البداية في الجذر طويلة حتى اكتمال P5.9؛ وP5.10 معتمدة لتأتي بعد P5.9 مع زوج `README` المختصر والفهارس والأدلة الموضوعية تحت `docs/` محجوزة ولا تُنشأ الآن. أضاف P5.0 زوج دليل النقل باللغتين فقط ويضيف P5.1 زوج المعمارية باللغتين. الإنجليزية تستخدم `.md`؛ والعربية فصحى عامة بلاحقة `.ar.md`؛ وكل صفحة تبدّل اللغة في أعلاها وتتبع روابطها الداخلية لغة الصفحة. تُحفظ `LICENSE` و`NOTICE.md` والنسب ومراجع التقارير التاريخية وتواريخها.
- **بيانات التحقق في P6:** `data/validation/` وزوج README فيه محجوزان لـ P6؛ ولا تُختلق بيانات تحقق ولا تُنقل الآن. ويبقى `data/evaluation/eval_understanding.jsonl` محجوزًا ولا يُستخدم للتدريب أو الضبط.
- **هوية المجزّئ:** يشترك `dataset/wameed_tokenizer.json` و`model/tokenizer.json` في بصمة blob واحدة (`c03c4b56fdbf6b22ebebabb974a729af653ff4d29b918cd08c4318bb92df3fe3`) عند خط الأساس؛ وهذا لا يثبت أي مجزّئ استخدمته جلسة تاريخية. تحقّق من الهوية التاريخية قبل دمج أو إزالة أي مسار؛ ولا تستنتجها.
- **فشل الاستئناف التاريخي على ويندوز:** لم يُثبَّت سببه الجذري نهائيًا من الأدلة المتاحة. تغطي الاختبارات الحالية إعادة المحاولة عند تعارض المشاركة المؤقت وملكية الأقفال والاستئناف عبر العمليات والتنظيف، لكن نجاحها لا يثبت سبب الحادثة الأصلية؛ ولا تثبته كذلك إصلاحات P5.1 لتسوية إعادة التشغيل الصريحة ومهلة القبول. فتعامل معه كمخاطرة مفتوحة أثناء النقل.
- **المواد المحلية والتنظيف:** تُغطّى `runs/` و`out/` و`checkpoints/` و`venv/` بقواعد التجاهل المتتبّعة؛ و`.local/` مقصود به أن يكون خاصًا لكنه غائب عن قواعد التجاهل المتتبّعة عند `d4cb6dcc1908d1474b34919d57daff677d4e612c`: `git check-ignore --no-index -v .local` يخرج بالرمز 1 دون مخرجات، والمجلد نفسه غير موجود. لا تنشئ P5.1 مجلد `.local/` ولا تغيّر `.gitignore`؛ ويبقى خارج Git يدويًا حتى قرار سياسة منفصل. لم تُنقل أي من هذه المواد المحلية ولم تُنظّف ولم تُلتزم. لا توجد موافقة حذف أو احتفاظ؛ ويجب مراجعة مسارات الجلسات التاريخية وأي أرشيف/نسخة احتياطية خارجية قبل الأرشفة أو الإزالة. الأعداد والأحجام المحلية الدقيقة في تقرير التسليم للمشغّل لا في Git العام.
- **مرونة التنفيذ:** تحدّد الشجرة المعتمدة الوجهات واتجاه الاستيراد وتسمح بدمج الوحدات الصغيرة المتماسكة وإضافة ملفات `__init__.py` للحزم عند الحاجة الفعلية؛ أما واجهات الوحدات الداخلية وترتيب الاستخراج وأشكال الواجهات الداخلية فتفاصيل تنفيذ معلّقة لمراجعة كل تغيير، ولا يحسمها هذا الجرد، ولا تجيز الشجرة أصنافًا مؤقتة تخمينية. يجب ربط أي ملف جديد أو غير متتبّع قبل نقله؛ وغيابه من قائمة الـ76 لا يبرّر حذفه.

## 8. سجل تحقق P5.0

فُحص هذا التغيير التوثيقي فقط برمجيًا قبل الالتزام: تسرد خريطتا اللغتين مسارات المصدر الـ76 نفسها ومجموعات الأهداف المعتمدة نفسها (مطابقة للقسم السابع في وثيقة المعمارية، بما فيه هدف المجلد `docs/`)؛ وكل رابط Markdown يحلّ محليًا؛ ولا مسارات جهاز أو أسماء ملفات خاصة أو سجلات خام أو بيانات اعتماد أو بيانات محلية أو مخرجات مولّدة مجهّزة؛ ولا يُضاف إلا `docs/migration.md` و`docs/migration.ar.md` مع سلامة المسافات ودون بصمة التزام ذاتية. لا نقل لأي ملف مصدر ولا عمل P5.1؛ وتشغّل البوابة النهائية المجموعات العشر كلها وإعادات اختبارات التزامن/المهلة بعد هذا الالتزام.

## 9. سجل تصحيحات توثيق P5.1

يضيف تغيير توثيق P5.1 هذا `docs/architecture.md` و`docs/architecture.ar.md` ويصحّح دليلَي النقل في التزام واحد. ويعيد تأكيد حدود المراحل المعتمدة — P5.10 بعد P5.9، وبيانات التحقق في P6، ودليل المجزّئ التاريخي، وقرارات الاحتفاظ، وسبب فشل الاستئناف التاريخي على ويندوز غير المُثبَت تبقى منفصلة — ويصحّح خط زمن القسم 6 إلى لقطات الالتزامات المقيسة (222 قبل P4-R1 عند `a936b305`، و240 بعد P4-R1 عند `7f62b853`، و253 بعد P4-R2 عند `ce380528`، ودون تغيير عند P5.0 `d4cb6dc`) مع تسجيل إضافات P5.1 اللاحقة منفصلة، ويصحّح طريقة القياس في القسم 4 إلى UTF-8 `splitlines()` (2,718 / 601 / 459 سطرًا) مع مطابقة فاصل السطر الأخير، ويصنّف `VerifiedSelection` كصنف ويفصل الحسابات النقية عن التأثيرات في القسم 5، ويسجّل نتيجة تجاوز قواعد التجاهل لـ `.local/` في القسم 7. وفُحصت ملفات التوثيق الأربعة كزوج إنجليزي/عربي متكافئ: تطابق بنية الأقسام والجداول، وحلّ الروابط المحلية ومبدّلات اللغة، وتكافؤ تغطية مسارات المصدر، وحفظ المرتكزات التاريخية، ودون مسارات خاصة بجهاز أو ملفات أدلة خاصة أو سجلات خام أو نسخة من التصميم الخارجي، مع سلامة المسافات ودون بصمة التزام ذاتية. ولم يُنقل أي ملف مصدر أو اختبار أو حزمة ولم يُضف أو يُغيَّر في هذا البند.

## 10. سجل تنفيذ P5.2 والتحقق منه

**اللقطة:** يبدأ P5.2 عند `3ace9824e0764994e4539e1280182c1811836cca`؛ والتزامات تنفيذه الخمسة هي `56adf06` (البند 1) و`0359767` (البند 2) و`d96ac97` (البند 3) و`9c2a83d` (البند 4) و`12d4312` (البند 5). غيّرت P5.2 عدد الملفات المتتبّعة من 82 إلى 92 (10 إضافات و8 تعديلات و0 حذف و0 إعادة تسمية)؛ ولم يُنقل أي مسار قديم ولم يُعد تسميته ولم يُحذف، ولم تُزل أي اعتراضية تشغيل ولم تُغيَّر بصمت، وتبقى لقطة جرد P5.0 وصفوف القسم 3 الـ76 كلها دون تغيير. وتبقى القياسات التاريخية في الأقسام 4 و6 و7 لقطات تاريخية أيضًا.

### المسارات الجديدة الفعلية والأدوار والمستدعون النشطون — 10 إضافات متتبّعة

| المسار | الدور المنفَّذ في P5.2 | المستدعي/المستدعون النشطون |
|---|---|---|
| `wameed/__init__.py` | مهيّئ حزمة خفيف، نص توثيقي فقط (5 أسطر). | يُستورد ضمنيًا عبر استيرادات `wameed.training.*` من المدرّبين والاختبارات. |
| `wameed/training/__init__.py` | مهيّئ حزمة التدريب الخفيف، نص توثيقي فقط (4 أسطر). | الحزمة الأم لـ `wameed.training.context` واستراتيجيات المرحلة. |
| `wameed/training/context.py` | `TrainingContext` حالة محاولة محلية بـ `__slots__` ومراجع صريحة وموضعَي البدء/الالتزام وتوقعات النشر وعلامة محاولة المحسّن و`initialize` و`note_optimizer_attempt` و`publication_kwargs` و`record_commit` و`should_publish` (133 سطرًا). | `trainer/train_pretrain.py` و`trainer/train_full_sft.py` و`tests/integration/test_resume_parity.py` و`trainer/test_p4_recovery.py`. |
| `wameed/training/strategies/__init__.py` | نص توثيقي للحزمة فقط (سطر واحد). | الحزمة الأم لاستيرادات الاستراتيجيات. |
| `wameed/training/strategies/base.py` | عقد `TrainingStrategy` مع `prepare_datasets` و`build_run_metadata` المشتركتين (73 سطرًا). | تُشتق منه الاستراتيجيتان الملموستتان؛ ويُستورد مباشرة في `tests/integration/test_sft_base.py` وضمنيًا عبر المدرّبين. |
| `wameed/training/strategies/pretrain.py` | `PretrainingStrategy` بلا حالة (36 سطرًا): رفض الجمع بين الاستئناف والبدء الدافئ، و`init_from='none'` في الاستئناف المُدار، وتفويض خدمة `init_model`. | `trainer/train_pretrain.py` ينشئ `STRATEGY = PretrainingStrategy()` ويستدعي طرقه الخمس؛ و`tests/integration/test_sft_base.py`. |
| `wameed/training/strategies/full_sft.py` | `FullSFTStrategy` بلا حالة (138 سطرًا): حرّاس بدء الأساس/البيانات وحرّاس تسمية المخرجات واختيار الأساس/دليل القديم/الفحص المتقاطع المجمّد وتحميل النموذج/هوية المجزّئ وحقول بيانات SFT الوصفية. | `trainer/train_full_sft.py` ينشئ `STRATEGY = FullSFTStrategy()` ويستدعي طرقها؛ و`tests/integration/test_sft_base.py`. |
| `tests/fixtures/synthetic_runs.py` | تجهيزة التقاء عامل محدودة للاختبارات فقط لمزامنة الإيقاف المؤقت/الاسترداد (284 سطرًا)؛ ولا يستوردها مدرّبو الإنتاج أبدًا. | `trainer/test_p4_resume.py` والتقاء العامل الخاص بالاختبار فقط. |
| `tests/integration/test_resume_parity.py` | 7 حالات توافق للسياق/الحلقة: حالة السياق الصريحة والاستدعاءات المستقلة داخل العملية وإعادة محاولة الحفظ الفاشل وتقدّم الالتزام وتخطي scaler وتوقيع `train_epoch` القديم والاستئناف النهائي (475 سطرًا). | تُشغَّل مباشرة كمجموعة؛ وتستورد المدرّبين و`TrainingContext`. |
| `tests/integration/test_sft_base.py` | 17 حالة عقد استراتيجية ورفض مدخل (12 حالة وحدة للعقد و5 حالات مدخل/ربط حقيقية؛ 660 سطرًا). | تُشغَّل مباشرة كمجموعة؛ وتستورد الاستراتيجيتين الملموستين وتطلق مدخلي المدرّبين في عمليات فرعية معزولة. |

### المسارات المتتبّعة المعدّلة — 8

| المسار | تغيير P5.2 | التوافق المُبقى |
|---|---|---|
| `trainer/session_manager.py` | البند 2 يسدّ فجوة مهلة نشر الطلب/الحجز: مهلة اختيارية في `atomic_replace` و`_PublicationDeadline` و`_atomic_write_json_before_deadline` وإعادة فحص المهلة قبل محاولات الاستبدال والتسوية بعد الانتهاء وإكمال الإقرار بعد نشر الطلب. | وحدة توافق بمكتبة بايثون القياسية فقط؛ مخططات الطلب/الإقرار الحالية وملفات الأقفال وحمولات الخروج 13/14 وأولوية الإيقاف تبقى. |
| `trainer/train_pretrain.py` | البندان 4–5 يربطان `TrainingContext` و`STRATEGY`/`_STAGE` و`SimpleNamespace` للخدمات؛ ويُفوَّض البدء وتحميل النموذج وتجهيز البيانات/التحقق وبيانات التشغيل الوصفية إلى `PretrainingStrategy`. | خيارات/إعدادات CLI ورموز الخروج وترتيب استيراد ويندوز والمتغيّرات العالمية للوحدة وتوقيع `train_epoch` القديم وحلقة دفعات `train_epoch` تبقى. |
| `trainer/train_full_sft.py` | البندان 4–5 يربطان `TrainingContext` و`STRATEGY`/`_STAGE` والخدمات؛ وتُفوَّض حرّاس الأساس/البيانات وحرّاس تسمية المخرجات ومنطق اختيار الأساس/القديم/المجمّد وتحميل النموذج/هوية المجزّئ وتجهيز البيانات/التحقق والبيانات الوصفية إلى `FullSFTStrategy`. | خيارات/ترتيب استيراد/خطاطيف CLI تبقى؛ وتبقى `check_base_weight` و`check_training_data` في المدرّب لاختبار المتن المعزول؛ وتبقى حلقة `train_epoch` في SFT. |
| `trainer/test_p4_control.py` | البند 2 يضيف 3 حالات نشر/تسوية محدودة بالمهلة (23 ← 26). | كل الحالات ونقاط التعديل السابقة تبقى. |
| `trainer/test_p4_sessions.py` | البند 2 يضيف حالة واحدة لانتهاء الإيقاف المؤقت/الاستئناف بعد تحضير الملف المؤقت (26 ← 27). | كل حالات التزامن/المهلة السابقة تبقى. |
| `trainer/test_p4_resume.py` | البند 1 يجعل حجز الإيقاف/الاسترداد حتميًا عند نقاط تشغيل/محاولة/حقبة/دفعة محدّدة النطاق ويضيف حالة إيقاف مؤقت متأخر عند حدّ آمن (7 ← 8). | كل حالات الاستئناف السابقة وتنظيف الأبناء وفحوص CLI تبقى. |
| `trainer/test_p4_recovery.py` | البند 4 ينشئ `TrainingContext` في `SaveScheduleTests` ويمرّر `ctx=ctx` إلى `train_epoch`. | كل الحالات الـ8 وخطاطيف المدرّب عبر runpy تبقى. |
| `tests/architecture/test_imports.py` | البند 3 يقوّي الماسح (11 ← 16 حالة): رفض المسح الفارغ والاستيرادات القديمة/البديلة المتداخلة واستيرادات الطرف الثالث في المكوّنات والمهيّئات ذات المكتبة القياسية فقط وعزل نقاط الحفظ/التحميل في التشغيل والاستيرادات الديناميكية كقيود. | فحوص الحدود/الدورات الحالية تبقى؛ ومسح الشجرة الحالية نظيف. |

### ملاحظات المطابقة والوجهات المؤجّلة

- يحتل `tests/integration/test_resume_parity.py` الجديد (7 حالات توافق للسياق/الحلقة) الآن مسار الوجهة المخطط المذكور لـ `trainer/test_p4_resume.py` (لا يزال 8 حالات في مكانه). ويجب أن يدمج النقل المستقبلي لـ `trainer/test_p4_resume.py` أو يُبقي كل الحالات القديمة ويحفظ مشغّل CLI عبر subprocess وتنظيف عمليات ويندوز، وألا يكتب فوق ملف P5.2 الجديد.
- يحتل `tests/integration/test_sft_base.py` الجديد (17 حالة استراتيجية/مدخل) الآن واحدًا من مساري الوجهة المخططين المذكورين لـ `trainer/test_p1_protections.py` (لا يزال 52 حالة مُجمّعة في مكانه). ويجب أن يدمج النقل المستقبلي أو يُبقي كل الحالات القديمة، ويحفظ خطاطيف المدرّب عبر runpy/subprocess ومتغيّرات بيئة الصندوق الرملي، ويُبقي `tests/regression/test_resume_integrity.py` وجهة أخرى؛ وألا يكتب فوق ملف P5.2 الجديد.
- أنشأت P5.2 الوجهات المخططة `wameed/training/context.py` و`wameed/training/strategies/pretrain.py` و`wameed/training/strategies/full_sft.py`، وأضافت أيضًا مهيّئات الحزم و`wameed/training/strategies/base.py`. وتبقى الوجهات المخططة `wameed/training/engine.py` و`wameed/training/optimization.py` و`wameed/training/schedules.py` و`wameed/config/training.py` وبقية وحدات مكوّنات `wameed/*` ونقل `tests/**` ونقل البيانات/الأصول واستخراج السكربتات/التقييم/الخدمة/التصدير مؤجّلة إلى مراحلها المعتمدة المنفصلة.
- أُضيف بالضبط 10 ملفات متتبّعة وعُدّل 8؛ ولم يُحذف أي صف من خريطة الـ76 صفًا ولم تُغيَّر وجهته. ويبقى فهرس الشجرة المعتمدة 292 مدخلًا (بما فيه المجلدات والأمثلة والمسارات المشروطة) وليس حصة ملفات في Git.

### المسؤوليات المنقولة والتوافق المُبقى وتمييز Transformers

- المنقول أو المنفَّذ في P5.2: حالة `TrainingContext` المحلية للمحاولة وتوقعات النشر؛ وعقد `TrainingStrategy` مع تجهيز البيانات/التحقق المشترك والبيانات الوصفية؛ وتفويض بدء/نموذج `PretrainingStrategy` ورفض الجمع بين الاستئناف والبدء الدافئ؛ وحرّاس الأساس/البيانات/تسمية المخرجات في `FullSFTStrategy` واختيار الأساس الموثّق ودليل القديم والفحص المتقاطع المجمّد وتحميل النموذج/هوية المجزّئ وبيانات SFT الوصفية. واكتسب `trainer/session_manager.py` مسار نشر محدودًا بالمهلة (مهلة اختيارية في `atomic_replace` و`_PublicationDeadline` و`_atomic_write_json_before_deadline` والتسوية بعد الانتهاء وإكمال الإقرار بعد النشر الناجح).
- المُبقى خارجًا أو عند الحدود: يبقى مدخلا المدرّبين القديمان وCLI نشطين دون تغيير في الخيارات أو الإعدادات الافتراضية أو رموز الخروج أو ترتيب استيراد ويندوز أو المتغيّرات العالمية للوحدة أو نقاط تعديل الاختبارات؛ ويبقى توقيع `train_epoch` القديم وأجسام الحلقة المكرّرة؛ وتبقى `check_base_weight`/`check_training_data` محليتين في `trainer/train_full_sft.py`؛ وتبقى `trainer/session_manager.py` وحدة التوافق ذات المكتبة القياسية فقط؛ ولم تُنقل `trainer/trainer_utils.py` ولا `trainer/validation.py` ولا `model/` ولا `dataset/` ولا `scripts/` ولم تتغيّر. ويُؤجَّل توزيع التخزين/نقاط الحفظ/الجلسة والمدرّبات المساعدة وفصل النموذج/المجزّئ/البيانات واستخراج التقييم/الخدمة/التصدير ونقل الاختبارات وتقسيم توثيق P5.10 والاحتفاظ/التنظيف.
- **استيرادات Transformers القديمة مقابل قواعد اعتماد الوجهة:** صف `model` في القسم 2 من المعمارية هو قاعدة الوجهة لحزمة `wameed/model/*` المخططة (بلا استيرادات مشروع؛ المكتبة القياسية وtorch فقط). ولا يزال `model/model_wameed.py` القديم يستورد `transformers` (`ACT2FN` و`PreTrainedModel` و`GenerationMixin` و`PretrainedConfig` و`MoeCausalLMOutputWithPast`) و`torch`؛ ويستخدم `model/model_lora.py` مكتبة `torch`؛ ويحتفظ `requirements.txt` بـ `transformers==4.57.6` و`datasets==3.6.0` واعتراضية torch لتشغيل المشروع. لم تنقل P5.2 النموذج ولم تزل أو تغيّر بصمت أي اعتراضية تشغيل؛ وقبل أي استخراج مستقبلي إلى `wameed/model/*`، يجب أن تغطي قاعدة الوجهة أو قرار اعتماد/حزم معتمد منفصلًا استيرادات النموذج الفعلية. وفحوص المكتبة القياسية فقط في الماسح تغطي مهيّئات حزمة `wameed` و`config` و`storage` و`runtime.sessions`، لا `model/` القديم.
- حقائق الاعتماد والعزل: لا يستورد `wameed/training/context.py` شيئًا؛ وتستورد وحدات الاستراتيجية `os` من المكتبة القياسية و`wameed.training.strategies.base` فقط؛ ومهيّئات الحزم نصوص توثيقية فقط؛ ولا يستورد `wameed/` الوحدات `trainer` أو `model` أو `dataset` أو `scripts` أو `runtime.sessions`.

### قياسات UTF-8 splitlines() المعاد حسابها والتكرار المتبقي وتسليم P5.3

فُكَّ ترميز ملفات `.py` المتتبّعة UTF-8 وعُدَّت بـ `str.splitlines()` عند كل التزام؛ والجداول الكاملة لكل ملف في القسم 6 من المعمارية.

| المراجعة | ملفات بايثون | غير اختبار | اختبار | ملفات غير اختبار فوق 400 سطر | ملفات اختبار فوق 500 سطر |
|---|---|---|---|---|---|
| `d4cb6dc` (بدء P5.1) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (بدء P5.2) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (نهاية تنفيذ P5.2) | 63 | 48 | 15 | 13 | 10 |

تبقى العتبات إشارات مراجعة مسؤولية؛ ولم يُقسَّم أي ملف لاستيفاء حصة أسطر. التكرار المتبقي: لا تزال `train_epoch` بطول 145 سطرًا في كل مدرّب (`trainer/train_pretrain.py` L47–L191 و`trainer/train_full_sft.py` L47–L191) بجسمين متطابقين نصيًا بطول 8,338 حرفًا عند `12d4312` (135 سطرًا / 7,787 حرفًا عند `d4cb6dc`)؛ وتبقى `sha256_file` ومساعدات ويندوز الذرّية/fsync ومنطق الأقفال مكرّرة. تسليم P5.3 (لم يبدأ): تنفيذ `TrainingEngine` (`wameed/training/engine.py`) بوصفه مالك حلقة الدفعات المشتركة الواحدة والترتيب عند الحدّ الآمن؛ واستبدال أجسام الحلقة المكرّرة بنداءات توافق مع حفظ المدخلين القديمين والتوقيعات القديمة والمتغيّرات العالمية وسلوك CLI وخطاطيف الاختبار؛ وتوسيع `TrainingContext` لبقية متعاوني المحاولة دون كتابة ملفات/عمليات أو حالة عالمية أو تحوير صامت للعشوائية/المحسّن؛ وإبقاء سياسة المرحلة في الاستراتيجيتين وحفظ ترتيب البيانات والإزاحة/الحشو السببي وأهداف المساعد فقط واختيار/جدولة التحقق ومفاتيح/صيغ نقاط الحفظ وتكافؤ الاستئناف؛ وترك المجالات المؤجّلة لمراحلها المعتمدة المنفصلة ومصالحة مسارات الاختبار المخططة دون الكتابة فوق ملفات التكامل الجديدة في P5.2.

### أعداد الاختبارات عند نهاية P5.1 ونهاية P5.2

| المجموعة | عند `3ace9824` (نهاية P5.1) | عند `12d4312` (نهاية P5.2) | تغيير P5.2 |
|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | دون تغيير |
| `dataset/test_sft_corpus.py` | 11 | 11 | دون تغيير |
| `trainer/test_p3_runtime.py` | 32 | 32 | دون تغيير |
| `trainer/test_review_corrections.py` | 82 | 82 | دون تغيير |
| `trainer/test_p4_recovery.py` | 8 | 8 | دون تغيير |
| `trainer/test_p4_sessions.py` | 26 | 27 | +1 (البند 2) |
| `trainer/test_p4_progress.py` | 5 | 5 | دون تغيير |
| `trainer/test_p4_control.py` | 23 | 26 | +3 (البند 2) |
| `trainer/test_p4_resume.py` | 7 | 8 | +1 (البند 1) |
| `trainer/test_p4_validation.py` | 14 | 14 | دون تغيير |
| **مجموع المجموعات السلوكية العشر** | **260** | **265** | **+5** |
| `tests/architecture/test_imports.py` | 11 | 16 | +5 (البند 3) |
| `tests/architecture/test_compatibility.py` | 8 | 8 | دون تغيير |
| `tests/integration/test_resume_parity.py` | — | 7 | مجموعة جديدة (البند 4) |
| `tests/integration/test_sft_base.py` | — | 17 | مجموعة جديدة (البند 5) |
| **مجموع المجموعات الـ14 المذكورة** | **279** | **313** | **+34** |

تبقى أعمدة القسم 6 التاريخية دون تغيير ولا تُنسب إضافات P5.2 هذه بأثر رجعي إلى الالتزامات السابقة.

### التحقق من التوثيق

فُحصت ملفات التوثيق الأربعة كلها — `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` — معًا قبل هذا الالتزام لتطابق بنية الأقسام والجداول وتطابق المسارات والأعداد والأوامر والمرتكزات في اللغتين؛ وحلّ الروابط المحلية ومبدّلات اللغة؛ وحفظ لقطتي P5.0/P5.1 وخريطة الـ76 صفًا؛ وخلوّها من مسارات خاصة بجهاز أو ملفات أدلة خاصة أو سجلات خام أو نسخ من التصميم الخارجي؛ وسلامة المسافات؛ ودون بصمة التزام ذاتية. ولم يتغيّر أي ملف مصدر أو اختبار أو حزمة في بند التوثيق هذا. وتشغّل البوابة النهائية لـ P5.2 المجموعات الـ14 كلها منفصلة على رأس HEAD النهائي بعد التزام التوثيق هذا، وتعيد تشغيل مجموعة الاستئناف ثلاث مرات متتالية باعتبار تشغيل المجموعة الكاملة أول مرة، وتعيد تشغيل حالات التزامن/المهلة الجديدة ثلاث مرات؛ وتبقى النتائج في أدلة المشغّل لا في Git.

## 11. سجل تنفيذ P5.3 والتحقق منه

**اللقطة:** يبدأ P5.3 عند `0c1bbe8e3bbfb64985cedbc383de659f007ac79f` (بعد عمل E1 المعتمد منفصلًا؛ 114 ملفًا متتبّعًا عند نقطة البدء هذه). والتزامات تنفيذه الثلاثة هي `b838b7aae2dc674dd2df3ed58ff45dbd13cdb3fd` (البند 1) و`abe14118697ea6f3b65418f2f70eeda6a4fa88d6` (البند 2) و`479196ac2988572060b91fe95ecbbf83cd2f7fc0` (البند 3)؛ والبند 4 هو تغيير التوثيق هذا. تغيّر P5.3 عدد الملفات المتتبّعة من 114 إلى 116: إضافتان و8 تعديلات (4 ملفات تنفيذ/اختبار وهذه الملفات التوثيقية الأربعة) و0 حذف و0 إعادة تسمية. لم يُنقل أي مسار قديم ولم يُعد تسميته ولم يُحذف؛ وتبقى إضافات E1 وجرد P5.0 ذو الـ76 صفًا وتصحيحات P5.1 وسجل P5.2 في القسم 10 دون تغيير.

### المسارات الجديدة الفعلية والمستدعون النشطون — إضافتان متتبّعتان

| المسار | الدور المنفَّذ في P5.3 | المستدعي/المستدعون النشطون |
|---|---|---|
| `wameed/training/optimization.py` | `set_learning_rate` المشتركة (تطبّق معدّل التعلّم على كل مجموعة معاملات في المحسّن) و`accumulate_and_step` (مرور خلفي مُقاس؛ وعند الحدّ الآمن الواحد إلغاء القياس والقص وخطوة/تحديث scaler و`zero_grad(set_to_none=True)` وكشف هبوط المقياس وتسجيل `note_optimizer_attempt` واحدة؛ وتعيد الدفعة غير الحدّية `(False, None)`؛ ويستورد `torch` فقط؛ 38 سطرًا). | يستدعي `wameed/training/engine.py` العمليتين في كل دفعة؛ وتُمارَسان عبر المدرّبين القديمين و`tests/integration/test_resume_parity.py`. |
| `wameed/training/engine.py` | `TrainingEngine` بتبعيات صريحة وحلقة الدفعات المشتركة الواحدة: `run` (61 سطرًا، L51–L111، حلقة مكرّر واحدة) و`_handle_save` (49 سطرًا، L113–L161، عقدتا حلقات) و`_handle_validation` (14 سطرًا، L163–L176) و`_verify_boundary` (14 سطرًا، L178–L191) و`_dispatch_boundary` (9 أسطر، L193–L201)؛ 201 سطر؛ ويستورد `time` من المكتبة القياسية و`wameed.training.optimization` فقط. | أغلفة التوافق `train_epoch` في `trainer/train_pretrain.py` و`trainer/train_full_sft.py`؛ و`EngineForwardingTests` في `tests/integration/test_resume_parity.py`. |

### المسارات المتتبّعة المعدّلة — 8

| المسار | تغيير P5.3 | التوافق المُبقى |
|---|---|---|
| `trainer/train_pretrain.py` | البند 2 يوجّه تجميع/خطوة المحسّن عبر `optimization.py`؛ والبند 3 يستبدل جسم `train_epoch` البالغ 145 سطرًا بغلاف تمرير بطول 42 سطرًا (L48–L89) ينشئ `TrainingEngine` من اعتماديات المدرّب المرتبطة حاليًا ويستدعي `run` مرة واحدة (470 ← 368 سطرًا). | تبقى خيارات/إعدادات CLI ورموز الخروج وترتيب استيراد ويندوز والمتغيّرات العالمية للوحدة/نقاط تعديل الاختبارات وتوقيع `train_epoch` القديم والإرجاع الضمني `None` وخطاطيف runpy/monkeypatch والحلقة الخارجية للحقب والمحمّل/العيّنات ومعالجة العشوائية والنشر النهائي. |
| `trainer/train_full_sft.py` | الاستخراج نفسه وغلاف التمرير بطول 42 سطرًا (L48–L89؛ 554 ← 452 سطرًا)؛ وتبقى حرّاس SFT و`check_base_weight`/`check_training_data` المحليتان. | سطح المدخل/الخطاطيف المحفوظ نفسه، بما فيه حرّاس أساس/بيانات SFT وسلوك البيانات الوصفية. |
| `wameed/training/strategies/base.py` | تحديث نص توثيق الملكية: المداخل تملك الحلقة الخارجية للحقب و`TrainingEngine` المشترك يملك حلقة الدفعات (73 سطرًا، العدد دون تغيير). | عقد الاستراتيجية وسلوك تجهيز البيانات/البيانات الوصفية المشترك دون تغيير. |
| `tests/integration/test_resume_parity.py` | البند 1 يضيف 5 حالات توصيف/إعادة استخدام حفظ حتمية (4 `CharacterizationTests` وحالة `SaveReuseTests`؛ 7 ← 12 حالة، 475 ← 1,447 سطرًا)؛ والبند 3 يضيف 3 `EngineForwardingTests` (التمرير مرة واحدة بالاعتماديات الصحيحة ورفض التحقق الفعلي والأغلفة الرفيعة بلا حلقات دفعات؛ 12 ← 15 حالة، 1,647 سطرًا). | تبقى الحالات السبع السابقة كلها والمشغّلات المباشرة للاختبارات؛ وتعمل الاختبارات دون ملفات مؤقتة أو تاريخ Git. |
| `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` | يحدّث البند 4 ترويسات الحالة ويضيف سجلّي تنفيذ P5.3 (القسم 7 في المعمارية والقسم 11 هنا). | تبقى الأقسام التاريخية وخريطة الـ76 صفًا وإضافات E1 وسجلا P5.2 محفوظة؛ توثيق فقط دون تغيير شيفرة أو اختبارات. |

### ملاحظات المطابقة والوجهات المؤجّلة

- يحتل `wameed/training/engine.py` و`wameed/training/optimization.py` الآن وجهتين مخططتين كانتا مؤجّلتين في القسم 10. ويبقى مؤجّلًا إلى مراحله المعتمدة المنفصلة: `wameed/training/schedules.py` و`wameed/training/sampling.py` و`wameed/training/validation.py` و`wameed/config/training.py` وبقية وحدات مكوّنات `wameed/*` وتوزيع التخزين/نقاط الحفظ من `trainer/trainer_utils.py` وتوزيع الجلسة/التحكم وفصل CLI وفصل النموذج/المجزّئ/البيانات (بما فيه قرار اعتراضية Transformers) واستخراج مداخل التقييم/الخدمة/التصدير ونقل الاختبارات تحت `tests/**` وتقسيم توثيق P5.10 للصفحة الرئيسية والاحتفاظ/التنظيف.
- يبقى `tests/integration/test_resume_parity.py` في مسار الوجهة المخطط المذكور لـ `trainer/test_p4_resume.py` وله الآن 15 حالة (7 ← 15) و1,647 سطرًا. ويجب أن يدمج النقل المستقبلي لـ `trainer/test_p4_resume.py` أو يُبقي كل الحالات القديمة الـ8 ومشغّل CLI عبر subprocess وتنظيف عمليات ويندوز، وألا يكتب فوق ملف P5.2/P5.3. ويبقى `tests/integration/test_sft_base.py` دون تغيير عند 17 حالة ويحتل أحد مساري الوجهة المخططين لـ `trainer/test_p1_protections.py` (52 حالة مُجمّعة ما تزال في مكانها)؛ ولا يجوز الكتابة فوقه كذلك.
- أُضيف بالضبط ملفان متتبّعان وعُدّل 8؛ ولم يُحذف أي صف من خريطة الـ76 صفًا ولم تُغيَّر وجهته. ويبقى فهرس الشجرة المعتمدة 292 مدخلًا (بما فيه المجلدات والأمثلة والمسارات المشروطة) وليس حصة ملفات في Git.

### المسؤوليات المنقولة والتوافق المُبقى وسلوك الأغلفة

- المنقول أو المنفَّذ في P5.3: تطبيق معدّل التعلّم المشترك وعمليات تجميع التدرجات/خطوة المحسّن في `optimization.py`؛ و`TrainingEngine` في `engine.py` الذي يملك مكرّر دفعات حقيقيًا واحدًا وقرار الحدّ الآمن الواحد لكل دفعة وآليات التجميع/autocast/الخسارة المدمجة/المرور الخلفي/القص/scaler/المحسّن وقيم السجل/القياسات وتوزيع الحفظ قبل التحقق قبل التحكم ومعالجة الحدّ النهائي. وغلافا `train_epoch` رفيعان (42 سطرًا و1,684 حرفًا وصفر عقد حلقات لكل منهما) وينشئان محركًا واحدًا بالضبط ويستدعيان `run` مرة واحدة.
- المُبقى أو المملوك عند الحدود: يبقى مدخلا المدرّبين القديمان وواجهتا CLI نشطين دون تغيير في الخيارات أو الإعدادات الافتراضية أو رموز الخروج أو ترتيب استيراد ويندوز أو المتغيّرات العالمية للوحدة أو نقاط تعديل الاختبارات. وتبقى `TrainingContext` محلية للمحاولة؛ ويُنشئ حذف `ctx` سياقًا توافقيًا ويهيّئه، بينما يحتفظ السياق الصريح المهيّأ بجلسته وبيانات تحققه ومساره وبياناته الوصفية وموضعه وتوقعات نشره عبر الحقب. ويحلّ الغلافان اعتماديات المدرّب المرتبطة حاليًا عند الاستدعاء محافظين على أجهزة `get_lr` و`Logger` و`make_pair_payloads` و`commit_generation` وخطاطيف التحقق. وتُمرَّر التسميات المهيّأة دون تغيير؛ وتبقى إزاحة/حشو السببية وتقنيع المساعد فقط في SFT واعتماد الأساس ورفض البدء الدافئ والبيانات الوصفية للمرحلة سياسة الاستراتيجية/المدخل/البيانات. وتبقى خدمات الحفظ/التحقق/التحكم محقونة: تحفظ الحفظات المُدارة إعادة الاستخدام الموثّقة دون تقديم الحفظ المتوقع وفحوص الصندوق و`session_counters` ونشر الزوج وتحديث التوقعات بعد الالتزام واستعادة نمط النموذج و`fail_save`؛ وتبقى نداءات الحمولة غير المُدارة متوافقة مع البدائل التي لا تقبل كلمة `session_counters`؛ ويُستدعى التحقق بتأخير عند تمكينه واستحقاقه؛ وترفض `_verify_boundary` جيلًا ملتزمًا أو موضع مرجع أو موضع سياق غير مطابق بـ `ResumeError` رمز 10؛ وتحافظ `_dispatch_boundary` على دالة التحقق الأصلية وتتخطى `apply_save_requests` عند الحدّ النهائي وتُبقي الاستثناءات تنتشر. ولم تُضف إعادة تطبيق للبدء الدافئ ولا اعتماد مبكر ولا إعادة كتابة للنهاية، ولم يتغيّر أي مفتاح/صيغة نقطة حفظ ولا فرط معامل ولا ترتيب بيانات ولا رياضيات نموذج ولا داخلية جلسة/نقاط حفظ ولا مدرّب مساعد ولا خيار/افتراضي/رمز خروج لـ CLI ولا اعتراضية تشغيل.
- المستثنى والمؤجّل: لم تُنقل `trainer/trainer_utils.py` ولا `trainer/validation.py` ولا `trainer/session_manager.py` (بما فيه إصلاح مهلة إعادة المحاولة النهائية المستثنى منفصلًا) ولا `model/` ولا `dataset/` ولا `scripts/` ولم تتغيّر. ويبقى توزيع التخزين/نقاط الحفظ/الجلسة والمدرّبات المساعدة وفصل النموذج/المجزّئ/البيانات واستخراج التقييم/الخدمة/التصدير ونقل الاختبارات وتقسيم توثيق P5.10 والاحتفاظ/التنظيف مؤجّلًا. وتبقى تصاريح أساس SFT أحادية المالك في `trainer/train_full_sft.py` وتُقدَّم للاستراتيجية كخدمات.

### قياسات UTF-8 splitlines() المعاد حسابها والحلقة وأحجام الملفات قبل الاستخراج وبعده

فُكَّ ترميز ملفات `.py` المتتبّعة UTF-8 وعُدَّت بـ `str.splitlines()` عند كل التزام؛ والجداول الكاملة لكل ملف عند `479196a` في القسم 7 من المعمارية.

| المراجعة | ملفات بايثون | غير اختبار | اختبار | ملفات غير اختبار فوق 400 سطر | ملفات اختبار فوق 500 سطر |
|---|---|---|---|---|---|
| `d4cb6dc` (بدء P5.1) | 51 | 41 | 10 | 13 | 8 |
| `3ace9824` (بدء P5.2) | 53 | 41 | 12 | 13 | 9 |
| `12d4312` (نهاية تنفيذ P5.2) | 63 | 48 | 15 | 13 | 10 |
| `0c1bbe8` (بدء P5.3) | 85 | 60 | 25 | 21 | 15 |
| `479196a` (نهاية تنفيذ P5.3) | 87 | 62 | 25 | 20 | 16 |

بين `12d4312` و`0c1bbe8` أضاف عمل E1 المعتمد منفصلًا 22 ملفًا متتبّعًا (92 ← 114؛ 22 ملف بايثون، 63 ← 85؛ غير اختبار 48 ← 60، اختبار 15 ← 25؛ العتبتان 13/10 ← 21/15)؛ وتبقى تلك الإضافات ولا تُنسب إلى P5.3. وتضيف P5.3 ملفي بايثون إنتاجيين متتبّعين (85 ← 87؛ غير اختبار 60 ← 62، اختبار 25 دون تغيير). وينخفض عدد الملفات غير الاختبارية فوق 400 سطر 21 ← 20 لأن `trainer/train_pretrain.py` يهبط تحت 400 (470 ← 368) بينما يبقى `trainer/train_full_sft.py` فوقها (554 ← 452)؛ ويبقى `engine.py` (201) و`optimization.py` (38) تحت 400. ويرتفع عدد ملفات الاختبار فوق 500 سطر 15 ← 16 لأن `tests/integration/test_resume_parity.py` يعبر 500 (475 ← 1,647)؛ وتبقى العتبات إشارات مراجعة ولم يُقسَّم أي ملف لاستيفاء حصة أسطر.

| العنصر | عند `0c1bbe8` (قبل) | عند `479196a` (بعد) |
|---|---|---|
| `trainer/train_pretrain.py` | 470 سطرًا | 368 سطرًا |
| `train_epoch` في `trainer/train_pretrain.py` | 145 سطرًا، L47–L191؛ 8,338 حرفًا؛ 4 عقد حلقات AST | 42 سطرًا، L48–L89؛ 1,684 حرفًا؛ 0 عقد حلقات |
| `trainer/train_full_sft.py` | 554 سطرًا | 452 سطرًا |
| `train_epoch` في `trainer/train_full_sft.py` | 145 سطرًا، L47–L191؛ 8,338 حرفًا؛ 4 عقد حلقات AST | 42 سطرًا، L48–L89؛ 1,684 حرفًا؛ 0 عقد حلقات |
| `wameed/training/engine.py` | غائب | 201 سطر؛ `run` 61 سطرًا L51–L111 (حلقة واحدة)، `_handle_save` 49 سطرًا L113–L161 (حلقتان)، `_handle_validation` 14، `_verify_boundary` 14، `_dispatch_boundary` 9 |
| `wameed/training/optimization.py` | غائب | 38 سطرًا؛ `set_learning_rate` 5 أسطر L11–L15، `accumulate_and_step` 21 سطرًا L18–L38 |
| `wameed/training/strategies/base.py` | 73 سطرًا | 73 سطرًا (تحديث النص التوثيقي) |
| `wameed/training/context.py` | 133 سطرًا | 133 سطرًا |
| `wameed/training/strategies/pretrain.py` / `full_sft.py` | 36 / 138 سطرًا | 36 / 138 سطرًا |
| `tests/integration/test_resume_parity.py` | 475 سطرًا، 7 حالات | 1,647 سطرًا، 15 حالة (1,447 سطرًا، 12 حالة بعد البند 1) |
| `tests/integration/test_sft_base.py` | 660 سطرًا | 660 سطرًا |
| `tests/architecture/test_imports.py` | 1,643 سطرًا | 1,643 سطرًا |
| `tests/architecture/test_compatibility.py` | 390 سطرًا | 390 سطرًا |

التكرار المتبقي: أُزيلت حلقة دفعات `train_epoch` المكرّرة؛ والغلافان غلافا تمرير متطابقان نصيًا ولا تبقى حلقات دفعات (مفحوص بنيويًا). ولا تزال `sha256_file` ومساعدات استبدال ويندوز الذري/fsync ومنطق الأقفال بتعريفات منفصلة في `trainer/trainer_utils.py` و`trainer/session_manager.py`؛ وتبقى تصاريح أساس SFT أحادية المالك في `trainer/train_full_sft.py` وتُقدَّم كخدمات.

### أعداد الاختبارات عند نهاية P5.2 وبدء P5.3 ونهايته

| المجموعة | عند `12d4312` (نهاية P5.2) | عند `0c1bbe8` (بدء P5.3) | عند `479196a` (نهاية P5.3) | تغيير P5.3 |
|---|---|---|---|---|
| `trainer/test_p1_protections.py` | 52 | 52 | 52 | دون تغيير |
| `dataset/test_sft_corpus.py` | 11 | 11 | 11 | دون تغيير |
| `trainer/test_p3_runtime.py` | 32 | 32 | 32 | دون تغيير |
| `trainer/test_review_corrections.py` | 82 | 82 | 82 | دون تغيير |
| `trainer/test_p4_recovery.py` | 8 | 8 | 8 | دون تغيير |
| `trainer/test_p4_sessions.py` | 27 | 27 | 27 | دون تغيير |
| `trainer/test_p4_progress.py` | 5 | 5 | 5 | دون تغيير |
| `trainer/test_p4_control.py` | 26 | 26 | 26 | دون تغيير |
| `trainer/test_p4_resume.py` | 8 | 8 | 8 | دون تغيير |
| `trainer/test_p4_validation.py` | 14 | 14 | 14 | دون تغيير |
| **مجموع المجموعات السلوكية العشر** | **265** | **265** | **265** | **دون تغيير** |
| `tests/architecture/test_imports.py` | 16 | 16 | 16 | دون تغيير |
| `tests/architecture/test_compatibility.py` | 8 | 8 | 8 | دون تغيير |
| `tests/integration/test_resume_parity.py` | 7 | 7 | 15 | +8 (5 في البند 1، 3 في البند 3) |
| `tests/integration/test_sft_base.py` | 17 | 17 | 17 | دون تغيير |
| **مجموع المجموعات الـ14 المذكورة** | **313** | **313** | **321** | **+8** |

أضاف E1 ملفات اختبار متتبّعة أخرى خارج قائمة المجموعات الـ14 التاريخية هذه؛ ولم تمسّها P5.3 ولا تغيّر هذه الأعداد. وتغطي بوابة الملفات الثمانية النهائية (الاستيرادات والتوافق وتكافؤ الاستئناف وأساس SFT والتقدم والاسترداد والاستئناف والتحقق) 83 حالة بداية زائد 8 حالات مضافة = 91 عند `479196a`؛ وتُشغَّل الحالات الأربع المستهدفة القائمة من P1/تصحيحات المراجعة منفصلة بـ `-m unittest -v` بأسمائها النقطية الكاملة. وتبقى أعمدة القسم 6 والقسم 10 التاريخية دون تغيير ولا تُنسب إضافات P5.3 هذه بأثر رجعي إلى الالتزامات السابقة.

### سجل التحقق والحدود وفحوص التوثيق

جمّد البند 1 آثار CPU حتمية للتدريب المسبق وSFT الكامل خارج Git (10 دفعات وتجميع 4 وفاصل حفظ/تقييم 3 وتسميات تدريب مسبق وSFT مقنّعة للمساعد مختلفة) تغطي ترتيب العيّنات ومعدّل التعلّم/الخسارة لكل دفعة ومحاولات المحسّن والتحديثات المطبَّقة والتدرجات المصفّرة ومواضع الحفظ والتحقق وترتيب أحداث الجلسة وحالة النموذج/المحسّن/scaler/العشوائية النهائية بدقة FP32، مع مقارن يكشف القيم القياسية والمتجهات والترتيب المحرّفة. وقارن البند 3 المرحلتين بآثارهما المجمّدة قبل إعادة الهيكلة بعد الاستخراج بصفر فروق في المتجهات (القيم وأنواع البيانات والأشكال) وحالة المحسّن والعشوائية والمواضع والعدادات وترتيب الأحداث؛ ونجحت فحوص الاستيراد والتوافق والتكافؤ وجدولة الحفظ المركزة. وتشغّل بوابة P5.3 النهائية المجموعات الثمانية المطلوبة منفصلة مرة واحدة على المرشّح الملتزم النهائي والحالات الأربع المستهدفة القائمة منفصلة كما هو محدّد، وتعيد استخدام تغطية P5.2 الحتمية للإيقاف المؤقت المبكر (0,4) والمتأخر (0,8) والاسترداد بعد الانهيار وتكافؤ العملية الجديدة، وتؤكد الحفظ عند 4/8/10 لعشر دفعات بتجميع 4/فاصل 3 والتحقق عند تلك المواضع لخطة حقبة واحدة وحفظ الاستئناف عند 500/750/1000/1250 من الدفعة 250 بفاصل 250/تجميع 1، وتتحقق من عدم إعادة تطبيق البدء الدافئ أو الاعتماد المبكر أو إعادة كتابة النهاية. والدليل CPU اصطناعي فقط؛ ولم تُمارَس سلوكيات GPU وتعدد الرتب، وتبقى نتائج التشغيل الدقيقة في أدلة المشغّل لا في Git.

فُحصت ملفات التوثيق الأربعة كلها — `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` — معًا قبل هذا الالتزام لتطابق بنية الأقسام والجداول وتطابق المسارات والأعداد والأوامر والمرتكزات في اللغتين؛ وحلّ الروابط المحلية ومبدّلات اللغة؛ وحفظ لقطات P5.0/P5.1/P5.2 وخريطة الـ76 صفًا وإضافات E1؛ وخلوّها من مسارات خاصة بجهاز أو ملفات أدلة خاصة أو سجلات خام أو نسخ من التصميم الخارجي؛ وسلامة المسافات؛ ودون بصمة التزام ذاتية. ولم يتغيّر أي ملف مصدر أو اختبار أو حزمة في بند التوثيق هذا.

## 12. سجل تنظيم اختبارات P5.4 والتحقق منه

**اللقطة:** اكتملت P5.3-R1 عند `006b8144c78a8db3f2da9484095d4b930f2401a2` (`fix(sessions): report deadline expiry after the final publication retry`)، وأضافت اختبارَي الانحدار النهائيين للمهلة `test_pause_expiry_after_last_replace_retry` و`test_restart_expiry_after_last_replace_retry` وإصلاح مدير الجلسات؛ ويبدأ P5.4 من هذا الالتزام. والتزامات تنفيذه السبعة هي `c1fdbe00eb95a9507f05cc8502f1c78af6bb7ae3` (البند 1) و`7f74fe6b6ddccb8899653cc9bcfb4ecf3b25c51d` (البند 2) و`16718b7807a6fbb3325dc4502306de489fb840df` (البند 3) و`9940fe0f5a1e5706cdeb6721530ff7ade6eaa811` (البند 4) و`d33734d57a796385faf3c2943ca3fd14fb71e0b9` (البند 5) و`da81a879df3972b6b52f8d79bbdb663b8f233aa8` (البند 6) و`b11a150fed967d08ff6de9da0f424b064b4d3380` (البند 7)؛ والبند 8 هو تغيير التوثيق هذا. يغيّر P5.4 الملفات المتتبّعة من 116 إلى 204: 88 وحدة اختبار/تجهيز مضافة و12 ملفًا أصليًا معدّلًا للاختبار/المدخل، إضافةً إلى ملفات التوثيق الأربعة هذه. لم تتغيّر أي شيفرة إنتاج ولا مسار تشغيل قديم ولا ترخيص ولا `.gitignore` ولا بيانات ولا نموذج ولا سكربت ولا اختبار تقييم ولا اختبار معمارية؛ وتبقى الأقسام التاريخية 1–11 وخريطة الـ76 صفًا وإضافات E1 دون تغيير، ولم يُحذف أي صف من خريطة الـ76 صفًا ولم تُغيَّر وجهته.

### مواقع الاختبارات الحالية والأوامر

تُجمع الحالات السلوكية العادية الـ299 من المجموعات الـ12 البادئة مرة واحدة لكل منها في 24 وحدة عامة تحت `tests/`؛ أما بقية الوحدات تحت `tests/fixtures/` والخلائط/المساعدات الخاصة `_` فلا تُجمع:

- `tests/unit` (6 وحدات، 71 حالة): `test_progress.py` (5)، `test_session_control.py` (28)، `test_schedules.py` (2)، `test_validation_loss.py` (10)، `test_resume_state.py` (2)، `test_runtime_resolution.py` (24).
- `tests/integration` (8 وحدات، 94 حالة): `test_clients.py` (8)، `test_managed_resume.py` (6)، `test_managed_sessions.py` (27)، `test_recovery.py` (6)، `test_resume_parity.py` (15)، `test_sft_base.py` (17)، `test_sft_certification.py` (11)، `test_validation.py` (4).
- `tests/regression` (10 وحدات، 134 حالة): `test_destination_binding.py` (11)، `test_generation_selection.py` (9)، `test_ownership.py` (18)، `test_prompt_parity.py` (8)، `test_publication.py` (4)، `test_resume_integrity.py` (51 = 30 `HelperUnit` + 11 `PretrainIntegration` + 10 `Item3ResumeStateTests`)، `test_runtime_entrypoints.py` (8)، `test_sft_corpus.py` (11)، `test_tokenizer_identity.py` (10)، `test_warm_start.py` (4).

تبقى مسارات الاختبار الأصلية الـ12 كلها قابلة للتشغيل من جذر المستودع بسلوك الاختيار والخروج الأصلي، بما فيها `dataset/test_sft_corpus.py` وملفات `trainer/test_p4_*.py` و`trainer/test_p3_runtime.py` و`trainer/test_p1_protections.py` و`trainer/test_review_corrections.py` و`tests/integration/test_resume_parity.py` و`tests/integration/test_sft_base.py`، مع بقاء `P4_ONLY` و`P1_ONLY`/`P1_FORCE_FAIL`/`P1_EVIDENCE` و`CORR_ONLY` محترمة وبقاء المحدِّدات النقطية القديمة قابلة للحل (بما فيها طريقا R1 و`PretrainIntegration.test_resume_plan_end_no_rewrite` و`PretrainIntegration.test_terminal_position_without_record_reports_incomplete` و`SftIntegration.test_official_completed_base_and_final` و`Item3ResumeStateTests.test_uninterrupted_matches_fresh_process_resume_with_randomness`). ومداخل التركيز الجديدة هي الوحدات القانونية، مثلًا:

```
venv\Scripts\python.exe -B tests\unit\test_session_control.py
venv\Scripts\python.exe -B tests\integration\test_managed_sessions.py
venv\Scripts\python.exe -B tests\regression\test_ownership.py
venv\Scripts\python.exe -B -m unittest -v tests.regression.test_resume_integrity.Item3ResumeStateTests
```

تشتق التجهيزات المشتركة تحت `tests/fixtures/` جذر المستودع من `__file__`. والتجهيزات التي تحتاج احتواءً نسبيًا للمستودع تنشئ جذورًا فريدة مملوكة للمهمة (مثل `.corr_tmp_<module>_` و`.p4_recovery_tmp_` و`.p3_tmp_`)؛ وتستخدم تجهيزات أخرى بادئات فريدة في مجلد النظام المؤقت (`p4_control_` و`p4_sessions_` و`p1sft_root_` و`p1pt_root_` و`p1_evidence_`). وتلتقط تجهيزات الوحدات والأصناف قائمتي `out/` و`checkpoints/` الحقيقيتين وتنظّف جذورها وحدها وتحفظ دورة حياة الوحدة/الصنف؛ وتبقى `tests/fixtures/synthetic_runs.py` وبروتوكول rendezvous الخاص بها دون تغيير. وتستخدم مجسات أبناء P1 مجلدات أدلة فريدة، ويبقى الفشل المتعمّد للابن خارج الاكتشاف العادي.

### الأعداد المتحقَّق منها والقياسات والملفات الكبيرة المتبقية

يتطابق خط الأساس والجمع القانوني: 299 معرّف `ClassName.test_method` عاديًا فريدًا (بصمة SHA-256 UTF-8 مفصولة بـ LF ومرتبة `b2f1f7233c21309449c346464a2775a15ebf76ff8997fcb1dc8a1c706761c715`)، و299 حالة قانونية مجمّعة، و0 مفقود، و0 مكرّر، و0 حالة قانونية بلا تعيين. ونجحت مشغّلات التوافق الأصلية غير المرشَّحة برمز خروج 0: البند 1 11 + 5 = 16؛ البند 2 28 + 27 = 55؛ البند 3 8 + 14 = 22؛ البند 4 8 + 15 = 23؛ البند 5 32؛ البند 6 52 + 17 = 69؛ البند 7 82؛ المجموع 299. وأُعيد تشغيل مشغّل P1 للبند 6 مرة واحدة بعد أن وسّع البند 7 اعتماده `tests/regression/test_resume_integrity.py`: نجحت 52 حالة برمز خروج 0. وشُغّلت مجموعتا المعمارية منفصلتين مرة واحدة على شجرة الشيفرة النهائية: `tests/architecture/test_imports.py` 16 و`tests/architecture/test_compatibility.py` 8، وكلتاهما برمز خروج 0؛ والمجموع 299 + 24 = 323 نجاحًا علويًا متميزًا بلا تخطيات غير متوقعة وبلا أخطاء. والدليل CPU اصطناعي فقط؛ ولم يحدث تدريب حقيقي ولا تقييم نموذج ولا نشاط E1. وواجهت محاولتان تطويريتان للبند 11 بطء جدولة على المضيف أمام مهلة العملية الفرعية الثابتة البالغة 25 ثانية؛ حُفظ جسم الاختبار والحدّ ونجح المشغّل الأصلي الكامل 82/82 بعد ذلك؛ وتبقى السجلات الدقيقة في أدلة المشغّل لا في Git.

| المراجعة | ملفات بايثون | غير اختبار | اختبار | ملفات غير اختبار فوق 400 سطر | ملفات اختبار فوق 500 سطر |
|---|---|---|---|---|---|
| `479196a` (نهاية P5.3) | 87 | 62 | 25 | 20 | 16 |
| `006b814` (بدء P5.4، بعد P5.3-R1) | 87 | 62 | 25 | 20 | 16 |
| `b11a150` (نهاية تنفيذ P5.4) | 175 | 62 | 113 | 20 | 11 |

لا يغيّر P5.4 أي ملف بايثون غير اختباري، لذا تبقى الملفات غير الاختبارية العشرون فوق 400 سطر المذكورة في القسم 7 من المعمارية (`trainer/session_manager.py` عند 2,216 سطرًا بعد إصلاح P5.3-R1 ذي السطرين). وملفات الاختبار الإحدى عشرة فوق 500 سطر عند `b11a150` هي:

| الملف | الأسطر | السبب |
|---|---|---|
| `tests/architecture/test_imports.py` | 1,643 | دون تغيير؛ اختبار معمارية خارج نطاق P5.4. |
| `tests/evaluation/test_e1_runtime.py` | 934 | مجموعة تقييم E1 دون تغيير؛ خارج نطاق P5.4. |
| `tests/evaluation/test_e1_scoring.py` | 820 | مجموعة تقييم E1 دون تغيير؛ خارج نطاق P5.4. |
| `tests/regression/_review_item5_mixin.py` | 732 | خليط خاص يحفظ أجسام تصحيحات المراجعة للبند 5 حرفيًا؛ بند أصلي متماسك واحد يستدعيه صنف عام رفيع. |
| `tests/evaluation/test_e1_workflow_integration.py` | 694 | مجموعة تقييم E1 دون تغيير؛ خارج نطاق P5.4. |
| `tests/regression/_review_item10_mixin.py` | 669 | خليط خاص يحفظ أجسام تصحيحات المراجعة للبند 10 حرفيًا؛ بند أصلي متماسك واحد يستدعيه صنف عام رفيع. |
| `tests/regression/_review_item9_mixin.py` | 662 | خليط خاص يحفظ أجسام تصحيحات المراجعة للبند 9 حرفيًا؛ بند أصلي متماسك واحد يستدعيه صنف عام رفيع. |
| `tests/regression/_review_item3_mixin.py` | 604 | خليط خاص يحفظ أجسام تصحيحات المراجعة للبند 3 حرفيًا؛ يشارك `test_resume_integrity.py` مع فحوص استئناف P1. |
| `tests/evaluation/test_e1_packets.py` | 592 | مجموعة تقييم E1 دون تغيير؛ خارج نطاق P5.4. |
| `tests/regression/_review_item8_mixin.py` | 539 | خليط خاص يحفظ أجسام تصحيحات المراجعة للبند 8 حرفيًا؛ بند أصلي متماسك واحد يستدعيه صنف عام رفيع. |
| `tests/evaluation/test_e1_metrics.py` | 510 | مجموعة تقييم E1 دون تغيير؛ خارج نطاق P5.4. |

كل مجموعات المصدر القديمة التي كانت فوق 500 سطر أصبحت الآن تحت العتبة؛ وتبقى خلائط تصحيحات المراجعة الخاصة الخمس فوق 500 فقط لأنها تحتفظ بأجسام الحالات الأصلية حرفيًا حسب بند المراجعة. وتغيير `session_manager.py` يخص P5.3-R1 لا P5.4.

فُحصت ملفات التوثيق الأربعة كلها — `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` — معًا قبل هذا الالتزام لتطابق بنية الأقسام والجداول وتطابق المسارات والأعداد والأوامر والمرتكزات في اللغتين؛ وحلّ الروابط المحلية ومبدّلات اللغة؛ وحفظ لقطات P5.0/P5.1/P5.2/P5.3 وخريطة الـ76 صفًا وإضافات E1؛ وخلوّها من مسارات خاصة بجهاز أو ملفات أدلة خاصة أو سجلات خام أو نسخ من التصميم الخارجي؛ وسلامة المسافات؛ ودون بصمة التزام ذاتية. ولم يتغيّر أي ملف مصدر أو وحدة إنتاج أو اختبار في بند التوثيق هذا.

## 13. سجل تخزين وأقفال P5.5 والتحقق منه

**اللقطة:** يبدأ P5.5 عند `d5645b771e59f275c69a1bec24e055524adde4a9`؛ والتزامات تنفيذه الخمسة هي `94410a5a8db6f05ffea7f172f1dee0b042b9475a` (البند 1) و`2d97f45b72e345a085f51eb96c86f325cc3eca2e` (البند 2) و`191ea0c52923788eec94cd0f67257ecabd204993` (البند 3) و`24c76f47b81c06210781950f508bf2a8d3330e2f` (البند 4) و`a1216d8645e514829b749ee74d51ced0de6f4c27` (البند 5)؛ والبند 6 هو تغيير التوثيق هذا. وتبقى الأقسام 1–12 وخريطة الـ76 صفًا وإضافات E1 دون تغيير. تضيف P5.5 أربع وحدات إنتاج (`wameed/storage/__init__.py` و`locks.py` و`atomic.py` و`integrity.py`)، وتضيف اختبارات مركزة في `tests/unit/test_storage.py` و`tests/integration/test_storage_locks.py`، وتعدّل `trainer/session_manager.py` و`trainer/trainer_utils.py`، وتحدّث ملفات التوثيق الأربعة هذه. ولم يُنقل أي مسار قديم أو يُغيَّر أي تخطيط قفل/نقطة حفظ أو مخطط أو عقد CLI أو اعتمادية أو ملف تقييم أو سياسة تنظيف/احتفاظ.

| المسار | تغيير P5.5 | التوافق المُبقى |
|---|---|---|
| `wameed/storage/__init__.py` و`locks.py` و`atomic.py` و`integrity.py` | مهيّئ توثيق فقط؛ بدائل حارس OS/`RunLock`/رمز قفل نقاط الحفظ؛ تفريغ/fsync مشترك وتراجع مسقوف وإعادة محاولة استبدال؛ ودالة تدفّق واحدة `sha256_file`. | قياسية فقط بمسارات صريحة ودون إدخال/إخراج عند الاستيراد؛ تُصدَّر الرموز القديمة أو تُستعار بنفس التواقيع ونقاط الترقيع. |
| `trainer/session_manager.py` | `RunLock` مستورد من التخزين؛ `_ControlLock` يفكّ مسارات الفشل؛ fsync/الاستبدال/التراجع تستخدم الآليات المشتركة؛ أُزيلت `sha256_file` المحلية. | ملكية الجلسة/التحكم وتخطيطات الأقفال والمخططات ورموز الخروج 12/13/14 والأسماء المؤقتة الفريدة وبايتات JSON والتنظيف وسياسة المهلة ذات 50 محاولة وتراجع/إعادة محاولة `read_json` محفوظة. |
| `trainer/trainer_utils.py` | نُقلت أقفال نقاط الحفظ واستعارات الرموز المحتجزة إلى التخزين؛ استُعير عدّاد/إعادة محاولة مسار الفشل من الآليات المشتركة؛ أُزيلت `sha256_file` المحلية. | خطأ قفل نقاط الحفظ (`ResumeError` 10) والمحاولات القابلة للضبط وإعادة محاولة winerror 5/32/33 على Windows فقط وتبديل الجيل/تحقق الاكتمال وقواعد الأسماء المؤقتة الثابتة/الأسطر الجديدة/التنظيف وسياسات هوية المجزّئ/النموذج محفوظة. |
| `tests/unit/test_storage.py` و`tests/integration/test_storage_locks.py` | تغطية وحدة وتكامل مركزة لـ P5.5 لحرّاس التخزين وحدود المهلة وفكّ قفل التحكم وملكية رمز نقاط الحفظ والذرّية/السياسات المشتركة والسلامة المشتركة. | الاختبارات القائمة والمحدِّدات والحدود وسلوك المشغّل سليمة؛ وتُعدّ الحالات الجديدة منفصلة عن حالات الميزانية الحالية الـ59. |

- **سلوك الفشل:** يُعاد التحقق من أحكام القفل البائد تحت الحارس الثابت، ولا يستطيع فشل الإزالة الدوران بعد الميزانية الأحادية المحدودة ولا يُطرد المالك الحي بالعمر؛ ولم يعد فشل دخول `_ControlLock` يسرّب ملكية الخيط/OS أو العمق؛ ويحفظ استخراج الذرّية/السلامة المشترك سلوك النجاح/الفشل وتحويل الأخطاء المرصود سابقًا.
- **المنصات المفحوصة:** Windows مع بيئة Python 3.12 وتجهيزات اصطناعية وعمليات وخيوط وأقفال حقيقية؛ ولم تُمارَس فروع الأقفال/الحياة غير الخاصة بـ Windows.
- **العمل المتبقي:** لا يزال المستدعون القدماء يستخدمون هذه البدائل المشتركة؛ ويبقى التوزيع الكامل للتخزين/نقاط الحفظ/الجلسات وفصل النموذج/المجزّئ/البيانات والتنظيف/الاحتفاظ وترحيل الإعدادات وتقسيم توثيق P5.10 وP5.6 وما بعده لقرارات منفصلة.

**تصحيح قفل P5.5-R1:** يكتب `wameed/storage/locks.py` سجل المالك JSON غير المتغيّر `{"pid": <int موجب>, "token": "<نص غير فارغ>"}` في `<target>.wlock` كاملًا قبل تسجيل الملكية في هذه العملية، ويتطلب التحرير تطابق PID/الرمز المحلي وعلى القرص؛ وملف الحارس OS المساعد الدائم الجديد `<target>.wlock.guard` يُنشأ عند أول استخدام ولا يُحذف أبدًا ويحرّره النظام عند موت العملية. تُحفظ السجلات غير الفارغة الغامضة أو غير الصالحة وعدم اليقين في حياة المالك؛ ولا يُسترد إلا سجل صالح بدليل موثوق على الوفاة، ولا يستخدم فحص PID على Windows دالة `os.kill`. ويُحفظ سجل لقطة P5.5 التاريخي وقائمة الالتزامات وأدلة التحقق أعلاه.

فُحصت ملفات التوثيق الأربعة كلها — `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` — معًا قبل هذا الالتزام لتطابق بنية الأقسام والجداول وتطابق المسارات والأعداد والأوامر والمرتكزات في اللغتين؛ وحلّ الروابط المحلية ومبدّلات اللغة؛ وحفظ لقطات P5.0–P5.4 وخريطة الـ76 صفًا وإضافات E1؛ وسلامة المسافات؛ وخلوّها من مسارات خاصة أو ملفات أدلة أو سجلات خام.

## 14. سجل جلسات التدريب المُدارة في P5.6.1 والتحقق منه

**اللقطة:** يبدأ P5.6.1 عند `b8005e181e2ed4c8a4389d7ab716848f644ad77a`؛ والتزامات تنفيذه الستة هي `6dea53e60d92d50898d08cffeb46fffa2b3befc5` (البند 1) و`8b4820fd28124ea9336e8b0cb02f1ffe48552c3e` (البند 2) و`48aac46a5da8de69b057eea47d4c1c6384488337` (البند 3) و`4f4e613a7459828b09a20408675b8c79970e9467` (البند 4) و`c75ff988483bb1c32334da7e364177513012b6ef` (البند 5) و`e1c6967872738ca3957b3479e0191d22e4f71b87` (البند 6)؛ والبند 7 هو تغيير التوثيق هذا. وتبقى الأقسام 1–13 وخريطة الـ76 صفًا وإضافات E1 دون تغيير. تضيف P5.6.1 `wameed/config/__init__.py` و`wameed/config/paths.py` و`wameed/runtime/__init__.py` و`wameed/runtime/sessions/__init__.py` ووحدات الجلسات السبع (`state.py` و`registry.py` و`progress.py` و`metrics.py` و`control.py` و`session.py` و`worker.py`) واختبارات مركزة في `tests/integration/test_session_launch.py` و`tests/unit/test_session_composition.py`؛ وتعدّل `trainer/session_manager.py` و`scripts/training_session.py` وملفات التوثيق الأربعة هذه. ولم يُنقل أي مسار قديم أو يُعدَّل اسمه أو يُحذف؛ ولم يتغيّر أي مدخل تدريب أو محرك أو استراتيجية أو نموذج أو مجزّئ أو بيانات أو بديل تخزين أو نقطة حفظ أو حلّ وقت تشغيل أو تقييم أو اعتمادية أو ميزة CLI أو إعادة تصميم إعدادات أو تنظيف/احتفاظ أو عمل P5.6.2.

| المسار | تغيير P5.6.1 والمالك والمستدعون الحاليون | التوافق المُبقى |
|---|---|---|
| `wameed/config/__init__.py` و`wameed/runtime/__init__.py` و`wameed/runtime/sessions/__init__.py` و`wameed/config/paths.py` | مهيّئات توثيق فقط (5 و4 و5 أسطر)؛ و`paths.py` (74 سطرًا؛ أكبر صنف `PathError`، 7 أسطر؛ وأكبر دالة `canonical_path`، 23 سطرًا) يملك جذور المستودع/السكربتات/التشغيلات الافتراضية وتعابير المعرّفات والتحقق من المسار/المعرّف وحلّ مسار التشغيل، ويستدعيه registry/control/session/worker وأسماء `session_manager.py` القديمة وخدمات عامل CLI. | سلوك الجذر و`scripts/` والمسارات المطلقة والبيئة و`--runs-root` المخصّص وتعبيرات المعرّفات وتحويل الرمز 2 محفوظة؛ وتبقى الإعدادات طرفية بلا اعتمادية وقت تشغيل. |
| `wameed/runtime/sessions/state.py` و`registry.py` و`progress.py` و`metrics.py` | يملك `state.py` (101 سطر؛ أكبر صنف `AdmissionExpired`، 15 سطرًا) المخططات والأوامر والحالات ورموز الخروج 13/14 وحدود 128/64 والأخطاء وهوية UTC والانتقالات بلا إدخال/إخراج، ويستدعيه جميع الوحدات الشقيقة والسطح القديم؛ و`registry.py` (508 أسطر؛ `JsonPersistence`، 102 سطر) يملك التخطيط والحجز الحصري ومساعدات الإنشاء/النشر المشتركة والحفظ وفحوص الهوية المجمّدة، ويستدعيه session/control/worker والأغلفة القديمة وخدمات CLI؛ و`progress.py` (217 سطرًا؛ أكبر دالة `render_progress`، 45 سطرًا) يملك المواضع والزمن النشط/الإيقاف والسرعة والوقت المتبقي والعرض، ويستدعيه session والعارضات القديمة المفوّضة؛ و`metrics.py` (61 سطرًا؛ `AttemptMetrics`، 51 سطرًا) يملك الصفوف المرتبطة بالمحاولة و`metrics.jsonl`، ويستدعيه session والسطح القديم. | صيغ الملفات والافتراضيات والمخططات والتقدم/المحاسبة وصفوف التحقق عند أحداث التقييم فقط وسياسة القراءة/الاستبدال على Windows والعرض النهائي عند حدود CLI محفوظة؛ وتُعاد استخدام بدائل التخزين دون تغيير. |
| `wameed/runtime/sessions/control.py` و`session.py` و`worker.py` | يملك `control.py` (832 سطرًا؛ `ControlLock`، 85 سطرًا؛ وأكبر دالة `reserve_restart_request`، 87 سطرًا) القفل القابل لإعادة الدخول والقبول والطلب/الإقرار وإعادات المحاولة والتقليم والأولوية وحجز إعادة التشغيل/تسويتها والاسترجاع، ويستدعيه session/worker والأغلفة القديمة وخدمات CLI؛ و`session.py` (869 سطرًا؛ `TrainingSession`، 765 سطرًا؛ `SessionDependencies`، 72 سطرًا) هو المنسّق الوحيد ومالك الحالة المتغيّرة، ويستدعيه `ManagedSession` القديم وworker ومداخل التدريب عبر السطح القديم؛ و`worker.py` (865 سطرًا؛ `WorkerServices`، 154 سطرًا؛ وأكبر دالة `start_command`، 129 سطرًا) يملك قرارات الإطلاق والوسائط/البيئة والجاهزية والتسليم وتنسيق إعادة التشغيل وفحوص العمليات وتنسيق الأوامر، ويستدعيه CLI مباشرة عبر `WorkerServices` والأغلفة القديمة للإطلاق/الجاهزية/الذيل. | المهلة الأحادية وإعادات نشر الطلب والخروج 13 مع الاسترجاع/14 دون قبول ورفضا 2/12 وحدّ 64 طلبًا غير نهائي غير إيقاف وأولوية الإيقاف وحدّ 128 سجلًا مسوّى وحماية غير المحسوم/المؤقت وعدم انتظار العامل تحت القفل وفكّ الفشل/التداخل والباني/`from_env`/الطرق والإشارات وعمر قفل الكاتب وحدود التحديث والإيقاف/الاستئناف ونداءات التحقق من الحفظ وإقرار الإيقاف بعد تحرير الكاتب والاكتمال/الفشل/الاسترداد وكل أوامر CLI من الجذر و`scripts/` محفوظة؛ ويبقى الوصول إلى نقاط الحفظ/النموذج خارج الجلسات. |
| `trainer/session_manager.py` و`scripts/training_session.py` | `trainer/session_manager.py` (479 سطرًا؛ أكبر صنف `_ClockProxy`، 11 سطرًا؛ وأكبر دالة `counters_from_checkpoint`، 36 سطرًا) هو سطح التوافق الرفيع باستخدام `_json_store` والوكلاء متأخري الربط/أغلفة `_late_*` وحقن تبعيات `ManagedSession`، ويستدعيه المدربان وCLI والاختبارات القائمة؛ و`scripts/training_session.py` (571 سطرًا؛ `_LateClock`، 11 سطرًا؛ وأكبر دالة `_base_validation`، 110 أسطر) يحفظ محلل الوسائط والعرض وتحويل الأخطاء إلى خروج وتجميع خدمات العامل، ويُستدعى من الجذر و`scripts/`. | الأسماء العامة والتواقيع والمخططات ورموز الخروج ونقاط الترقيع النشطة (`sm.time` و`cli.time` و`sm.os` و`sm._fsync_file` و`sm.read_json` و`sm.write_ack` و`sm._outstanding_nonstop_locked` و`sm.spawn_trainer` و`sm.subprocess.Popen` و`RunLock.acquire` و`_ControlLock` و`ManagedSession.on_batch`) محفوظة؛ وتبقى المحوّلات الكسولة الضيقة `_base_validation` و`_validate_validation_data` و`_assert_training_split` و`_torch_cuda_available` إضافة إلى `_LateClock`/`_LateOS`/`_LateSubprocess` عند المدخل؛ ولا استيرادات عكسية إلى trainer/scripts ولا استيرادات ثقيلة في الجلسات. |
| `tests/integration/test_session_launch.py` و`tests/unit/test_session_composition.py` | تغطية مركزة: ملف الإطلاق (396 سطرًا؛ `SessionLaunchTests`، 194 سطرًا؛ 3 حالات) للتداخل بين عمليتين وفشل الحصول القسري وتنظيف التكرار/العادي/الفشل؛ وملف التكوين (846 سطرًا؛ `SessionCollaboratorTests`، 787 سطرًا؛ 14 حالة) للمسارات/الحالة/السجل/التقدم/المقاييس/التحكم/الجلسة/خدمات العامل ووصلات التوافق وعرض CLI. | التأكيدات والمحدِّدات والاستكشاف والمهلات وقواعد المعمارية وملفات الاختبار القائمة بقيت سليمة؛ وأحصى الاختيار النهائي 102 حالة قائمة زائد 17 حالة جديدة (3 + 14) = 119 حالة متميزة. |

- **دليل إصلاح الإطلاق:** عند خط الأساس نشر البدء `run.json`/`status.json` قبل الحصول على `control/spawn.lock`، ما سمح للاستئناف بالفوز بقفل الإطلاق في نافذة النشر تلك؛ وأُلتقط فشل اختبار الانحدار ذي العمليتين على المسار القديم قبل تغيير الإنتاج. وفي البند 1 يُحجز مجلد التشغيل حصريًا، ويُحصل على قفل الإطلاق القائم قبل ظهور أي `run.json` صالح، وتُنشر البيانات الوصفية/الحالة الأولية ويُبقى القفل خلال الإطلاق/الجاهزية؛ ويفشل الحصول المغلق برمز التنازع 12 دون إطلاق أو استجابة جاهزية كاذبة أو تعديل حالة أجنبية أو حذف قفل أو تحرير قفل مالك آخر، مع فكّ الموارد المملوكة فقط. ويسجّل التداخل المضبوط إطلاقًا واحدًا من البدء وصفرًا من الاستئناف وهوية المحاولة الأصلية وتحريرًا نظيفًا للقفل؛ ويسجّل الفشل القسري للحصول الأولي صفر إطلاق؛ ويُغطّى بدء التكرار والبدء العادي وتنظيف الفشل دون ادّعاء كاتبين حقيقيين أو فقد بيانات سابق.
- **التحقق:** نجح مرشّح الشيفرة النهائي (`e1c6967872738ca3957b3479e0191d22e4f71b87`) في الاختيار النهائي الكامل باستخدام Windows Python 3.12 عبر `venv\Scripts\python.exe -B -m unittest -v` بترميز UTF-8 وبيئة نظيفة وعمليات منفصلة متتابعة: 102 حالة قائمة متميزة زائد 17 حالة جديدة =119، بصفر تخطيات غير متوقعة ولا اختيارات فارغة ولا أخطاء تحميل وكل رموز الخروج 0؛ وسبق مرشّح الاختبار التزام التوثيق هذا، لذا لم تتغيّر بعده إلا الملفات الأربعة. وطابقت أغلفة مشغّل P4 القديمة (ستة أغلفة P4 مع `trainer/test_p3_runtime.py`) أصنافها المتوقعة (7 أغلفة، 14 صنفًا) دون إعادة تشغيل الحالات البطيئة. وتطابقت الآثار الحتمية من الأساس المصحّح للبند 1 المستخرج `6dea53e60d92d50898d08cffeb46fffa2b3befc5` والشيفرة النهائية في 36 سجلًا بعد تطبيع المعرّفات المولّدة والطوابع الزمنية وPIDs وبادئات الجذور المؤقتة فقط، مع حفظ الحالة وترتيب الأوامر والرموز والأعداد والمواضع المتحقَّقة والخسائر المسجّلة. وتستورد `wameed/config/paths.py` ووحدات الجلسات السبع تحت `-B -S` دون `PYTHONPATH` خارجي ودون استيرادات ثقيلة/قديمة ممنوعة ودون كتابة في المستودع عند الاستيراد.
- **المنصات والقيود:** بيئة Python 3.12 الافتراضية على Windows بتجهيزات مؤقتة اصطناعية وعمليات CPU صغيرة وعمليات/خيوط/أقفال حقيقية فقط؛ ولم تُمارَس فروع الأقفال/العمليات غير الخاصة بـ Windows، ولم تُستخدم جلسة مستخدم فعلية ولا أوزان حقيقية ولا تدريب على مدوّنة ولا تقييم نموذج ولا خدمة ولا شبكة عدا Git. ويبقى السبب الجذري لحادثة الاستئناف التاريخية على Windows مفتوحًا. وتتجاوز `session.py` (869) و`worker.py` (865) و`control.py` (832) و`registry.py` (508) 400 سطر، ويبقى `trainer/session_manager.py` (479) و`scripts/training_session.py` (571) فوق 400، وتتجاوز `tests/unit/test_session_composition.py` (846) 500 كمالكين/حدود/جناح متماسكين مبرَّرين؛ ولم تُضغط الملفات التاريخية الكبيرة القائمة أو تُقسَّم. وتغيّرت أعداد ملفات Python في المستودع من 183 ملفًا متتبَّعًا (66 غير اختبار، 117 اختبار؛ 21 غير اختبار فوق 400، 15 اختبار فوق 500) عند خط الأساس إلى 196 (77 غير اختبار، 119 اختبار؛ 25 غير اختبار فوق 400، 16 اختبار فوق 500) عند `e1c6967`. ويبقى توزيع التخزين/نقاط الحفظ/التدريب/النموذج/المجزّئ/البيانات، والتنظيف/الاحتفاظ، وترحيل الإعدادات، وتقسيم توثيق P5.10، وP5.6.2 وما بعده لقرارات منفصلة.

فُحصت ملفات التوثيق الأربعة كلها — `docs/architecture.md` و`docs/architecture.ar.md` و`docs/migration.md` و`docs/migration.ar.md` — معًا قبل هذا الالتزام لتطابق بنية الأقسام والجداول وتطابق المسارات والأعداد والأوامر والمرتكزات في اللغتين؛ وحلّ الروابط المحلية ومبدّلات اللغة؛ وحفظ لقطات P5.0–P5.5 وخريطة الـ76 صفًا وإضافات E1 والتصحيحات السابقة؛ وسلامة المسافات؛ وخلوّها من بيانات خاصة أو مسارات خاصة بجهاز أو رموز أو سجلات خام أو تقارير مولّدة. ولم يتغيّر أي ملف مصدر أو وحدة إنتاج أو اختبار في بند التوثيق هذا.
