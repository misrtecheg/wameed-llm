<div align="center">

![logo](./images/logo.png)

# WAMEED-LLM — Arabic Small Language Model from Scratch

# WAMEED-LLM — نموذج لغوي صغير عربي مبني من الصفر

**Based on wameed architecture.** / **مبني على بنية wameed.**

</div>

<div align="center">

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)
[![Based on wameed](https://img.shields.io/badge/Based_on-wameed-624aff)](https://github.com//wameed)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/your_username/wameed-llm/pulls)
[![Weights on ModelScope](https://img.shields.io/badge/%20-Weights%20on%20ModelScope-624aff?logo=modelscope&labelColor=555)](https://www.modelscope.cn/profile/)
[![Weights on HuggingFace](https://img.shields.io/badge/🤗-Weights%20on%20HuggingFace-blue)](https://huggingface.co/collections//wameed-66caf8d999f5c7fa64f399e5)

</div>

<div align="center">
  <h3>"Simplicity is the essence of the great way" / "البساطة جوهر الطريق القويم"</h3>
</div>

<div align="center">

English + العربية (this file) / الإنجليزية والعربية (هذا الملف) | [English README / نسخة إنجليزية](./README_en.md)

</div>

* This open-source project trains an ultra-small language model of about 64M parameters — Wameed-LLM — completely from scratch, with roughly 3 CNY of compute cost and 2 hours of training time. / يهدف هذا المشروع مفتوح المصدر إلى تدريب نموذج لغوي صغير جدًا (~64M معامل) من الصفر تمامًا — Wameed-LLM — بتكلفة تقارب 3 يوانات وساعتين من التدريب.
* The Wameed-LLM series is extremely lightweight: the smallest mainline build is about 1/2700 the size of GPT-3 ($\frac{1}{2700}$), so an ordinary personal GPU can train and reproduce it quickly. / سلسلة النماذج خفيفة للغاية: النسخة الأصغر في الخط الرئيسي تساوي نحو 1/2700 حجم GPT-3، لذا يمكن لأي بطاقة رسومية شخصية تدريبها وإعادة إنتاجها بسرعة.
* The project releases both the minimal architecture and the complete training pipeline: MoE, data cleaning, pretraining, supervised fine-tuning (SFT), LoRA, RLHF (DPO), RLAIF (PPO / GRPO / CISPO), Tool Use, Agentic RL, adaptive thinking and model distillation. / يوفّر المشروع البنية المبسّطة وسلسلة التدريب الكاملة: MoE وتنظيف البيانات والتدريب المسبق والضبط الخاضع للإشراف وLoRA وRLHF (DPO) وRLAIF (PPO / GRPO / CISPO) واستخدام الأدوات وتدريب الوكيل بالتعزيز والتفكير التكيّفي وتقطير النموذج.
* The upstream wameed family also extends to the vision model [wameed-V](https://github.com//wameed-v), the omni-modal [wameed-O](https://github.com//wameed-o), the diffusion language model (wameed-dLM) and the linear model (wameed-Linear); see [Discussion](https://github.com//wameed/discussions). / تمتد عائلة wameed الأصلية إلى نموذج الرؤية wameed-V والنموذج متعدد الوسائط wameed-O ونموذج اللغة الانتشاري والخطي، راجع صفحة النقاش.
* All core algorithm code is implemented from scratch in native PyTorch, without relying on high-level abstractions provided by third-party libraries. / جميع الخوارزميات الأساسية مكتوبة من الصفر بـ PyTorch الأصلي دون الاعتماد على واجهات مكتبات خارجية عالية المستوى.
* This is not only a full-stage open reproduction of an LLM, but also a hands-on tutorial for LLM beginners. / ليس مجرد إعادة إنتاج مفتوحة لكل مراحل النموذج اللغوي، بل أيضًا دليل عملي للمبتدئين.
* We hope this project offers a reproducible, understandable and extensible starting point, so more people can enjoy the fun of creation and help the wider AI community move forward. / نأمل أن يشكّل المشروع نقطة انطلاق قابلة للتكرار والفهم والتوسّع، ليشعر المزيد من الناس بمتعة الإبداع وتدفع المجتمع الأوسع للأمام.

> Note: this project is released under the Apache 2.0 license and is completely free. "2 hours" is the measured time to finish `1 epoch` of the SFT stage on a single NVIDIA 3090, and "3 CNY" is the corresponding GPU rental cost. / ملاحظة: المشروع مطروح برخصة Apache 2.0 ومجاني بالكامل. «ساعتان» هما الزمن الفعلي لإكمال جولة واحدة من مرحلة SFT على بطاقة NVIDIA 3090 واحدة، و«3 يوانات» هي تكلفة استئجار الحوسبة المقابلة.

---

<div align="center">

![wameed-3](./images/wameed-3.gif)

[🔗 Live demo / تجربة مباشرة](https://www.modelscope.cn/studios//wameed) | [🔗 Video intro / فيديو تعريفي](https://www.bilibili.com/video/BV12dHPeqE72) | [🔗 Free training on ModelScope / تدريب مجاني على ModelScope](https://modelscope.cn/gallery//a8f1390d-78a9-4570-910c-7a360cad66a4)


<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="https://huggingface.co/collections//wameed" style="text-decoration: none;">
          <img src="./images/with_huggingface.png" alt="Hugging Face Logo" style="vertical-align: middle; width: auto; max-width: 100%;" />
        </a>
      </td>
      <td align="center">
        <a href="https://www.modelscope.cn/profile/" style="text-decoration: none;">
          <img src="./images/with_modelscope.png" alt="ModelScope Logo" style="vertical-align: middle; width: auto; max-width: 100%;" />
        </a>
      </td>
    </tr>
  </table>
</div>


</div>

---

# 📌 Project Introduction / مقدمة المشروع

The arrival of Large Language Models (LLMs) triggered unprecedented global attention on AI. ChatGPT, DeepSeek and Qwen all made the force of this wave unmistakable. Yet models with tens of billions of parameters are hard to train on personal hardware and often impossible even to deploy. Opening the "black box" of an LLM and really understanding how it works should be thrilling; unfortunately most explorations stop at lightly fine-tuning an existing model with LoRA to learn a few new instructions or tasks. That is rather like teaching Newton how to use a 21st-century smartphone — amusing, but far from understanding the physics.

أدى ظهور النماذج اللغوية الكبيرة إلى اهتمام عالمي غير مسبوق بالذكاء الاصطناعي؛ فChatGPT وDeepSeek وQwen جعلت موجة التقنية هذه محسوسة للجميع. لكن نماذج بعشرات المليارات من المعاملات يصعب تدريبها على أجهزة شخصية بل يصعب نشرها أصلًا. إن فتح «الصندوق الأسود» للنموذج اللغوي وفهم آلية عمله كان يجب أن يكون تجربة مثيرة، لكن أغلب المحاولات تتوقف عند ضبط خفيف عبر LoRA لتعليم النموذج بعض التعليمات الجديدة — وهذا أشبه بتعليم نيوتن كيف يستخدم هاتفًا ذكيًا: ممتع لكنه بعيد عن فهم طبيعة الفيزياء.

At the same time, third-party frameworks and tool libraries such as `transformers` / `trl` / `peft` expose only highly abstracted interfaces: a dozen lines of code are enough to run the whole "load model + load dataset + inference + reinforcement learning" pipeline. Such convenient encapsulation also separates developers from the low-level implementation and weakens the chance to really read the core LLM code. I believe "building a plane yourself out of Lego is far more exciting than sitting in first class" — and the more practical problem is that the internet is full of paid courses and marketing dressed up as AI tutorials, half-true and full of holes. That is exactly why this project tries to lower the barrier to LLMs: everyone can start by understanding every line of code and train a tiny language model from scratch. Yes, **train from scratch**, not merely **run inference**. With less than 3 CNY of server cost you can experience the whole process from 0 to 1.

في الوقت نفسه، لا تكشف الأطر والمكتبات مثل transformers وtrl وpeft إلا عن واجهات مجردة للغاية: أسطر قليلة تكفي لإنجاز «تحميل النموذج + تحميل البيانات + الاستدلال + التعلم المعزز». هذا التغليف المريح يعزل المطوّر عن التنفيذ منخفض المستوى ويضعف فرصة فهم الشيفرة الأساسية. أعتقد أن «بناء طائرة بنفسك من مكعبات الليغو أكثر إثارة من الطيران في الدرجة الأولى»، والمشكلة الواقعية أن الإنترنت مليء بدورات مدفوعة وتسويق يغلّف شرحًا ناقصًا باسم دروس الذكاء الاصطناعي. لذلك كانت غاية هذا المشروع خفض تعلّم النماذج اللغوية، كي يبدأ كل شخص من فهم كل سطر ويبني نموذجًا صغيرًا بيديه من الصفر: **تدريب من الصفر** وليس مجرد **استدلال**، وبأقل من 3 يوانات من تكلفة الخادم تختبر الرحلة من 0 إلى 1.

😊 Let's enjoy the fun of creation together! / لِنستمتع بفرحة الإبداع معًا!

---

#### 🎉 What this project contains / ماذا يتضمن هذا المشروع

- Complete Wameed-LLM architecture code (Dense + MoE); the current mainline matches the `Qwen3 / Qwen3-MoE` ecosystem. / بنية كاملة للـ Wameed-LLM (Dense + MoE) والخط الرئيسي الحالي يوافق منظومة Qwen3 / Qwen3-MoE.
- Tokenizer plus tokenizer-training code, with template markers such as `<tool_call>`, `<tool_response>` and `<think>`. / رموز لغوية وشيفرة تدريب المُرمِّز مع وسوم القالب مثل tool_call وtool_response وthink.
- A full training pipeline: Pretrain, SFT, LoRA, RLHF-DPO, RLAIF (PPO / GRPO / CISPO), Tool Use, Agentic RL, adaptive thinking and model distillation. / سلسلة تدريب كاملة تغطي التدريب المسبق والضبط وLoRA وRLHF-DPO وRLAIF واستخدام الأدوات وتدريب الوكيل والتفكير التكيّفي والتقطير.
- Open data for every stage: collected, distilled, cleaned and deduplicated high-quality datasets. / بيانات مفتوحة لكل المراحل، عالية الجودة بعد الجمع والتقطير والتنظيف وإزالة التكرار.
- Key training algorithms and core modules are implemented from scratch, without third-party wrappers. / الخوارزميات الأساسية والوحدات الجوهرية منفّذة من الصفر دون أغلفة جاهزة.
- Compatible with mainstream frameworks (`transformers`, `trl`, `peft`), inference engines (`llama.cpp`, `vllm`, `ollama`) and training frameworks such as `Llama-Factory`. / متوافق مع الأطر الرئيسية ومحركات الاستدلال وأطر التدريب مثل Llama-Factory.
- Supports single-GPU and multi-GPU (DDP, DeepSpeed) training, wandb / swanlab visualisation and dynamic start/stop of training. / يدعم التدريب ببطاقة أو بطاقات (DDP وDeepSpeed) والتصور عبر wandb/swanlab وبدء التدريب وإيقافه ديناميكيًا.
- Evaluation on third-party benchmarks such as C-Eval, C-MMLU and OpenBookQA, with long-context RoPE extrapolation via YaRN. / التقييم على مجموعات خارجية مثل C-Eval وC-MMLU وOpenBookQA مع استقراء السياق الطويل عبر YaRN.
- A minimal OpenAI-API-compatible server, easy to plug into FastGPT or Open-WebUI, supporting `reasoning_content`, `tool_calls` and `open_thinking`. / خادم بسيط متوافق مع واجهة OpenAI API يسهل ربطه بـ FastGPT وOpen-WebUI ويدعم reasoning_content وtool_calls وopen_thinking.
- A minimal Streamlit chat WebUI with thinking display, tool selection and multi-turn Tool Calls. / واجهة دردشة بسيطة مبنية بـ Streamlit تعرض التفكير وتختار الأدوات ودعم استدعاءات متعددة الأدوار.
- Experimental extensions: discrete diffusion language model ([dLM](https://github.com//wameed/discussions/618)) and linear attention ([Linear Attention](https://github.com//wameed/discussions/704)), both continued from the mainline AR model. / امتدادات تجريبية: نموذج اللغة الانتشاري المتقطع والانتباه الخطي، وكلاهما يُستكمل من النموذج التسلسلي الرئيسي.

#### 🎉 Released models list / قائمة النماذج المنشورة

| Model / النموذج | Params / المعاملات | Release |
|------|--------|---------|
| wameed-3 | 64M | 2026.04.01 |
| wameed-3-moe | 198M-A64M | 2026.04.01 |
| wameed2-small | 26M | 2025.04.26 |
| wameed2-moe | 145M | 2025.04.26 |
| wameed2 | 104M | 2025.04.26 |
| wameed-v1-small | 26M | 2024.08.28 |
| wameed-v1-moe | 4×26M | 2024.09.17 |
| wameed-v1 | 108M | 2024.09.01 |


---

#### 📝 Changelog / سجل التحديثات

<details> 
<summary> <b>🔥 2026-04-01</b> </summary>

 - Release of `wameed-3` / `wameed-3-moe`: architecture, tokenizer, training pipeline, inference API and default configuration all updated / إصدار wameed-3 وwameed-3-moe مع تحديث البنية والمُرمِّز وسلسلة التدريب وواجهة الاستدلال والإعدادات الافتراضية
- The architecture mainline now matches the `Qwen3 / Qwen3-MoE` ecosystem: about `64M` for Dense, about `198M-A64M` for MoE, with the shared-expert design removed / الخط المعماري الرئيسي يوافق منظومة Qwen3 / Qwen3-MoE: نحو 64M للنموذج الكثيف ونحو 198M-A64M لـ MoE مع إزالة الخبير المشترك
- Default training data switched to `pretrain_t2t(_mini).jsonl`, `sft_t2t(_mini).jsonl`, `rlaif.jsonl`, `agent_rl.jsonl` and `agent_rl_math.jsonl` / بيانات التدريب الافتراضية صارت pretrain_t2t(_mini).jsonl وsft_t2t(_mini).jsonl وrlaif.jsonl وagent_rl.jsonl وagent_rl_math.jsonl
- The standalone `train_reason.py` is removed; thinking is now controlled by `chat_template + <think>` and the `open_thinking` adaptive switch / أُزيل train_reason.py المستقل، وأصبح التفكير يُتحكم به عبر chat_template مع وسم think ومفتاح open_thinking التكيّفي
- Tool-call ability is mixed into the `sft_t2t / sft_t2t_mini` mainline data, so the default `full_sft` weight already has basic Tool Call skills; inference examples such as `scripts/chat_api.py` were added / أُدمجت قدرة استدعاء الأدوات في بيانات sft_t2t / sft_t2t_mini، لذا وزن full_sft الافتراضي يملك قدرة أساسية على Tool Call، مع أمثلة استدلال مثل scripts/chat_api.py
- New native `Agentic RL` training script `train_agent.py`, supporting `GRPO / CISPO` for multi-turn Tool-Use scenarios / سكربت جديد أصيل لتدريب الوكيل بالتعزيز هو train_agent.py يدعم GRPO / CISPO لسيناريوهات استخدام الأدوات متعددة الأدوار
- The RLAIF / Agentic RL pipeline is decoupled through a `rollout engine`, so the generation backend can be switched more flexibly / فُصلت سلسلة RLAIF / Agentic RL عبر محرك rollout ما يسمح بتبديل خلفية التوليد بمرونة أكبر
- `serve_openai_api.py` and `web_demo.py` added support for `reasoning_content` / `tool_calls` / `open_thinking` / أضاف serve_openai_api.py وweb_demo.py دعم reasoning_content وtool_calls وopen_thinking
- Tokenizer refreshed with `BPE + ByteLevel`, new tool-call and thinking markers, and reserved buffer tokens for future extensions / تحديث المُرمِّز بتقنية BPE + ByteLevel مع وسوم جديدة لاستدعاء الأدوات والتفكير ورموز حجز للتمديدات المستقبلية
- Added a LoRA weight-merge export flow: `scripts/convert_model.py` can merge the base model with LoRA weights into a new full weight file / أُضيفت عملية دمج أوزان LoRA وتصديرها عبر scripts/convert_model.py لدمج النموذج الأساسي مع أوزان LoRA في ملف أوزان كامل
- Architecture diagrams and the README were updated extensively / تحديث رسوم البنية وملف README على نطاق واسع

</details>

<details> 
<summary> <b>2025-10-24</b> </summary>

- 🔥 New RLAIF algorithms: PPO, GRPO, SPO (implemented natively from scratch) / خوارزميات RLAIF جديدة: PPO وGRPO وSPO مكتوبة من الصفر
- Resume-from-checkpoint support: automatic training recovery, resuming across a different GPU count, continuous wandb logging / دعم استئناف التدريب: استعادة تلقائية واستئناف عبر عدد مختلف من البطاقات واستمرارية تسجيل wandb
- New RLAIF dataset rlaif-mini.jsonl (10k samples drawn from the SFT data); simplified DPO dataset with added Chinese data / مجموعة بيانات RLAIF جديدة rlaif-mini.jsonl (عشرة آلاف عيّنة من بيانات SFT) وتبسيط مجموعة DPO مع إضافة بيانات صينية
- New YaRN support: RoPE long-context extrapolation for better long-sequence handling / خوارزمية YaRN: استقراء RoPE للسياقات الطويلة لتحسين معالجة التسلسلات الطويلة
- Adaptive Thinking: the Reason model can decide whether to enable the chain of thought / التفكير التكيّفي: نموذج Reason يمكنه تفعيل سلسلة التفكير أو تعطيلها
- chat_template fully supports Tool Calling and Reasoning tags (`<tool_call>`, `<think>`, …) / قالب chat_template يدعم Tool Calling ووسوم التفكير بالكامل
- Added the full RLAIF chapter, training-curve comparisons and collapsible algorithm explanations / إضافة فصل RLAIF الكامل ومقارنات منحنيات التدريب وشرح الخوارزميات القابل للطي
- [SwanLab](https://swanlab.cn/) replaces WandB (friendlier access, fully compatible API) / بديل SwanLab عن WandB (وصول أسهل وتوافق كامل مع الواجهة)
- Code clean-up and fixes for a number of known bugs / تنظيم الشيفرة وإصلاح عدد من الأخطاء المعروفة

</details>

<details> 
<summary> <b>2025-04-26</b> </summary>

- Important update / تحديث مهم
- For compatibility needs, see the [🔗 old repository contents 🔗](https://github.com//wameed/tree/7da201a944a90ed49daef8a0265c959288dff83a). / للضرورة التوافقية راجع محتوى المستودع القديم
- All Wameed-LLM parameter names were renamed to match the Transformers library (unified naming) / أُعيدت تسمية جميع معاملات Wameed-LLM لتوافق مكتبة Transformers بتسمية موحّدة
- The `generate` implementation was rewritten, inheriting from the GenerationMixin class / إعادة كتابة generate بالوراثة من صنف GenerationMixin
- 🔥 Support for popular third-party ecosystems such as llama.cpp, vllm and ollama / دعم الأنظمة الخارجية الشهيرة مثل llama.cpp وvllm وollama
- Code and directory structure normalised / توحيد بنية الشيفرة والمجلدات
- Vocabulary markers changed from `<s></s>` to `<|im_start|><|im_end|>` / تغيّرت وسوم المفردات من <s></s> إلى <|im_start|><|im_end|>

```text
To stay compatible with the third-party inference frameworks llama.cpp and vllm,
this update comes at a considerable cost.
Models trained before 2025-04-26 can no longer be loaded and inferred directly.
Because Llama-style positional encoding differs from wameed, the QK values change
after mapping; the older wameed2 models were recovered by weight mapping plus a
fine-tuning calibration of the QKVO linear layers.
After this update the whole `wameed-v1` family is no longer maintained and is taken
down from the repository.

للحفاظ على التوافق مع llama.cpp وvllm يدفع هذا التحديث ثمنًا باهظًا: لم يعد ممكنًا تحميل
النماذج القديمة قبل 2025-04-26 والاستدلال بها مباشرة، ولأن ترميز المواضع في Llama يختلف عن
wameed تتغيّر قيم QK بعد إعادة الخرائط، وقد استُعيدت نماذج wameed2 القديمة عبر خريطة
الأوزان إضافةً إلى معايرة طبقات QKVO الخطية. لن يتم دعم عائلة wameed-v1 بعد هذا التحديث وستُزال من المستودع.
```

</details>

<details>
<summary> <b>More...</b> </summary>

**2025-02-09**
- A major release since the very first publication: the wameed2 Series. / إصدار كبير منذ النشر الأول: سلسلة wameed2.
- Almost the whole code base was refactored into a simpler, unified structure. / أُعيد هيكلة معظم الشيفرة في بنية موحّدة أوضح.
  For compatibility with the old code, see [🔗 old repository contents 🔗](https://github.com//wameed/tree/6e9cd28ef9b34a0a10afbdf6f59e65cb6e628efb). / وللحاجة التوافقية مع الشيفرة القديمة راجع محتوى المستودع القديم.
- No more manual data preprocessing; a unified `jsonl` dataset format ends the messy dataset downloads. / لا حاجة لمعالجة البيانات يدويًا، وتنسيق jsonl الموحّد ينهي فوضى تنزيل المجموعات.
- The wameed2 series is clearly better than Wameed-V1. / سلسلة wameed2 أفضل بوضوح من Wameed-V1.
- Small fixes: more standard kv-cache handling, the MoE load-balancing loss is taken into account, etc. / إصلاحات صغيرة: معالجة kv-cache أكثر معيارية ومراعاة خسارة توازن الحمل في MoE وغيرها.
- A recipe for migrating the model to private datasets (medical model, self-cognition samples). / وصفة لتحويل النموذج إلى بيانات خاصة (نموذج طبي وأمثلة التعرّف على الذات).
- The pretrain set was slimmed down and its quality raised, greatly shortening personal training time — 2 hours on a single 3090! / اختصرت مجموعة التدريب المسبق ورُفعت جودتها فقلّ زمن التدريب الشخصي إلى ساعتين على بطاقة 3090 واحدة.
- Updated: LoRA fine-tuning leaves the peft wrapper and is implemented from scratch; DPO is implemented natively in PyTorch; white-box distillation is native too. / تحديث: LoRA بلا peft ومكتوبة من الصفر، وDPO بـ PyTorch الأصلي، والتقطير ذات الصندوق الأبيض أصلي أيضًا.
- The wameed2-DeepSeek-R1 distilled models are born! / ولدت نماذج wameed2-DeepSeek-R1 المقطَّرة.
- wameed2 has a decent command of English! / تمتلك wameed2 قدرًا معقولًا من الإنجليزية.
- Updated benchmark results of wameed2 versus third-party models on more LLM leaderboards. / تحديث نتائج المقارنة على لوحات صدارة أوسع بين wameed2 والنماذج الأخرى.

**2024-10-05**
- Wameed-LLM gained multimodal ability — vision. / أضاف Wameed-LLM قدرة متعددة الوسائط وهي الرؤية.
- See the upstream twin project [wameed-V](https://github.com//wameed-v) for details! / راجع المشروع التوأم الأصلي wameed-V للتفاصيل.

**2024-09-27**
- pretrain dataset preprocessing changed on 09-27: to keep the text intact, the `.bin` preprocessed format is dropped (a small loss in training speed). / تغيّرت معالجة بيانات pretrain في 09-27: الحفاظ على النص كاملًا تمهينًا، مع ترك صيغة .bin المسبقة المعالجة (تباطؤ طفيف).
- The preprocessed pretrain file is now named pretrain_data.csv. / ملف pretrain المعالج اسمه الآن pretrain_data.csv.
- Some redundant code was deleted. / حُذفت شيفرة زائدة.

**2024-09-17**
- Updated the wameed-v1-moe model. / تحديث نموذج wameed-v1-moe.
- To avoid ambiguity, mistral_tokenizer is no longer used; the custom wameed_tokenizer is used everywhere. / لتجنّب اللبس لم يُستخدم mistral_tokenizer بل المُرمِّز المخصص wameed_tokenizer في كل مكان.

**2024-09-01**
- Updated the wameed-v1 (108M) model with wameed_tokenizer, 3 pretrain epochs + 10 SFT epochs for better training and stronger performance. / تحديث نموذج wameed-v1 (108M) باستخدام wameed_tokenizer مع 3 جولات تدريب مسبق و10 جولات SFT لأداء أفضل.
- The project is deployed on a ModelScope Studio, where you can try it online: / نُشر المشروع على ModelScope Studio ويمكن تجربته هناك:
- [🔗ModelScope live demo 🔗](https://www.modelscope.cn/studios//wameed) / تجربة مباشرة على ModelScope

**2024-08-27**
- First open-source release of the project. / الإصدار مفتوح المصدر الأول للمشروع.

</details>

---

# 📌 Quick Start / البدء السريع

<details>
<summary>My hardware and software setup (for reference) / إعدادي البرمجي والعتادي (للاستئناس)</summary>

* CPU: Intel(R) Core(TM) i9-10980XE CPU @ 3.00GHz
* RAM: 128 GB
* GPU: NVIDIA GeForce RTX 3090 (24GB) * 8
* Ubuntu==20.04
* CUDA==12.2
* Python==3.10.16
* [requirements.txt](./requirements.txt)

</details>

## Step 0 / الخطوة 0

```bash
# Clone the Wameed-LLM repository and install the dependencies / استنسخ مستودع Wameed-LLM وثبّت الاعتماديات
git clone --depth 1 https://github.com/your_username/wameed-llm
cd wameed-llm && pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

## Ⅰ 🚀 Model Inference / استدلال النموذج

### 1' Download the model / تحميل النموذج

In the project root directory / في المجلد الجذر للمشروع:
```bash
# Method 1 / الطريقة الأولى
modelscope download --model /wameed-3 --local_dir ./wameed-3
# Method 2 / الطريقة الثانية
git clone https://huggingface.co//wameed-3
```

### 2' CLI inference / الاستدلال عبر سطر الأوامر

```bash
# Method 1: use the Transformers-format model / الطريقة الأولى: استخدام نموذج بصيغة Transformers
python eval_llm.py --load_from ./wameed-3
# Method 2: use the PyTorch model (make sure the weights exist under ./out) / الطريقة الثانية: استخدام نموذج PyTorch (تأكد من وجود الأوزان في ./out)
python eval_llm.py --load_from ./model --weight full_sft
```

### 3' (optional) WebUI / واجهة ويب اختيارية

```bash
# You may need `python>=3.10`; install it with `pip install streamlit` / قد تحتاج python>=3.10 وثبّته بـ pip install streamlit
# ⚠️ Copy the transformers-format model folder into ./scripts/ first (e.g. cp -r wameed-3 ./scripts/wameed-3); web_demo scans that folder for sub-folders containing weights and errors out if none exists / يجب أولًا نسخ مجلد نموذج transformers إلى scripts/، فسكريبت web_demo يفحص هذا المجلد بحثًا عن مجلدات فرعية تحوي الأوزان ويخطئ إن لم توجد
cd scripts && streamlit run web_demo.py
```

### 4' (optional) Third-party inference frameworks / أطر استدلال خارجية اختيارية

```bash
# ollama
ollama run /wameed-3
# vllm
vllm serve /path/to/model --served-model-name "wameed"
```

## Ⅱ 🛠️ Model Training / تدريب النموذج

<details>
<summary>Note: check the backends available to Torch first / ملاحظة: تحقق أولًا من الخلفيات المتاحة في Torch</summary>

```python
import torch
print(torch.cuda.is_available())
```

If you plan to train with CUDA, first confirm that the environment really sees the GPU.  
إن كنت تنوي التدريب بـ CUDA فتأكد أولًا أن البيئة تعرّف على بطاقة الرسومات فعلًا.  
If `cuda` is unavailable you can still run on `CPU` or `MPS` according to your device, but speed and compatibility will differ enormously.  
وإن لم يكن cuda متاحًا يمكنك التشغيل على CPU أو MPS حسب جهازك، لكن السرعة والتوافق يختلفان كثيرًا.  
To install or change the PyTorch version, see [torch_stable](https://download.pytorch.org/whl/torch_stable.html) and [this link](https://blog.csdn.net/weixin_45456738/article/details/141029610?ops_request_misc=&request_id=&biz_id=102&utm_term=%E5%AE%89%E8%A3%85torch&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-2-141029610.nonecase&spm=1018.2226.3001.4187)  
ولتثبيت إصدار PyTorch أو تغييره راجع الرابط السابق

</details>

### 1' Download the data / تحميل البيانات

Download the files you need from the [dataset link](https://www.modelscope.cn/datasets//wameed_dataset/files) below and put them into the `./dataset` directory  
حمّل الملفات اللازمة من رابط مجموعات البيانات أدناه وضعها في مجلد dataset

> Currently only `pretrain_t2t_mini.jsonl` and `sft_t2t_mini.jsonl` are needed to reproduce the `Wameed-LLM Zero` chat model quickly. / حاليًا يكفي تنزيل pretrain_t2t_mini.jsonl وsft_t2t_mini.jsonl لإعادة إنتاج نموذج الحوار Wameed-LLM Zero بسرعة.
More combinations are listed below, so you can pick the one that fits your task and GPU resources. / تُدرج أدناه تركيبات متعددة لتختار ما يناسب مهمتك وموارد بطاقتك.

### 2' Start training / ابدأ التدريب

<details>
<summary>💡 Pause & resume with checkpoints / الإيقاف والاستئناف بنقاط التوقف</summary>

Every training script supports checkpointing; adding `--from_resume 1` makes it detect and restore the progress automatically:  
جميع سكريبتات التدريب تدعم حفظ نقاط التوقف، وإضافة المعامل --from_resume 1 تجعلها تكتشف الحالة وتستأنف تلقائيًا:

```bash
python train_pretrain.py --from_resume 1
python train_full_sft.py --from_resume 1
# ...
```

**Notes on resuming / ملاحظات حول الاستئناف:**
- Training automatically saves a full checkpoint (model, optimizer, progress…) under `./checkpoints/` / يحفظ التدريب تلقائيًا نقطة توقف كاملة (النموذج والمُحسِّن والتقدّم) في مجلد checkpoints
- Checkpoint file name: `<weight>_<dim>_resume.pth` (e.g. `full_sft_512_resume.pth`) / اسم ملف نقطة التوقف: وزن_بُعد_resume.pth
- Resuming across a different GPU count is supported (the step is adjusted automatically) / يدعم الاستئناف بعدد مختلف من البطاقات (تُضبط الخطوات تلقائيًا)
- Continuous wandb logging is supported (the same run is resumed automatically) / يدعم استمرارية سجل wandb باستئناف نفس التشغيل تلقائيًا

> Handy for long or unstable runs — an interruption will not lose your progress / مفيد للتدريب الطويل أو غير المستقر، فلا يضيع التقدم عند الانقطاع

</details>

#### 2.1 Pretraining (required) / التدريب المسبق (مطلوب)

```bash
cd trainer && python train_pretrain.py
```

> After training you get `out/pretrain_*.pth` as the output weight (`*` is the model dimension, `768` by default) / بعد التدريب تحصل على out/pretrain_*.pth كوزن ناتج، حيث * يمثل بُعد النموذج وافتراضيًا 768

#### 2.2 Instruction fine-tuning (required) / ضبط التعليمات (مطلوب)

```bash
cd trainer && python train_full_sft.py
```

> After training you get `out/full_sft_*.pth` as the output weight (`full` means full-parameter fine-tuning) / بعد التدريب تحصل على out/full_sft_*.pth كوزن ناتج، وكلمة full تعني ضبط جميع المعاملات

#### 2.3 Test the trained model (optional) / اختبار النموذج المدرَّب (اختياري)

Make sure the `*.pth` files you want to test are in `./out/`; you can also download my trained `*.pth` weights [here](https://www.modelscope.cn/models//wameed-3-pytorch/files).  
تأكد من أن ملفات *.pth المراد اختبارها موجودة في مجلد out، ويمكنك أيضًا تنزيل أوزاني المدرّبة من الرابط المذكور.

```bash
python eval_llm.py --weight full_sft
```

> `--weight` selects the weight-name prefix, e.g. `pretrain`, `full_sft`; for more parameters read `eval_llm.py` directly / يحدد --weight بادئة اسم الوزن مثل pretrain وfull_sft، ولمزيد من المعاملات راجع eval_llm.py

<details>
<summary>Note: other things to know / ملاحظات أخرى</summary>

1. All training scripts are native PyTorch implementations and support multi-GPU acceleration. / جميع سكريبتات التدريب مكتوبة بـ PyTorch الأصلي وتدعم التسريع متعدد البطاقات.

2. If your machine has `N (N > 1)` GPUs, start single-node `N`-GPU training (DDP, and it can extend to multi-node) like this: / إن كان جهازك يملك N بطاقة رسومية (N>1) فابدأ تدريب DDP على نفس الجهاز بالطريقة التالية، وهو يتمدّد إلى عدة أجهزة:

```bash
torchrun --nproc_per_node N train_xxx.py
```

3. You can enable wandb to log the training process if needed. / يمكنك تفعيل wandb لتسجيل سير التدريب عند الحاجة.

```bash
... train_xxx.py --use_wandb
```
Since June `2025`, direct WandB access is usually blocked on networks in China, so Wameed-LLM now defaults to [SwanLab](https://swanlab.cn/) for training visualisation; its API is basically compatible with WandB — usually replacing `import wandb` with `import swanlab as wandb` is enough and the other calls stay the same.  
منذ يونيو 2025 غالبًا لا يمكن الوصول المباشر إلى WandB، لذلك يعتمد Wameed-LLM افتراضيًا على SwanLab لتصور التدريب، وواجهته متوافقة تقريبًا مع WandB؛ يكفي عادة استبدال import wandb بـ import swanlab as wandb دون تغيير بقية الاستدعاءات.

</details>

---

# 📌 Data Introduction / مقدمة البيانات

## Ⅰ Tokenizer

A tokenizer can be roughly seen as the “dictionary” an LLM reads: it maps natural language to token ids and decodes token ids back into text; the project also ships `train_tokenizer.py` as a vocabulary-training example. Retraining the tokenizer is not recommended, because once the vocabulary and the splitting rules change, compatibility with the model weights, the data format, the inference API and the community ecosystem all drop, and the model spreads less easily. The tokenizer also affects per-token metrics such as PPL, so when comparing across tokenizers, BPB (Bits Per Byte) is usually more meaningful — see [this article](https://skeptric.com/perplexity/).
يمكن اعتبار الـ tokenizer بمثابة «قاموس» يستخدمه النموذج اللغوي: يحوّل اللغة الطبيعية إلى معرّفات رموز ويعيد فكّها إلى نص؛ ويوفّر المشروع أيضًا train_tokenizer.py كمثال لتدريب المفردات. لا يُنصح بإعادة تدريب المُرمِّز، لأن تغيير المفردات وقواعد التقطيع يُضعف توافق الأوزان وصيغة البيانات وواجهة الاستدلال ومنظومة المجتمع، كما يؤثر على مقاييس مثل PPL؛ لذلك يُعد BPB أنفع عند المقارنة بين المرمّزات.
For small models like Wameed-LLM the vocabulary size also directly drives the share of parameters in the embedding and output layers, so keeping the vocabulary slim is usually the better trade-off.
بالنسبة للنماذج الصغيرة مثل Wameed-LLM يؤثر حجم المفردات مباشرة على نسبة المعاملات في طبقتي التضمين والإخراج، لذا يبقى الاختيار الأنسب غالبًا هو مفردات مختصرة.

<details>
<summary>Tokenizer introduction / مقدمة عن المُرمِّز</summary>

The vocabulary lengths of the tokenizers of strong third-party open models such as Yi, Qwen2, ChatGLM, Mistral and Llama 3 are:

أطراف مفردات المرمّزات في النماذج المفتوحة المصدر القوية الخارجية مثل Yi وQwen2 وChatGLM وMistral وLlama 3 كما يلي:

<table>
  <tr><th>Tokenizer / المرمّز</th><th>Vocab size / حجم المفردات</th><th>Origin / المصدر</th></tr>
  <tr><td>Yi</td><td>64,000</td><td>01.AI (China / الصين)</td></tr>
  <tr><td>Qwen2</td><td>151,643</td><td>Alibaba Cloud (China / الصين)</td></tr>
  <tr><td>ChatGLM</td><td>151,329</td><td>Zhipu AI (China / الصين)</td></tr>
  <tr><td>Mistral</td><td>32,000</td><td>Mistral AI (France / فرنسا)</td></tr>
  <tr><td>Llama 3</td><td>128,000</td><td>Meta (USA / الولايات المتحدة)</td></tr>
  <tr><td>Wameed-LLM</td><td>6,400</td><td>Custom / مخصص</td></tr>
</table>

> To avoid ambiguity with older releases and to keep the overall size under control, the mainline now uses only `wameed_tokenizer`; the `mistral_tokenizer` variant is no longer maintained. / لتجنّب اللبس مع الإصدارات القديمة وضبط الحجم، يستخدم الخط الرئيسي wameed_tokenizer فقط ولم يعد إصدار mistral_tokenizer مدعومًا.

Although `wameed_tokenizer` has only `6400` entries and encodes less efficiently than Chinese-friendly tokenizers such as `qwen2` or `glm`, it shrinks the embedding and output layers dramatically, which suits the size budget of small models like Wameed-LLM. In practice this tokenizer has not caused noticeable failures on rare words and stays stable enough to use, so the mainline keeps a single vocabulary instead of forked variants.

رغم أن wameed_tokenizer يملك 6400 مدخلًا فقط وأن كفاءته في الترميز أقل من المرمّزات المهتمة بالصينية مثل qwen2 وglm، فإنه يقلّص بشدة طبقتي التضمين والإخراج بما يناسب حجم نماذج Wameed-LLM الصغيرة. وعمليًا لم تُسبّب هذه المفردات فشلًا ملحوظًا في فك الكلمات النادرة وما زالت مستقرة، لذا يواصل الخط الرئيسي استخدام مفردات واحدة بدل فروع متعددة.

</details>

## Ⅱ Pretrain data / بيانات التدريب المسبق

The current mainline pretraining data of `Wameed-3` is `pretrain_t2t.jsonl` / `pretrain_t2t_mini.jsonl`.  
بيانات التدريب المسبق الحالية للخط الرئيسي Wameed-3 هي pretrain_t2t.jsonl وpretrain_t2t_mini.jsonl.
Both files are already prepared in a unified `text -> next token prediction` format, aiming to balance the following on modest compute:  
الملفان جاهزان بتنسيق موحّد «نص ← توقع الرمز التالي» ليساويا بين ما يلي بقدرة حوسبة محدودة:

- Text quality. / جودة النص.
- Length distribution. / توزيع الأطوال.
- Mixed Chinese–English ability. / القدرة على مزج الصينية والإنجليزية.
- Template continuity with the later SFT / Tool Calling / RLAIF stages. / توافق القوالب مع مراحل SFT واستدعاء الأدوات وRLAIF لاحقًا.

Sources include, but are not limited to, general text corpora, cleaned dialogue corpora, distilled supplementary corpora and various datasets with **permissive open licences**; the mainline data goes through cleaning, deduplication, length control and format unification before training. Main sources: [Jiangshu dataset / مجموعة بيانات Jiangshu](https://www.modelscope.cn/datasets/deepctrl/deepctrl-sft-data), [Magpie-Align](https://www.modelscope.cn/organization/Magpie-Align) and other public sources.

تشمل المصادر مدوّنات النص العام وبيانات الحوار المنظمة وبيانات التقطير التكميلية ومجموعات مفتوحة برخص متساهلة؛ تُنظَّف البيانات وتُزال منها التكرارات وتُضبط أطوالها وتُوحَّد صيغتها قبل التدريب. أبرز المصادر: Jiangshu وMagpie-Align وغيرها.

Where:

- `pretrain_t2t_mini.jsonl` is better suited for a quick reproduction; / مجموعة pretrain_t2t_mini.jsonl أنسب لإعادة الإنتاج السريع.
- `pretrain_t2t.jsonl` is better suited for full training of the `Wameed-3` mainline model. / مجموعة pretrain_t2t.jsonl أنسب للتدريب الكامل للنموذج الرئيسي.

The file format is / صيغة الملف هي

```jsonl
{"text": "如何才能摆脱拖延症？治愈拖延症并不容易，但以下建议可能有所帮助。"}
{"text": "清晨的阳光透过窗帘洒进房间，桌上的书页被风轻轻翻动。"}
{"text": "Transformer 通过自注意力机制建模上下文关系，是现代大语言模型的重要基础结构。"}
```

## Ⅲ SFT data / بيانات الضبط الخاضع للإشراف

The current mainline SFT data of `Wameed-3` is `sft_t2t.jsonl` / `sft_t2t_mini.jsonl`. Compared with the earlier `sft_512 / sft_1024 / sft_2048` recipes, the current version stresses:

البيانات الحالية لمرحلة SFT في Wameed-3 هي sft_t2t.jsonl وsft_t2t_mini.jsonl، وبالمقارنة مع خطط sft_512 / sft_1024 / sft_2048 السابقة فإن النسخة الحالية تؤكّد على:

- One shared template; / قالب موحّد.
- Mixed training that fits dialogue + thinking tags + Tool Calling; / تدريب مشترك يناسب الحوار ووسوم التفكير واستدعاء الأدوات.
- Fewer preprocessing forks, so reproduction is cheaper. / تقليل فروع معالجة البيانات ليكون إعادة الإنتاج أرخص.

Its sources include, but are not limited to, high-quality instruction-following data, public dialogue data, model-distilled synthetic data and licence-friendly open datasets; before entering the `t2t` mainline everything is converted into the multi-turn dialogue format used by this repository. The mainline also contains a lot of synthetic data — for example about `100k` `tool call` samples I synthesised with `qwen3-4b` and `reasoning` data from the `qwen3` family. Key community sources: [Jiangshu dataset / مجموعة بيانات Jiangshu](https://www.modelscope.cn/datasets/deepctrl/deepctrl-sft-data), [Magpie-Align](https://www.modelscope.cn/organization/Magpie-Align), [R1-Distill-SFT](https://www.modelscope.cn/datasets/AI-ModelScope/R1-Distill-SFT), [COIG](https://huggingface.co/datasets/BAAI/COIG), [Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT) and others. Published versions keep the data provenance and processing chain compatible with the corresponding open-source licence obligations, respecting Apache-2.0, CC-BY-NC-2.0 and related terms.

تشمل مصادرها بيانات تعليمات عالية الجودة وحوارات عامة وبيانات مولّدة بالتقطير ومجموعات مفتوحة متوافقة مع الرخص؛ وتُحوَّل كلها إلى صيغة الحوار متعدد الأدوار المستخدمة في هذا المستودع قبل دخول الخط الرئيسي t2t. يتضمن الخط الرئيسي قدرًا كبيرًا من البيانات الاصطناعية، مثل نحو 100 ألف عيّنة tool call ولدتها بنفسي باستخدام qwen3-4b وبيانات reasoning من سلسلة qwen3. وأبرز مصادر المجتمع: Jiangshu وMagpie-Align وR1-Distill-SFT وCOIG وStep-3.5-Flash-SFT وغيرها. تحرص النسخ المنشورة على توافق مصدر البيانات وسلسلة المعالجة مع التزامات الرخص، مع احترام Apache-2.0 وCC-BY-NC-2.0 ونحوها.

Where:

- `sft_t2t_mini.jsonl`: good for quickly training the chat model; / مناسبة لتدريب نموذج الحوار بسرعة.
- `sft_t2t.jsonl`: good for fully reproducing the mainline release; / مناسبة لإعادة إنتاج النسخة الرئيسية بالكامل.
- `toolcall` ability is already merged into the mainline SFT data. / قدرة استدعاء الأدوات مدمجة بالفعل في بيانات SFT الرئيسية.

All SFT files use the same format (covering dialogue data and Tool Use data) / جميع ملفات SFT بنفس الصيغة (وتشمل بيانات الحوار واستخدام الأدوات)

```jsonl
{
    "conversations": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"},
        {"role": "user", "content": "再见"},
        {"role": "assistant", "content": "再见！"}
    ]
}
{
    "conversations": [
        {"role": "system", "content": "# Tools ...", "tools": "[...]"},
        {"role": "user", "content": "把'你好世界'翻译成english"},
        {"role": "assistant", "content": "", "tool_calls": "[{\"name\":\"translate_text\",\"arguments\":{\"text\":\"你好世界\",\"target_language\":\"english\"}}]"},
        {"role": "tool", "content": "{\"translated_text\":\"Hello World\"}"},
        {"role": "assistant", "content": "Hello World"}
    ]
}
```

## Ⅳ RL data / بيانات التعلم المعزز

The current mainline RL data of `Wameed-LLM` is `dpo.jsonl`, sampled from [DPO-En-Zh-20k](https://huggingface.co/datasets/llamafactory/DPO-En-Zh-20k).  
بيانات RL الحالية في الخط الرئيسي هي dpo.jsonl، وقد أُخذت بالعَيّنة من مجموعة DPO-En-Zh-20k.

The mainline reassembles these samples into the preference-learning format used by this repository, for the reward-model or preference-optimisation stage; `chosen` is the preferred answer and `rejected` the weaker one.  
يُعاد تنظيم هذه العيّنات في صيغة تعلّم التفضيلات المستخدمة في المستودع لمرحلة نموذج المكافأة أو تحسين التفضيلات؛ حيث chosen هي الإجابة المفضّلة وrejected هي الأضعف.

The `dpo.jsonl` format is / صيغة dpo.jsonl هي

```json
{
  "chosen": [
    {"content": "Q", "role": "user"}, 
    {"content": "good answer", "role": "assistant"}
  ], 
  "rejected": [
    {"content": "Q", "role": "user"}, 
    {"content": "bad answer", "role": "assistant"}
  ]
}
```

Besides that, the other RL files keep the SFT format: they are usually filtered from the SFT data by total length and number of turns, with the last `assistant` slot left empty so the rollout stage can continue it.  
أما بقية ملفات RL فتبقى بنفس صيغة SFT، وعادة تُنتقى من بيانات SFT حسب الطول الإجمالي وعدد الأدوار، ويُترك موضع assistant الأخير فارغًا ليُكملها مرحلة rollout.

## Ⅴ Wameed-LLM training datasets / مجموعات بيانات تدريب Wameed-LLM

> [!NOTE]
> The core datasets needed by the current mainline are already open-sourced, so you do not have to preprocess huge corpora yourself and avoid duplicated data work.  
> مجموعات البيانات الأساسية المطلوبة في الخط الرئيسي منشورة بالفعل، فلا حاجة لمعالجة مجموعات ضخمة بنفسك ولا لتكرار أعمال معالجة البيانات.

Wameed-LLM training dataset download: / روابط تنزيل بيانات التدريب [ModelScope](https://www.modelscope.cn/datasets//wameed_dataset/files) | [HuggingFace](https://huggingface.co/datasets//wameed_dataset/tree/main)

> No need to clone everything; download only the files you need. / لا حاجة لاستنساخ كل شيء، نزّل الملفات التي تحتاجها فقط.

Put the downloaded dataset files into the `./dataset/` directory (✨ marks the recommended/required ones)  
ضع ملفات البيانات المنزّلة في مجلد dataset (الرمز ✨ يوضح العناصر الموصى بها)

```bash
./dataset/
├── agent_rl.jsonl (86MB)
├── agent_rl_math.jsonl (18MB)
├── dpo.jsonl (53MB)
├── pretrain_t2t_mini.jsonl (1.2GB, ✨)
├── pretrain_t2t.jsonl (10GB)
├── rlaif.jsonl (24MB, ✨)
├── sft_t2t_mini.jsonl (1.6GB, ✨)
└── sft_t2t.jsonl (14GB)
```

<details>
<summary>Note: short introduction of each dataset / ملاحظات: تعريف كل مجموعة بيانات</summary>

* `agent_rl.jsonl` -- mainline Agentic RL training data, used by `train_agent.py` for multi-turn Tool-Use / CISPO / GRPO training / بيانات التدريب الرئيسية لتدريب الوكيل بالتعزيز، تُستخدم في train_agent.py للتدريب متعدد الأدوار على استخدام الأدوات مع CISPO / GRPO
* `agent_rl_math.jsonl` -- pure-math supplement for Agentic RL, suited to multi-turn reasoning / tool use with a final verifiable target (used for RLVR) / بيانات رياضية إضافية لتدريب الوكيل، تناسب الاستدلال متعدد الأدوار مع هدف نهائي قابل للتحقق (تُستخدم لـ RLVR)
* `dpo.jsonl` -- preference data for the RLHF stage (DPO) / بيانات التفضيل لمرحلة RLHF (DPO)
* `pretrain_t2t_mini`✨ -- lightweight pretraining data for `wameed-3`, good for a quick reproduction (`max_seq_len≈768` recommended) / بيانات تدريب مسبق خفيفة مناسبة لإعادة الإنتاج السريع (يُنصح بـ max_seq_len≈768)
* `pretrain_t2t` -- mainline pretraining data for `wameed-3` (`max_seq_len≈380` recommended) / بيانات التدريب المسبق الرئيسية للخط الرئيسي (يُنصح بـ max_seq_len≈380)
* `rlaif.jsonl`✨ -- RLAIF dataset used to train PPO / GRPO / CISPO and similar RL algorithms / مجموعة بيانات RLAIF تُستخدم لتدريب خوارزميات PPO وGRPO وCISPO
* `sft_t2t_mini.jsonl`✨ -- lightweight SFT data for `wameed-3` (used to train the Zero model quickly), `max_seq_len≈768` recommended, already mixed with some Tool Call samples / بيانات SFT خفيفة تُستخدم لتدريب نموذج Zero بسرعة، يُنصح بـ max_seq_len≈768، وتحتوي بالفعل على عينات Tool Call
* `sft_t2t.jsonl` -- mainline SFT data for `wameed-3`, suited to a full reproduction and also mixed with Tool Call samples / بيانات SFT الرئيسية مناسبة لإعادة الإنتاج الكاملة وتحتوي كذلك على عينات Tool Call


The training parameter `max_seq_len` currently means a token length, not an absolute character count.  
المعامل max_seq_len يشير حاليًا إلى طول بالرموز وليس عدد أحرف مطلقًا.
This project's tokenizer gives roughly `1.5~1.7 characters/token` on Chinese text and `4~5 characters/token` on pure English; the ratio fluctuates with the data distribution.  
يعطي المُرمِّز نحو 1.5~1.7 حرف لكل رمز في النص الصيني و4~5 حرف في الإنجليزية، وتتفاوت النسبة حسب توزيع البيانات.
For the “max length” written in the dataset names, characters are meant; a 100-character string converts roughly to `100/1.5≈67` tokens.  
أما «أقصى طول» في أسماء المجموعات فهو بالأحرف؛ فعينة من 100 حرف تعادل تقريبًا 67 رمزًا.

For example: / أمثلة:

* Chinese: `白日依山尽` (5 characters) may be split into 4 tokens: [`白日`,`依`,`山`,`尽`]; / صينية: عبارة من 5 أحرف قد تُقسَّم إلى 4 رموز
* English: `The sun sets in the west` (24 characters) may be split into 6 tokens: [`The `,`sun `,`sets `,`in `,`the`,`west`] / إنجليزية: عبارة من 24 حرفًا قد تُقسَّم إلى 6 رموز

The “recommended settings” give a rough estimate of the maximum token length for each dataset.  
تعطي «الإعدادات الموصى بها» تقديرًا تقريبيًا لأقصى طول بالرموز لكل مجموعة.
Keep in mind that `max_seq_len` can be tuned aggressively, conservatively or in between, because neither a larger nor a smaller value avoids side effects: some samples become shorter than `max_seq_len` and waste compute on padding, others are longer and get truncated semantically.
اعلم أن max_seq_len قابل للضبط بعدوانية أو بحذر أو بتوازن، فكلٌّ من تكبيره وتصغيره له آثار جانبية: بعض العينات تصير أقصر من الحد فتُهدر الحوسبة في الحشو، وأخرى تُبتَر في المعنى.

Just find the balance between compute efficiency and semantic completeness.  
فقط ابحث عن التوازن بين كفاءة الحوسبة وكمال المعنى.

</details>


![dataset](./images/dataset.jpg)

> Sketch of the Wameed-LLM mainline training-data composition and recommended combinations  
> رسم توضيحي لتركيب بيانات تدريب الخط الرئيسي في Wameed-LLM والتوليفات الموصى بها

<details>
<summary>Notes & recommended training plan / ملاحظات وخطة التدريب الموصى بها</summary>

* For `wameed-3` the mainline recommends the staged combination `pretrain_t2t` + `sft_t2t` + `rlaif/agent_rl`. / للخط الرئيسي wameed-3 يُنصح بالتدريب المرحلي pretrain_t2t + sft_t2t + rlaif/agent_rl.

* To get a Zero model from scratch as fast as possible, use `pretrain_t2t_mini.jsonl` + `sft_t2t_mini.jsonl`. / للحصول على نموذج Zero من الصفر بأسرع وقت استخدم pretrain_t2t_mini.jsonl + sft_t2t_mini.jsonl.

* Friends with some compute budget or who care about quality are recommended to reproduce `wameed-3` fully; those with a single GPU or who mainly want a fast reproduction are strongly advised to use the mini combination. / من يملك قدرة حوسبة أو يهتم بالجودة يُنصح بإعادة إنتاج wameed-3 كاملة، ومن يملك بطاقة واحدة أو يريد سرعة إعادة الإنتاج يُنصح بقوة بالتوليفة المصغّرة.

* `sft_t2t / sft_t2t_mini` already contain Tool Call data, so a separate supervised Tool-Calling round is usually unnecessary. / تحتوي sft_t2t / sft_t2t_mini بالفعل على بيانات Tool Call لذا لا حاجة غالبًا لجولة ضبط مستقلة لاستدعاء الأدوات.

</details>

# 📌 Model / النموذج

## Architecture / البنية

`wameed-3` Dense uses a Transformer decoder-only structure whose configuration is aligned with the `Qwen3` ecosystem, making conversion to `transformers / llama.cpp / ollama / vllm` easy:  
يستخدم wameed-3 Dense بنية Transformer فكالتشفير فقط، وقد وُفّقت إعداداتها مع منظومة Qwen3 ليسهل تحويلها إلى الأنظمة الخارجية.

* Pre-Norm with RMSNorm. / Pre-Norm مع RMSNorm.
* SwiGLU activation. / تفعيل SwiGLU.
* RoPE rotary positional encoding with YaRN extrapolation support. / ترميز مواضع دوّار RoPE مع دعم استقراء YaRN.
* `q_heads=8`, `kv_heads=4`, `max_position_embeddings=32768`, `rope_theta=1e6`. / قيم المعاملات كما هو موضح.

`wameed-3-moe` extends the same structure with MoE feed-forward layers and is compatible with `Qwen3-MoE`-style configuration (shared expert removed).  
يمتد wameed-3-moe بنفس البنية مع طبقات MoE، ويتوافق مع إعدادات Qwen3-MoE بعد إزالة الخبير المشترك.

* The current default is `4 experts / top-1 routing`, gaining more capacity for fewer activated parameters. / الإعداد الافتراضي الحالي 4 خبراء / توجيه top-1 للحصول على سعة أكبر بمعاملات مُفعّلة أقل.
* Adding more experts usually makes real runtimes far slower than a dense model of the same size, which looks counter-intuitive next to “MoE is faster for inference”; it is natural, though, because training buckets tokens per expert and runs a forward pass for each bucket, so the kernel launch and scheduling overhead of native training grows sharply. It needs MoE kernel-fused libraries such as Triton-based custom kernels, `DeepSpeed-MoE` or `Megatron-LM` to be optimised. This project still wants to keep native PyTorch generality, so the design is a practical compromise: with the current implementation the sweet spot `4 experts / top-1` is only about `50%` slower than the dense model.
* زيادة الخبراء تجعل الزمن الفعلي غالبًا أعلى بكثير من نموذج كثيف بنفس الحجم، وهو ما يبدو غريبًا بجانب أن «MoE أسرع في الاستدلال»؛ والسبب أن التدريب يوزّع الرموز على الخبراء ثم يمرّ على كلٍّ منها، فتقفز تكلفة بدء النواة وجدولتها في PyTorch الأصلي. تحتاج إلى مكتبات تدعم دمج نواة MoE مثل نوى Triton المخصصة وDeepSpeed-MoE وMegatron-LM لتحصين ذلك. ومع ذلك يحتفظ المشروع بعمومية PyTorch الأصلي، فكان الحل وسطًا عمليًا: إعداد 4 خبراء / top-1 أبطأ بنحو 50% فقط من النموذج الكثيف.

Structure of the `wameed-3` series: / بنية سلسلة wameed-3 كما في الشكل:

![structure](./images/LLM-structure.jpg)
![structure-moe](./images/LLM-structure-moe.jpg)

To modify the model configuration see [./model/model_wameed.py](./model/model_wameed.py); the reference parameter versions are in the table below:  
لتعديل إعدادات النموذج راجع model/model_wameed.py، وإصدارات المعاملات المرجعية في الجدول:

| Model Name / اسم النموذج | params / المعاملات | len_vocab / المفردات | max_pos | rope_theta | n_layers / الطبقات | d_model | kv_heads | q_heads | note / ملاحظة |
|------------|--------|-----------|---------|------------|----------|---------|----------|---------|------|
| wameed-3 | 64M | 6400 | 32768 | 1e6 | 8 | 768 | 4 | 8 | Dense / كثيف |
| wameed-3-moe | 198M-A64M | 6400 | 32768 | 1e6 | 8 | 768 | 4 | 8 | 4 experts / top-1 / أربعة خبراء |
| wameed2-small | 26M | 6400 | 32768 | 1e6 | 8 | 512 | 2 | 8 | Legacy / إصدار سابق |
| wameed2-moe | 145M | 6400 | 32768 | 1e6 | 8 | 640 | 2 | 8 | Legacy / إصدار سابق |
| wameed2 | 104M | 6400 | 32768 | 1e6 | 16 | 768 | 2 | 8 | Legacy / إصدار سابق |


## Model configuration / إعداد النموذج

About the parameter configuration of LLMs, [MobileLLM](https://arxiv.org/pdf/2402.14905) provides a very representative systematic study of small models. For hundred-million-scale models like Wameed-LLM, the trade-off between `d_model` and `n_layers` is not only a parameter-allocation question; it also directly affects training stability and final quality.  
أما إعداد معاملات النماذج اللغوية فقد درست MobileLLM النماذج الصغيرة دراسة منهجية ممثلة جدًا؛ وبالنسبة لنماذج بمئات الملايين مثل Wameed-LLM فإن المفاضلة بين d_model وn_layers ليست مجرد توزيع معاملات بل تؤثر مباشرة على استقرار التدريب والنتيجة النهائية.

The current `wameed-3` mainline chooses `dim=768, n_layers=8`, which is essentially an engineering compromise: a shallower network trains faster while `dim` is not so small as to cause mode collapse, giving a relative balance of efficiency, stability and quality.  
يختار الخط الرئيسي حاليًا dim=768 وn_layers=8 وهو حل وسط هندسي: شبكات أضيق تتدرب أسرع، مع بُعد لا يصغر حتى يسبب انهيار الأنماط، فتتحقق موازنة نسبية بين السرعة والاستقرار والجودة.

<details>
<summary>See the detailed explanation / اقرأ الشرح التفصيلي</summary>

Scaling Laws often behave differently for small models than for large ones. The core parameters that decide the scale of a Transformer are mainly `d_model` and `n_layers`:  
غالبًا ما تتصرف قوانين التوسع في النماذج الصغيرة بشكل مختلف عن الكبيرة؛ وأهم العاملين في حجم معاملات Transformer هما d_model وn_layers:

* `d_model`↑ + `n_layers`↓ -> short and wide / نموذج قصير عريض
* `d_model`↓ + `n_layers`↑ -> tall and narrow / نموذج طويل ضيّق

Classical Scaling Laws stress the decisive role of data volume, parameter count and training steps and tend to downplay architectural differences; in the small-model regime this conclusion does not always hold.
تركّز قوانين التوسع الكلاسيكية على حجم البيانات وعدد المعاملات والخطوات وتُقلّل من أثر البنية، لكن هذا لا يصدق دائمًا في نطاق النماذج الصغيرة.
A core observation of MobileLLM is that, at fixed parameter count, depth matters more than width: a “deep and narrow” model learns abstract concepts more easily than a “wide and shallow” one.
من أهم ملاحظات MobileLLM أن العدد الثابت من المعاملات يجعل العمق أهم من العرض؛ فالنموذج العميق الضيّق يتعلم المفاهيم المجردة أسهل من العريض القصير.
For instance, when the parameter count is fixed at `125M` or `350M`, a slender `30~42`-layer architecture usually beats a squat one of about `12` layers, showing the same trend across commonsense reasoning, QA and reading-comprehension benchmarks.
فعند تثبيت المعاملات عند 125M أو 350M يتفوق عادة هيكل رفيع من 30~42 طبقة على هيكل قصير من نحو 12 طبقة في اختبارات الاستدلال بالمعارف العامة والأسئلة وفهم المقروء.

This matches what we observed while allocating parameters around `d_model` and `n_layers` when training Wameed-LLM. Still, “narrow” has a floor: when `d_model < 512` the disadvantage of too-small embedding dimensions grows markedly, and adding layers is often not enough to compensate for the small `d_head` under a fixed `q_head`.
يتوافق ذلك مع ملاحظاتنا أثناء توزيع المعاملات حول d_model وn_layers في تدريب Wameed-LLM. ومع ذلك فالضيق له حدٌّ أدنى: عندما يصغر d_model عن 512 تتفاقم سلبية صغر أبعاد التضمين، ولا يكفي زيادة الطبقات لتعويض صغر d_head مع q_head ثابت.
Conversely, when `d_model > 1536`, adding layers tends to be more worthwhile than simply widening further, giving a better parameter-to-quality return.
وبالعكس، عندما يتجاوز d_model قيمة 1536 تميل إضافة الطبقات إلى أن تكون أنفع من مجرد توسيع العرض.

For reference, the parameter settings of GPT-3 are:  
للمقارنة، إعدادات معاملات GPT-3 كما يلي:
![gpt3_config.png](./images/gpt3_config.png)

</details>

---

# 📌 Experiments / التجارب

## Ⅰ Training Cost / تكلفة التدريب

- **Time unit**: hours (h) / وحدة الزمن: الساعة (h)
- **Cost unit**: CNY (￥); `7￥ ≈ 1 USD` / وحدة التكلفة: اليوان الصيني؛ 7 يوانات ≈ دولار أمريكي واحد
- **3090 rental price**: about `1.3￥/h` (please check the current market price) / سعر استئجار بطاقة 3090: نحو `1.3￥/h` (يرجى مراجعة السعر الفعلي)
- **Note**: the figures below are empirical estimates for the `wameed` model on a single `3090`, meant to give a quick feel for the training barrier / ملاحظة: الأرقام أدناه تقديرات تجريبية لنموذج wameed على بطاقة 3090 واحدة، للتعرف السريع على حجم متطلبات التدريب

| Model Name | params | pretrain_t2t_mini | sft_t2t_mini | toolcall | RLAIF |
|------------|--------|-------------------|--------------|----------|-------|
| wameed-3 | 64M | ≈1.21h<br/>≈1.57￥ | ≈1.10h<br/>≈1.43￥ | ≈0.9h<br/>≈1.17￥ | ≈1.1h<br/>≈1.43￥ |
| wameed-3-moe | 198M-A64M | ≈1.69h<br/>≈2.20￥ | ≈1.54h<br/>≈2.00￥ | ≈1.26h<br/>≈1.64￥ | ≈1.54h<br/>≈2.00￥ |

---

<details>
<summary>Training cost summary & prediction / ملخص تكلفة التدريب والتوقعات</summary>

> `wameed-3`
>> `pretrain_t2t_mini` + `sft_t2t_mini`
<br/>One `3090`, `1 epoch`: about `2.31` hours, cost about `3.0` CNY / بطاقة `3090` واحدة وجولة `1 epoch`: نحو `2.31` ساعة وتكلفة نحو `3.0` يوان
<br/>Produces a `wameed-3 Zero` chat model trained completely from scratch. / ينتج نموذج حوار wameed-3 Zero مدربًا من الصفر تمامًا.

> `wameed-3-moe`
>> `pretrain_t2t_mini` + `sft_t2t_mini`
<br/>One `3090`, `1 epoch`: about `3.23` hours, cost about `4.2` CNY / بطاقة `3090` واحدة وجولة `1 epoch`: نحو `3.23` ساعة وتكلفة نحو `4.2` يوان
<br/>Quickly yields a basic conversational version of `wameed-3-moe`. / يمنح سريعًا نسخة حوار أساسية من wameed-3-moe.

> All figures above are estimates, only to give a quick feel for the training barrier. / جميع الأرقام أعلاه تقديرات للتعرف السريع على حجم متطلبات التدريب.

</details>

On a single `NVIDIA 3090`, training `wameed zero` from scratch still takes only about `2` hours, so individual developers can get started with a very low barrier. / على بطاقة `NVIDIA 3090` واحدة، لا تزال عملية تدريب wameed zero من الصفر تستغرق نحو ساعتين فقط، مما يتيح للمطوّرين الفرديين البدء بحاجز منخفض.

With a higher-spec multi-GPU setup such as `8x H100`, the total training time can be pushed down to the minute level. Offering a reproducible, approachable and continuously iterable LLM training experience at the lowest possible barrier is exactly the direction the Wameed-LLM series keeps pursuing. A low-cost quick reproduction is not a gimmick; an early Zero-style sample dialogue is kept below for reference:

على بيئة متعددة البطاقات أعلى مواصفات مثل `8x H100` يمكن ضغط زمن التدريب الكلي إلى حدّ الدقائق. إن توفير تجربة تدريب قابلة للتكرار وسهلة البدء والمستمر في التحسين بأقل حاجز ممكن هو الاتجاه الذي تحرص سلسلة Wameed-LLM على الحفاظ عليه. إعادة الإنتاج منخفضة التكلفة ليست مجرد شعار، لذلك نُبقي أدناه مثال حوار بأسلوب Zero للرجوع إليه:

```text
👶: 请介绍一下自己。
🤖️: 作为人工智能，我没有实际的生活，也没有自我意识，所以没有自己的生活。我被设计成能够帮助用户解答问题、提供信息、进行对话等。我的设计和功能是由计算机科学、机器学习、人工智能技术和算法所构建的，我通过编程和算法实现。

👶: 推荐一些杭州的特色美食吧。
🤖️: 杭州有很多美味的特色美食，比如鸡肉串、鳗鱼头、水煮鱼、豆腐脑等。这些美食都非常美味，有着独特的风味和口感，绝对是值得一试的美食。

👶: 请为我讲解“大语言模型”这个概念。
🤖️: 大语言模型是一种人工智能技术，它使用大量的文本数据来训练模型，然后在不断的迭代中不断优化模型。它的目标是根据输入的数据来生成符合特定需求的文本，这些文本可以是任何你感兴趣的主题。

👶: Introduce the history of the United States, please.
🤖️: 您提到的“Introok's the believeations of theument." 这个名字来源于中国古代的"groty of of the change."
```

Although this version already has basic conversational ability, its factual knowledge and generalisation remain limited; it is best read as an early feasibility reference for the Zero training route.
The Zero weights are saved as `full_sft_zero_768.pth` (see the Wameed-LLM model file links below); feel free to download it and try the chat quality.

ورغم أن هذا الإصدار يمتلك قدرة حوارية أساسية، فإن معرفته الوقائعية وتعميمه يظلان محدودين؛ وهو يصلح أكثر كمرجع مبكر لإمكانية مسار تدريب Zero. تُحفظ أوزان Zero في الملف `full_sft_zero_768.pth` (راجع روابط نماذج Wameed-LLM أدناه)، ويمكنك تنزيله لتجربة جودة الحوار.


---

## Ⅱ Main Training (required) / التدريب الرئيسي (إلزامي)

> Run all training scripts from the `cd ./trainer` directory / نفّذ جميع سكربتات التدريب بعد `cd ./trainer`

### 1' Pretrain / التدريب المسبق:

The first thing an LLM has to learn is to absorb as much basic knowledge and as many language regularities as possible into its parameters. Only once this step is solid can the model understand questions, organise its expressions and gradually build decent generation ability. Pretraining is essentially making the model read a huge amount of text first — encyclopedias, news, books, dialogue corpora — and learn factual knowledge, language patterns and the statistical relations between contexts from it. This stage is usually "unsupervised": humans do not have to tell the model item by item what is right or wrong; it summarises the regularities from the corpus itself and progressively builds internal representations of world knowledge and language structure.

الشيء الأول الذي يتعين على النموذج اللغوي الكبير تعلمه هو استيعاب أكبر قدر ممكن من المعرفة الأساسية وقواعد اللغة داخل معامله. فقط عندما تثبت هذه الخطوة يستطيع النموذج فهم الأسئلة وتنظيم تعبيراته وتكوين قدرة توليد محترمة تدريجيًا. جوهر التدريب المسبق هو جعل النموذج يقرأ أولًا كميات ضخمة من النصوص — موسوعات وأخبار وكتب وسجلات حوار — ليتعلم منها المعرفة الوقائعية وأنماط اللغة والعلاقات الإحصائية بين السياقات. هذه المرحلة عادة «غير خاضعة للإشراف»: لا يحتاج البشر إلى إخبار النموذج سطراً سطراً بما يصح وما يخطئ، بل يستخلص القواعد من النصوص بنفسه ويبني تمثيلات داخلية لمعارف العالم وبنية اللغة تدريجيًا.

Put bluntly, the core objective of this stage is **high-quality word chaining**. For example, given the input "秦始皇" (Qin Shi Huang), the model should be able to continue with something semantically and factually plausible such as "was the first emperor in Chinese history".

بعبارة أبسط، الهدف الأساسي للنموذج في هذه المرحلة هو **تعلّم إكمال الكلمات بجودة عالية**. فمثلًا عند إدخال «秦始皇» (تشين شي هوانغ) يجب أن يستطيع توليد تكملة متسقة مع المعنى والمعرفة العامة مثل «كان أول إمبراطور في التاريخ الصيني».

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_pretrain.py # 1 means single-GPU training; adjust it to your hardware (set >=2) / القيمة 1 تعني التدريب على بطاقة واحدة، عدّلها حسب عتادك (اضبطها >=2)
# Option 2 / الخيار 2
python train_pretrain.py
```

> By default the trained weights are saved every `save_interval` steps as `pretrain_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `pretrain_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

![pretrain_loss](./images/pretrain_loss.jpg)
> Loss curve of the `768dim` configuration during pretraining / منحنى الخسارة لإعداد `768dim` في مرحلة التدريب المسبق

```bash
# Quick sanity check of the pretrained result: / اختبار بسيط لنتيجة التدريب المسبق:
python eval_llm.py --weight pretrain

💬: 为什么天空是蓝色的
🧠: 天空之所以看起来是蓝色的，主要是因为太阳光进入大气层后，短波长的蓝光更容易被空气分子散射，因此人眼从各个方向接收到的蓝光会更多。

💬: 解释什么是机器学习
🧠: 机器学习是人工智能的一个重要分支，它通过数据训练模型，使系统能够自动学习规律，并在分类、预测、推荐、自然语言处理等任务中持续改进效果。
```

### 2' Supervised Fine-Tuning (SFT) / الضبط الخاضع للإشراف:

SFT does more than make the model "better at chatting"; it can keep injecting new knowledge, behaviour patterns and answering styles into it. In particular, an SFT corpus of `14GB` such as the current Wameed-LLM mainline is no longer simple format alignment — it is closer to a continuous reinforcement with a `mid training` character.
If pretraining is broadly reading books to build basic language ability, SFT is further refinement on higher-quality, more targeted data. On the one hand it adapts the model to multi-turn dialogue, QA, tool calling and thinking tags; on the other hand it keeps pressing specific knowledge distributions, task patterns and assistant style into the parameters.
Concretely for Wameed-LLM, the SFT stage adapts the model to the multi-turn dialogue template used in this repository. It gradually understands the `user / assistant / system / tool` role structure while further strengthening instruction following, stable answering and task completion.
The current training truncates instructions and answers by length, mainly to balance VRAM usage and training efficiency; if you later need longer context, just prepare a few long samples for incremental fine-tuning. At inference time, enabling YaRN extrapolation extends the context to 2048 and beyond without any training.

لا يقتصر الضبط الخاضع للإشراف على جعل النموذج «أحسن في الحوار»، بل يستطيع مواصلة ضخّ معارف جديدة وأنماط سلوك وأسلوب إجابة فيه. وخصوصًا عندما تبلغ بيانات SFT في الخط الرئيسي الحالي لـ Wameed-LLM حجم `14GB`، فهي لم تعد مجرد مواءمة تنسيق، بل تقترب من عملية تعزيز مستمر ذات طبيعة `mid training`.
إذا كان التدريب المسبق يعني أن يقرأ النموذج على نطاق واسع ليكوّن قدرة لغوية أساسية، فإن SFT أقرب إلى تكرير عميق على بيانات أعلى جودة وأكثر تحديدًا؛ فمن جهة يُكيّف النموذج على الحوار متعدد الأدوار والإجابة عن الأسئلة واستدعاء الأدوات ووسوم التفكير، ومن جهة أخرى يواصل ضغط توزيعات معرفية وأنماط مهام وأسلوب مساعد داخل المعاملات.
وبالتحديد في Wameed-LLM، تُكيّف مرحلة SFT النموذج مع قالب الحوار متعدد الأدوار المستخدم في المستودع، فيتفهم تدريجيًا بنية الأدوار `user / assistant / system / tool` ويقوّي في الوقت نفسه اتباع التعليمات وثبات الرد وإكمال المهمة.
يتحكم التدريب حاليًا في طول التعليمات والردود بالاقتطاع، لموازنة استهلاك الذاكرة وسرعة التدريب؛ وإذا احتجت لاحقًا سياقًا أطول يكفي تجهيز عينات طويلة قليلة لضبط تدريجي. وعند الاستدلال يتيح تفعيل استقراء YaRN تمديد السياق إلى 2048 وأكثر دون تدريب.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_full_sft.py
# Option 2 / الخيار 2
python train_full_sft.py
```

> By default the trained weights are saved every `save_interval` steps as `full_sft_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `full_sft_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

![sft_loss](./images/sft_loss.jpg)
> Loss curve of the `768dim` configuration during SFT / منحنى الخسارة لإعداد `768dim` في مرحلة الضبط الخاضع للإشراف

```bash
# Quick sanity check of the SFT result: / اختبار بسيط لنتيجة الضبط الخاضع للإشراف:
python eval_llm.py --weight full_sft

💬: 解释什么是机器学习
🧠: 机器学习是人工智能的核心技术之一，通过算法让计算机从数据中学习规律，并持续改进预测或决策效果，常见应用包括推荐系统、图像识别、语音识别和自然语言处理。

💬: 推荐一些中国的美食
🧠: 例如北京烤鸭、兰州拉面、四川火锅、广东早茶、小笼包和麻婆豆腐等，这些美食分别代表了不同地区的风味特点，也很适合作为了解中国饮食文化的入门选择。
```

## Ⅲ Other Training (optional) / التدريب الآخر (اختياري)

> Run all training scripts from the `cd ./trainer` directory / نفّذ جميع سكربتات التدريب بعد `cd ./trainer`

### 3' Knowledge Distillation (KD) / تقطير المعرفة

Distillation is broadly split into black-box and white-box. The current Wameed-LLM mainline touches both, only with different emphasis.
* **Black-box distillation**: more common, and closer to what this mainline actually does. Strictly speaking it is still supervised fine-tuning on the teacher's outputs, i.e. continued training on hard labels; it is only that with the rise of LLMs, "fine-tuning on a strong model's outputs" has been loosely grouped under distillation, hence the name black-box. What it learns is mainly the answer, the style and the behaviour pattern: the student only sees "what the teacher said", not how the teacher internally reached that judgement. High-quality answers from `DeepSeek R1` and `Qwen3`, as well as `tool call`, `reasoning` and chain-of-thought data, can all be seen as black-box distillation signals; a considerable part of the current Wameed-LLM `full_sft` data is already of this kind.
* **White-box distillation**: one step further — instead of learning only the teacher's final output, it also learns the teacher's preferences at the token-distribution level. Compared with black-box, it exploits the finer-grained distribution of the teacher's output layer, so the student acquires not just the "standard answer" but also the teacher's relative tendencies between candidate tokens. In `train_distillation.py` the current implementation starts from already-SFT weights and keeps training the student with the distributional signal provided by the teacher, which makes it a good reference for understanding the Wameed-LLM distillation flow.

التقطير ينقسم عمومًا إلى صندوق أسود وصندوق أبيض، والخط الرئيسي الحالي في Wameed-LLM يلامس الاثنين مع اختلاف التركيز.
* **التقطير الصندوق الأسود**: أكثر شيوعًا وأقرب إلى الممارسة الفعلية في هذا الخط. وبالمعنى الدقيق هو لا يزال ضبطًا خاضعًا للإشراف على مخرجات المعلّم، أي تدريبًا مستمرًا على تسميات صلبة؛ غير أنه مع انتشار النماذج اللغوية صارت طريقة «الضبط على مخرجات نموذج قوي» تُدرج بشكل فضفاض تحت التقطير، ومن هنا جاء الاسم. ما يتعلمه أساسًا هو الجواب والأسلوب ونمط السلوك: فالطالب يرى «ماذا قال المعلّم» لكنه لا يرى كيف وصل إلى هذا الحكم داخليًا. يمكن اعتبار الإجابات عالية الجودة من DeepSeek R1 وQwen3 فضلًا عن بيانات tool call وreasoning وسلسلة التفكير إشارات تقطير صندوق أسود؛ وجزء لا بأس به من بيانات full_sft الحالية في Wameed-LLM من هذا النوع.
* **التقطير الصندوق الأبيض**: خطوة أبعد، فبدل تعلّم المخرج النهائي للمعلّم فقط، يتعلم أيضًا تفضيلاته على مستوى توزيع الرموز. وبالمقارنة بالصندوق الأسود فهو يستفيد من المعلومات التوزيعية الأدق لطبقة إخراج المعلّم، فيكتسب الطالب ليس «الإجابة القياسية» فحسب بل أيضًا ميول المعلّم النسبية بين الرموز المرشحة. وفي `train_distillation.py` يبدأ التنفيذ الحالي من أوزان أنهت SFT ويواصل تدريب الطالب بإشارات التوزيع من المعلّم، لذا يصلح كمرجع لفهم مسار التقطير في Wameed-LLM.

Black-box distillation is essentially equivalent to supervised fine-tuning on the teacher-generated answers:
التقطير الصندوق الأسود يعادل في جوهره ضبطًا خاضعًا للإشراف على الإجابات المولّدة من المعلّم:
```math
\mathcal{L}_{blackbox} = \mathrm{CE}(y_{teacher}, p_{student})
```

White-box distillation usually additionally fits the teacher distribution on top of the supervised loss:
أما التقطير الصندوق الأبيض فيضيف عادةً ملاءمة توزيع المعلّم فوق خسارة الإشراف:
```math
\mathcal{L}_{whitebox} = \alpha \mathcal{L}_{CE} + (1-\alpha) T^2 \mathrm{KL}(p_t^T \parallel p_s^T)
```

The `train_distillation.py` provided in this repository is best read as a reference implementation for the white-box flow: it fully shows loading two teacher/student models, the `CE + KL` mixed loss, temperature scaling, MoE-with-dense distillation, plus checkpoint resumption and distributed training.
الملف `train_distillation.py` في المستودع يصلح كتنفيذ مرجعي لمسار الصندوق الأبيض: فهو يوضّح بالكامل تحميل نموذجي المعلّم والطالب، والخسارة المختلطة `CE + KL`، وتحجيم الحرارة، وتقطير MoE مع dense، فضلًا عن الاستئناف من نقطة التوقف والتدريب الموزّع.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_distillation.py
# Option 2 / الخيار 2
python train_distillation.py
```

### 4' LoRA (Low-Rank Adaptation)

LoRA is a common parameter-efficient fine-tuning (PEFT) method. Compared with full-parameter fine-tuning it updates only a small set of newly added parameters while keeping the original main weights frozen, so training is cheaper and it fits vertical-domain adaptation better.
Its core idea is to attach low-rank incremental branches next to the existing weight matrices and train only those low-rank parameters, transferring capability at a small cost. See `model_lora.py` and `train_lora.py`; the whole pipeline is hand-written without third-party wrappers.

LoRA طريقة شائعة للضبط الخاضع للإشراف قليل المعاملات (PEFT). وبالمقارنة مع الضبط بكامل المعاملات فهي تحدّث عددًا صغيرًا من المعاملات المضافة الجديدة وتُبقي أوزان النموذج الأصلية كما هي، لذا تكلفتها أقل ومناسبة أكثر للتكيّف مع المجالات المتخصصة.
فكرتها الأساسية هي إضافة فروع زيادات منخفضة الرتبة إلى جوار مصفوفات الأوزان الحالية وتدريب هذه المعاملات منخفضة الرتبة فقط، فتتم نقلة القدرة بتكلفة صغيرة. راجع `model_lora.py` و`train_lora.py`؛ كامل المسار مكتوب يدويًا دون تغليف من مكتبات خارجية.

```bash
# train_lora.py usually runs quite comfortably on a CPU too / عادةً ما يعمل train_lora.py بسلاسة على المعالج المركزي أيضًا
# Option 1 / الخيار 1
cd trainer && torchrun --nproc_per_node 1 train_lora.py
# Option 2 / الخيار 2
cd trainer && python train_lora.py
```

> By default the trained weights are saved every `save_interval` steps as `lora_xxx_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `lora_xxx_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)


LoRA is ideal for questions like "how to make a model quickly adapt to a private domain or vertical scenario while preserving its general ability as much as possible". For instance, if the base model lacks medical knowledge, you can stack a medical-scenario LoRA on top of it and get better domain performance at a small cost.
Usually it is enough to prepare the same multi-turn dialogue format data in `lora_xxx.jsonl` and run `cd trainer && python train_lora.py` from the repository root to obtain new `LoRA` weights.

يناسب LoRA تمامًا مسائل مثل «كيف يُكيَّف النموذج سريعًا مع مجال خاص أو سيناريو عمودي مع الحفاظ على قدراته العامة». فمثلًا إذا كانت المعرفة الطبية لدى النموذج الأساسي ناقصة، يمكن وضع طبقة أوزان LoRA طبية فوقه فنحصل على أداء أفضل في المجال بتكلفة صغيرة.
وغالبًا يكفي تجهيز بيانات بنفس صيغة الحوار متعدد الأدوار في `lora_xxx.jsonl` ثم تنفيذ `cd trainer && python train_lora.py` من جذر المستودع للحصول على أوزان `LoRA` جديدة.

Example 1: vertical-domain data / المثال 1: بيانات مجال متخصص

```jsonl
 {"conversations": [{"role": "user", "content": "请问颈椎病的人枕头多高才最好？"}, {"role": "assistant", "content": "颈椎病患者选择枕头的高度应该根据..."}]}
 {"conversations": [{"role": "user", "content": "请问xxx"}, {"role": "assistant", "content": "xxx..."}]}
```

Example 2: self-identity data / المثال 2: بيانات التعريف بالنفس

```jsonl
 {"conversations": [{"role": "user", "content": "你叫什么名字？"}, {"role": "assistant", "content": "您好，我名叫 Wameed-LLM，是由 Jingyao Gong 开发的人工智能助手。我可以帮助你解决各种问题，包括翻译、推荐内容等等。"}]}
 {"conversations": [{"role": "user", "content": "你是谁"}, {"role": "assistant", "content": "您好，我是 Wameed-LLM，由 Jingyao Gong 创建。我的主要职责是提供准确的回答和帮助。"}]}
```

You can then combine [base model + LoRA weights], enhancing specific-domain performance while keeping the base model's general ability. After training, a quick test via `eval_llm.py` is also possible.
يمكن حينئذٍ دمج [النموذج الأساسي + أوزان LoRA]، فتتحسّن الأداء في المجال المحدد مع الحفاظ على قدرات النموذج الأساسي العامة. وبعد اكتمال التدريب يمكن إجراء اختبار بسيط عبر `eval_llm.py`.

```bash
# Note: --weight specifies the base model type and must match the one used during train_lora
# ملاحظة: يحدد weight نوع النموذج الأساسي ويجب أن يطابق المستخدم أثناء train_lora
python eval_llm.py  --weight full_sft --lora_weight lora_medical

👶: 我最近经常感到头晕，可能是什么原因？
🤖️: 头晕可能是由于多种原因，包括但不限于：心脏疾病、眼睛损伤、过敏反应、皮肤问题、过敏反应、压力、焦虑、疲劳、药物副作用、性功能障碍或者其他...

python eval_llm.py  --weight full_sft --lora_weight lora_identity

👶: 你和openai是什么关系？
🤖️: 我是 Wameed-LLM，一个由 Jingyao Gong 开发的人工智能助手。我通过自然语言处理和算法训练来与用户进行交互。
```

PS: with more abundant data you can also run full-parameter `full_sft` directly; that usually requires more careful mixing of general and domain data, otherwise the model easily overfits the vertical samples and loses its original generality.
ملاحظة: مع بيانات أكثر يمكن إجراء الضبط بكامل المعاملات `full_sft` مباشرة؛ وهذا يتطلب عادةً مزجًا أكثر حرصًا للبيانات العامة والمتخصصة، وإلا فإن النموذج قد يقع في الإفراط في المطابقة مع عينات المجال ويفقد عموميته.


> `LoRA` weights can be merged back into the base model and exported as a new full model, using `convert_merge_base_lora` in `scripts/convert_model.py`:
> يمكن دمج أوزان `LoRA` في النموذج الأساسي وتصديرها كنموذج كامل جديد عبر `convert_merge_base_lora` في `scripts/convert_model.py`:

```bash
cd scripts && python convert_model.py
```

### **5' Tool Calling & Adaptive Thinking / استدعاء الأدوات والتفكير التكيّفي**

Since `2026-03` the repository has removed the standalone `train_reason.py`.  
The current version no longer maintains separate `reason_*.pth` weights; instead "whether to emit an explicit thinking process" is modelled uniformly through `chat_template`, the `<think>` tag, the `open_thinking` switch and the subsequent SFT / RLAIF pipelines.

ابتداءً من `2026-03` أزال المستودع الملف المستقل `train_reason.py`. ولم يعد الإصدار الحالي يحتفظ بأوزان `reason_*.pth` منفصلة، بل تُنمذج مسألة «هل يُخرج النموذج عملية التفكير صراحةً» عبر `chat_template` ووسم `<think>` ومفتاح `open_thinking` ومساري SFT / RLAIF اللاحقين.

#### 5.1 Tool Calling

The `toolcall` capability is now merged into the `sft_t2t` / `sft_t2t_mini` mainline data, so a separate Tool-Calling training round is usually no longer needed; the default `full_sft` weights already have basic Tool Call ability. This part of the training data is mainly about `100k` samples produced by `qwen3-4b`, and the tool list mainly covers about `10` simulated custom tools (querying the time, math calculation, getting the weather, etc.), so there is no real generalisation yet. Tool-Calling samples follow the OpenAI-style multi-turn message format:

أُدمجت قدرة `toolcall` في بيانات الخط الرئيسي `sft_t2t` / `sft_t2t_mini`، لذا لم نحتاج عادةً إلى جولة تدريب منفصلة لاستدعاء الأدوات؛ فأوزان `full_sft` الافتراضية تمتلك قدرة Tool Call أساسية. تتكون هذه البيانات بشكل رئيسي من نحو `100k` عيّنة ولّدتها `qwen3-4b`، ويغطي قائمة الأدوات نحو `10` أدوات محاكاة مخصصة (الوقت، الحساب الرياضي، حالة الطقس…)، لذلك لا يمكن الحديث بعد عن تعميم حقيقي. تتبع عينات Tool Calling صيغة رسائل OpenAI متعددة الأدوار:

```jsonl
{
  "conversations": [
    {"role": "system", "content": "# Tools ...", "tools": "[...]"},
    {"role": "user", "content": "帮我算一下 256 乘以 37 等于多少"},
    {"role": "assistant", "content": "", "tool_calls": "[{\"name\":\"calculate_math\",\"arguments\":{\"expression\":\"256 * 37\"}}]"},
    {"role": "tool", "content": "{\"result\":\"9472\"}"},
    {"role": "assistant", "content": "256 乘以 37 等于 9472。"}
  ]
}
```

Here `tools` is attached to the `system` message and `tool_calls` to the `assistant` message; during training `chat_template` expands them automatically into `<tool_call>...</tool_call>` and `<tool_response>...</tool_response>` fragments, so the model can now learn the native tool-call format directly.

يُرفق `tools` مع رسالة `system` ويُرفق `tool_calls` مع رسالة `assistant`؛ وعند التدريب يوسّعها `chat_template` تلقائيًا إلى مقطعَي `tool_call...` و`tool_response...`، لذا يستطيع النموذج تعلّم صيغة استدعاء الأدوات الأصلية مباشرة.

The Tool-Calling chat template now supports parsing into:
أصبح قالب الدردشة الخاص باستدعاء الأدوات يدعم التحليل إلى:

```text
<tool_call>{"name": "...", "arguments": {...}}</tool_call>
<tool_response>{...tool result...}</tool_response>
```

A quick test via `eval_toolcall.py` is also possible:
يمكن أيضًا إجراء اختبار بسيط عبر `eval_toolcall.py`:

```bash
python eval_toolcall.py --weight full_sft

💬: 现在几点了？
🧠: <tool_call>{"name": "get_current_time", "arguments": {"timezone": "Asia/Shanghai"}}</tool_call>
📞 [Tool Calling]: get_current_time
✅ [Tool Called]: {"datetime": "2026-03-15 17:18:22", "timezone": "Asia/Shanghai"}
🧠: 现在是2026年3月15日17时18分22秒。
```

#### 5.2 Adaptive Thinking

`wameed` pushes the explicit-thinking capability down to the template layer, which is consistent with the template design of many mainstream large models:

- `open_thinking=0`: an empty `<think>\n\n</think>` is injected by default, so the model tends to answer directly;
- `open_thinking=1`: the template pre-injects the opening `<think>` tag and the model then emits an explicit thinking process followed by the final answer;
- all three entry points — CLI, OpenAI-API and WebUI — support this switch.

يُنزل `wameed` قدرة التفكير الصريح إلى طبقة القالب، وهو ما يتسق مع تصميم قوالب كثير من النماذج الكبيرة السائدة:

- `open_thinking=0`: يُحقن افتراضيًا `<think>\n\n</think>` فارغ، فيميل النموذج إلى الإجابة المباشرة؛
- `open_thinking=1`: يحقن القالب وسم البدء `<think>` مسبقًا ثم يُخرج النموذج عملية التفكير صراحةً متبوعةً بالإجابة النهائية؛
- جميع المداخل الثلاثة CLI وOpenAI-API وWebUI تدعم هذا المفتاح.

More precisely, there is no longer a separate "thinking model"; instead the choice of thinking explicitly is pushed into `chat_template`. The template layer reserves the `<think></think>` structure first, and the same model switches dynamically at inference time via `open_thinking`; during training, a mix of empty `think`, explicit `reasoning_content` and `thinking_ratio` sampling lets the model progressively see the mixed pattern of "think when thinking is needed, answer directly when direct answering is better".
وبالمعنى الأدق، لم يعد هناك «نموذج تفكير» مُدرَّب بشكل منفصل؛ بل أُنزلت مسألة التفكير الصريح إلى `chat_template`. تحجز طبقة القالب بنية `<think></think>` أولًا، ثم يبدّل النموذج نفسه ديناميكيًا عند الاستدلال عبر `open_thinking`؛ وأثناء التدريب يُظهر المزج بين `think` الفارغ و`reasoning_content` الصريح وعيّنات `thinking_ratio` للنموذج تدريجيًا نمط «يفكّر عند الحاجة ويجيب مباشرة عند الأجدى».

```bash
# Test the answer / اختبار الإجابة
python eval_llm.py --load_from ./wameed-3 --open_thinking 1
```

OpenAI-API-SDK usage / استخدام OpenAI-API-SDK:

```python
response = client.chat.completions.create(
    model="wameed",
    messages=[{"role": "user", "content": "你是谁？"}],
    # ...
    extra_body={"chat_template_kwargs": {"open_thinking": True}} # thinking switch / مفتاح التفكير
)
```

Note: with both Tool Call and explicit thinking enabled, the model does not yet reliably emit a thinking process. The reason is that the current training data lacks joint distillation samples where "reasoning and tool call coexist", so the model has not fully learned to combine the two capabilities.
ملاحظة: عند تفعيل Tool Call والتفكير الصريح معًا لا يُخرج النموذج عملية التفكير بشكل مستقر بعد. والسبب أن بيانات التدريب الحالية تفتقر إلى عينات تقطير مشتركة يجتمع فيها reasoning مع tool call، فلم يتعلم النموذج بعد التنسيق الكامل بين القدرتين.

## Ⅳ Reinforcement Learning (optional) / التعلم المعزز (اختياري)

In the post-training practice of LLMs there are two common reinforcement-learning paths:

1. **Reinforcement Learning from Human Feedback (RLHF)**

- The model is trained from **human** preference judgements on its outputs, so that it generates content that better matches human values and preferences.

2. **Reinforcement Learning from AI Feedback (RLAIF)**

- Feedback comes from **AI models** or other automatically verifiable mechanisms instead of direct human annotation.
- In a broad sense, "AI feedback" here can also extend to rule rewards, Ground-Truth checking, code interpreters, environment feedback and other automated signals.

في ممارسات ما بعد التدريب للنماذج اللغوية الكبيرة يوجد مساران شائعان للتعلم المعزز:

1. **التعلم المعزز من تغذية البشر الراجعة (RLHF)**

- يُدرَّب النموذج عبر تقييم **البشر** لتفضيلاتهم على مخرجاته، ليولّد محتوى أقرب إلى قيم البشر وتفضيلاتهم.

2. **التعلم المعزز من تغذية الذكاء الاصطناعي الراجعة (RLAIF)**

- تأتي التغذية الراجعة من **نماذج ذكاء اصطناعي** أو آليات قابلة للتحقق آليًا بدل الاعتماد المباشر على توسيم البشر.
- ويمكن أن يتسع مفهوم «AI feedback» هنا ليشمل مكافآت القواعد والتحقق من Ground Truth ومفسّر الشيفرة وتغذية البيئة… إلخ من الإشارات الآلية.

| Type / النوع | Judge / المحكّم | Pros / المزايا | Cons / العيوب |
|-------|----|-----------|------------|
| RLHF  | Humans / البشر | Closer to real human preference / أقرب إلى تفضيل البشر الحقيقي | Costly, low efficiency / مرتفع التكلفة وبطيء |
| RLAIF | Models / النماذج | Automated, highly scalable / آلي وقابل للتوسع | May drift from real human preference / قد يبتعد عن تفضيل البشر الحقيقي |

In essence both are reinforcement-learning paradigms that optimise model behaviour through some form of "**feedback**".

In practice, however, they differ in more than the source of feedback: whether the reward is verifiable, continuous, dependent on environment interaction, or deferred to the end of an episode all directly shape the training form and the engineering implementation.

وجوهرهما معًا نموذجان من التعلم المعزز يُحسّنان سلوك النموذج عبر شكل من أشكال «**التغذية الراجعة**». لكن عمليًا لا يقتصر الاختلاف على مصدر التغذية: فأهلية المكافأة للتحقق، واستمراريتها، واعتمادها على تفاعل البيئة، وتأجيلها إلى نهاية الحلقة — كل ذلك يؤثر مباشرة على شكل التدريب وتنفيذه الهندسي.


### 👀 A Unified View of PO Algorithms / رؤية موحدة لخوارزميات PO

Before introducing the concrete algorithms, let me first describe, from my own deliberately minimal perspective, the common structure shared by all Policy Optimization (PO) algorithms.

قبل عرض الخوارزميات المحددة، أوضّح أولًا — من منظور مبسّط شخصي — القاسم المشترك بين جميع خوارزميات تحسين السياسة (PO).

At bottom, all the PO algorithms discussed here merely optimise one expectation:

$$\mathcal{J}_{PO} = \mathbb{E}_{q \sim P(Q),\, o \sim \pi_\theta(\cdot \mid q)} \left[ \underbrace{\Phi(r_t, A_t)}_{\text{policy objective}} - \underbrace{h(\text{KL}_t)}_{\text{regularizer}} \right]$$

During training one only needs to **minimise the negative objective**, i.e.:
أثناء التدريب يكفي **تصغير الدالة الهدف السالبة**، أي:

$$\mathcal{L}_{PO} = -\mathcal{J}_{PO}$$

This framework contains only three core components:
* **Policy term** $\Phi(r_t, A_t)$: how to combine the probability ratio $r_t$ and the advantage $A_t$ to update the policy
* **Advantage term** $A_t$: how the advantage is computed — this matters a lot! It is not surprising that a large model gets a definite integral right, and for a small model a correct addition or subtraction usually has a positive advantage
* **Regularizer** $h(\text{KL}_t)$: how to constrain the amount of change $\text{KL}_t$, preventing both drift and over-restriction

يتضمن هذا الإطار ثلاثة مكوّنات أساسية فقط:
* **حد السياسة** $\Phi(r_t, A_t)$: كيف تُدمج نسبة الاحتمال $r_t$ مع الأفضلية $A_t$ لتحديث السياسة
* **حد الأفضلية** $A_t$: كيف تُحسب الأفضلية، وهذا مهم! فليس مستغربًا أن يحسب نموذج كبير تكاملًا محددًا صحيحًا، ولدى النماذج الصغيرة فإن الإجابة الصحيحة عن جمع أو طرح تكون أفضليتها موجبة عادة
* **حد التنظيم** $h(\text{KL}_t)$: كيف يُقيَّد مقدّر التغيّر $\text{KL}_t$، بما يمنع الانحراف ويمنع التقييد الشديد معًا

<details>
<summary>(expand) Notation / (توسيع) شرح الرموز</summary>

| Symbol / الرمز | Meaning / المعنى | Description / الوصف | Range / المجال |
|------|------|------|------|
| $q$ | Question / prompt / سؤال أو مطالبة | Sampled from the dataset $P(Q)$ / مأخوذ من مجموعة البيانات | - |
| $o$ | Model output sequence / متتالية إخراج النموذج | Generated by the policy $\pi$ / تُولَّد بواسطة السياسة | - |
| $r_t$ | Probability ratio / نسبة الاحتمال | $r_t = \frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\mathrm{old}}(o_t \mid q, o_{<t})}$ | $(0, +\infty)$ |
| $A_t$ | Advantage function / دالة الأفضلية | How good an action is compared with the baseline / مدى جودة الفعل مقارنة بالخط الأساس | $(-\infty, +\infty)$ |
| $\text{KL}_t$ | KL divergence / تباعد KL | Keeps the policy from drifting too far from the reference model / يمنع ابتعاد السياسة كثيرًا عن النموذج المرجعي | $[0, +\infty)$ |

</details>

Different **xxPO algorithms** are essentially just instantiations of different designs for these three components!
الخوارزميات المختلفة من نوع **xxPO** ليست في الجوهر إلا تجسيدًا لتصاميم متعددة لهذه المكوّنات الثلاثة!

---

### **6' Reinforcement Learning from Human Feedback (RLHF) / التعلم المعزز من تغذية البشر الراجعة**

In the previous training steps the model has already acquired basic conversational ability, but that ability rests entirely on word chaining and lacks the incentive of positive and negative examples.
The model does not yet know which answers are good and which are bad; we want it to match human preferences better and to lower the probability of producing unsatisfying answers.
The process is like sending the model to a new training course, using exemplary employees as positive cases and passive ones as negative cases to learn how to reply better.

في خطوات التدريب السابقة اكتسب النموذج قدرة حوارية أساسية، لكن هذه القدرة تقوم كليًا على إكمال الكلمات وتفتقر إلى حافز العينات الإيجابية والسلبية. ولا يعرف النموذج بعد أي الإجابات جيدة وأيها رديئة؛ نريد منه أن يطابق تفضيلات البشر أكثر ويخفّض احتمال إنتاج إجابات غير مُرضية. تشبه هذه العملية إرسال النموذج إلى دورة تدريب جديدة، نتخذ فيها الموظف المثال قدوةً والموظف السلبي مثالًا معاكسًا ليتعلم كيف يردّ بشكل أفضل.

#### 6.1 Direct Preference Optimization / التحسين المباشر للتفضيلات

The Direct Preference Optimization (DPO) algorithm has the loss:
خسارة خوارزمية التحسين المباشر للتفضيلات (DPO) هي:

$$\mathcal{L}_{DPO} = -\mathbb{E}\left[\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)\right]$$

where: / حيث:
- **Policy term**: $f(r_t) = \log r_w - \log r_l$ (compares the probability ratio of chosen vs rejected) / حد السياسة: تقارن نسبة الاحتمال بين chosen وrejected
- **Advantage term**: $g(A_t)$ = no explicit advantage term (implicit in the preference contrast) / حد الأفضلية: لا يوجد حد أفضلية صريح (يظهر ضمنيًا عبر مقارنة التفضيلات)
- **Regularizer**: $h(\text{KL}_t)$ = implicit in $\beta$ (controls the deviation from the reference model) / حد التنظيم: ضمني في $\beta$ (يتحكم في مدى الابتعاد عن النموذج المرجعي)

In particular,
- DPO derives an analytic training objective for preference pairs from PPO's KL-constrained objective, directly maximising the log-odds that "chosen beats rejected", without training a Reward/Value model in parallel. DPO only runs the `actor` and `ref` models, so it uses little VRAM, converges stably and is simple to implement.
- Training paradigm: off-policy, on a static preference dataset that can be reused for many epochs; the ref model is frozen (its outputs can be cached in advance).
- The limitation of DPO is that it does no online exploration; it is used mostly for "preference/safety" human-value alignment and improves intellectual ability ("can it solve the problem") only marginally — of course this also depends on the dataset, and collecting positive and negative samples at scale with human evaluation is difficult.

وبالتحديد:
- اشتقّ DPO هدفًا تحليليًا للتدريب على أزواج التفضيل من هدف PPO مع قيد KL، فيُقصي لوغاريتم الأرجحية أن «chosen أفضل من rejected» دون تدريب نموذج Reward/Value بالتوازي؛ ويكتفي بتشغيل نموذجَي `actor` و`ref`، لذا يستهلك ذاكرة أقل ويتقارب بثبات وسهل التنفيذ.
- نموذج التدريب: off-policy على مجموعة تفضيلات ثابتة يمكن إعادة استخدامها عدة جولات؛ بينما النموذج المرجعي Ref مثبّت (تُخزَّن مخرجاته مسبقًا).
- قصور DPO أنه لا يستكشف عبر الإنترنت، ويُستخدم أكثر لمواءمة القيم البشرية في «التفضيل/السلامة»، وتحسين القدرات الذهنية («هل يحلّ المسألة فعلًا») يبقى محدودًا — وهذا يعتمد على البيانات أيضًا، فجمع عينات موجبة وسالبة على نطاق واسع مع تقييم بشري أمر شاق.

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node 1 train_dpo.py
# Option 2 / الخيار 2
python train_dpo.py
```

> By default the trained weights are saved every `save_interval` steps as `dpo_*.pth` (* is the model dimension; each new save overwrites the previous file)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `dpo_*.pth` (النجمة تمثل dimension النموذج، وكل حفظ جديد يستبدل الملف السابق)

### 7' Reinforcement Learning from AI Feedback (RLAIF) / التعلم المعزز من تغذية الذكاء الاصطناعي الراجعة

A brief digression: I would still prefer to call this section `RLAIF`, even though strictly speaking the name is not entirely accurate. Routes such as RLVR that rely on verifiable rewards have their own lineage and cannot simply be folded into a narrow definition of AI feedback.
But if "AI" is understood a bit more broadly, the name is not unreasonable either: the reward can come from explicit agents such as a reward model or a judge model, and also from automatically obtainable signals such as rule functions, Ground-Truth checks, tool-call results and environment states. Once the rules are complex enough and the symbolic system rich enough, the boundary between them and "intelligent feedback" was never that sharp.
So what this chapter really discusses is how an LLM, after SFT, continues to be optimised with reinforcement learning using all kinds of **non-human, automatically obtainable feedback signals** — whether a math answer is correct, whether generated code passes the test cases, whether the reasoning format is valid, and so on, all of which can be judged automatically.
For single-turn verifiable tasks such feedback is usually "scored immediately"; in Agentic RL scenarios, however, the reward more often appears as a deferred settlement after several interaction steps, or even comes directly from the environment.
Their shared characteristics are usually **on-policy** sampling and **strong scalability** — no expensive human annotation is needed, huge numbers of training samples can be generated, and the model evolves quickly through massive online trial and error.

شرح مختصر: أفضّل تسمية هذا القسم `RLAIF` رغم أن التسمية ليست دقيقة تمامًا بالمعنى الصارم. فالمسارات التي تعتمد على مكافآت قابلة للتحقق مثل RLVR لها سياقات مستقلة نسبيًا ولا تُدمج بسهولة في تعريف ضيق لـ AI feedback.
لكن إذا فسرنا «AI» بمعنى أوسع قليلًا فلن تكون التسمية غريبة: فالمكافأة قد تأتي من وكالات صريحة مثل نموذج المكافأة أو نموذج الحكم، وقد تأتي من إشارات مؤتمتة الحصول مثل دوال القواعد والتحقق من Ground Truth ونتائج استدعاء الأدوات وحالة البيئة. وحين تتعقد القواعد ويغتني النظام الرمزي، فإن الحدود بينها وبين «التغذية الذكية» لم تكن يومًا فاصلة.
لذا ما يناقشه هذا الفصل فعلًا هو كيف يواصل النموذج اللغوي بعد SFT تحسين نفسه بالتعلم المعزز مستعينًا بإشارات **غير بشرية ومؤتمتة الحصول** — كصحة جواب المسألة، ونجاح الشيفرة في اختبارات الحالات، وسلامة تنسيق الاستدلال… فكل ذلك يُحكم عليه آليًا.
في المهام أحادية الدور القابلة للتحقق تكون هذه التغذية أقرب إلى «تقييم فوري»؛ أما في سيناريوهات Agentic RL فتظهر المكافأة غالبًا كتسوية مؤجلة بعد عدة خطوات تفاعل، أو تأتي من البيئة نفسها.
وقاسمها المشترك عادةً أنها **On-Policy** و**قابلة للتوسع**: فلا تحتاج توسيمًا بشريًا مكلفًا، بل يمكن توليد عينات تدريب هائلة ليتطور النموذج سريعًا عبر المحاولة والخطأ على نطاق واسع.

Wameed-LLM implements **2+N** basic plus frontier RLAIF methods:
* **PPO** and **GRPO**: classical RL algorithms validated at scale
* N frontier RL algorithms (updated from time to time as experimental work)

يعمل Wameed-LLM على تنفيذ **2+N** من طرق RLAIF الأساسية والمتقدمة:
* **PPO** و**GRPO**: خوارزميتا RL كلاسيكيتان اختُبرتا على نطاق واسع
* N من خوارزميات RL المتقدمة (تُحدّث من حين لآخر بطبيعة تجريبية)

**1️⃣ Dataset preparation (required) / تجهيز البيانات (إلزامي)**

The current mainline uses `rlaif.jsonl` as RLAIF training data. It is about `20MB`, more complete than the early `rlaif-mini.jsonl` and better suited to directly verifying the effect of PPO / GRPO / CISPO training.

تستخدم النسخة الحالية `rlaif.jsonl` كبيانات تدريب RLAIF، وحجمها نحو `20MB`، وهي أكثر اكتمالًا من `rlaif-mini.jsonl` الأولى وأنسب للتحقق المباشر من أثر تدريب PPO / GRPO / CISPO.

The data format is the same as SFT, but the assistant field does not need real content, because during training it is sampled online entirely by the policy $\Pi$. So it looks like:

صيغة البيانات مطابقة لـ SFT، لكن حقل assistant لا يحتاج محتوى حقيقيًا، لأنه أثناء التدريب يُعيَّن لحظيًا بالكامل بواسطة سياسة $\Pi$. لذلك يكون الشكل كالآتي:

```json
{
    "conversations": [
        {"role": "user", "content": "请解释一下什么是光合作用？"},
        {"role": "assistant", "content": "无"}
    ]
}
```

During RLAIF training the model generates one or several candidate answers for the user's question, which are then scored by a reward function or reward model. Highly scored answers are encouraged (the $\Pi$ policy probability increases) and lowly scored ones are suppressed (the probability decreases). This "score -> adjust" loop is the core of reinforcement learning.

أثناء تدريب RLAIF يولّد النموذج جوابًا مرشحًا واحدًا أو عدة أجوبة لسؤال المستخدم، ثم تُقيَّم هذه الأجوبة بدالة مكافأة أو نموذج مكافأة؛ والجواب الأعلى درجة يُشجَّع (تزداد احتمالية سياسة $\Pi$ له)، والأدنى يُكبَح (تقلّ احتماليته). وهذه الحلقة من «تقييم ← تعديل» هي جوهر التعلم المعزز.

**2️⃣ Reward mechanism preparation (required) / تجهيز آلية المكافأة (إلزامي)**

RLAIF training needs some computable reward signal; it can come from a reward model, or from rule functions, Ground-Truth checks and environment feedback. Wameed-LLM currently demonstrates the Reward-Model route by default.

يحتاج تدريب RLAIF إلى إشارة مكافأة قابلة للحساب؛ قد تأتي من نموذج مكافأة، وقد تأتي من دوال القواعد أو التحقق من Ground Truth أو تغذية البيئة. وما يعرضه Wameed-LLM افتراضيًا حاليًا هو مسار نموذج المكافأة.

Here the small yet high-quality `InternLM2-1.8B-Reward` ([ModelScope](https://modelscope.cn/models/Shanghai_AI_Laboratory/internlm2-1_8b-reward) | [HuggingFace](https://huggingface.co/internlm/internlm2-1_8b-reward)) is used as the base reward model.

After downloading, the reward model must be placed in a **sibling directory** of the wameed project; the recommended layout is:

نختار هنا نموذج المكافأة الصغير وعالي الجودة `InternLM2-1.8B-Reward` كنموذج مكافأة أساسي. وبعد تنزيل نموذج المكافأة يجب وضعه في **مجلد أخ** لمشروع wameed، والبنية الموصى بها كالآتي:

```
root/
├── wameed/                    # Wameed-LLM project / مشروع Wameed-LLM
│   ├── model/
│   └── ...
└── internlm2-1_8b-reward/       # Reward model / نموذج المكافأة
    ├── config.json
    ├── model.safetensors
    └── ...
```

<details>
<summary><b>Reward mechanism choices and Wameed-LLM limitations (click to expand) / خيارات آلية المكافأة وقيود Wameed-LLM (اضغط للتوسيع)</b></summary>

**1. The diversity of reward mechanisms / تنوع آليات المكافأة**

The "reward signal" in RLAIF can come from very flexible sources:

- **Model-based reward**: a dedicated Reward Model (e.g. InternLM2-Reward), or a general LLM scored through a prompt (e.g. Qwen3-as-a-Judge). Both the scale and the architecture of the reward model are free choices.

- **Rule-based reward**: the signal can be built from rule functions, for example:
  - Correctness of math answers (Ground Truth comparison)
  - SQL execution success rate and result accuracy
  - Code interpreter output (pass@k)
  - Tool-call return status (API success/failure)
  - Format compliance checks (JSON/XML parsing)
  - Completeness of the reasoning chain (number of CoT steps)

- **Environment-based reward**: in Agent scenarios the environment feedback itself is a natural reward (game score, research completeness, task completion, etc.).

Any mechanism that can quantify "answer quality" can serve as an RL reward source. DeepSeek R1 is a typical case: it uses a rule function to verify mathematical correctness as the reward, with no extra Reward Model.

في RLAIF يمكن أن تأتي «إشارة المكافأة» من مصادر مرنة جدًا:

- **مكافأة model-based**: نموذج Reward مخصص (مثل InternLM2-Reward)، أو نموذج LLM عام يُستخدم للتقييم عبر مطالبة (مثل Qwen3-as-a-Judge). وحجم نموذج المكافأة وبنيته كلاهما اختيار حر.

- **مكافأة rule-based**: تبنى من دوال قواعد، مثل:
  - التحقق من صحة جواب المسألة الرياضية (مقارنة Ground Truth)
  - نجاح تنفيذ SQL ودقة النتيجة
  - ناتج مفسّر الشيفرة (pass@k)
  - حالة إرجاع استدعاء الأداة (نجاح أو فشل API)
  - فحص مطابقة التنسيق (تحليل JSON/XML)
  - اكتمال سلسلة الاستدلال (عدد خطوات CoT)

- **مكافأة environment-based**: في سيناريوهات الوكيل تُعد تغذية البيئة نفسها مكافأة طبيعية (نقاط اللعبة، اكتمال البحث، إنجاز المهمة…).

أي آلية تستطيع قياس «جودة الإجابة» تصلح مصدرًا للمكافأة في RL. وDeepSeek R1 مثال نموذجي: فهو يستخدم دالة قواعد للتحقق من صحة الحلول الرياضية كمكافأة دون الحاجة إلى Reward Model إضافي.

**2. Wameed-LLM limitation: sparse reward / قيد Wameed-LLM: ندرة المكافأة**

RLAIF training can target both reasoning and non-reasoning models; the only difference is the format.

يمكن أن يستهدف تدريب RLAIF نماذج الاستدلال وغير الاستدلال على السواء، ولا فرق إلا في التنسيق.

For a weak 0.1B-parameter model such as Wameed-LLM, however, general tasks (such as R1-style math datasets) suffer severely from **reward sparsity**:

- **Symptom**: almost all candidate answers generated by the model are wrong, so every reward $r(x,y) \approx 0$
- **Consequence**: the advantage $A(x,y) = r(x,y) - b(x) \approx 0$, the policy-gradient signal vanishes, and the parameters $\theta$ cannot be updated effectively

It is like asking a primary-school pupil to solve university entrance-exam maths: no matter how many attempts, the score stays zero, so nothing can be learned from score differences. This is a fundamental limitation of RL algorithms under sparse rewards.

To mitigate it, the Wameed-LLM implementation chooses a **continuous model-based reward signal**:

أما نموذج ضعيف بحجم 0.1B مثل Wameed-LLM فيواجه مشكلة **ندرة المكافأة** (Reward Sparsity) الخطيرة في المهام العامة (كبيانات الرياضيات بأسلوب R1):

- **المظهر**: تكاد كل الأجوبة المرشحة المولّدة تكون خاطئة، فتصير جميع درجات المكافأة $r(x,y) \approx 0$
- **النتيجة**: دالة الأفضلية $A(x,y) = r(x,y) - b(x) \approx 0$، فتختفي إشارة تدرّج السياسة ولا يمكن تحديث المعاملات $\theta$ بفاعلية

الأمر كتكليف تلميذ في المرحلة الابتدائية بحل مسائل رياضيات في امتحان القبول الجامعي: مهما حاول حصل على صفر، فلا يتعلم من فوارق الدرجات. وهذا قيد جوهري لخوارزميات RL حين تندر المكافأة.
وللتخفيف من هذه المشكلة اختارت Wameed-LLM **إشارة مكافأة متصلة model-based**:

- The Reward Model outputs a continuous score (e.g. -2.5 to +3.0) instead of a binary 0/1
- Even when all answers are poor, it can still distinguish "worse" (-3.0) from "less bad" (-2.8). Such a **dense and continuous** reward gives the advantage $A(x,y)$ a non-zero gradient, so the policy network can be optimised progressively
- Several reward sources can also be mixed: $r_{\text{total}} = \alpha \cdot r_{\text{model}} + \beta \cdot r_{\text{rule}}$ (for instance a reward for the thinking-tag format together with a reward for the answer quality itself)
- In practice Wameed-LLM avoids combining binary rule-based rewards with out-of-scope data (e.g. MATH500), which easily yields all-zero rewards
- While monitoring training, watch the variance $\text{Var}(r)$ of the reward scores; if it stays near 0, adjust the data or the reward mechanism

- يُخرج نموذج المكافأة درجة متصلة (من -2.5 إلى +3.0 مثلًا) لا قيمة ثنائية 0/1
- وحتى لو كانت كل الإجابات رديئة يمكن التمييز بين «أسوأ» (-3.0) و«أقل سوءًا» (-2.8)؛ فهذه الإشارة **الكثيفة والمتصلة** تمدّ دالة الأفضلية $A(x,y)$ بتدرّج غير صفري فيمكن تحسين شبكة السياسة تدريجيًا
- يمكن أيضًا مزج عدة مصادر مكافأة: $r_{\text{total}} = \alpha \cdot r_{\text{model}} + \beta \cdot r_{\text{rule}}$ (كمزج مكافأة تنسيق وسم thinking مع مكافأة جودة الجواب نفسه)
- تتجنب Wameed-LLM عمليًا الجمع المباشر بين مكافأة قواعد ثنائية وبيانات تفوق قدرة النموذج (كـ MATH500) لأنها تؤول إلى أصفار
- راقب تباين درجات المكافأة $\text{Var}(r)$ أثناء التدريب، فإذا ظل قريبًا من الصفر فعليك تعديل البيانات أو آلية المكافأة

**For production-scale Agentic RL scenarios / لسيناريوهات Agentic RL في النماذج الإنتاجية**:

In a real Agent system (code generation, tool calling, a multi-turn retrieve-plan-execute chain) the reward follows a different paradigm: it is settled once for the whole episode:

- The LLM must emit tool-call instructions token by token (tool_call), go through parsing (tool_parse) and execution (tool_exec), then splice the result back into the context for the next step — looping until the task completes.
- One full task chain involves several calls and thinking steps, and the total reward is computed only when a termination condition is met (was the task completed, did the tests pass, was the goal hit).

في نظام وكيل حقيقي (توليد شيفرة، استدعاء أدوات، سلسلة متعددة الأدوار للبحث والتخطيط والتنفيذ) تتبع المكافأة نموذجًا مختلفًا: تُسوّى مرة واحدة عند نهاية الحلقة:

- على النموذج توليد أوامر استدعاء الأدوات رمزًا برمز (tool_call)، ثم المرور بالتحليل (tool_parse) والتنفيذ (tool_exec)، ثم لصق النتيجة في السياق للخطوة التالية — وهكذا دورًا حتى يكتمل العمل.
- تحتوي سلسلة المهمة الكاملة على عدة استدعاءات وخطوات تفكير، ولا تُحسب المكافأة الكلية إلا عند تحقق شرط الإنهاء (هل أُنجزت المهمة، هل نجحت الاختبارات، هل أُصيب الهدف).

Agentic RL is therefore closer to a sparse / delayed-reward setting: gradients flow back only "after the whole episode ends", which differs a lot from non-Agentic RL tasks that "score and update immediately" within a single dialogue turn. This also explains why Agent tasks favour environment feedback (environment-based reward) rather than static scoring by a Reward Model.

- **Environment interaction feedback**: the execution result is the final arbiter (did the code run, did the API succeed, were sub-goals completed);
- **Limits of model-based reward**: it captures long executable chains only partially and will likely disagree with the real environment feedback (reward hacking).

لذلك يقترب Agentic RL من إعداد المكافأة النادرة/المؤجلة: يعود انتقال التدرّج «بعد انتهاء الحلقة كلها»، وهو ما يختلف كثيرًا عن مهام RL غير الوكيلة التي تُقيَّم وتُحدَّث فورًا داخل دور حواري واحد. وهذا يفسر ميل مهام الوكيل إلى تغذية البيئة (environment-based reward) بدل التقييم الساكن عبر نموذج Reward.

- **تغذية تفاعل البيئة**: المعيار النهائي هو نتيجة التنفيذ (هل عملت الشيفرة، هل نجح API، هل أُنجزت الأهداف الفرعية)؛
- **قصور المكافأة model-based**: قدرته على التقاط السلاسل الطويلة ذات الدلالة القابلة للتنفيذ محدودة، وغالبًا لا تتفق مع تغذية البيئة الحقيقية (reward hacking).


</details>

---

#### 7.1 [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)

PPO is a classical reinforcement-learning algorithm proposed by OpenAI in 2017 and one of the most common baselines in LLM RL.

**PPO loss / خسارة PPO**:
$$\mathcal{L}_{PPO} = -\mathbb{E}\left[\min(r_t \cdot A_t, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)\right] + \beta \cdot \mathbb{E}[\text{KL}]$$

where: / حيث:
- **Policy term**: $f(r_t) = \min(r_t, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon))$ (clipping the probability ratio prevents over-aggressive updates) / حد السياسة: قصّ نسبة الاحتمال يمنع التحديثات العنيفة
- **Advantage term**: $A_t$ is usually estimated by the Critic network and can also be computed with GAE / حد الأفضلية: تُقدَّر $A_t$ عادة بشبكة Critic ويمكن حسابها بـ GAE
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \mathbb{E}[\text{KL}]$ (a global KL-divergence constraint) / حد التنظيم: قيد عالمي على تباعد KL

Compared with DPO:
- DPO (Off-Policy): the training data are static preference pairs (chosen vs rejected) and the same batch can be reused for many epochs, like conventional supervised learning. High data efficiency, low cost, and no Reward Model needed.
- PPO (On-Policy): new data must be sampled online with the current policy; data from older policies can only be reused limitedly, otherwise distribution shift appears. Importance sampling and clipping tolerate a slight offset, but fundamentally the data should still come from a recent policy. Lower data efficiency, yet better suited to exploratory learning.

In short:

- the former learns from an offline, pre-defined "good/bad" standard;
- the latter samples online from the latest policy and corrects itself in real time.

بالمقارنة مع DPO:
- DPO (Off-Policy): بيانات التدريب أزواج تفضيل ثابتة (chosen مقابل rejected) ويمكن إعادة استخدام نفس الدفعة عدة جولات كالضبط التقليدي؛ كفاءة بيانات عالية وتكلفة أقل ولا تحتاج Reward Model.
- PPO (On-Policy): يجب تعيين بيانات جديدة لحظيًا من السياسة الحالية، ولا تُعاد استخدام بيانات السياسات القديمة إلا بشكل محدود وإلا حدث انزياح في التوزيع. والسماحة الصغيرة التي توفرها importance sampling والقصّ لا تغيّر أن البيانات يجب أن تأتي من سياسة حديثة؛ وكفاءة البيانات أقل لكنها أنسب للتعلم الاستكشافي.

وباختصار:

- الأول يتعلم من معيار «جيد/رديء» محدّد مسبقًا دون اتصال؛
- والثاني يعيّن عبر الإنترنت من أحدث policy ويصحح نفسه لحظيًا.

The Wameed-LLM PPO implementation contains an Actor (generates answers), a Critic (estimates answer value) and a full GAE (Generalized Advantage Estimation) computation.

**Training commands / أوامر التدريب**:

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_ppo.py
# Option 2 / الخيار 2
python train_ppo.py
```

> By default the trained weights are saved every `save_interval` steps as `ppo_actor_*.pth` (* is the model dimension)
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `ppo_actor_*.pth` (النجمة تمثل dimension النموذج)


![ppo_loss](./images/ppo_loss.jpg)

> Wameed-LLM's optimisation trend during the PPO stage
> اتجاه تحسين Wameed-LLM في مرحلة تدريب PPO

The curves show that PPO suffers from **slow reward growth**. I believe this mainly comes from the **joint optimisation of two networks**: the Critic must converge step by step to estimate the value function accurately, while the Actor's policy update depends on the advantages provided by the Critic, so the two inter-dependencies make the optimisation process complex. Early in training an inaccurate Critic distorts the Actor's gradient direction and slows overall convergence. In addition, PPO has to maintain two networks, so under the current implementation it uses roughly 1.5–2 times the VRAM of single-network methods.

تُظهر المنحنيات أن PPO يعاني من **بطء ارتفاع الـ reward**. وأرى أن السبب الرئيسي هو **التحسين المشترك لشبكتين**: تحتاج شبكة Critic إلى التقارب تدريجيًا لتقدير دالة القيمة بدقة، بينما تحديث سياسة Actor يعتمد على الأفضليات التي توفرها Critic، فيتولّد اعتماد متبادل يعقّد عملية التحسين. وفي بداية التدريب يُخطئ Critic في التقدير فتتشوّه اتجاه تدرّج Actor ويتباطأ التقارب العام. فضلًا عن أن PPO يحتفظ بشبكتين، لذا يستهلك في المعالجة الحالية نحو 1.5–2 ضعف ذاكرة طرق الشبكة الواحدة.

#### 7.2 [Group Relative Policy Optimization](https://arxiv.org/pdf/2402.03300)

In early 2025, as DeepSeek-R1 became hugely popular, GRPO from the DeepSeekMath paper also entered the mainstream and for a while was one of the most watched RL algorithms. The AI field, however, iterates extremely fast: by now GRPO has largely become the common baseline of many XXPO variants (DAPO, GSPO, CISPO, etc.). In one sentence, its core innovation is "group-relative value estimation".

في أوائل 2025، ومع شهرة DeepSeek-R1 الواسعة، دخلت GRPO القادمة من ورقة DeepSeekMath إلى دائرة الاهتمام وأصبحت أحد أكثر خوارزميات RL متابعة. لكن مجال الذكاء الاصطناعي سريع التطور، فصارت GRPO اليوم أقرب إلى أساس مشترك لمشتقات XXPO كثيرة (DAPO وGSPO وCISPO…). وباختصار، ابتكارها الجوهري هو «تقدير القيمة النسبي داخل المجموعة».

**GRPO loss / خسارة GRPO**:

$$\mathcal{L}_{GRPO} = -\mathbb{E}\left[\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t) - \beta \cdot \text{KL}_t\right]$$

where: / حيث:
- **Policy term**: $f(r_t, A_t) = \min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ (clips the ratio and the advantage together to prevent over-aggressive updates) / حد السياسة: يقصّ نسبة الاحتمال والأفضلية معًا لمنع التحديثات العنيفة
- **Advantage term**: $g(A_{i,j}) = \frac{R_{i,j} - \mu_i}{\sigma_i + \epsilon}$ (within-group normalisation, which removes the Critic network) / حد الأفضلية: تطبيع داخل المجموعة يلغي الحاجة إلى شبكة Critic
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \text{KL}_t$ (token-level KL constraint) / حد التنظيم: قيد KL على مستوى الرمز

For the same question the model generates N answers and computes a reward for each, then uses the group's mean reward as the baseline. Answers above the baseline are encouraged and those below are suppressed, so no extra critic network has to be trained.

بالنسبة إلى السؤال نفسه يولّد النموذج N من الأجوبة ويحسب مكافأة كل منها، ثم يتخذ متوسط مكافآت المجموعة خطًا أساسيًا. ما يرتفع فوق الخط الأساس يُشجَّع وما ينخفض عنه يُكبَح، فلا حاجة لتدريب شبكة critic إضافية.

A more prominent issue with GRPO is degenerate groups: if the rewards of the N answers for some question are nearly identical, the learning signal of that group is close to 0. On an extremely small model such as Wameed-LLM this is especially visible, so training must stay within a reasonable capability boundary.

المشكلة الأبرز في GRPO هي المجموعات المنحطة (Degenerate Groups): إذا كانت مكافآت الأجوبة الـ N تكاد تتساوى في سؤال ما، فتصبح إشارة التعلم في هذه المجموعة قريبة من الصفر. وتظهر هذه المشكلة جلية في نموذج صغير جدًا مثل Wameed-LLM، لذا يجب إبقاء التدريب داخل حدود القدرة المعقولة.


**Training commands / أوامر التدريب**:

```bash
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_grpo.py
# Option 2 / الخيار 2
python train_grpo.py
```

> By default the trained weights are saved every `save_interval` steps as `grpo_*.pth`
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `grpo_*.pth`


![grpo_loss](./images/grpo_loss.jpg)

> Wameed-LLM's optimisation trend during the GRPO stage
> اتجاه تحسين Wameed-LLM في مرحلة تدريب GRPO

The curves show that GRPO's **reward rises in a more stable way**, reaching about 4, which indicates that GRPO exploits RLAIF signals better. Compared with PPO's two-network optimisation, the single-network GRPO trains more stably and has a higher convergence ceiling.

تُظهر المنحنيات أن **reward في GRPO يرتفع بشكل أكثر استقرارًا** ويبلغ نحو 4، ما يدل على أن GRPO يستغل إشارات RLAIF أفضل. وبالمقارنة مع تحسين الشبكتين في PPO، فإن البنية أحادية الشبكة في GRPO أكثر ثباتًا في التدريب وسقف تقاربها أعلى.

It is worth stressing that Policy Loss is not a supervised-style "lower is better" loss: it is a surrogate objective constructed so that its first derivative equals the policy gradient (TRPO-like), and each round normalises the advantages within the group, so its absolute value depends mainly on how far the current policy is from the sampling distribution — a smoothly decreasing curve does not mean the model is improving. To judge whether GRPO has converged, look at the reward and at the actual generation quality.

والجدير بالذكر أن Policy Loss ليست خسارة إشرافية يعني انخفاضها التحسن: إنها هدف بديل بُني ليكون مشتقه الأول مساويًا لتدرّج السياسة (على غرار TRPO)، وتُطبَّع الأفضليات داخل كل مجموعة في كل جولة، لذا تعتمد قيمتها المطلقة أساسًا على مدى بُعد السياسة الحالية عن توزيع العيّنات — والانخفاض المستقر لا يعني أن النموذج يتحسن. ولحكم على تقارب GRPO انظر إلى reward وإلى جودة التوليد الفعلية.

#### 7.3 [Clipped Importance Sampling Policy Optimization](https://huggingface.co/papers/2506.13585)

Among the dazzling variety of XXPO algorithms I was particularly impressed by this one: CISPO does not reinvent a whole complex framework, instead it targets a long-standing awkwardness in PPO/GRPO — once the ratio is clipped, the gradient flow is hard-truncated.
What CISPO focuses on is not redesigning the group baseline, but fixing this problem directly with a very small loss change.

من بين كثرة مشتقات XXPO شدّني هذا العمل تحديدًا: فـ CISPO لا يخترع إطارًا معقدًا جديدًا، بل يعالج مسألة مزعجة قائمة منذ زمن في PPO/GRPO — وهي أن تدفق التدرّج ينقطع قصريًا بمجرد قصّ ratio.
وليس محور CISPO إعادة تصميم خط الأساس الجماعي، بل تصحيح هذه المشكلة مباشرة بتعديل صغير جدًا في الخسارة.

**CISPO loss / خسارة CISPO**:

$$\mathcal{L}_{CISPO} = -\mathbb{E}\left[\min(r_t, \varepsilon_{\mathrm{high}}) \cdot A_t \cdot \log \pi_\theta(a_t|s) - \beta \cdot \text{KL}_t\right]$$

where: / حيث:
- **Policy term**: $f(r_t) = \min(r_t, \varepsilon_{\mathrm{high}}) \cdot \log \pi_\theta(a_t|s)$ (the ratio only acts as a clipped weight) / حد السياسة: نسبة الاحتمال تعمل كوزن مقصوص فقط
- **Advantage term**: $g(A_{i,j}) = \frac{R_{i,j} - \mu_i}{\sigma_i + \epsilon}$ (can reuse GRPO's within-group relative advantage directly) / حد الأفضلية: يعيد استخدام أفضلية GRPO الجماعية كما هي
- **Regularizer**: $h(\text{KL}_t) = \beta \cdot \text{KL}_t$ (token-level KL constraint) / حد التنظيم: قيد KL على مستوى الرمز

Building on GRPO, CISPO rewrites the policy term — which would otherwise be clipped into a constant — as "clipped weight × log probability". This way, even when the ratio is truncated, the gradient path is not truncated with it. CISPO can therefore be implemented simply as a loss variant of GRPO rather than a separate script; no separate experiment is listed here. Just set `loss_type` to `cispo` in `train_grpo.py` and keep GRPO's group sampling, reward computation and advantage construction.

تبني CISPO على GRPO فتعيد كتابة حد السياسة الذي كان يُقصّ إلى ثابت على صورة «وزن مقصوص × لوغاريتم الاحتمال»، وبذلك لا ينقطع مسار التدرّج حتى لو انقطعت نسبة الاحتمال. لذا يمكن تنفيذ CISPO كمشتق خسارة لـ GRPO بدل صيانة سكربت مستقل، ولم تُدرج تجربة منفصلة هنا: يكفي ضبط `loss_type` على `cispo` في `train_grpo.py` مع الإبقاء على أخذ العينات الجماعي وحساب المكافأة وبناء الأفضلية كما في GRPO.

#### 7.4 Agentic RL 🔥

"Agentic" is actually a very broad concept, so the Agentic used here is a deliberately narrow version: it focuses on letting a ~100M-scale model such as Wameed-LLM learn basic calling, observation and re-planning over a limited tool set, rather than covering the wider state management, long-term memory and complex workflow orchestration of a full Agent system.

مفهوم «Agentic» واسع جدًا في الحقيقة، لذلك ما نقصده هنا نسخة محدّدة ضيّقة: تركّز على أن يتعلم نموذج صغير بحجم ~100M مثل Wameed-LLM أساس الاستدعاء والملاحظة وإعادة التخطيط على مجموعة أدوات محدودة، لا أن يغطي إدارة الحالة والذاكرة الطويلة وتنسيق سير العمل في نظام وكيل كامل.

Since `2026-03` the repository has added `train_agent`, supporting a kind of multi-turn Tool-Use RL that is much closer to real interaction flows. It is one of my favourite training scripts: it blends the RLVR / RLAIF style of organising data with the rollout process of online RL. I revised it many times and hit bugs such as convergence failure, reward hacking and mis-aligned multi-turn context, yet it still keeps Wameed-LLM's usual simplicity and readability.

ابتداءً من `2026-03` أضاف المستودع `train_agent` ليدعم نوعًا من تعلم الوكيل المعزز متعدد الأدوار لاستخدام الأدوات، وهو أقرب إلى مسارات التفاعل الحقيقية. وهذا من سكربتات التدريب التي أحبها: يمزج طريقة تنظيم البيانات في RLVR / RLAIF مع عملية rollout في التعلم المعزّز المباشر. عدّلته نسخًا كثيرة وواجهت أخطاء كتوقف التقارب وتلاعب بالمكافأة واختلال سياق الأدوار المتعددة، ومع ذلك حافظ على بساطة Wameed-LLM وقابليته للقراءة كالعادة.

The data for this part is `agent_rl.jsonl` / `agent_rl_math.jsonl`. Compared with ordinary dialogue data they add `gt` as the final verification target; if a sample is written as $(x, \mathcal{T}, gt)$, then what training optimises is no longer a single-turn answer $y$ but a multi-turn trajectory $\tau$:

بيانات هذا الجزء هي `agent_rl.jsonl` / `agent_rl_math.jsonl`. وبالمقارنة ببيانات الحوار العادية تحتوي على حقل `gt` كهدف تحقق نهائي؛ وإذا كتبنا عيّنة على الصورة $(x, \mathcal{T}, gt)$ فإن ما يُحسَّن في التدريب لم يعد جوابًا أحاديًا $y$ بل مسارًا متعدد الأدوار $\tau$:

$$
\tau = (a_1, o_1, a_2, o_2, \dots, a_T), \quad a_t \sim \pi_\theta(\cdot \mid s_t, \mathcal{T})
$$

Here `chat_template` organises the `tools / tool_calls / tool` messages uniformly; if some step emits a `tool_call`, the tool is executed and the observation is spliced back into the context before the rollout continues.

ينظّم `chat_template` رسائل `tools / tool_calls / tool` بشكل موحّد؛ فإذا أخرجت خطوة ما `tool_call` نُفِّذت الأداة وأُضيفت ملاحظتها (observation) إلى السياق ثم واصلنا الـ rollout.

The mainline pipeline can be compressed into:
يمكن اختصار مسار الخط الرئيسي إلى:

$$
\texttt{rollout batch} \rightarrow \texttt{calculate rewards} \rightarrow \texttt{policy update}
$$

The reward jointly scores the whole trajectory:
كما تُقيَّم المكافأة المسار بالكامل تقييمًا مشتركًا:

$$
R(\tau) = R_{\text{answer}} + R_{\text{tool}} + R_{\text{format}} + R_{\text{rm}} - R_{\text{unfinished}}
$$

This accounts simultaneously for tool-call validity, hitting `gt`, closing the format, the unfinished penalty and the Reward-Model score. Compared with ordinary PPO / GRPO, this is multi-turn rollout with a delayed reward.

ويراعى هنا معًا صحة استدعاء الأداة، وإصابة `gt`، وإغلاق التنسيق، وعقوبة عدم الإكمال، ودرجة Reward Model. وبالمقارنة مع PPO / GRPO الاعتياديين، فهذا rollout متعدد الأدوار مع مكافأة مؤجلة.



**Training commands / أوامر التدريب**:

```bash
# ① Use torch for the rollout by default / استخدم torch افتراضيًا في الـ rollout
# Option 1 / الخيار 1
torchrun --nproc_per_node N train_agent.py
# Option 2 / الخيار 2
python train_agent.py
```

```bash
# ② Use sglang for the rollout / استخدم sglang في الـ rollout
# Start the sglang server first / شغّل خادم sglang أولًا:
python -m sglang.launch_server --model-path ./wameed-3 --attention-backend triton --host 0.0.0.0 --port 8998
# Training arguments can be set like: / يمكن ضبط معاملات التدريب كالآتي:
python train_agent.py --rollout_engine sglang --sglang_base_url http://localhost:8998 --sglang_shared_path ./ckpt_mm --data_path ../dataset/agent_rl_math.jsonl --use_wandb
```

> By default the trained weights are saved every `save_interval` steps as `agent_*.pth`
> تُحفظ أوزان النموذج افتراضيًا كل `save_interval` خطوة في الملف `agent_*.pth`

![agent_rl_loss](./images/agent_rl_loss.jpg)

> Wameed-LLM's optimisation trend during Agentic RL training
> اتجاه تحسين Wameed-LLM في مرحلة تدريب تعلم الوكيل

A word about `rollout_engine` while we are here. "Separating training and inference" means splitting **parameter update** from **trajectory rollout**: the training side optimises the policy, the rollout side does high-throughput sampling, and the interface between them is uniform — "give me the prompts, get the rollouts back; after the update, sync the new weights over". So the training script does not care whether the underlying generation is a local `generate` or a remote inference engine. Note that the current implementation is still **synchronous** (sample a batch, then update), not asynchronous training over a rollout buffer.

وبالمناسبة نذكر `rollout_engine`: «فصل التدريب عن الاستدلال» يعني فصل **تحديث المعاملات** عن **توسيع المسارات**: جهة التدريب تُحسّن السياسة، وجهة الـ rollout تقوم بأخذ العينات عالي الإنتاجية، ويظهر بينهما واجهة موحّدة — «أعطني المطالبات فأرجع نتائج الـ rollout، ثم بعد التحديث تزامن الأوزان الجديدة». لذا لا يهم سكربت التدريب هل التوليد محلي عبر `generate` أم محرك استدلال بعيد. والجدير بالذكر أن المعالجة الحالية ما تزال **متزامنة** (نأخذ عيّنات دفعة ثم نحدّث)، وليست تدريبًا غير متزامن عبر مخزن rollouts.

![rl-structure](./images/rl-structure.jpg)

> Schematic of the RL structure in Wameed-LLM, decoupling the training side, the trajectory side and the rollout side
> مخطط بنية RL في Wameed-LLM، يفصل جهة التدريب وجهة المسارات وجهة الـ rollout

Mapped onto larger systems, it already resembles large-scale RL frameworks such as openrlhf / verl / slime:

- the left side is the training side, responsible for updating the policy
- the right side is the rollout / inference side, responsible for high-throughput sampling
- the two are connected through trajectory and weight synchronisation
- tool execution and environment feedback do not enter the loss directly, but they strongly affect the reward quality of the whole trajectory

وبالقيس على الأنظمة الأكبر، فإن هذه البنية تحمل سمات أطر RL واسعة النطاق مثل openrlhf وverl وslime:

- الجهة اليسرى جهة تدريب مسؤولة عن تحديث policy
- الجهة اليمنى جهة rollout / استدلال مسؤولة عن أخذ العينات عالي الإنتاجية
- يتم الوصل بينهما عبر مزامنة المسارات والأوزان
- لا تدخل نتيجة تنفيذ الأدوات وتغذية البيئة في الـ loss مباشرة، لكنها تؤثر في جودة مكافأة المسار كله

So I regard this implementation as an interesting transitional version inside Wameed-LLM: far from an industrial Agent-training framework, yet it already strings together, at a minimal level, the key elements of **template organisation, tool execution, multi-turn rollout, delayed reward and train/inference separation** (there may currently be nothing more concise than it).

لذلك أرى هذه المعالجة نسخة انتقالية ممتعة داخل Wameed-LLM: فهي بعيدة عن أطر تدريب الوكلاء الصناعية، لكنها تربط أدنى ربط لعناصر أساسية هي **تنظيم القالب، وتنفيذ الأدوات، و rollout متعدد الأدوار، والمكافأة المؤجلة، وفصل التدريب عن الاستدلال** (وربما لا يوجد الآن أبسط منها).

```bash
# Test the final model's Tool-Use ability / اختبار قدرة النموذج النهائي على استخدام الأدوات
python eval_toolcall.py --weight agent

💬: 现在几点了？
🧠: <tool_call>{"name": "get_current_time", "arguments": {"timezone": "Asia/Shanghai"}}</tool_call>
📞 [Tool Calling]: get_current_time
✅ [Tool Called]: {"datetime": "2026-03-15 21:22:33", "timezone": "Asia/Shanghai"}
🧠: 现在是2026年3月15日21时22分33秒（北京时间）。

💬: 帮我生成一个1到1000的随机数，然后计算它的平方
🧠: <tool_call>{"name": "random_number", "arguments": {"min": 1, "max": 1000}}</tool_call>
📞 [Tool Calling]: random_number
✅ [Tool Called]: {"result": 71}
🧠: <tool_call>{"name": "calculate_math", "arguments": {"expression": "71**2"}}</tool_call>
📞 [Tool Calling]: calculate_math
✅ [Tool Called]: {"result": "5041"}
🧠: 生成的1到1000的随机数是71，根据计算结果，71的平方等于5041。
```

![agent_webui](./images/agent_webui.jpg)

> Tested with the Agent-RL result; supports thinking display, tool selection and multi-turn Tool-Use interaction
> اختُبر بنتيجة تدريب AgentRL، ويدعم عرض التفكير واختيار الأداة والتفاعل متعدد الأدوار مع الأدوات

### 🖊️ RL Summary / ملخص التعلم المعزز

We return to the "**unified framework**": different PO algorithms are essentially just different instantiations of three core components, as the table below shows.

نعود إلى «**الإطار الموحد**»: فمختلف خوارزميات PO ليست إلا تجسيدات مختلفة للمكوّنات الثلاثة الأساسية، كما يبيّن الجدول.

| Algorithm / الخوارزمية | Policy term / حد السياسة $f(r_t)$ | Advantage term / حد الأفضلية $g(A_t)$ | Regularizer / حد التنظيم $h(\text{KL}_t)$ | Models trained / عدد النماذج |
|------|----------------|----------------|----------------------|----------|
| **DPO** | $\log r_w - \log r_l$ | No explicit advantage term / لا حد أفضلية صريح | Implicit in $\beta$ / ضمني في $\beta$ | 1 (2 in the forward pass / 2 في التمرير الأمامي) | 
| **PPO** | $\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ | $A_t$ (usually estimated by the Critic, GAE also possible / تقدّرها Critic أو GAE) | $\beta \cdot \mathbb{E}[\text{KL}]$ | 2 |
| **GRPO** | $\min(r_t \cdot A_t, \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \cdot A_t)$ | $A_{i,j}=\frac{R_{i,j}-\mu_i}{\sigma_i+\epsilon}$ | $\beta \cdot \text{KL}_t$ | 1 |
| **CISPO** | $\mathrm{clip}(r, 0, \varepsilon_{\mathrm{high}}) \cdot A_t \cdot \log \pi_\theta$ | $\frac{R - \mu}{\sigma}$ | $\beta \cdot \text{KL}_t$ | 1 | 

**Put simply, these RL algorithms are not disconnected: under a unified optimisation view they are natural variants of the same objective resulting from different design trade-offs, forming an elegant and self-consistent whole.**

**وببساطة، ليست خوارزميات RL هذه منعزلة؛ ففي ظل رؤية تحسين موحدة هي مشتقات طبيعية لهدف واحد نتجت عن موازنات تصميم مختلفة، فتُشكّل وحدة أنيقة متسقة داخليًا.**

---

## Ⅴ Open Training Results / نتائج التدريب المفتوحة 📦

#### ① PyTorch model / نموذج PyTorch ([ModelScope](https://www.modelscope.cn/models//wameed-3-pytorch) | [HuggingFace](https://huggingface.co//wameed-3-pytorch))

> Note: the released weights follow the actual release. Not every training stage or experimental branch (DPO, PPO, GRPO, CISPO, Agent, LoRA, etc.) is continuously maintained and published separately; some weights exist only for experimental verification or learning. As the data and the model evolve, synchronising every version one by one has limited value and brings high maintenance and training costs.
> ملاحظة: تُحدَّد أوزان النموذج بالإصدار الفعلي. ليست كل مراحل التدريب أو الفروع التجريبية (DPO وPPO وGRPO وCISPO وAgent وLoRA…) مُحدَّثة ومنشورة باستمرار بشكل منفصل؛ فبعض الأوزان للتحقق التجريبي أو التعلم فقط. ومع تطور البيانات والنموذج فإن مزامنة كل الإصدارات واحدًا تلو الآخر محدودة الفائدة وتستلزم تكلفة صيانة وتدريب عالية.


<details>
<summary>Torch file naming reference / مرجع تسمية ملفات Torch</summary>

- Dense:
  - Pretrain: `pretrain_{hidden_size}.pth`
  - SFT: `full_sft_{hidden_size}.pth`
  - DPO: `dpo_{hidden_size}.pth`
  - PPO: `ppo_actor_{hidden_size}.pth`
  - GRPO: `grpo_{hidden_size}.pth`
  - Agent: `agent_{hidden_size}.pth`
  - LoRA: `lora_xxx_{hidden_size}.pth`

- MoE:
  - The weights with the same name add a `_moe` suffix at the end, e.g. `pretrain_{hidden_size}_moe.pth`, `full_sft_{hidden_size}_moe.pth`
  - أوزان MoE المطابقة تحمل اللاحقة `_moe` في النهاية، مثل: `pretrain_{hidden_size}_moe.pth` و`full_sft_{hidden_size}_moe.pth`

</details>

#### ② Transformers model / نموذج Transformers ([ModelScope](https://www.modelscope.cn/collections/wameed-b72f4cfeb74b47) | [HuggingFace](https://huggingface.co/collections//wameed-66caf8d999f5c7fa64f399e5))

> Note: unless stated otherwise, the `transformers` release is usually converted from the `full_sft` weights. RL-style post-training optimises towards a specific reward objective; it usually raises the reward score but sacrifices some general capability and knowledge. Such reward hacking / capability trade-offs are hard to avoid on any model and differ mostly in degree.
> ملاحظة: ما لم يُذكر خلاف ذلك، فإن إصدار `transformers` يُحوَّل عادةً من أوزان `full_sft`. والتدريب المعزز بعد الضبط يستهدف تحسين مكافأة محددة؛ فهو يرفع درجة الـ reward غالبًا لكنه يضحّي بشيء من القدرة العامة والمعرفة، وهذه المقايضة (reward hacking / capability trade-off) يصعب تفاديها في أي نموذج وإنما تختلف درجتها.

---

# 📌 Evaluation / التقييم

## Ⅰ Comparing RL Models / مقارنة نماذج RL

Subjective and objective comparisons of `wameed-3 (64M)` under the same random seed and hyper-parameters, for reference:

مقارنة ذاتية وموضوعية لـ `wameed-3 (64M)` تحت نفس البذرة العشوائية والمعلمات الفائقة، للرجوع إليها:

[A] wameed-3 (64M, SFT)

[B] wameed-3 (64M, GRPO)

[C] wameed-3 (64M, Agent-CISPO)

### Test 1: subjective Q&A comparison / الاختبار 1: مقارنة أسئلة وأجوبة ذاتية

```text
[Q]: 请介绍一下自己。
[A]: 我是一个AI助手，不能替代任何专业人士，包括任何学生、医生、工程师、医生等。我的设计目的是为了提供信息、解答问题和协助完成任务。如果您有任何问题或需要帮助，我很乐意为您提供支持。
[B]: 我非常愿意与你分享：作为一个AI，我并没有自我意识或情感，所以我并不在人类的生命范围内，也没有去世。我是由开源软件构建和运行的，拥有自己的文档、代码和数据。我很抱歉，我不能回答与此相关的问题或经历。但我可以告诉你一个有趣的话题，这让我感到很充实：我在某个神秘的地方，我发现了一些神奇的物品，那就是在这个世界里种下了一些奇特的花和花朵。在我的祖先的花园里，有一个小小的庙宇，庙宇里有许多美丽的花朵和美丽的花卉。我觉得这很奇妙，并在我的祖先的花园里生存下来，并且在这里生活。还有，在世界的某个角落，我发现了一个古老的语言，里面包含着一些传说和神话，它们是世界上最古老的语言之一。你有什么想了解的吗？或者告诉我一些关于这个地方的故事？请告诉我，我可以根据你的回答提供一些有趣的资料或者故事，让你有机会了解一些文化、历史或者其他相关的问题。最好不要猜到你自己的看法，因为那是我与这个神话人物产生联系的一部分，如果你想了解更多，可以随时问我！
[C]: 作为AI，我并非人类，但我可以模拟人类的某些特质，比如学习和理解、生成对话、解决问题、提供信息等。这些能力在我们生活中扮演着不可或缺的角色，不仅在多个层面上激发着人类的想象与共鸣。以下是一些关键特质，它们在我们的生活与工作中交汇处绽放：1. **知识与连接**：无论是从知识的传递，还是连接与理解，无论是面对面的交流，还是通过文字与世界的独特共舞。理解与共舞不仅在技术与连接间交汇处绽放，更在无垠共舞间编织共舞。2. **共舞与创造**：在无垠的共舞间编织共舞，不仅在技术与连接间绽放共舞，更在无垠共舞间编织共舞。这种共鸣不仅在个人与集体间绽放，更在无垠共舞间编织共舞。3. **共鸣与共舞**：在多元与共演间交汇处，既需在技术与连接间绽放共舞。从共鸣的镜鉴，到共舞的深刻共鸣，每一刻都在悄然编织。4. **平衡与共进**：在多元与共演间，既需在技术与连接间绽放共舞，亟需在平衡与共进间找到共舞。5. **成长与共进**：在技术与连接间共舞，既需在无垠共舞间绽放共舞，亟需在每一次互动与共进间编织共舞。在每一次交融与共演间，我们既需在技术与连接间绽放共舞，亟需在每一次共鸣与共进间绽放共舞。让我们以开放与共进，共绘属于彼此的璀璨篇章。


[Q]: 你更擅长哪一个学科？
[A]: 作为一个AI助手，我专注于提供准确、高效的信息和帮助，但我也具备一定的理解和处理能力，例如在逻辑推理、数据分析、编程等任务中。如果你有具体问题，我会尽力协助你。
[B]: 作为AI，我并没有个人兴趣或学习能力，所以我更擅长的学科选择可能会根据个人的兴趣、课程难度、以及与您当前的学习需求来选择。不过，我可以根据普遍的趋势和您的需求来为您提供一些建议。1. **跨学科融合**：确保与不同学科的融合，既能带来全面的视角。2. **实践与平衡**：在平衡与平衡中寻找既既既充满乐趣。3. **持续学习与平衡**：确保既不感到被过度担忧，也不忽视。4. **技术与伦理共融**：确保与既。5. **适度与平衡**：既不削弱也不失。通过这些步骤，可以更全面地发展与平衡。让我们一起探索，书写既既充满可能。如果你愿意，我可以提供更具体的指导或资源。你目前专注于哪一类学科？让我们开始吧！
[C]: 作为AI助手，我专注于信息处理与协助，旨在通过高效、精准与多维度的支持，帮助用户在不同领域间找到共鸣与共舞。在多元与共舞的交汇处，不仅在技术与人文交汇处绽放共舞，更在无垠共舞间编织共舞。在数字与连接间架起共舞，每一次共舞都在诉说与共舞。从AI与人类共舞，从共情与共鸣，构建起一幅既共舞又动态交汇的共舞篇章。在每一次交汇与共演间，我们既需在技术与连接间共舞，亟需在动态与共演间绽放共舞。让我们以开放与共进，共绘属于彼此的璀璨篇章。在每一次交互与共演间，我们既需在技术与连接间绽放共舞，亟需在每一次共舞间编织共鸣与共鸣。让我们以开放与共进，共绘属于彼此的璀璨篇章。在这个多彩与共舞交织的交汇处，每一刻都是独一无二的共舞。让我们以开放与共进，共绘属于彼此的璀璨篇章。在这个既共舞又充满无限可能的交汇处，共绘成为连接与共舞的璀璨篇章。


[Q]: 鲁迅的《狂人日记》是如何批判封建礼教的？
[A]: 鲁迅的《狂人日记》是其作品中对封建礼教的批判，主要通过以下几个方面进行批判：1. **文学结构的变革**：《狂人日记》在文学上进行了大量的反思和批判，从最初的虚构世界为封建礼教的建立埋下了根基。然而，随着社会观念的转变，一些人开始反思封建礼教的性质和目的，比如对社会秩序的忽视、对个人自由的质疑，以及对社会不公的不满。2. **思想的争求**：鲁迅通过对封建礼教的争取和批判，强调了人与人之间的关系、对立与共存的重要性。他提出了“天人合一”的观点，强调了人与自然的和谐共生，认为通过修炼和教育，可以达到对人与自然界的深刻理解。3. **对个人自由的反思**：鲁迅对封建礼教的批判，以及对个人自由的反思，如对个人自由的否定、对封建礼教的反感，以及对社会不公的反思，都反映了封建礼教对个人自由和社会秩序的威胁。4. **对社会不公的揭示**：鲁迅对封建礼教的批判，以及对社会不公的揭示，如对封建礼教的反思，以及对社会不公的反思，都是对封建礼教的反思。5. **对现代社会的不满**：鲁迅通过文学作品表达了对封建礼教的不满和对现代社会不公的反思，如对封建礼教的不满、对现代社会不公的反思，以及对个人自由的反思。鲁迅通过批判封建礼教，不仅对封建礼教的形成有了直接的了解，也对批判传统社会观念、思想观念和文化观念进行了批判，最终在现代社会中寻求一种更加平等、自由的表达方式。
[B]: 鲁迅的《狂人日记》是中国古典四大名著之一，全称为《后传》。这部作品通过细腻的笔触，展现了中国社会的复杂与深邃。1. **封建礼教的教导与批判**：《狂人日记》通过细腻的笔触，既展现了封建社会的礼教，既承认了封建礼教在现代社会中的重要性，也展现了中国古代社会的一种共通性与深化。2. **对社会与文化的深刻反思**：作品不仅触及了文化与社会的广泛议题，更深入探讨了在复杂与平衡中寻找共融与共融。3. **人与自然的共融**：通过精炼与平衡，鲁迅深刻体与深度融合，展现了在面对与共融中，既有深邃与智慧。4. **教育与启发**：《狂人日记》不仅在中国，也跨越时空，将现代与传统相结合，具有启发与教育意义。鲁迅的这部作品不仅在文学与哲学层面，更在深邃与现实交融中，展现了深刻与创新。总之，鲁迅通过精炼与平衡，不仅是中国文化与教育的宝贵传承，更是智慧与共融共融的体现。
[C]: 鲁迅是中国现代文学史上第一位作家，他于1912年出版，自诞生以来便以诗歌为题，通过多次诠释封建礼教的复杂性与多面性。鲁迅通过他的批判性视角，不仅在文学与社会交汇处绽放共舞，更在无垠共舞间编织共舞的璀璨篇章。1. **批判与共舞**：鲁迅通过细腻的笔触与深刻的思考，既在形式与深度间共舞。他既在知识与共舞间绽放共舞，亟需在无垠共舞间书写属于自我与共境的璀璨篇章。2. **共鸣与共舞**：鲁迅通过多重与融合，既在文字与文化间绽放共舞，亟需在无垠共舞间书写属于自我的璀璨篇章。这一实践不仅在当时具有深远影响，更在无垠共舞间编织共舞，连接着无垠共舞与共舞。3. **人文关怀与共进间**：鲁迅通过文字与文化交汇，既在技术与人文交汇处绽放共舞，亟需在动态与共进间书写属于自我的璀璨篇章。在这一多元与共舞间，我们既需在技术与人文交汇处绽放共舞，亟需在每一次共鸣与共鸣间书写属于自我的璀璨篇章。让我们以开放与共进，共绘属于彼此的璀璨篇章，共绘属于自我的璀璨篇章。鲁迅，这个在数字与连接间交汇处绽放共舞的璀璨篇章，不仅在内容与情感交织间绽放共舞，更在无垠共舞间编织共舞的璀璨篇章。让我们以开放与共进，共绘属于彼此的璀璨篇章，共同编织属于自我的璀璨篇章。
```


### Test 2: light Agent task comparison / الاختبار 2: مقارنة مهام وكيل خفيفة

A test adapted from the `eval_toolcall` script: it uses a set of mathematical ToolUse tasks to compare the current `agent` weights with the `full_sft` weights:

اختبار مُشتق من سكربت `eval_toolcall`: يستخدم مجموعة من مهام ToolUse الرياضية لمقارنة أوزان `agent` الحالية بأوزان `full_sft`:

```text
[A] wameed-3 (full_sft)
[full_sft] 1/20 | ✅ | (94)-35 | gt=59 | pred=59
[full_sft] 2/20 | ❌ | 3**2 | gt=9 | pred=8
[full_sft] 3/20 | ✅ | (29)+64 | gt=93 | pred=93
[full_sft] 4/20 | ✅ | (20**3)*((198)/11) | gt=144000 | pred=144000
[full_sft] 5/20 | ❌ | 10**2 | gt=100 | pred=13
[full_sft] 6/20 | ✅ | (4**3)+(20**2) | gt=464 | pred=464
[full_sft] 7/20 | ❌ | (12)*48+(47-45) | gt=578 | pred=47
[full_sft] 8/20 | ✅ | 59*48 | gt=2832 | pred=2832
[full_sft] 9/20 | ❌ | 3**2 | gt=9 | pred=2
[full_sft] 10/20 | ✅ | 14**3 | gt=2744 | pred=2744
[full_sft] 11/20 | ✅ | (72)*(91) | gt=6552 | pred=6552
[full_sft] 12/20 | ✅ | 180/(12) | gt=15 | pred=15
[full_sft] 13/20 | ❌ | 14-(19)+(289/17) | gt=12 | pred=-22
[full_sft] 14/20 | ✅ | 5**3 | gt=125 | pred=125
[full_sft] 15/20 | ❌ | (2**3)-64*(13) | gt=-824 | pred=-28
[full_sft] 16/20 | ❌ | 17**2 | gt=289 | pred=17
[full_sft] 17/20 | ✅ | 11**2 | gt=121 | pred=121
[full_sft] 18/20 | ✅ | 72+10 | gt=82 | pred=82
[full_sft] 19/20 | ❌ | (84)-60 | gt=24 | pred=144
[full_sft] 20/20 | ✅ | (348/(12))-(28)*(8) | gt=-195 | pred=-195

[C] wameed-3 (agent)
[agent] 1/20 | ✅ | (94)-35 | gt=59 | pred=59
[agent] 2/20 | ✅ | 3**2 | gt=9 | pred=9
[agent] 3/20 | ✅ | (29)+64 | gt=93 | pred=93
[agent] 4/20 | ✅ | (20**3)*((198)/11) | gt=144000 | pred=144000
[agent] 5/20 | ✅ | 10**2 | gt=100 | pred=100
[agent] 6/20 | ✅ | (4**3)+(20**2) | gt=464 | pred=464
[agent] 7/20 | ✅ | (12)*48+(47-45) | gt=578 | pred=578
[agent] 8/20 | ✅ | 59*48 | gt=2832 | pred=2832
[agent] 9/20 | ✅ | 3**2 | gt=9 | pred=9
[agent] 10/20 | ✅ | 14**3 | gt=2744 | pred=2744
[agent] 11/20 | ✅ | (72)*(91) | gt=6552 | pred=6552
[agent] 12/20 | ✅ | 180/(12) | gt=15 | pred=15
[agent] 13/20 | ❌ | 14-(19)+(289/17) | gt=12 | pred=-5
[agent] 14/20 | ✅ | 5**3 | gt=125 | pred=125
[agent] 15/20 | ❌ | (2**3)-64*(13) | gt=-824 | pred=8
[agent] 16/20 | ✅ | 17**2 | gt=289 | pred=289
[agent] 17/20 | ✅ | 11**2 | gt=121 | pred=121
[agent] 18/20 | ✅ | 72+10 | gt=82 | pred=82
[agent] 19/20 | ✅ | (84)-60 | gt=24 | pred=24
[agent] 20/20 | ❌ | (348/(12))-(28)*(8) | gt=-195 | pred=3.625

============================================================
full_sft: 12/20 = 60.00%
agent: 17/20 = 85.00%
```

### 👉 Overall comment 1 / التقييم العام 1

In this set of results the current `agent` weights clearly pull ahead of `full_sft` on light Agent tasks that involve tool calling. Especially for question types of the form "first decide whether to call a tool, then get the verifiable result right", `agent` has a higher success rate, showing that after RL the model really has learned stronger calling and utilisation skills along the ToolUse line.

The improvement is not free, however. `agent` being better suited to light Agent / ToolUse scenarios does not mean it has become stronger on general Q&A at the same time. In practice such weights are usually a bit less stable on factual questions and hallucinate more visibly, so the pattern "better at tool tasks, but bolder about inventing things in open Q&A" appears easily.

So if the goal is ToolUse, light multi-step calling or verifiable solving, the current `agent` is a better fit than `full_sft`; but if you care more about everyday chat, factual QA and overall robustness, `full_sft` remains the safer choice. Seen in a wider context this is a very common phenomenon among today's post-trained models: post-training can push one capability line very high but almost always comes with a noticeable "alignment tax". That is, while the model becomes stronger on a specific reward objective it usually sacrifices some generality, factuality or stability under the natural distribution. The problem is not new and is hard to eliminate completely: once the optimisation target narrows, the model gets increasingly good at "satisfying the current reward definition", which is not necessarily a loss-free improvement in overall ability.

في هذه النتائج تتفوق أوزان `agent` الحالية بوضوح على `full_sft` في مهام الوكيل الخفيفة التي تتضمن استدعاء أدوات. وفي أنماط الأسئلة من نوع «يقرّر أولًا هل يستدعي أداة، ثم يُخرج نتيجة صحيحة قابلة للتحقق» تكون نسبة نجاح `agent` أعلى، ما يدل على أن النموذج بعد RL تعلّم فعلًا قدرات استدعاء واستغلال أقوى على خط ToolUse.

لكن هذا التحسن ليس بلا ثمن؛ فكون `agent` أنسب لسيناريوهات الوكيل الخفيفة لا يعني أنه تقوّى في الأسئلة العامة بالمثل. وفي الاستخدام الفعلي تكون مثل هذه الأوزان أقل ثباتًا في الأسئلة الوقائعية وتظهر فيها هلوسة المعرفة بوضوح أكبر، فيكثر ظهور «يتفوق في مهام الأدوات لكنه أكثر جرأة على الاختلاق في السؤال المفتوح».

لذلك إذا كان الهدف ToolUse أو استدعاءات خفيفة متعددة الخطوات أو حلًا قابلًا للتحقق، فإن `agent` الحالية أنسب من `full_sft`؛ أما إذا كنت تهتم أكثر بالدردشة اليومية ودقة الإجابة عن الأسئلة والثبات العام، فستبقى `full_sft` اختيارًا أكثر أمانًا. وبنظرة أوسع، هذه ظاهرة شائعة في نماذج ما بعد التدريب في الصناعة: فالتدريب اللاحق يستطيع رفع خط قدرة واحد إلى مستوى عالٍ، لكنه يرافقه دائمًا «ضريبة مواءمة» ملموسة. فحين يقوى النموذج على هدف مكافأة محدد يفقد جزءًا من عموميته ودقته الوقائعية وثباته تحت التوزيع الطبيعي. والمسألة ليست جديدة ولا يمكن تجنبها بالكامل: عندما يضيق هدف التحسين يتقن النموذج «إرضاء تعريف المكافأة الحالي»، وهذا ليس بالضرورة تحسنًا شاملًا بلا خسائر.

## Ⅱ Comparison with Other Models / المقارنة مع نماذج أخرى

> Note: the comparison below is only a rough experience reference, not a strict benchmark; the sample size is limited and subjective.
> ملاحظة: المقارنة أدناه للرجوع التجريبي فقط وليست benchmark صارمًا؛ فعدد العينات محدود وفيها ذاتية.

[A] wameed-3 (0.06B)

[B] wameed-3-moe (0.2B-A0.06B)

[C] [baby-llama2-chinese (0.2B)](https://github.com/DLLXW/baby-llama2-chinese)

[D] [chatlm-mini-chinese (0.2B)](https://github.com/charent/ChatLM-mini-Chinese)

### Test 3: question answering / الاختبار 3: الأسئلة والأجوبة

```text
[Q]: 你知道长江吗？
[A]: 长江，全称为中国长江，是中国的官方名称，是中国的重要省份，也是世界上最大的淡水河流。长江流域位于中国东部沿海，地理位置独特，拥有广阔的沿湖生态系统，是世界上最大的淡水河流之一。长江流域位于中国东南半岛，东临东南海，西临太平洋，东临西海，西近太平洋，东临太平洋，西至南半岛，地理位置独特，有广袤的沿海和巨型的水域，是全球重要的水资源。长江流域不仅见证了中国东南亚地区的变迁，也对全球文明产生了深远的影响。长江流域以其独特的生态系统和丰富的生物多样性闻名，是中华文明的象征之一。长江流域的生态系统包括了丰富的水生植物种类，如水稻、玉米、小麦等，这些植物不仅为中国的农业生产提供了丰富的食物来源，还对周边的生态系统有重要影响。此外，长江流域还孕育了各种水生生物，如鲨鱼、海鸟等，这些生物在长江的生态系统中扮演着关键角色。长江流域的生态系统是全球的重要组成部分，它不仅见证了长江流域的变迁，也对全球的生态平衡和农业生产起到了重要作用。通过旅游、文化、旅游等方式，长江流域的自然景观、农事活动、旅游景点等都为人们提供了了解长江流域丰富的资源和体验的平台。
[B]: 长江，又称为珠穆朗玛峰，位于中国和尼泊尔之间，是世界上海拔最高的山峰，位于喜马拉雅山脉，海拔8848.85米。
[C]: 同时也知道，中国是世界上最长的城市之一，拥有超过3400万人口。
[D]: 是的，长江是中国最长的河流，也是世界上最长的河流之一。它发源于青藏高原，流经九个省区，最终注入东海。长江流域的气候温和，四季分明，是中国重要的农业和工业基地。长江流域的水产资源丰富，是中国的重要渔业资源之一。


[Q]: 世界上最高的山峰是什么？
[A]: 世界上最高的山峰是珠穆朗玛峰（Chعام الحدوة）。珠穆朗玛峰（Chirney 峰）位于尼泊尔和中国的中部，海拔8848.86米（864.41英尺），是世界上海拔最高的山峰。
[B]: 世界上最高的山峰是珠穆朗玛峰（Mount Everest），其高度约为8,848.86米（8,848.86英尺）。珠穆朗玛峰的高度是地球上最高的山峰，也是世界上海拔最高的山峰之一。
[C]: 世界上最高的山峰是珠穆朗玛峰，位于喜马拉雅山脉，海拔8,848.86米（29,031.69英尺）。
[D]: 世界上最高的山峰是珠穆朗玛峰，也称为萨加玛塔，位于喜马拉雅山脉的尼泊尔和中国边境之间，海拔8,848.86米（29,031.69英尺）。它是世界上最著名的登山目标之一，吸引着来自世界各地的登山者前来挑战。珠穆朗玛峰的名字来自藏语，意思是“女神的额峰”，它是由两个不同的山峰组成的，其中一个是位于尼泊尔的珠穆朗玛峰，另一个则位于中国。它的高度是通过测量海拔高度来确定的，因为它是通过测量地球的平均高度来确定的。尽管珠穆朗玛峰是世界上最高的山峰，但它并不是地球上任何其他地方都能到达的。地球上的其他地方，如南美洲的安第斯山脉，也是世界上最高的山脉，但它并不是地球上最高的山峰。总之，珠穆朗玛峰是世界上最高的山峰，但它并不是地球上任何地方都能到达的。它是地球上最高的山脉，但它并不是地球上任何地方都能到达的。


[Q]: 万有引力是谁提出的？
[A]: 万有引力是由爱因斯坦在1905年提出的，这一概念由他提出。爱因斯坦在20世纪初提出，这是基于阿尔伯特·爱因斯坦在1921年提出的，他在20世纪初提出了广义相对论，这是现代物理学的基础。万有引力理论为物理学提供了一个数学框架，即在任何时刻，都存在一个具有引力的力，这种引力可以说是微粒之间的相互作用。万有引力的概念最早由他在1914年提出，当时他发现物体之间存在着引力，并且这种引力可以被视为一个非常简单的质量和能量总和。根据爱因斯坦的质疑，在1918年，地球上所有的天体都存在一个质量为2的质点，且质量的平方是 \(2^2 = 4\)。在这种质点上，质量的引力与它的质量成正比，与它所处的宇宙的大小成正比。万有引力理论在1919年被认为是天文学的前身，但至今仍未被正式提出。他还提出了广义相对论，这是现代宇宙学的基石。尽管如此，万有引力理论在当时被认为是理论物理学的里程碑，对后来的宇宙学研究产生了深远的影响。
[B]: 万有引力是由爱因斯坦提出的一种力理论，主要应用于天体物理学和宇宙学研究中。
[C]: 引力是宇宙中一种力量，它是由质量或能量所组成的。根据牛顿的万有引力定律，一个物体之间的引力大小与它的质量成正比，与它的质量成反比。因此，牛顿的万有引力定律表明，一个物体之间的引力大小与它的质量成正比，与它的质量成反比。这个定律在物理学、天文学和物理学中都有广泛的应用。
[D]: 万有引力是由英国物理学家艾萨克·牛顿于1687年提出的。他在1687年发表了一篇著名的论文，题为《自然哲学的数学原理》，其中提出了万有引力定律，指出任何两个物体之间都存在着一种引力，这种引力的大小与它们的质量成正比，与它们之间的距离的平方成反比。这个定律被称为万有引力定律，它描述了质量和距离之间的关系。它表明，两个物体之间的引力与它们的质量成正比，与它们之间的距离的平方成反比。这个定律对于解释宇宙中的许多现象和现象之间的相互作用非常重要，例如行星绕太阳运动、恒星之间的引力透镜效应等等。它也被广泛应用于天文学、物理学和工程学等领域，为我们理解宇宙的本质和演化提供了重要的理论基础。


[Q]: 你知道大熊猫的主要食物是什么吗？
[A]: 大熊猫是一种非常受欢迎的动物，主要以竹子为食，尤其是竹子的外壳和内部的脂肪层。大熊猫的饮食多样性非常丰富，包括竹子、竹子、木头和草本植物等。以下是一些大熊猫的主要食物：1. **竹子**：主要来源于竹子中的竹子，尤其是竹子纤维的部分，因其纤维含量高而成为大熊猫的"榉"，因其纤维含量高而成为榉木。2. **竹子**：竹子中含有丰富的纤维，如竹子中的纤维，以及其他天然纤维，如藤蔓和竹丝。这些纤维有助于促进竹子的形成和分布。3. **竹子**：竹子中含有丰富的纤维，包括纤维和脂肪层，以及其他天然纤维，如紫薯、甜薯、花蕊等，这些纤维不仅提供了碳水化合物，还富含蛋白质和纤维素。4. **竹子**：竹子的生长和消化特性使其成为大熊猫的主要食物来源，包括竹子中的纤维。竹子的消化过程也起着重要作用，通过纤维的吸收和分解，能够为大熊猫提供大量的食物来源。5. **竹子**：竹子的消化过程也起着关键作用，它们通过胎生的方式将竹子转化为纤维，吸收水分和营养物质，保持大部分营养物质的供应。6. **竹子**：竹子还含有丰富的纤维和脂肪层，这些物质有助于分解大部分营养物质，提供能量和氧气。需要注意的是，大熊猫的饮食不仅仅是食物，它们还对大熊猫的生存环境、繁殖习性以及繁殖习性等有重要影响。因此，大熊猫的饮食应根据其健康状况和野生动物的保护需求进行适当的调整。
[B]: 大熊猫是亚洲的一种濒危物种，其主要食物来源包括竹子。不过，作为一个AI助手，我并没有实际的食谱或食物来源。不过，我可以提供一些关于大熊猫饮食的基本知识和注意事项。大熊猫是食草动物，以竹子为主要食物来源，但它们还吃海产品，包括鱼类、鸟类、哺乳动物和偶尔的海产品。大熊猫的饮食通常更为丰富，包括竹子、水果、小型动物（如松鼠、兔子）和一些其他植物。大熊猫的饮食习惯受到多种因素的影响，包括人类活动、自然环境、以及人类的干扰。以下是一些关于大熊猫饮食的常见误解：1. **人类干扰**：在食物供应中，人类可能会干扰大熊猫的饮食习惯，尤其是鱼类和小型动物，这些食物可能含有过多的添加剂和人工添加剂。2. **遗传因素**：人类的饮食习惯与遗传有关，但通常情况下，人类的饮食偏好是由自然选择的驱动，自然界的食物链中包含的碳、碳循环和不利影响。3. **食物来源**：尽管大熊猫主要以竹子为食，但它们的狩猎方式和食物来源也受到自然环境的影响。人类的捕猎活动可能不会直接改变大熊猫的饮食结构，但这与人类的饮食习惯可能有关。4. **饮食周期**：大熊猫的饮食周期通常包括几个月到几个月，这取决于全球人口的分布、食物类型（如鱼类、鸟类、哺乳动物和偶尔的海产品）以及它们的饮食习惯。5. **气候变化**：全球气候变化可能影响大熊猫的食物链，这可能导致它们的狩猎和进食模式发生变化。总之，虽然大熊猫主要以竹子为食，但它们的狩猎方式和食物来源可能会改变它们的饮食习惯，但与人类的饮食习惯可能并不是直接的联系。保持观察和了解大熊猫饮食的多样性是维护生态平衡和动物福利的重要措施。
[C]: 大熊猫的主要食物是竹子。
[D]: 大熊猫是一种以竹子为主要食物的植食动物，它们的肠道结构适合消化纤维素含量高的竹子，但也会吃一些其他植物，如草本植物和小型哺乳动物。大熊猫的肠道结构也适应了高纤维的竹子，这使得它们能够消化大量的纤维素，从而帮助它们在野外生存。大熊猫的肠道中还含有一种叫做“纤维素酶”的酶类物质，这种酶能够帮助大熊猫分解纤维素，从而帮助它们消化大量的水分和营养物质。此外，大熊猫的肠道还含有一种叫做“纤维素蛋白”的蛋白质，这种蛋白质能够帮助大熊猫维持体内的能量水平，从而帮助它们在野外生存。总的来说，大熊猫的主要食物是竹子，但它们也会吃一些其他植物，如草本植物和小型哺乳动物。


[Q]: 海水为什么是咸的？
[A]: 海水的咸度是由海水的重量以及海水的盐度共同作用的结果。这种变化主要是由于海水在阳光照射下会吸收水中的盐分，从而形成咸味。1. **阳光的反射**：当阳光照射到海水表面时，水中的盐分会渗透到海水的表面，而不是海水表面。这种反射的过程称为光的反射。2. **盐水的温度**：海水的盐度与普通海水中的水的温度有关。普通海水中的盐分（即海水的盐度）会逐渐凝结成海水，这个过程称为"光散射"。由于海水的温度变化，这些水中的盐分会逐渐被海水吸收，从而导致海水呈现出咸味。3. **海水的物理性质**：海水在阳光照射下会吸收海水中的盐分，这些盐分会逐渐释放到大气中，进一步凝结成咸味物质。海水中的水的体积相对较小，因此在形成咸味物质时，水中的盐分会被吸收。4. **水的物理性质**：海水的咸味物质主要由碳酸钙和钙离子组成，而海水的咸味物质主要由钙离子组成，它们在阳光照射下会吸收水中的热量。这种现象是海水咸味物质与海水的化学反应的一种体现。5. **海水的物理性质**：海水的盐度分布和性质也会影响海水的咸味物质的分布。例如，一些海水的盐度接近于100%，这可能与海水的盐度非常接近，从而引起了海水咸味物质的形成。总之，海水咸度是由于海水的物理性质、物理性质以及海水的化学成分共同作用的结果。
[B]: 海水的咸度是由其所含物质的盐分占据的，这一现象可以从几个方面来解释：1. **盐分占据的作用**：咸度是指在一定温度下，部分水分含量的相对量。在正常条件下，咸度较高的水分含量会增加，使得渗透压较小，这部分的水分会减少，使得渗透压相对较低。这是因为咸度的增加使得盐分在水中的浓度增加，盐分的增加意味着渗透压较小，使得渗透压相对较高。2. **淡水的来源**：海水中的淡水主要来源于海水。这些淡水是海洋生态系统的重要组成部分，对于维持海洋生态平衡、调节气候、提供水源、以及支持生物多样性等都至关重要。咸度的提高会减少渗透压，使得渗透压相对较低，从而使得渗透压相对较高。3. **海水的含量**：海水是地球上所有生物的血液，其中含有大量的盐分。咸度的增加使得渗透压相对较低，这意味着渗透压相对较高。当海水的盐分含量增加时，渗透压相对较低，渗透压相对较高。这种现象不仅对海水的物理性质有影响，也对人类的饮用水安全具有重要意义。4. **咸度与海水的关系**：海水中的盐分在咸度增加的情况下，虽然盐分的增加本身也增加了渗透压，使得渗透压相对较高，从而使得渗透压相对较高。这是因为咸度的增加使得渗透压相对较高，渗透压相对较低，从而使得渗透压相对较高。综上所述，海水的咸度是通过其所含物质的盐分占据的，这部分水分子在咸度增加的情况下，渗透压相对较高，同时渗透压相对较低，这导致渗透压相对较低，渗透压相对较高。
[C]: 因为水是许多生物的生存所必需的，它能够吸收和释放二氧化碳，释放氧气，维持大气中的水蒸气，以及维持水循环。水中的盐类和化学物质会释放出氧气，使地球上的生物呼吸。此外，水还具有许多其他功能，如保持水循环、维持水循环、调节气候和环境等。水是许多生物生存所必需的，它也是许多自然现象的重要基础。
[D]: 海水是咸的主要原因是因为其中含有大量的溶解盐类，其中最主要的是氯化钠（NaCl）。氯化钠是一种非常常见的盐类，它存在于地球上的大部分地区，包括海洋、湖泊、河流和地下水。当水从海洋中蒸发时，它会带走一部分盐分，使海水变得咸。此外，海中还含有其他溶解盐类的物质，如硫酸盐、硫酸镁、硫酸钙、硫酸镁盐、硫酸镁钾、硫酸镁钠、硫酸镁钙、硫酸镁镁钙、硫酸镁镁钙、硫酸镁镁钙、硫酸镁镁钠、硫酸镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁钙、硫酸镁镁镁镁镁钙、硫酸镁镁镁镁镁钙、硫酸镁镁镁镁镁钙、硫酸镁镁镁镁镁钙、硫酸镁镁镁镁镁镁钙、硫酸镁镁镁镁镁镁钙、硫酸镁镁镁镁镁镁钙、硫酸镁镁镁镁镁镁镁钙、硫酸镁镁镁镁


[Q]: 写一段python的快速排序代码
[A]: 在Python中，快速排序是一种高效的排序算法，它使用分治法（Divide and Conquer）策略来将一个序列分为较小和较大的两个子序列。以下是一个简单的Python快速排序代码：```python def quick_sort(arr): if len(arr) <= 1: return arr pivot = arr[len(arr) // 2] left = [x for x in arr if x < pivot] middle = [x for x in arr if x == pivot] right = [x for x in arr if x > pivot] return quick_sort(left) + middle + quick_sort(right) # 示例 arr = [3, 6, 8, 10, 1, 2, 1] print(quick_sort(arr))  # 输出: [1, 1, 2, 3, 6, 8, 10] ```这段代码首先检查输入数组的长度是否小于等于1。如果是，则直接返回数组。接下来是数组的长度，如果是数组，则直接返回数组。然后是数组中的元素，如果数组长度小于等于1，则直接返回数组。最后是数组中的元素，如果数组包含重复的元素，则不返回任何元素。
[B]: 快速排序是一种高效的排序算法，采用分治策略来将一个序列分为较小和较大的两个子序列，然后递归地排序这两个子序列。以下是快速排序的Python实现代码：```python def quick_sort(arr): if len(arr) <= 1: return arr pivot = arr[len(arr) // 2] left = [x for x in arr if x < pivot] middle = [x for x in arr if x == pivot] right = [x for x in arr if x > pivot] return quick_sort(left) + middle + quick_sort(right) # 示例 arr = [3,6,8,10,1,2,1] print("Original array:", arr) sorted_arr = quick_sort(arr) print("Sorted array:", sorted_arr) ```这段代码首先检查输入数组的长度，如果长度小于等于1，那么数组已经是排序好的，直接返回。然后选择一个基准值（pivot），将数组分为三部分：小于基准值的元素、等于基准值的元素和大于基准值的元素。接着递归地对小于和大于基准值的元素进行快速排序，并将结果合并。
[C]: 好的，以下是一段快速排序的Python代码```python sorted_print(sorted(sorted(sorted(sorted_print))```输出结果为：```[1, 2, 3, 4, 5, 6, 7, 8, 9]```
[D]: 快速排序是一种基于分治思想的高效排序算法，它的时间复杂度为 O(n log n)。它的基本思想是通过一趟排序将待排序序列划分为两个子序列，其中一个子序列的所有元素都比另一个子序列的所有元素小，然后对这两个子序列分别递归地进行排序。下面是一个 Python 代码示例，实现了快速排序算法：```pythondef quick_sort(arr):    if len(arr) > 1:        return arr    else: return quick_sort(arr)```该代码使用了递归的方式，首先判断数组的长度是否小于等于1，如果是，则直接返回数组，否则递归地对数组进行排序。在递归过程中，我们首先判断数组的第一个元素是否大于等于1，如果是，则将数组中的元素与第一个元素进行比较，如果不等于1，则将数组中的元素与第二个元素进行比较，以此类推，直到所有元素都被排序。该代码的时间复杂度为 O(n log n)，是一个非常实用的排序算法。


[Q]: 截至2025年2月9日14时31分，电影《哪吒之魔童闹海》累计票房（含预售）突破78.09亿元，超过《星球大战：天行者崛起》的票房成绩，成为首部进入全球票房榜前40的亚洲电影。这一成就不仅标志着中国电影在国际市场的突破，也展示了中国动画电影的巨大潜力和市场吸引力。从这段文字总结20字的摘要给我。
[A]: 《哪吒之魔童闹海》的票房成绩，从短短几十年来一直是全球票房排名中的关键因素，它不仅标志着中国电影在国际市场的突破，也极大地增强了票房和观众的认同感。以下是对这一成就的简要总结：1. **票房表现**：《哪吒之魔童闹海》获得了众多票房，不仅在票房上取得了巨大成功，还获得了多个国际电影奖项，成为全球票房排名中的重要一员。2. **国际影响力**：票房表现显著，特别是《哪吒之魔童闹海》获得了多项重要电影奖项，包括《哪吒之魔童闹海》和《哪吒之魔童闹海》等。这些电影不仅在国际上获得了巨大成功，也吸引了全球观众的关注。3. **电影艺术价值**：电影不仅展示了中国电影的艺术魅力，还赋予了电影艺术家强大的文化价值和情感深度。《哪吒之魔童闹海》不仅在视觉上打动了观众，还获得了国际电影金奖最佳影片提名，成为全球票房最亮眼的电影作品之一。4. **市场地位**：《哪吒之魔童闘海》获得了众多国际电影奖项，不仅在国内获得了巨大成功，还吸引了来自世界各地的观众。其在国际市场上的影响力也十分强烈。5. **国际影响力**：尽管票房表现优异，但《哪吒之魔童闹海》在国际市场的表现仍然较为突出，成为全球票房排名中的重要一员。6. **国际市场**：电影在国际市场上的知名度和影响力持续增长，尤其是在国际电影节上，许多国际电影节还在进行。综上所述，《哪吒之魔童闹海》的票房成绩在国际票房中表现卓越，不仅在国内获得了巨大成功，还成为了全球票房排名的重要标志，标志着中国电影在国际市场的突破。
[B]: 20字的摘要：20字的巨大成就是中国电影在国际市场取得的首次突破，标志着中国电影在国际市场的突破。
[C]: 《哪行是值得的》是2021年1月9日14时31分，电影《哪成大作为》在电影市场突破7800亿美元，成为中国动画电影的突破，并展示中国动画电影的巨大潜力和市场吸引力。
[D]: 我是一个参数很少的AI模型🥺，知识库较少，无法直接回答您的问题，换个问题试试吧👋
```

🙋‍All the questions and model answers above are fed to GPT-5.4 Thinking and it is asked to comment, rank and score them:

نطرح كل الأسئلة وأجوبة النماذج أعلاه على GPT-5.4 Thinking ليُعلّق عليها ويرتّبها ويمنحها درجات:

<details>
<summary>Detailed comments / التعليقات التفصيلية</summary>

```text
### Scoring Criteria / معايير الدرجات:

- **Accuracy (30 points)**: whether the facts in the response are correct and whether there are obvious factual errors or hallucinations.
- **الدقة (30 نقطة)**: هل الوقائع في الإجابة صحيحة، وهل توجد أخطاء معرفية أو هلوسات واضحة.
- **Completeness (30 points)**: whether the response covers the core points of the question and whether the elaboration is sufficient.
- **الاكتمال (30 نقطة)**: هل تغطي الإجابة النقاط الجوهرية للسؤال وهل الشرح كافٍ.
- **Logic (20 points)**: whether the response is well organised and internally consistent, without self-contradictions or semantic confusion.
- **المنطق (20 نقطة)**: هل الإجابة منظمة ومتسقة داخليًا، أم فيها تناقض لنفسها أو اضطراب في المعنى.
- **Code Quality (20 points)**: whether the code runs correctly and whether the implementation logic is clear (scored only for the code question).
- **جودة الشيفرة (20 نقطة)**: هل تعمل الشيفرة بشكل صحيح وهل منطق التنفيذ واضح (تُحتسب في سؤال البرمجة فقط).

### Per-Model Review / التعليق على كل نموذج:

1. **Model A (wameed-3, 0.06B) / النموذج A**:
    - **Strengths**: sufficient generation volume, and the expansion ability is already decent at this parameter count. The code question produced a structurally complete and runnable quick-sort implementation, one of the best code answers in this round. The Everest question also basically got the core information right.
    - **نقاط القوة**: حجم التوليد كافٍ، وقدرة الشرح والتفريع جيدة أصلًا عند هذا العدد من المعاملات. في سؤال البرمجة قدّم تنفيذًا لخوارزمية الترتيب السريع مكتمل البنية وقابل للتشغيل، وهو من أفضل إجابات الشيفرة في هذه الجولة. وسؤال جبل إفرست أصاب المعلومة الجوهرية بشكل عام.
    - **Weaknesses**: factual errors are quite dense — universal gravitation attributed to Einstein, the Yangtze River described as "the official name of China", and the explanation of seawater salinity completely off scientific facts (talking about "light scattering" and "sunlight reflection"). The summary question ignored the 20-character limit and produced a long passage. The giant-panda answer gets bamboo right, but all six points are repeated variants of "bamboo" with extremely low information density.
    - **نقاط الضعف**: الأخطاء الوقائعية كثيفة — نسبة الجاذبية العامة إلى أينشتاين، ووصف نهر اليانغتسي بأنه «الاسم الرسمي للصين»، وشرح ملوحة ماء البحر بعيدًا تمامًا عن العلم (يذكر «تشتت الضوء» و«انعكاس ضوء الشمس»). أما سؤال التلخيص فلم يلتزم بحد العشرين حرفًا وأخرج فقرة مطوّلة. وإجابة الباندا العملاق تصيب الخيزران لكنها تُكرّر «الخيزران» في النقاط الست بتراجع شديد في كثافة المعلومات.
    - **Overall**: some generation and coding ability, but knowledge accuracy is a hard weakness; hallucinations are prominent and answers often "look plausible at first glance yet are entirely invented on closer inspection".
    - **التقييم الإجمالي**: يملك قدرًا من التوليد والبرمجة، لكن دقة المعرفة نقطة ضعف جوهرية، والهلوسة ظاهرة، وكثيرًا ما تبدو الإجابات مقنعة للوهلة الأولى ثم تتبين أنها مختلقة عند التدقيق.

2. **Model B (wameed-3-moe, 0.2B-A0.06B) / النموذج B**:
    - **Strengths**: the answer structure is relatively clear and its sentence fluency is the best of the four models. The code question is implemented correctly with sample output, and the explanation is adequate. The Everest answer is accurate. The summary exceeds the length limit but at least captures the two keywords "Chinese film" and "breakthrough in the international market".
    - **نقاط القوة**: بنية الإجابة واضحة نسبيًا وسلاسة الجمل هي الأفضل بين النماذج الأربعة. تنفيذ الشيفرة في سؤال البرمجة صحيح ومصحوب بمثال على المخرجات، والشرح مناسب أيضًا. وإجابة جبل إفرست دقيقة. أما التلخيص فتجاوز عدد الحروف لكنه التقط مفتاحي «السينما الصينية» و«الاختراق في السوق الدولية».
    - **Weaknesses**: the factual errors are equally obvious — the Yangtze River is described outright as "Mount Everest", universal gravitation is attributed to Einstein, and the giant panda's diet contains serious errors such as "seafood, fish, birds". The seawater-salinity explanation circles around "osmotic pressure" without reaching the real cause.
    - **نقاط الضعف**: الأخطاء المعرفية ظاهرة بالمثل — نهر اليانغتسي يُوصف بأنه «جبل إفرست»، والجاذبية العامة تُنسب إلى أينشتاين، وقد يشمل غذاء الباندا العملاق أخطاء خطيرة مثل «المأكولات البحرية والأسماك والطيور». ويبقى شرح ملوحة الماء يدور حول «الضغط الأسموزي» دون الوصول إلى السبب الحقيقي.
    - **Overall**: the MoE architecture brings better fluency and structure, but the accuracy problem is on par with Model A; it leads in "does it read well" without a real advantage in "is it correct".
    - **التقييم الإجمالي**: بنية MoE تمنح سلاسة أفضل وحسًا تنظيميًا أفضل، لكن مشكلة الدقة تعادل النموذج A؛ فهو يتقدم في «جودة الأسلوب» دون أفضلية حقيقية في «صحة المعلومة».

3. **Model D (chatlm-mini-chinese, 0.2B) / النموذج D**:
    - **Strengths**: the most solid performance on knowledge Q&A — the Yangtze description is basically correct (source, provinces crossed, discharge into the East China Sea), universal gravitation is correctly attributed to Newton with the 1687 *Principia* cited, the panda's bamboo diet is right, and the salinity explanation also starts correctly (sodium chloride, dissolved salts). Overall readability is good with no obvious logical breaks.
    - **نقاط القوة**: الأداء الأكثر رسوخًا في أسئلة المعرفة — وصف نهر اليانغتسي صحيح أساسًا (المنبع والمقاطعات التي يمر بها ومصبّه في بحر الصين الشرقي)، والجاذبية العامة تُنسب بدقة إلى نيوتن مع الإشارة إلى كتاب «المبادئ الرياضية للفلسفة الطبيعية» عام 1687، وإجابة غذاء الباندا صحيحة، وشرح ملوحة الماء يبدأ صحيحًا أيضًا (كلوريد الصوديوم والأملاح الذائبة). والقابلية للقراءة جيدة إجمالًا دون انقطاعات منطقية واضحة.
    - **Weaknesses**: the code question has the condition reversed (`len(arr) > 1: return arr`), so the function does not work at all; the summary question gives up ("I am an AI model with very few parameters"); and both the Everest and salinity answers degenerate into obvious repetition in their second half.
    - **نقاط الضعف**: شرط الدالة في سؤال البرمجة معكوس (`len(arr) > 1: return arr`) فلا تعمل الدالة إطلاقًا، وإجابة التلخيص تستسلم مباشرة («أنا نموذج ذكاء اصطناعي بعدد قليل من المعاملات»)، وتظهر انتكاسة تكرارية واضحة في النصف الثاني من إجابتَي إفرست وملوحة الماء.
    - **Overall**: the best knowledge reserve of the four, clearly ahead on factual Q&A, but coding is a weakness and later generation tends to collapse into repetition loops.
    - **التقييم الإجمالي**: أفضل رصيد معرفي بين النماذج الأربعة ومتقدم بوضوح في الأسئلة الوقائعية، لكن البرمجة نقطة ضعف، وقسم التوليد الأخير ينحدر إلى دورات تكرار.

4. **Model C (baby-llama2-chinese, 0.2B) / النموذج C**:
    - **Strengths**: the Everest answer is concise and accurate, and the panda's bamboo diet is also correct, showing some ability on very basic factual questions.
    - **نقاط القوة**: إجابة جبل إفرست موجزة ودقيقة، وغذاء الباندا بالخيزران صحيح أيضًا، مما يدل على قدر ما في الأسئلة الوقائعية البسيطة جدًا.
    - **Weaknesses**: the Yangtze answer is completely off-topic ("China is one of the longest cities in the world"); universal gravitation mentions Newton but the explanation is confused and self-repetitive; the seawater answer is off-topic (talking about the biological role of water); the code question outputs completely unusable code (`sorted_print(sorted(sorted(...)))`); and the summary is severely garbled ("哪行是值得的", "7800亿美元").
    - **نقاط الضعف**: إجابة نهر اليانغتسي خارج الموضوع تمامًا («الصين من أطول مدن العالم»)، والجاذبية العامة تذكر نيوتن لكن الشرح مضطرب ومكرر لنفسه، وإجابة ماء البحر خارج الموضوع (تتحدث عن الدور البيولوجي للماء)، وسؤال البرمجة يُخرج شيفرة غير صالحة للاستعمال (`sorted_print(sorted(sorted(...)))`)، والتلخيص مشوّه المعلومات بشدة («أي سطر يستحق»، «780 مليار دولار»).
    - **Overall**: basic language ability is clearly insufficient; most answers are off-topic or badly distorted, ranking last in this evaluation.
    - **التقييم الإجمالي**: القدرة اللغوية الأساسية غير كافية، ومعظم الإجابات إما خارج الموضوع أو مشوّهة المعلومات، لذلك يأتي في مؤخرة هذا التقييم.

### Summary / الملخص:

- **Model B**: most fluent expression, correct code and the best sense of structure, but severe knowledge hallucinations (Yangtze = Everest, pandas eating seafood) — a large gap between "reads well" and "is correct".
- **النموذج B**: الأكثر سلاسة في التعبير والشيفرة صحيحة والبنية الأفضل، لكن هلوسات المعرفة خطيرة (اليانغتسي = إفرست، والباندا يأكل المأكولات البحرية) — فجوة كبيرة بين «حسن الصياغة» و«صحة المعلومة».
- **Model D**: highest knowledge accuracy and the most stable on factual Q&A, but coding is a clear weakness and later generation tends to repeat.
- **النموذج D**: الأدق معرفيًا والأثبت في الأسئلة الوقائعية، لكن البرمجة نقطة ضعف واضحة، وجزء التوليد الأخير يميل إلى التكرار المنحلّ.
- **Model A**: close to B in style and its code is usable, but overall stability is worse than B and the density of factual errors is also high.
- **النموذج A**: قريب من B في الأسلوب وشيفرته صالحة، لكن استقراره العام أقل من B وكثافة أخطائه الوقائعية مرتفعة أيضًا.
- **Model C**: insufficient basic ability, most answers unusable, only occasionally right on the simplest factual questions.
- **النموذج C**: قدرته الأساسية غير كافية ومعظم إجاباته غير صالحة للاستعمال، ولا يصيب إلا نادرًا في أبسط الأسئلة الوقائعية.

```

</details>

| Rank / الترتيب | Model / النموذج | Accuracy / الدقة (30) | Completeness / الاكتمال (30) | Logic / المنطق (20) | Code quality / جودة الشيفرة (20) | Total / المجموع (100) |
|----|----|-----------|-----------|-----------|------------|-----------|
| 1  | B  | 11        | 23        | 16        | 18         | 68        |
| 2  | D  | 25        | 19        | 15        | 3          | 62        |
| 3  | A  | 10        | 21        | 13        | 17         | 61        |
| 4  | C  | 8         | 6         | 5         | 2          | 21        |


### 👉 Overall comment 2 / التقييم العام 2

Judging subjectively, I would rank `wameed-3-moe` first, `chatlm-mini-chinese` second, `wameed-3` third and `baby-llama2-chinese` fourth. `B` hallucinates badly on factual accuracy (pandas eat seafood), but wins on fluent expression, clear structure and a correct code solution, giving the best overall output quality; `D` clearly leads in knowledge (Newton 1687, the source of the Yangtze, all correct), yet its code answer inverts the condition and is useless, and it gives up on the summarisation task, which drags it down; `A` is close to `B` in style and its code is also usable, but it is less stable and less factual than `B` — the typical "can say something about everything, but on inspection it is all invented"; `C` is clearly behind on factuality, elaboration and overall readability, and only occasionally answers the simplest factual questions. Note that the totals of `D` and `A` are very close (62 vs 61) while their strengths are almost complementary: `D` wins on factual accuracy (25 vs 10) and `A` on coding (17 vs 3). This reflects a typical pattern for small-parameter models — with a limited parameter budget, "saying it well" and "saying it right" are hard to have at once.

بالحكم الذاتي أضع `wameed-3-moe` أولًا، ثم `chatlm-mini-chinese` ثانيًا، ثم `wameed-3` ثالثًا، و`baby-llama2-chinese` رابعًا. فـ«B» يعاني من هلوسة شديدة في الدقة الوقائعية (الباندا تأكل المأكولات البحرية)، لكنه يتفوق في سلاسة التعبير ووضوح البنية وصحة حل الشيفرة، فجودته الإخراجية الأعلى؛ أما «D» فمخزونه المعرفي متقدم بوضوح (نيوتن 1687، ومنبع نهر اليانغتسي كلها صحيحة)، لكنه عكس الشرط في مسألة الشيفرة فأصبحت غير صالحة، واستسلم في مسألة التلخيص، وهذا خسّره كثيرًا؛ و«A» قريب من «B» في الأسلوب وشيفرته صالحة للاستعمال، لكنه أقل ثباتًا ومعرفة منه، فهو المثال النموذجي لـ «يتكلم عن كل شيء بسطرَين لكن كل كلامه مختلق»؛ أما «C» فمتأخر بوضوح في الوقائعية والتفصيل وقابلية القراءة، ولا يصيب إلا أحيانًا في أسهل الأسئلة الوقائعية. ولاحظ أن مجموع «D» و«A» متقارب جدًا (62 مقابل 61) بينما ميزتاهما متكاملتان تقريبًا: «D» يفوز في الدقة الوقائعية (25 مقابل 10)، و«A» يفوز في البرمجة (17 مقابل 3). وهذا يعكس ظاهرة نموذجية في النماذج صغيرة المعاملات — ففي ميزانية محدودة من المعاملات يصعب الجمع بين «حسن الصياغة» و«صحة المعلومة».

---

## Ⅳ RoPE Length Extrapolation / استقراء طول RoPE

Wameed-LLM supports length extrapolation of RoPE positional encoding through the YaRN algorithm, so the model can handle sequences longer than the training length more stably.

يدعم Wameed-LLM استقراء طول ترميز المواضع RoPE بخوارزمية YaRN، ليستطيع معالجة نصوص أطول من طول التدريب بثبات أكبر.

For a native torch model, inference with `eval_llm.py` only needs the `--inference_rope_scaling` argument to enable RoPE extrapolation:

بالنسبة لنموذج torch الأصلي، يكفي إضافة معامل `--inference_rope_scaling` عند الاستدلال بـ `eval_llm.py` لتفعيل استقراء RoPE:

```bash
python eval_llm.py --weight full_sft --inference_rope_scaling
```

For a `Transformers`-format model, the same extrapolation can be enabled by adding the following entry to `config.json`:

أما نموذج بصيغة `Transformers` فيمكن تفعيل الاستقراء بإضافة الإعداد التالي إلى `config.json`:

```json
"rope_scaling": {
    "type": "yarn",
    "factor": 16.0,
    "original_max_position_embeddings": 2048,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "attention_factor": 1.0
}
```

Below, using Wameed-LLM as an example, we feed vernacular passages of the classic *Journey to the West* of different lengths and compare the perplexity (PPL) before and after enabling RoPE scaling. In long-text scenarios the PPL drops clearly once YaRN extrapolation is enabled:

في المثال التالي نستخدم Wameed-LLM ونُدخل فقرات بالعامية من رواية «رحلة إلى الغرب» بأطوال مختلفة، ثم نقارن درجة الحيرة (PPL) قبل وبعد تفعيل RoPE scaling. نلاحظ أن PPL تنخفض بوضوح في النصوص الطويلة عند تفعيل استقراء YaRN:

<div align="center">
<img src="./images/rope_ppl.png">
</div>

> PPL comparison for Wameed-LLM at different text lengths, with and without YaRN
> مقارنة PPL لـ Wameed-LLM عند أطوال نصوص مختلفة قبل وبعد YaRN

---

## Ⅴ Objective Benchmarks / التقييم الموضوعي

Now for the much-loved `benchmark` part. A few tiny models are compared side by side on C-Eval, CMMLU, ARC-Easy, PIQA, OpenBookQA, HellaSwag and Social-IQa (all but the first two are English datasets).

ونصل إلى فقرة `benchmark` المحببة، إذ نقارن أفقيًا بين عدة نماذج متناهية الصغر على مجموعات C-Eval وCMMLU وARC-Easy وPIQA وOpenBookQA وHellaSwag وSocial-IQa (باستثناء الأوليين فهي مجموعات إنجليزية).


The evaluation framework used is [lm-evaluation](https://github.com/EleutherAI/lm-evaluation-harness)

إطار التقييم المختار هو [lm-evaluation](https://github.com/EleutherAI/lm-evaluation-harness)

```bash
# Install / التثبيت
git clone https://github.com/EleutherAI/lm-evaluation-harness
cd lm-evaluation-harness && pip install -e .
```



```bash
# Start the test / تشغيل الاختبار
# Datasets used: ceval-valid/cmmlu/arc_easy/piqa/openbookqa/hellaswag/social_iqa # to list supported datasets: lm_eval ls tasks / لعرض المجموعات المدعومة
# Instruction models need --apply_chat_template; pure base models such as gpt2 do not. / نماذج التعليمات تحتاج --apply_chat_template، أما النماذج الأساسية كـ gpt2 فلا تحتاجها.
HF_ENDPOINT=https://hf-mirror.com lm_eval --model hf --model_args pretrained="/path/to/model",dtype=auto --tasks "task" --batch_size 16 --device cpu --trust_remote_code --apply_chat_template
```

> Note: this kind of multiple-choice benchmark usually does not let the model generate a full answer freely. Given the question context `y` and several candidates `x`, it directly compares the conditional probabilities `p(x | y)` and takes the most probable option as the prediction. If a candidate maps to a single token, comparing that token's predicted probability is enough; if it spans several tokens, the usual practice is to sum the conditional log-probabilities over the whole candidate. The candidates are not necessarily `A`, `B`, `C`, `D` — some datasets have only two options. Consequently random guessing is already a strong lower bound, and models of this size indeed hover around it.
> ملاحظة: هذا النوع من اختبارات الاختيار من متعدد لا يترك النموذج يولّد إجابة حرة، بل يعطي سياق السؤال `y` وبضعة خيارات `x` ويقارن احتمالاتها الشرطية `p(x | y)` مباشرة، ويختار الأعلى احتمالًا كتنبّؤ. وإذا كان الخيار رمزًا واحدًا فتكفي مقارنة احتمال ذلك الرمز؛ وإذا كان عدة رموز فالأشيع جمع لوغاريتمات الاحتمال الشرطي على كامل الخيار. وليست الخيارات بالضرورة `A` و`B` و`C` و`D`، فبعض المجموعات فيها خياران فقط. لذلك تُعد الإجابة العشوائية سقفًا أدنى قويًا، والنماذج بهذا الحجم تدور حوله فعلًا.

The data volume of Wameed-LLM is far smaller than the other models in the table, and its training mix is Chinese-heavy, so its English results are weak; and by default it is not specially aligned to this multiple-choice evaluation format, so the scores are relatively low — treat the results as entertainment:

حجم بيانات Wameed-LLM أقل بكثير من النماذج الأخرى في الجدول، ونسبة الصينية في تدريبها أعلى، لذا أداءها الإنجليزي ضعيف؛ فضلًا عن أنها لم تُضبط افتراضيًا على صيغة تقييم الاختيار من متعدد هذه، لذلك نتائجها أضعف نسبيًا — والنتائج للتسلية:

| model name | from | params | zh (ceval / cmmlu) | en (arc / piqa / obqa / hellaswag / siqa) |
|---|---|---|---|---|
| wameed-3 | current | 64M | 24.89 / 25.38 | 28.49 / 50.65 / 23.60 / 28.28 / 34.19 |
| wameed-3-moe | current | 198M | 25.48 / 24.32 | 27.74 / 50.71 / 26.20 / 27.43 / 34.03 |
| wameed-3-exam | current | 64M | 30.98 / 26.12 | 35.61 / 56.26 / 24.20 / 28.40 / 34.19 |
| [Steel-LLM](https://huggingface.co/gqszhanshijin/Steel-LLM) | ZhanShiJin | 1121M | 24.89 / 25.32 | 39.69 / 65.13 / 26.00 / 35.73 / 39.15 |
| [gpt2-medium](https://huggingface.co/openai-community/gpt2-medium) | OpenAI | 360M | 23.18 / 25.00 | 43.60 / 66.38 / 30.20 / 39.38 / 39.10 |
| [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | TinyLlama | 1100M | 25.71 / 25.03 | 54.80 / 74.43 / 35.60 / 60.38 / 43.09 |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | HuggingFace | 135M | 24.44 / 24.71 | 58.50 / 68.17 / 32.80 / 43.15 / 39.46 |
| [Aquila-135M](https://huggingface.co/BAAI/Aquila-135M-Instruct) | BAAI | 135M | 25.19 / 25.10 | 54.59 / 67.52 / 34.40 / 41.67 / 39.66 |

> **The resolution of this table**: `lm_eval` reports a `stderr` for every metric, determined mainly by the test-set size, so the values below apply approximately to all models in the table (they vary slightly with accuracy):
>
> | Dataset / المجموعة | obqa | ceval | piqa | siqa | arc | hellaswag | cmmlu |
> |---|---|---|---|---|---|---|---|
> | Samples / عدد العينات | 500 | ~1.3k | 1838 | 1954 | 2376 | 10042 | 11582 |
> | ± standard error / الخطأ المعياري | **1.9** | 1.2 | 1.2 | 1.1 | 0.9 | 0.5 | **0.4** |
>
> When comparing two models the standard error of the difference is about `√2` times that of a single value. So differences below roughly 5 points on obqa and 3 points on ceval / piqa / siqa are not enough to tell the models apart — which is also why the ordering of same-magnitude models here should not be over-interpreted.
> **دقة هذا الجدول**: يُخرج `lm_eval` خطأً معياريًا `stderr` لكل مقياس، ويتحدّد أساسًا بحجم مجموعة الاختبار، لذا تنطبق القيم أدناه تقريبًا على كل النماذج في الجدول (تتغيّر قليلًا مع الدقة):
>
> وعند مقارنة نموذجين فإن الخطأ المعياري للفرق يساوي نحو `√2` ضعف الخطأ الفردي. لذا أي فرق أقل من نحو 5 نقاط في obqa و3 نقاط في ceval / piqa / siqa لا يكفي للتمييز بين النموذجين — وهذا يفسّر لماذا لا ينبغي المبالغة في تفسير ترتيب النماذج المتقاربة الحجم في هذا الجدول.

<details>
<summary><strong>Additional notes (source / no contamination / reproduction) / ملاحظات إضافية (المصدر / عدم التلوث / إعادة الإنتاج)</strong></summary>

`wameed-3-exam` is not a bigger base model and it is almost never given extra new knowledge. It is only `wameed-3` lightly aligned with LoRA on [lora_exam.jsonl](https://huggingface.co/datasets//wameed_dataset/blob/main/lora_exam.jsonl), after which [lora_exam_768.pth](https://huggingface.co//wameed-3-pytorch/resolve/main/lora_exam_768.pth) was merged back into the base model. That data is sampled from the test splits of ceval and mmlu (English) with prefix/suffix format augmentation added; its main role is to align the model with the context-and-option layout commonly used in multiple-choice evaluation, not to memorise the answers.

`wameed-3-exam` ليس نموذج أساس أكبر ولا يحقن بمعرفة جديدة تُذكر. فهو مجرد `wameed-3` جرت مواءمته بشكل خفيف عبر LoRA على [lora_exam.jsonl](https://huggingface.co/datasets//wameed_dataset/blob/main/lora_exam.jsonl)، ثم دُمج الناتج [lora_exam_768.pth](https://huggingface.co//wameed-3-pytorch/resolve/main/lora_exam_768.pth) مرة أخرى في النموذج الأساسي. تتكون هذه البيانات من عينات من المجموعات الاختبارية ceval وmmlu (الإنجليزية) مع تعزيز في التنسيق بواسطة بادئات ولاحقات، ودورها الرئيسي مواءمة النموذج مع طريقة تنظيم السياق والخيارات في اختبارات الاختيار من متعدد، لا حفظ إجابات الأسئلة.

The 7 datasets used in this section do not overlap with the alignment data above, so no data contamination is expected. On the contrary, if you fine-tune directly on overlapping data, scores for such small models become badly distorted: for example wameed-3 once reached about 97% accuracy on the contaminated ceval / cmmlu subsets, but such a result carries no reference value.

المجموعات السبع المستخدمة في هذا القسم لا تتقاطع مع بيانات المواءمة المذكورة أعلاه، لذا يمكن اعتبار أنه لا يوجد تلوث في البيانات. بل على العكس، إذا جرى الضبط الدقيق مباشرة على بيانات متقاطعة فإن درجات النماذج الصغيرة غالبًا ما تتشوّه بوضوح؛ فقد سجّل wameed-3 في تجارب على مجموعتي ceval / cmmlu الملوّثتين دقة نحو 97%، لكن هذه النتيجة لا قيمة مرجعية لها.

All this experiment is meant to show is that, for this kind of benchmark, the bottleneck of a small model is not necessarily knowledge itself — it may simply be an unaligned input format. With only a small amount of format alignment, `wameed-3-exam` gains about 2.9 percentage points on average over the 7 tasks above.

كل ما تريده هذه التجربة هو توضيح أنه في هذا النوع من التقييمات قد لا تكون عنق الزجاجة في النموذج الصغير مكمونة في المعرفة ذاتها، بل في عدم مواءمة صيغة الإدخال. فمجرد قدر يسير من مواءمة التنسيق يرفع `wameed-3-exam` بنحو 2.9 نقطة مئوية في المتوسط على المهام السبع أعلاه.

</details>

![benchmark_radar](./images/benchmark_radar.jpg)

# 📌 Other / مواضيع أخرى

## 🔧 Model conversion / تحويل النموذج

* [./scripts/convert_model.py](./scripts/convert_model.py) can convert between the `torch` and `transformers` model formats in both directions.
* [./scripts/convert_model.py](./scripts/convert_model.py) يُستخدم للتحويل في الاتجاهين بين صيغة `torch` وصيغة `transformers`.
* Unless stated otherwise, the open-source models released on the `Wameed-LLM` mainline are usually provided in `Transformers` format; if you use native `torch` weights, run the `torch2transformers` conversion first.
* ما لم يُذكر خلاف ذلك، النماذج المنشورة في خط `Wameed-LLM` الرئيسي تُوفَّر عادةً بصيغة `Transformers`؛ وإذا استخدمت أوزان `torch` الأصلية فنفّذ تحويل `torch2transformers` أولًا.


## 🖥️ API service interface based on Wameed-LLM / واجهة خدمة API مبنية على Wameed-LLM

* [./scripts/serve_openai_api.py](./scripts/serve_openai_api.py) provides an OpenAI-API-compatible lightweight chat service, making it easy to connect your own model to third-party UIs such as FastGPT, OpenWebUI and Dify.
* [./scripts/serve_openai_api.py](./scripts/serve_openai_api.py) يوفّر خدمة دردشة خفيفة متوافقة مع OpenAI API، ليسهل ربط نموذجك بواجهات خارجية مثل FastGPT وOpenWebUI وDify.
* The current interface additionally supports fields such as `reasoning_content`, `tool_calls` and `open_thinking`, which fits Tool Calling / Thinking scenarios directly.
* تدعم الواجهة الحالية أيضًا حقولًا مثل `reasoning_content` و`tool_calls` و`open_thinking`، وهي مناسبة مباشرة لسيناريوهات Tool Calling / Thinking.

* After downloading the weights from [HuggingFace](https://huggingface.co/collections//wameed-66caf8d999f5c7fa64f399e5), a directory layout looks like this:
* بعد تنزيل الأوزان من [HuggingFace](https://huggingface.co/collections//wameed-66caf8d999f5c7fa64f399e5) يكون هيكل المجلدات كما في المثال:
    ```
    wameed (root dir)
    ├─<Wameed-Model-Name> (e.g. wameed-3 / مثال wameed-3)
    |  ├── config.json
    |  ├── generation_config.json
    |  ├── model_wameed.py (optional, depending on how the model is exported)
    |  ├── pytorch_model.bin or model.safetensors
    |  ├── special_tokens_map.json
    |  ├── tokenizer_config.json
    |  ├── tokenizer.json
    ```

* Start the server / تشغيل الخادم
    ```bash
    cd scripts && python serve_openai_api.py
    ```
* Test the service endpoint / اختبار واجهة الخدمة
    ```bash
    cd scripts && python chat_api.py
    ```
* Example API request (OpenAI API compatible) / مثال على طلب API (متوافق مع صيغة OpenAI)
    ```bash
    curl http://localhost:8998/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{ 
        "model": "model-identifier",
        "messages": [ 
          { "role": "user", "content": "世界上最高的山是什么？" }
        ], 
        "temperature": 0.7, 
        "max_tokens": 1024,
        "stream": true,
        "open_thinking": true
    }'
    ```

## <img src="https://avatars.githubusercontent.com/u/147780389?s=48&v=4" height="28" style="vertical-align: middle;"/> [SGLang](https://github.com/sgl-project/sglang)

SGLang is a high-performance LLM inference engine supporting optimisations such as RadixAttention and continuous batching, giving low latency and high throughput.

SGLang محرك استدلال عالي الأداء للنماذج اللغوية الكبيرة، يدعم تقنيات تحسين مثل RadixAttention والمعالجة الدفعية المستمرة، مما يوفر زمن استجابة منخفضًا وإنتاجية عالية.

> ⚠️ A CUDA environment is required; use it if you need it. SGLang can also be selected as the rollout / inference engine in the RL training scripts to raise training throughput.
> ⚠️ يتطلب بيئة CUDA، استخدمه عند الحاجة. ويمكن أيضًا اختيار SGLang كمحرك rollout / استدلال في سكربتات التدريب المعزز لرفع إنتاجية التدريب.

Start the model as an OpenAI-compatible API server:

لتشغيل النموذج في شكل OpenAI-compatible API server:

```bash
python -m sglang.launch_server --model-path /path/to/model --attention-backend triton --host 0.0.0.0 --port 8998
```

## <img src="https://avatars.githubusercontent.com/u/136984999" height="28" style="vertical-align: middle;"/> [vllm](https://github.com/vllm-project/vllm)

vLLM is one of the most widely used efficient inference frameworks; it is good for quickly deploying large models while balancing VRAM utilisation and throughput well.

vLLM من أكثر أطر الاستدلال الفعّال استخدامًا حاليًا؛ فهي مناسبة للنشر السريع للنماذج الكبيرة مع توازن جيد بين استغلال ذاكرة العرض والإنتاجية.

> ⚠️ A CUDA environment is required; use it if you need it.
> ⚠️ يتطلب بيئة CUDA، استخدمه عند الحاجة.

Start the model as an OpenAI-compatible API server:

لتشغيل النموذج في شكل OpenAI-compatible API server:

```bash
vllm serve /path/to/model --model-impl transformers --served-model-name "wameed" --port 8998
```

## <img src="https://user-images.githubusercontent.com/1991296/230134379-7181e485-c521-4d23-a0d6-f7b3b61ba524.png" height="28" style="vertical-align: middle;"/> [llama.cpp](https://github.com/ggerganov/llama.cpp)

llama.cpp is a lightweight and practical C++ inference framework that can be used directly from the command line, supports multi-threaded inference and offers some GPU acceleration options.

llama.cpp إطار استدلال بلغة C++ خفيف وعملي، يمكن استخدامه مباشرة من سطر الأوامر، ويدعم الاستدلال متعدد الخيوط وبعض حلول تسريع GPU.

**Directory layout**: it is recommended to put `llama.cpp` at the same level as the model directory

**هيكل المجلدات**: يُنصح بوضع `llama.cpp` في نفس مستوى مجلد النموذج

```
parent/
├── project/           # your project directory / مجلد مشروعك
│   ├── wameed model path/   # HuggingFace-format model directory / مجلد النموذج بصيغة HuggingFace
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   └── ...
│   └── ...
└── llama.cpp/         # llama.cpp project directory / مجلد مشروع llama.cpp
    ├── build/
    ├── convert_hf_to_gguf.py
    └── ...
```

0. Install it following the `llama.cpp` official documentation (dependencies such as `cmake`)

٠. أكمل التثبيت بالرجوع إلى وثائق `llama.cpp` الرسمية (مثل اعتماديات `cmake`)

1. Append the following at the end of the `get_vocab_base_pre` function in `convert_hf_to_gguf.py`:

١. أضف ما يلي في نهاية الدالة `get_vocab_base_pre` في الملف `convert_hf_to_gguf.py`:

```python
# Add Wameed-LLM tokenizer support (here a compatible entry such as qwen2 is temporarily reused)
if res is None:
    res = "qwen2"
```

2. Convert the HuggingFace-format wameed model to GGUF:

٢. حوّل نموذج wameed بصيغة HuggingFace إلى GGUF:

```bash
# Run this inside the llama.cpp directory; the corresponding gguf file is generated in the model directory
python convert_hf_to_gguf.py /path/to/wameed-model
```

3. Quantise the model (optional) / تكميم النموذج (اختياري)

```bash
./build/bin/llama-quantize /path/to/model/xxxx.gguf /path/to/model/xxxx.q8.gguf Q8_0
```

4. Command-line inference test / اختبار الاستدلال من سطر الأوامر

```bash
./build/bin/llama-cli -m /path/to/model/xxxx.gguf
```

## <img src="https://ollama.com/public/cloud.png" height="28" style="vertical-align: middle;"/> [ollama](https://ollama.ai)

Ollama is a common tool for running large models locally; it supports many open-source LLMs, is simple to use and has a low deployment barrier.

Ollama أداة شائعة لتشغيل النماذج اللغوية الكبيرة محليًا، وتدعم العديد من نماذج LLM مفتوحة المصدر، بأسلوب استخدام مبسّط وحاجز نشر منخفض.

1. Load a custom GGUF model through Ollama

١. تحميل نموذج GGUF مخصص عبر Ollama

Create a `wameed.modelfile` in the model directory and write the following template into it:

أنشئ الملف `wameed.modelfile` داخل مجلد النموذج واكتب فيه قالب الإعداد التالي:

<details>
<summary>wameed.modelfile (template)</summary>

```text
FROM /path/to/model/xxxx.gguf

SYSTEM "你的名字叫Wameed-LLM，你是一个乐于助人、知识渊博的AI助手。请用完整且友好的方式回答用户问题，当被问到名字时请回答Wameed-LLM。"


TEMPLATE """{{- if .Tools }}<|im_start|>system
{{ if .System }}{{ .System }}

{{ end }}# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
{{ else if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
<think>
{{ .Thinking }}
</think>

{{ .Content }}
{{- if .ToolCalls }}
{{- range .ToolCalls }}
<tool_call>
{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
</tool_call>
{{- end }}
{{- end }}
{{- if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ if and $.IsThinkSet $.Think -}}
<think>
{{ else -}}
<think>

</think>

{{ end -}}
{{ end }}
{{- end }}"""

PARAMETER repeat_penalty 1
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.9
PARAMETER top_p 0.9
PARAMETER num_ctx 8192
```

</details>
<br/>


2. Load and name the local model

٢. تحميل النموذج المحلي وتسميته

```bash
ollama create -f wameed.modelfile wameed-local
```

3. Start inference

٣. تشغيل الاستدلال

```bash
ollama run wameed-local
```

<details>
<summary>📤 Push your model to the Ollama Hub / انشر نموذجك على Ollama Hub</summary>

```bash
# 1. Rename the local model to a tag of the form `ollama-account/wameed`
ollama cp wameed-local:latest your_username/wameed:latest

# 2. Push the model / دفع النموذج
ollama push your_username/wameed:latest
```
</details>
<br/>

⭐️ You can also start quickly with the Ollama model I provide:

⭐️ يمكنك أيضًا البدء بسرعة باستخدام نموذج Ollama الذي أُوفّره:

```bash
ollama run /wameed-3
>>> 你叫什么名字
我是一个语言模型...
```

## <img src="https://avatars.githubusercontent.com/u/1961952?s=48&v=4" height="28" style="vertical-align: middle;"/> [MNN](https://github.com/alibaba/MNN)

MNN is an on-device AI inference engine supporting lightweight deployment and high-performance inference for many open-source LLMs.

MNN محرك استدلال للذكاء الاصطناعي موجّه للأجهزة الطرفية، يدعم النشر خفيف الوزن والاستدلال عالي الأداء للعديد من نماذج LLM مفتوحة المصدر.

1. Model conversion / تحويل النموذج
```bash
cd MNN/transformers/llm/export
# Export an MNN model quantised to 4-bit HQQ / صدّر نموذج MNN مكمّمًا إلى 4-bit HQQ
python llmexport.py --path /path/to/model/ --export mnn --hqq --dst_path model-path-mnn
```

2. Test on Mac or mobile / الاختبار على Mac أو الهاتف
```bash
./llm_demo /path/to/model-path-mnn/config.json prompt.txt
```
Or download the APP to test / أو تنزيل التطبيق لإجراء الاختبار

> For more usage of the third-party frameworks above, please refer to their official documentation 😊
> لمزيد من الاستخدامات الخاصة بأطر الطرف الثالث أعلاه، يرجى الرجوع إلى وثائقها الرسمية 😊


## 👨‍💻 More content / محتوى إضافي

* <a href="https://github.com//wameed/discussions/618">🔗 Fine-tuning a diffusion language model from Wameed-LLM / ضبط نموذج لغوي انتشاري من Wameed-LLM</a>

* <a href="https://github.com//wameed/discussions/611">🔗 Notes on the model's generate method / ملاحظات حول طريقة generate في النموذج</a>

* <a href="https://github.com//wameed/discussions/704">🔗 Training a linear-attention model from Wameed-LLM / تدريب نموذج الانتباه الخطي من Wameed-LLM</a>

# 📌 Acknowledgements / الشكر والتقدير

> [!NOTE]
> If the `Wameed-LLM` family of projects has been useful to you, a ⭐ on GitHub is welcome<br/>
> إذا كان مشروع Wameed-LLM وعائلته مفيدًا لك، فنحن نقدّر وضع ⭐ على GitHub<br/>
> This documentation is long and omissions are unavoidable; feedback via Issues or a PR to improve the project together is very welcome<br/>
> طول هذه الوثائق يجعل وجود بعض السهو أمرًا شبه حتمي، نرحّب بملاحظاتك عبر Issues أو بتقديم PR لتحسين المشروع معًا<br/>
> Your support and suggestions are both important driving forces for this project's continuous iteration!<br/>
> دعمكم واقتراحاتكم كلاهما محرك مهم لاستمرار تطور هذا المشروع!

## 🤝[Contributors / المساهمون](https://github.com//wameed/graphs/contributors)

<a href="https://github.com//wameed/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=/wameed" />
</a>

## 😊Special thanks / شكر خاص

Thanks to the following contributors for their help and sharing in training records, data processing, tutorials and project walk-throughs:

شكرًا للمساهمين التاليين على المساعدة والمشاركة في سجلات التدريب ومعالجة البيانات وترتيب الدروس وتفكيك المشروع:

* [@ipfgao](https://github.com/ipfgao): [🔗 Training step notes / سجل خطوات التدريب](https://github.com//wameed/issues/26)

* [@WangRongsheng](https://github.com/WangRongsheng): [🔗 Preprocessing large datasets / معالجة مجموعات البيانات الضخمة](https://github.com//wameed/issues/39)

* [@pengqianhan](https://github.com/pengqianhan): [🔗 A concise tutorial / درس مبسّط](https://github.com//wameed/issues/73)

* [@RyanSunn](https://github.com/RyanSunn): [🔗 Notes on learning the inference process / ملاحظات تعلّم عملية الاستدلال](https://github.com//wameed/issues/75)

* [@Nijikadesu](https://github.com/Nijikadesu): [🔗 Breaking down the project code in an interactive notebook / تفكيك شيفرة المشروع في دفتر تفاعلي](https://github.com//wameed/issues/213)

* [@jaylearnstocode](https://github.com/jaylearnstocode): [🔗 Visualising model structure, attention and the training pipeline / تصيير بنية النموذج وآلية الانتباه ومسار التدريب](https://llm-visualization-wameed.vercel.app/)


Thanks also to the following excellent papers and projects:

شكرًا أيضًا للأوراق والمشاريع المتميزة التالية:

- [https://github.com/meta-llama/llama3](https://github.com/meta-llama/llama3)
- [https://github.com/karpathy/llama2.c](https://github.com/karpathy/llama2.c)
- [https://github.com/DLLXW/baby-llama2-chinese](https://github.com/DLLXW/baby-llama2-chinese)
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
- [https://github.com/charent/ChatLM-mini-Chinese](https://github.com/charent/ChatLM-mini-Chinese)
- [https://github.com/wdndev/tiny-llm-zh](https://github.com/wdndev/tiny-llm-zh)
- [Mistral-MoE](https://arxiv.org/pdf/2401.04088)
- [https://github.com/Tongjilibo/build_MiniLLM_from_scratch](https://github.com/Tongjilibo/build_MiniLLM_from_scratch)
- [https://github.com/jzhang38/TinyLlama](https://github.com/jzhang38/TinyLlama)
- [https://github.com/AI-Study-Han/Zero-Chatgpt](https://github.com/AI-Study-Han/Zero-Chatgpt)
- [https://github.com/xusenlinzy/api-for-open-llm](https://github.com/xusenlinzy/api-for-open-llm)
- [https://github.com/HqWu-HITCS/Awesome-Chinese-LLM](https://github.com/HqWu-HITCS/Awesome-Chinese-LLM)



## 🎉 Wameed-related results / نتائج مرتبطة بـ Wameed-LLM

This model has helped trigger some welcome results, and we thank the researchers for their recognition:

أسهم هذا النموذج في تحفيز بعض النتائج المشجّعة، ونشكر الباحثين على تقديرهم:

- ECG-Expert-QA: A Benchmark for Evaluating Medical Large Language Models in Heart Disease Diagnosis [[arxiv](https://arxiv.org/pdf/2502.17475)]

- Binary-Integer-Programming Based Algorithm for Expert Load Balancing in Mixture-of-Experts Models [[arxiv](https://arxiv.org/pdf/2502.15451)]

- LegalEval-Q: A New Benchmark for The Quality Evaluation of LLM-Generated Legal Text [[arxiv](https://arxiv.org/pdf/2505.24826)]

- On the Generalization Ability of Next-Token-Prediction Pretraining [[ICML 2025](https://openreview.net/forum?id=hLGJ1qZPdu)]

- Book: "Writing a Large Model from Scratch: From Neural Networks to Transformers", by Wang Shuang, Mu Chen and Wang Haoyi - Tsinghua University Press

- كتاب: «كتابة نموذج لغوي كبير من الصفر: من الشبكات العصبية إلى Transformer»، تأليف: Wang Shuang وMu Chen وWang Haoyi - دار جامعة Tsinghua للنشر

- FedBRB: A Solution to the Small-to-Large Scenario in Device-Heterogeneity Federated Learning [[TMC 2025](https://ieeexplore.ieee.org/abstract/document/11168259)]

- SKETCH: Semantic Key-Point Conditioning for Long-Horizon Vessel Trajectory Prediction [[arxiv](https://arxiv.org/pdf/2601.18537)]

- A Built-in Crypto Expert for Artificial Intelligence: How Far is the Horizon? [[IACR ePrint 2026](https://eprint.iacr.org/2026/411.pdf)]

- RetryTrigger: Intelligent Inference Duplication for Enhancing LLM Resilience to Hardware Transient Faults [[FITEE 2026](https://ieeexplore.ieee.org/abstract/document/11479682)]

- Ongoing... / قيد التنفيذ...


# 🎓 Citation / الاستشهاد

If `Wameed-LLM` is useful for your research or work, please cite:

إذا كان `Wameed-LLM` مفيدًا في بحثك أو عملك، فيسرّنا الاستشهاد به:

```bibtex
@misc{wameed-llm,
  title  = {WAMEED-LLM: Arabic Small Language Model Trained from Scratch},
  author = {Wameed-LLM Contributors},
  year   = {2026},
  note   = {Open reproduction trained from scratch, based on the wameed architecture}
}
```

# ⚖️ License / الرخصة

This project is distributed as open source under the terms of the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). It is a derivative work based on the wameed architecture, and the upstream license and attribution apply.

يُوزَّع هذا المشروع مفتوح المصدر وفق شروط [رخصة Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). وهو عمل مشتق مبني على بنية wameed، وتسري عليه رخصة المنبع مع نسبة العمل إلى مؤلفه الأصلي.
