"""P5.7.1 pre-move contract: local offline export and standalone reload."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoModelForCausalLM

from model.model_wameed import WameedConfig, WameedForCausalLM

IDS = torch.tensor([[1, 5, 7, 9, 11, 13]])


def tsha(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def local_python_texts():
    texts = set()
    for sub in ('model', 'wameed'):
        base = os.path.join(ROOT, sub)
        for dirpath, _dirs, files in os.walk(base):
            if '__pycache__' in dirpath:
                continue
            for name in files:
                if name.endswith('.py'):
                    with open(os.path.join(dirpath, name), 'r',
                              encoding='utf-8') as f:
                        texts.add(f.read().replace('\r\n', '\n'))
    return texts


class ExportStandaloneContractTests(unittest.TestCase):
    def test_export_reload_and_clean_offline_child(self):
        work = tempfile.mkdtemp(prefix='wameed_p57_export_')
        self.addCleanup(shutil.rmtree, work, True)
        export_dir = os.path.join(work, 'export')
        cfg = WameedConfig(
            hidden_size=16, num_hidden_layers=2, vocab_size=48,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=32, max_position_embeddings=32,
            tie_word_embeddings=True)
        had_cfg = hasattr(WameedConfig, '_auto_class')
        old_cfg = getattr(WameedConfig, '_auto_class', None)
        had_lm = hasattr(WameedForCausalLM, '_auto_class')
        old_lm = getattr(WameedForCausalLM, '_auto_class', None)
        try:
            torch.manual_seed(11)
            model = WameedForCausalLM(cfg)
            model.eval()
            WameedConfig.register_for_auto_class()
            WameedForCausalLM.register_for_auto_class('AutoModelForCausalLM')
            model.to(torch.float16)
            model.save_pretrained(export_dir, safe_serialization=False)
        finally:
            if had_cfg:
                WameedConfig._auto_class = old_cfg
            elif hasattr(WameedConfig, '_auto_class'):
                delattr(WameedConfig, '_auto_class')
            if had_lm:
                WameedForCausalLM._auto_class = old_lm
            elif hasattr(WameedForCausalLM, '_auto_class'):
                delattr(WameedForCausalLM, '_auto_class')

        export_files = sorted(os.listdir(export_dir))
        self.assertIn('model_wameed.py', export_files)
        local_texts = local_python_texts()
        exported_py = [n for n in export_files if n.endswith('.py')]
        self.assertTrue(exported_py)
        for name in exported_py:
            with open(os.path.join(export_dir, name), 'r',
                      encoding='utf-8') as f:
                text = f.read().replace('\r\n', '\n')
            self.assertIn(text, local_texts, name)

        with open(os.path.join(export_dir, 'config.json'), encoding='utf-8') as f:
            saved_cfg = json.load(f)
        selected = {k: saved_cfg.get(k) for k in (
            'model_type', 'hidden_size', 'num_hidden_layers', 'vocab_size',
            'auto_map', 'architectures')}
        self.assertEqual(selected, {
            'model_type': 'wameed', 'hidden_size': 16,
            'num_hidden_layers': 2, 'vocab_size': 48,
            'auto_map': {
                'AutoConfig': 'model_wameed.WameedConfig',
                'AutoModelForCausalLM':
                    'model_wameed.WameedForCausalLM'},
            'architectures': ['WameedForCausalLM']})

        reloaded = AutoModelForCausalLM.from_pretrained(
            export_dir, trust_remote_code=True)
        reloaded.eval()
        reloaded16 = AutoModelForCausalLM.from_pretrained(
            export_dir, trust_remote_code=True, torch_dtype=torch.float16)
        reloaded16.eval()
        with torch.no_grad():
            orig_out = model(IDS).logits
            reload_out = reloaded(IDS).logits
            reload16_out = reloaded16(IDS).logits
        self.assertEqual(type(reloaded).__qualname__, 'WameedForCausalLM')
        self.assertEqual(tsha(orig_out),
                         '6fe85a7b78687ddddcf60f34e3304052f8d4a0d72a354afeadbba59f536b84fa')
        self.assertEqual(tsha(reload_out),
                         '1637054243a73afe2b7c51a453953ad2d2ed3840e20e257abec19280357f8dc7')
        self.assertEqual(tsha(reload16_out),
                         '5092d8b17fbd8df58a9121a53a89b8f5759da6fd0302383a49e8bc1938515f8c')
        self.assertFalse(torch.equal(reload16_out, orig_out))
        self.assertEqual(tuple(reload_out.shape), (1, 6, 48))
        self.assertEqual(reload_out.dtype, torch.float32)

        child_script = os.path.join(work, 'child.py')
        child_out = os.path.join(work, 'child_result.json')
        with open(child_script, 'w', encoding='utf-8') as f:
            f.write(
                "import json, sys, os, hashlib\n"
                "rn=os.path.normcase(os.path.abspath(sys.argv[3]));"
                " vn=os.path.normcase(os.path.abspath(sys.argv[4]))\n"
                "res={'sys_path_repo': any((os.path.normcase(os.path.abspath(p))==rn or "
                "(os.path.normcase(os.path.abspath(p)).startswith(rn+os.sep) and "
                "not os.path.normcase(os.path.abspath(p)).startswith(vn))) "
                "for p in sys.path if p)}\n"
                "try:\n"
                "    import torch\n"
                "    from transformers import AutoModelForCausalLM\n"
                "    m=AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True)\n"
                "    m.eval()\n"
                "    ids=torch.tensor([[1,5,7,9,11,13]])\n"
                "    with torch.no_grad(): out=m(ids).logits\n"
                "    res.update(ok=True, cls=type(m).__name__, shape=list(out.shape), "
                "dtype=str(out.dtype))\n"
                "    res['sha256']=hashlib.sha256(out.contiguous().numpy().tobytes()).hexdigest()\n"
                "except Exception as exc:\n"
                "    res.update(ok=False, error=type(exc).__name__, msg=str(exc)[:400])\n"
                "with open(sys.argv[2], 'w', encoding='utf-8') as f: json.dump(res, f)\n")
        env = {k: v for k, v in os.environ.items()
               if k not in ('PYTHONPATH', 'PYTHONHOME')}
        env.update({
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'HF_DATASETS_OFFLINE': '1',
            'HF_HOME': os.path.join(work, 'child_hf'),
            'XDG_CACHE_HOME': os.path.join(work, 'child_cache'),
            'TORCH_HOME': os.path.join(work, 'child_torch'),
            'PYTHONIOENCODING': 'utf-8'})
        proc = subprocess.run(
            [sys.executable, '-I', '-B', child_script, export_dir, child_out,
             ROOT, sys.prefix],
            cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', timeout=180)
        self.assertEqual(proc.returncode, 0)
        with open(child_out, encoding='utf-8') as f:
            child = json.load(f)
        self.assertFalse(child.get('sys_path_repo'))
        self.assertTrue(child.get('ok'), child)
        self.assertEqual(child.get('cls'), 'WameedForCausalLM')
        self.assertEqual(child.get('shape'), [1, 6, 48])
        self.assertEqual(child.get('dtype'), 'torch.float32')
        self.assertEqual(child.get('sha256'), tsha(reload_out))


if __name__ == '__main__':
    unittest.main()
