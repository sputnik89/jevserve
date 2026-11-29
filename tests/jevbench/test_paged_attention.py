from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
"""Physical-page ownership and ragged, causal attention across page boundaries."""

import importlib.util
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jevbench.paged_attention import PageAllocator


class PageAllocatorTests(unittest.TestCase):
    def test_shared_prefix_is_reclaimed_only_after_last_owner(self):
        pool = PageAllocator(5)
        prefix = pool.allocate(2)
        pool.retain(prefix)
        pool.retain(prefix)
        private = pool.allocate(3)
        self.assertEqual(pool.occupied, 5)
        with self.assertRaises(RuntimeError):
            pool.allocate(1)
        pool.release(prefix)
        pool.release(private)
        self.assertEqual(pool.occupied, 2)
        pool.release(prefix)
        self.assertEqual(pool.occupied, 2)
        pool.release(prefix)
        self.assertEqual(pool.occupied, 0)
        self.assertEqual(set(pool.allocate(5)), set(range(5)))


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires model runtime")
class PagedAttentionTests(unittest.TestCase):
    def test_failed_growth_discards_partial_pool_and_allows_retry(self):
        import torch
        from transformers import Qwen3Config
        from jevbench.paged_attention import PagedKV

        config = Qwen3Config(num_hidden_layers=2, num_key_value_heads=2, head_dim=16)
        pool = PagedKV(SimpleNamespace(config=config, layers=[]), torch.device("cpu"))
        original = torch.zeros
        calls = 0

        def allocate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("injected allocation failure")
            return original(*args, **kwargs)

        with patch.object(torch, "zeros", side_effect=allocate):
            with self.assertRaisesRegex(RuntimeError, "injected allocation failure"):
                pool.reserve(8, torch.float32)
        pool.clear()
        self.assertEqual(pool.layers, [])
        self.assertEqual(pool.allocator.refs, [])
        pool.reserve(8, torch.float32)
        self.assertEqual(len(pool.layers), 2)

    def check_attention(self, device):
        import torch
        from transformers import Qwen3Config
        from jevbench.paged_attention import PagedKV, paged_attention_forward

        config = Qwen3Config(num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
        backbone = SimpleNamespace(config=config, layers=[])
        pool = PagedKV(backbone, torch.device(device))
        module = SimpleNamespace(_jevbench_pages=pool, layer_idx=0)
        torch.manual_seed(41)
        for prefix_length in (127, 128, 129):
            lengths = [1, 129, 257]
            width = max(lengths)
            with torch.inference_mode():
                pool.reserve(pool.pages_for(prefix_length) + sum(pool.pages_for(n) for n in lengths), torch.float32)
                pk = torch.randn(1, 2, prefix_length, 16, device=device)
                pv = torch.randn_like(pk)
                pool.store_prefix(SimpleNamespace(layers=[SimpleNamespace(keys=pk, values=pv)]), prefix_length)
                pool.branch(lengths)
                q = torch.randn(3, 4, width, 16, device=device)
                k = torch.randn(3, 2, width, 16, device=device)
                v = torch.randn_like(k)
                actual, _ = paged_attention_forward(module, q, k, v, None, 0.25)
                for b, length in enumerate(lengths):
                    keys = torch.cat([pk, k[b:b+1, :, :length]], dim=2).repeat_interleave(2, dim=1)
                    values = torch.cat([pv, v[b:b+1, :, :length]], dim=2).repeat_interleave(2, dim=1)
                    mask = torch.arange(prefix_length + length, device=device)[None, :] <= (
                        prefix_length + torch.arange(length, device=device)[:, None])
                    expected = torch.nn.functional.scaled_dot_product_attention(q[b:b+1, :, :length], keys, values,
                                                                                attn_mask=mask, scale=0.25)
                    torch.testing.assert_close(actual[b:b+1, :length], expected.transpose(1, 2), atol=1e-5, rtol=1e-5)
                # Prefix pages are shared and immutable, including a partial page.
                slots = torch.tensor([p * 128 + j for p in pool.prefix_pages for j in range(128)][:prefix_length], device=device)
                torch.testing.assert_close(pool.layers[0][0].index_select(2, slots), pk, atol=0, rtol=0)
                self.assertEqual(pool.allocator.occupied, pool.pages_for(prefix_length) + 6)
                self.assertEqual(pool.filled, [prefix_length + sum(lengths)])
                pool.release_branches()
                self.assertEqual(pool.allocator.occupied, pool.pages_for(prefix_length))
                backing = pool.layers[0][0].data_ptr()
                pool.clear()
                self.assertEqual(pool.allocator.occupied, 0)
                self.assertEqual(pool.layers[0][0].data_ptr(), backing)
                self.assertTrue(all(row["occupied_bytes"] == row["useful_bytes"] == 0 for row in pool.accounting()))

    def test_cpu_page_boundaries_and_branch_isolation(self):
        self.check_attention("cpu")

    @unittest.skipUnless(os.environ.get("JEVBENCH_CUDA_TEST") == "1", "Set JEVBENCH_CUDA_TEST=1 on GPU host")
    def test_compiled_cuda_page_boundaries_and_branch_isolation(self):
        self.check_attention("cuda")
