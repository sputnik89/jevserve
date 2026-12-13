"""Historical paged-attention primitive; not used by current cached executors.

Its old current-request shared-prefix execution is ineligible for this study.
Current state-only and blind executors use independent SDPA paths and historical
KV only. This module is retained for historical kernel/mask reference tests.

No logical [paths, heads, prefix + suffix, dim] KV tensor is constructed. The
last (possibly partial) prefix page is immutable; suffixes start on fresh pages.
"""


class PageAllocator:
    """References describe ownership, not copies of a physical page."""

    def __init__(self, capacity):
        self.refs = [0] * capacity
        self.free = list(reversed(range(capacity)))

    def allocate(self, count):
        if count > len(self.free):
            raise RuntimeError("Insufficient reserved KV pages")
        pages = [self.free.pop() for _ in range(count)]
        for page in pages:
            self.refs[page] = 1
        return pages

    def retain(self, pages):
        if any(self.refs[p] <= 0 for p in pages):
            raise RuntimeError("Cannot retain a free KV page")
        for page in pages:
            self.refs[page] += 1

    def release(self, pages):
        if any(self.refs[p] <= 0 for p in pages):
            raise RuntimeError("Cannot release a free KV page")
        for page in pages:
            self.refs[page] -= 1
            if not self.refs[page]:
                self.free.append(page)

    @property
    def occupied(self):
        return len(self.refs) - len(self.free)


def paged_attention_forward(module, query, key, value, attention_mask, scaling, **kwargs):
    pool = module._jevbench_pages
    pool.write_suffix(module.layer_idx, key, value)
    k, v = pool.layers[module.layer_idx]
    # The default FP32 tiles exceed the RTX 3090's per-block shared memory.
    # Tiles divide the 128-token sparse pages; they do not change page ownership.
    # Qwen3's normalization/RoPE can promote Q/K to FP32 under BF16 autocast.
    # SDPA autocasts them back; FlexAttention needs that compute cast explicitly.
    out = pool.attend(query.to(k.dtype), k, v, block_mask=pool.block_mask, enable_gqa=True,
                      scale=scaling, kernel_options={"FLOAT32_PRECISION": "'ieee'",
                                                    "BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1})
    return out.transpose(1, 2).contiguous(), None


class PagedKV:
    page_size = 128

    def __init__(self, backbone, device):
        import torch
        from torch.nn.attention.flex_attention import flex_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.torch, self.device, self.config = torch, device, backbone.config
        self.layers, self.filled = [], []
        self.allocator = PageAllocator(0)
        self.prefix_pages, self.suffix_pages = [], []
        self.prefix_length = 0
        self.block_mask = self.write_slots = self.source_slots = None
        self.mapping = ()
        # CPU is only used by tiny-model tests. The public executor requires CUDA.
        self.attend = (torch.compile(flex_attention, fullgraph=True, dynamic=True)
                       if device.type == "cuda" else flex_attention)
        ALL_ATTENTION_FUNCTIONS.register("jevbench_paged", paged_attention_forward)
        for layer in backbone.layers:
            layer.self_attn._jevbench_pages = self

    def pages_for(self, length):
        return (length + self.page_size - 1) // self.page_size

    def reserve(self, capacity, dtype):
        """Grow only between states; capacity persists, contents are never reused."""
        if self.allocator.occupied:
            raise RuntimeError("Cannot resize a live KV pool")
        if self.layers and self.layers[0][0].dtype == dtype and capacity <= len(self.allocator.refs):
            return
        self.layers = []  # release old storage before allocating replacement
        self.filled = []
        self.allocator = PageAllocator(capacity)
        shape = (1, self.config.num_key_value_heads, capacity * self.page_size, self.config.head_dim)
        try:
            for _ in range(self.config.num_hidden_layers):
                # Masked, unused slots must not contain NaNs (zero * NaN is NaN).
                self.layers.append(tuple(self.torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(2)))
                self.filled.append(0)
        except BaseException:
            # A partial pool must never be mistaken for a reusable reservation.
            self.layers, self.filled = [], []
            self.allocator = PageAllocator(0)
            raise

    def store_prefix(self, cache, length):
        self.prefix_length = length
        self.prefix_pages = self.allocator.allocate(self.pages_for(length))
        slots = self.torch.tensor([p * self.page_size + j for p in self.prefix_pages
                                  for j in range(self.page_size)][:length], device=self.device)
        for i, layer in enumerate(cache.layers):
            for dst, src in zip(self.layers[i], (layer.keys, layer.values)):
                dst.index_copy_(2, slots, src.to(dst.dtype))
            self.filled[i] = length

    def branch(self, lengths):
        """Build sparse physical-page lists and a physical-to-logical causal mask."""
        from torch.nn.attention.flex_attention import BlockMask

        if self.suffix_pages:
            raise RuntimeError("Previous KV branches are still live")
        torch, size, prefix = self.torch, self.page_size, self.prefix_length
        width, capacity = max(lengths), len(self.allocator.refs)
        bases, valid, indices, source, destination = [], [], [], [], []
        try:
            for b, length in enumerate(lengths):
                pages = self.allocator.allocate(self.pages_for(length))
                self.allocator.retain(self.prefix_pages)
                self.suffix_pages.append(pages)
                base, count = [-1] * capacity, [0] * capacity
                for j, page in enumerate(self.prefix_pages):
                    base[page], count[page] = j * size, min(size, prefix - j * size)
                for j, page in enumerate(pages):
                    base[page], count[page] = prefix + j * size, min(size, length - j * size)
                bases.append(base)
                valid.append(count)
                indices.append(self.prefix_pages + pages)
                source.extend(b * width + j for j in range(length))
                destination.extend(pages[j // size] * size + j % size for j in range(length))
            logical = torch.tensor(bases, device=self.device)
            counts = torch.tensor(valid, device=self.device)
            offset = torch.tensor(prefix, device=self.device)

            def mask(b, h, q, kv):
                page, within = kv // size, kv % size
                return (within < counts[b, page]) & (logical[b, page] >= 0) & (logical[b, page] + within <= offset + q)

            rows = self.pages_for(width)
            kv_indices = torch.zeros((len(lengths), 1, rows, capacity), dtype=torch.int32, device=self.device)
            kv_counts = torch.empty((len(lengths), 1, rows), dtype=torch.int32, device=self.device)
            for b, pages in enumerate(indices):
                kv_indices[b, 0, :, :len(pages)] = torch.tensor(pages, dtype=torch.int32, device=self.device)
                kv_counts[b].fill_(len(pages))
            self.block_mask = BlockMask.from_kv_blocks(kv_counts, kv_indices, BLOCK_SIZE=size, mask_mod=mask,
                                                       seq_lengths=(width, capacity * size), compute_q_blocks=False)
            self.mapping = (logical, counts, offset, kv_indices, kv_counts)
            self.source_slots = torch.tensor(source, device=self.device)
            self.write_slots = torch.tensor(destination, device=self.device)
        except BaseException:
            self.release_branches()
            raise

    def write_suffix(self, layer, key, value):
        for dst, src in zip(self.layers[layer], (key, value)):
            # Gather only private suffix tokens; no prefix is expanded or copied.
            flat = src.transpose(1, 2).reshape(-1, src.shape[1], src.shape[-1])
            selected = flat.index_select(0, self.source_slots).transpose(0, 1).unsqueeze(0)
            dst.index_copy_(2, self.write_slots, selected.to(dst.dtype))
        self.filled[layer] = self.prefix_length + self.write_slots.numel()

    def release_branches(self):
        for pages in self.suffix_pages:
            self.allocator.release(pages)
            self.allocator.release(self.prefix_pages)
        self.suffix_pages = []
        self.block_mask = self.write_slots = self.source_slots = None
        self.mapping = ()
        self.filled = [self.prefix_length] * len(self.layers)

    def clear(self):
        self.release_branches()
        self.allocator.release(self.prefix_pages)
        self.prefix_pages, self.prefix_length = [], 0
        self.filled = [0] * len(self.layers)

    def reset(self):
        """Drop the physical reservation at an independent replay boundary."""
        self.clear()
        self.layers = []
        self.filled = []
        self.allocator = PageAllocator(0)

    def tensors(self):
        for layer in self.layers:
            yield from layer
        yield from self.mapping
        if self.write_slots is not None:
            yield self.write_slots
            yield self.source_slots

    def accounting(self):
        for i, layer in enumerate(self.layers):
            for tensor in layer:
                unit = tensor.element_size() * tensor.shape[1] * tensor.shape[3]
                storage = tensor.untyped_storage()
                yield {"storage_id": "request:" + str(storage.data_ptr()), "capacity_bytes": storage.nbytes(),
                       "occupied_bytes": self.allocator.occupied * self.page_size * unit,
                       "useful_bytes": self.filled[i] * unit}
