from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator

import torch
from torch import Tensor

from ..common.validation import compatible_tensors, floating_tensor, positive_ints


class VisualMemoryCache:
    def __init__(self, max_subjects: int):
        positive_ints(max_subjects=max_subjects)
        self.max_subjects = max_subjects
        self._gallery_chunks: list[Tensor] = []
        self._gallery_count = 0
        self._subjects: OrderedDict[Hashable, tuple[Tensor | None, Tensor]] = OrderedDict()

    def set_gallery_memory(self, memory: Tensor) -> None:
        self.set_gallery_chunks((memory,))

    def set_gallery_chunks(self, chunks: Iterable[Tensor]) -> None:
        snapshot = []
        count = 0
        tokens = width = None
        for chunk in chunks:
            floating_tensor(chunk, 'gallery memory block', (None, tokens, width))
            if snapshot:
                compatible_tensors(snapshot[0], chunk)
            tokens, width = chunk.shape[1:]
            count += chunk.size(0)
            snapshot.append(chunk.detach().clone())
        if not snapshot:
            raise ValueError('a gallery must contain at least one stimulus')
        self._gallery_chunks = snapshot
        self._gallery_count = count
        self.clear_subjects()

    def append_gallery_chunk(self, chunk: Tensor) -> None:
        if not self._gallery_chunks:
            self.set_gallery_memory(chunk)
            return
        first = self._gallery_chunks[0]
        floating_tensor(chunk, 'gallery chunk', (None, first.size(1), first.size(2)))
        compatible_tensors(first, chunk)
        self._gallery_chunks.append(chunk.detach().clone())
        self._gallery_count += chunk.size(0)
        self.clear_subjects()

    @property
    def gallery_memory(self) -> Tensor:
        if not self._gallery_chunks:
            raise RuntimeError('gallery memory has not been set')
        if len(self._gallery_chunks) > 1:
            return torch.cat(self._gallery_chunks, dim=0)
        return self._gallery_chunks[0].clone()

    def iter_gallery_chunks(self, chunk_size: int) -> Iterator[Tensor]:
        positive_ints(chunk_size=chunk_size)
        if not self._gallery_chunks:
            raise RuntimeError('gallery memory has not been set')
        for memory in self._gallery_chunks:
            for block in memory.split(chunk_size, dim=0):
                yield block.clone()

    def encode_gallery(
        self,
        encode_fn: Callable[[Tensor, Tensor | None], Tensor],
        visual_queries: Tensor | None,
        *,
        chunk_size: int,
    ) -> Tensor:
        table = []
        width = None
        for block in self.iter_gallery_chunks(chunk_size):
            embeddings = encode_fn(block, visual_queries)
            floating_tensor(embeddings, 'encoded gallery chunk', (block.size(0), width))
            if embeddings.device != block.device:
                raise ValueError('encoded gallery and memory must share a device')
            width = embeddings.size(1)
            table.append(embeddings)
        return table[0] if len(table) == 1 else torch.cat(table, dim=0)

    @staticmethod
    def _same_queries(stored: Tensor | None, current: Tensor | None) -> bool:
        if stored is None or current is None:
            return stored is current
        return (stored.device == current.device and stored.dtype == current.dtype
                and stored.shape == current.shape and torch.equal(stored, current))

    def get_subject_embeddings(self, subject_key: Hashable) -> Tensor | None:
        entry = self._subjects.get(subject_key)
        if entry is None:
            return None
        self._subjects.move_to_end(subject_key)
        return entry[1].clone()

    def set_subject_embeddings(self, subject_key: Hashable, embeddings: Tensor,
                               visual_queries: Tensor | None = None) -> None:
        if not self._gallery_chunks:
            raise RuntimeError('set gallery memory before caching subject embeddings')
        floating_tensor(embeddings, 'gallery embeddings', (self._gallery_count, None))
        if embeddings.device != self._gallery_chunks[0].device:
            raise ValueError('gallery embeddings must reside on the memory device')
        snapshot = None if visual_queries is None else visual_queries.detach().clone()
        self._subjects[subject_key] = (snapshot, embeddings.detach().clone())
        self._subjects.move_to_end(subject_key)
        if len(self._subjects) > self.max_subjects:
            self._subjects.popitem(last=False)

    def get_or_compute_subject_embeddings(
        self,
        subject_key: Hashable,
        encode_fn: Callable[[Tensor, Tensor | None], Tensor],
        visual_queries: Tensor | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        entry = self._subjects.get(subject_key)
        if entry is not None and self._same_queries(entry[0], visual_queries):
            self._subjects.move_to_end(subject_key)
            return entry[1].clone()
        with torch.no_grad():
            queries = None if visual_queries is None else visual_queries.detach().clone()
            if chunk_size is None:
                embeddings = encode_fn(self.gallery_memory, queries)
            else:
                embeddings = self.encode_gallery(encode_fn, queries, chunk_size=chunk_size)
        self.set_subject_embeddings(subject_key, embeddings, visual_queries)
        return embeddings.detach().clone()

    def invalidate_subject(self, subject_key: Hashable) -> None:
        self._subjects.pop(subject_key, None)

    def clear_subjects(self) -> None:
        self._subjects.clear()

    def clear_all(self) -> None:
        self.clear_subjects()
        self._gallery_chunks.clear()
        self._gallery_count = 0
