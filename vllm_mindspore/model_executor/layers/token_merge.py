# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Token merging, a technique to reduce the number of tokens during model inference to speed up computation."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Self, Union

import mindspore as ms
from mindspore import Tensor, mint, nn, ops


class TokenMergeMethod(Enum):
    """Token merge methods."""

    NONE: str = "none"
    TOME: str = "tome"  # Token Merging: Your ViT but Faster


class TokenMergeTracker(ABC):
    """Tracks the token merging information during the model inference."""

    def __init__(self, method: TokenMergeMethod) -> None:
        self.method = method

    @staticmethod
    def create(method: Union[str, TokenMergeMethod]) -> Self:
        """Factory method to create TokenMergeTracker."""
        if isinstance(method, str):
            method = TokenMergeMethod(method)
        tracker_cls_map = {
            TokenMergeMethod.NONE: DummyTokenMergeTracker,
            TokenMergeMethod.TOME: ToMeTracker,
        }
        tracker_cls = tracker_cls_map[method]
        return tracker_cls(method)

    @abstractmethod
    def init_track_data(self, batch_valid_length: Tensor) -> Optional[dict]:
        """Initialize the tracking data for token merging.
        Called BEFORE any merging operation of a batched input.

        Args:
            batch_valid_length (Tensor): Tensor of shape [b,], the real lengths of each sequence in the batch.

        Returns:
            Optional[dict]: A dict with the initialized tracking data.
        """
        raise NotImplementedError

    @abstractmethod
    def unmerge_tokens(
        self, hidden_states: Tensor, batch_valid_length: Tensor, track_data: Optional[dict]
    ) -> tuple[Tensor, Tensor]:
        """Unmerge tokens to restore the original sequence length.
        Called AFTER all merging operations of a batched input, so that the following operations can work with the
          original sequence length.

        Args:
            hidden_states (Tensor): The input hidden states, shape [t, h].
            batch_valid_length (Tensor): Tensor of shape [b,], the merged real lengths of each sequence in the batch.

        Returns:
            tuple[Tensor, Tensor]: The unmerged hidden_states and original batch_valid_length.
        """
        raise NotImplementedError


class DummyTokenMergeTracker(TokenMergeTracker):
    """A dummy token merge tracker that does nothing."""

    def init_track_data(self, batch_valid_length: Tensor) -> None:
        return None

    def unmerge_tokens(
        self, hidden_states: Tensor, batch_valid_length: Tensor, track_data: None
    ) -> tuple[Tensor, Tensor]:
        return hidden_states, batch_valid_length


class ToMeTracker(TokenMergeTracker):
    """Tracker for ToMe. Token Merging: Your ViT but Faster."""

    def init_track_data(self, batch_valid_length: Tensor) -> dict[str, Tensor]:
        b = batch_valid_length.shape[0]
        s = int(mint.amax(batch_valid_length))
        size = mint.ones((1, b, s, 1), dtype=ms.int32)
        source_eye = mint.eye(s, dtype=ms.int32)
        source_eye = mint.reshape(source_eye, (1, 1, s, s))
        source = mint.broadcast_to(source_eye, (1, b, s, s))
        return {
            "size": size,
            "source": source,
        }

    def unmerge_tokens(
        self, hidden_states: Tensor, batch_valid_length: Tensor, track_data: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        source = track_data["source"]

        hidden_states = th_to_bsh(hidden_states, batch_valid_length)
        source = mint.squeeze(source, 0)  # shape [b, s, s_origin]
        indices = mint.argmax(source, dim=1)  # shape [b, s_origin]
        hidden_states = ops.gather(hidden_states, indices, axis=1, batch_dims=1)

        _, s, s_origin = source.shape
        merged_seq_len = s_origin - s
        batch_valid_length = mint.add(batch_valid_length, merged_seq_len)
        hidden_states = bsh_to_th(hidden_states, batch_valid_length)

        return hidden_states, batch_valid_length


@dataclass
class TokenMergeConfig:
    """Configuration for token merging."""

    method: TokenMergeMethod = TokenMergeMethod.NONE
    merge_ratio: float = 0  # Merged token per layer = merge_ratio * min(seq_len)


class TokenMergeBlock(nn.Cell, ABC):
    """Abstract base class for token merging blocks."""

    def __init__(self, config: TokenMergeConfig) -> None:
        super().__init__()
        self.merge_ratio = config.merge_ratio

    @staticmethod
    def create(config: TokenMergeConfig) -> Self:
        """Factory method to create TokenMergeBlock."""
        token_merge_cls_map = {
            TokenMergeMethod.NONE: DummyTokenMergeBlock,
            TokenMergeMethod.TOME: ToMeBlock,
        }
        token_merge_cls = token_merge_cls_map[config.method]
        return token_merge_cls(config)

    @abstractmethod
    def construct(
        self,
        hidden_states: Tensor,
        metric: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        batch_valid_length: Tensor,
        track_data: Optional[dict],
        *args,
        **kwargs
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor, Optional[dict]]:
        """Perform token merging, and update hidden_states, position_embeddings, and batch_valid_length.

        Args:
            hidden_states (Tensor): The input hidden states, shape [t, h].
            metric (Tensor): The metric used for token merging, shape [t, ?].
            position_embeddings (tuple[Tensor, Tensor]): The position embeddings (cos, sin), each of shape [t, h].
            batch_valid_length (Tensor): The valid lengths of each sequence in the batch, shape [b,].
            track_data (Optional[dict]): The tracking data for token merging.

        Returns:
            tuple[Tensor, tuple[Tensor, Tensor], Tensor, Optional[dict]]:
              hidden_states, position_embeddings, batch_valid_length, and updated track_data.
        """
        raise NotImplementedError


class DummyTokenMergeBlock(TokenMergeBlock):
    """A dummy token merge block that does nothing."""

    def construct(
        self,
        hidden_states: Tensor,
        metric: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        batch_valid_length: Tensor,
        track_data: None,
        *args,
        **kwargs
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor, None]:
        return hidden_states, position_embeddings, batch_valid_length, None


class ToMeBlock(TokenMergeBlock):
    """Token merging block for ToMe. Token Merging: Your ViT but Faster."""

    def bipartite_soft_matching(
        self, metric: Tensor, batch_valid_length: Tensor, merge_num: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Inspired by https://github.com/facebookresearch/ToMe/blob/main/tome/merge.py
        Applies ToMe with a balanced matching set (50%, 50%).

        Input size is [batch, seq_len, hidden_size], while seq_len dim may ends with padding zeros.
        batch_valid_length is the original sequence lengths before padding.
        merge_num indicates the number of tokens to remove.
        """
        metric = mint.nn.functional.normalize(metric, dim=-1)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        b_t = mint.transpose(b, -1, -2)
        scores = mint.matmul(a, b_t)

        # Set the padding score to -2, which is less than any cosine similarity score ([-1, 1]).
        half_seq_lens = mint.div(batch_valid_length, 2)
        valid_lens_a = mint.ceil(half_seq_lens)
        valid_lens_b = mint.floor(half_seq_lens)
        batch_size, a_len, b_len = scores.shape
        a_range = mint.arange(a_len)
        a_range = mint.reshape(a_range, (1, a_len, 1))
        b_range = mint.arange(b_len)
        b_range = mint.reshape(b_range, (1, 1, b_len))
        valid_lens_a = mint.reshape(valid_lens_a, (batch_size, 1, 1))
        valid_lens_b = mint.reshape(valid_lens_b, (batch_size, 1, 1))
        mask_a = mint.lt(a_range, valid_lens_a)
        mask_b = mint.lt(b_range, valid_lens_b)
        mask = mint.logical_and(mask_a, mask_b)
        scores = mint.where(mask, scores, -2)

        node_max, node_idx = mint.max(scores, dim=-1, keepdim=True)
        edge_idx = mint.argsort(node_max, dim=-2, descending=True)
        unmerge_src_idx = edge_idx[..., merge_num:, :]
        merge_src_idx = edge_idx[..., :merge_num, :]
        merge_dst_idx = mint.gather(node_idx, dim=-2, index=merge_src_idx)

        return unmerge_src_idx, merge_src_idx, merge_dst_idx

    def merge(self, x: Tensor, merge_idx: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """
        Inspired by https://github.com/facebookresearch/ToMe/blob/main/tome/merge.py
        Do merging process based on the merge_idx. Always use 'sum' mode for merging.

        Input size is [num_tensors, batch_size, seq_len, hidden_size], i.e. 'num_tensors' of [b, s, h] tensors stacked.
        merge_idx is the output of bipartite_soft_matching.
        """
        num_tensors, _, _, hidden_size = x.shape
        unmerge_src_idx, merge_src_idx, merge_dst_idx = merge_idx
        src, dst = x[..., ::2, :], x[..., 1::2, :]

        unmerge_src_idx = mint.unsqueeze(unmerge_src_idx, 0)
        unmerge_src_idx = mint.tile(unmerge_src_idx, (num_tensors, 1, 1, hidden_size))
        unm = mint.gather(src, dim=-2, index=unmerge_src_idx)

        merge_src_idx = mint.unsqueeze(merge_src_idx, 0)
        merge_src_idx = mint.tile(merge_src_idx, (num_tensors, 1, 1, hidden_size))
        src = mint.gather(src, dim=-2, index=merge_src_idx)

        merge_dst_idx = mint.unsqueeze(merge_dst_idx, 0)
        merge_dst_idx = mint.tile(merge_dst_idx, (num_tensors, 1, 1, hidden_size))
        dst = mint.scatter_add(dst, dim=-2, index=merge_dst_idx, src=src)

        x = mint.cat((dst, unm), dim=-2)
        return x

    def construct(
        self,
        hidden_states: Tensor,
        metric: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        batch_valid_length: Tensor,
        track_data: dict[str, Tensor],
        *args,
        **kwargs
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor, dict[str, Tensor]]:
        min_seq_len = mint.amin(batch_valid_length)
        merge_num = mint.floor(min_seq_len * self.merge_ratio).astype(ms.int32)
        if merge_num <= 0:
            return hidden_states, position_embeddings, batch_valid_length, track_data

        size = track_data["size"]
        source = track_data["source"]

        metric = th_to_bsh(metric, batch_valid_length)
        merge_idx = self.bipartite_soft_matching(metric, batch_valid_length, merge_num)

        hidden_states = th_to_bsh(hidden_states, batch_valid_length)
        cos, sin = position_embeddings
        cos = mint.squeeze(cos, (0, 2))
        sin = mint.squeeze(sin, (0, 2))
        cos = th_to_bsh(cos, batch_valid_length)
        sin = th_to_bsh(sin, batch_valid_length)

        hidden_states = mint.unsqueeze(hidden_states, 0)
        hidden_states = mint.mul(hidden_states, size)
        hidden_states = self.merge(hidden_states, merge_idx)  # need div merged size

        position_embeddings = mint.stack((cos, sin), dim=0)
        position_embeddings = mint.mul(position_embeddings, size)
        position_embeddings = self.merge(position_embeddings, merge_idx)  # need div merged size

        size = self.merge(size, merge_idx)
        source = self.merge(source, merge_idx)

        hidden_states = mint.div(hidden_states, size)
        (hidden_states,) = hidden_states
        position_embeddings = mint.div(position_embeddings, size)
        cos, sin = position_embeddings[0], position_embeddings[1]

        batch_valid_length -= merge_num
        hidden_states = bsh_to_th(hidden_states, batch_valid_length)
        cos = bsh_to_th(cos, batch_valid_length)
        sin = bsh_to_th(sin, batch_valid_length)
        cos = mint.unsqueeze(cos, 0)
        cos = mint.unsqueeze(cos, 2)
        sin = mint.unsqueeze(sin, 0)
        sin = mint.unsqueeze(sin, 2)
        position_embeddings = (cos, sin)

        track_data = {
            "size": size,
            "source": source,
        }

        return hidden_states, position_embeddings, batch_valid_length, track_data


def generate_tome_config(method: Union[str, TokenMergeMethod], num_layers: int, **kwargs) -> list[TokenMergeConfig]:
    """
    Generate TokenMergeConfig for each layer based on the method.

    Args:
        method (TokenMergeMethod): The token merge method.
        num_layers (int): Number of ViT layers.
        kwargs: Additional arguments for specific methods.

    Returns:
        list[TokenMergeConfig]: A list of TokenMergeConfig for each layer.
    """
    if isinstance(method, str):
        method = TokenMergeMethod(method)
    if method == TokenMergeMethod.TOME:
        merge_ratio = kwargs.get("decay_ratio", 0)
        # Modify the merge ratio here for different layers, for different strategies.
        configs = [TokenMergeConfig(method=TokenMergeMethod.TOME, merge_ratio=merge_ratio) for _ in range(num_layers)]
    else:
        configs = [TokenMergeConfig(method=TokenMergeMethod.NONE, merge_ratio=0) for _ in range(num_layers)]
    return configs


def th_to_bsh(x: Tensor, seq_len: Tensor) -> Tensor:
    """
    Converts a flattened tensor of shape [t, h] to a batched tensor of shape [b, s, h].

    Args:
        x (Tensor): The input tensor to process, with shape [t, h].
        seq_len (Tensor): A tensor of shape (b,) where sum(seq_len) = t.

    Returns:
        Tensor: The resulting tensor with shape [b, s, h], where s is max(seq_len).
    """
    b = seq_len.shape[0]
    h = x.shape[1]
    s = int(mint.amax(seq_len))
    s_range = mint.arange(s)
    seq_len_t = seq_len.unsqueeze(1)
    mask = mint.lt(s_range, seq_len_t)
    scatter_indices = mint.nonzero(mask)
    return ops.scatter_nd(scatter_indices, x, (b, s, h))


def bsh_to_th(x: Tensor, seq_len: Tensor) -> Tensor:
    """
    Converts a batched tensor of shape [b, s, h] to a flattened tensor of shape [t, h].

    Args:
        x (Tensor): The input tensor to process, with shape [b, s, h].
        seq_len (Tensor): A tensor of shape (b,) where sum(seq_len) = t.

    Returns:
        Tensor: The resulting tensor with shape [t, h], where t is sum(seq_len).
    """
    s = int(mint.amax(seq_len))
    s_range = mint.arange(s)
    seq_len_t = seq_len.unsqueeze(1)
    mask = mint.lt(s_range, seq_len_t)
    scatter_indices = mint.nonzero(mask)
    return ops.gather_nd(x, scatter_indices)
