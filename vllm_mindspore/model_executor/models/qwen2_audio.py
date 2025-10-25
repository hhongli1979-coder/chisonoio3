from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Optional, TypedDict, Union

from transformers.models.qwen2_audio import (
    Qwen2AudioConfig,
    Qwen2AudioEncoder,
    Qwen2AudioProcessor,
)

from transformers.models.whisper import WhisperFeatureExtractor

from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from mindspore import Tensor

# # === Audio Inputs === #
class Qwen2AudioInputs(TypedDict):
    input_features: Tensor
    """Shape: `(num_audios, num_mel_bins, 3000)`"""

    feature_attention_mask: Tensor
    """Shape: `(num_audios, 3000)`"""


# === Audio Encoder === #

# From Qwen2AudioEncoder._get_feat_extract_output_lengths
def _get_feat_extract_output_lengths(input_lengths: Tensor):
    feat_lengths = (input_lengths - 1) // 2 + 1
    output_lengths = (feat_lengths - 2) // 2 + 1
    return feat_lengths, output_lengths


class Qwen2AudioProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen2AudioConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen2AudioProcessor:
        return self.ctx.get_hf_processor(Qwen2AudioProcessor, **kwargs)

    def get_feature_extractor(self, **kwargs: object) -> WhisperFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor  # type: ignore
        assert isinstance(feature_extractor, WhisperFeatureExtractor)
        return feature_extractor

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}


# class Qwen2AudioFeatureInputs(TensorSchema):
#     """
#     Dimensions:
#         - na: Number of audios
#         - nmb: Number of mel bins
#     """

#     type: Literal["audio_features"]
#     input_features: Annotated[
#         Tensor | list[Tensor],
#         TensorShape("na", "nmb", 3000),
#     ]

#     feature_attention_mask: Annotated[
#         Tensor,
#         TensorShape("na", 3000),
#     ]
