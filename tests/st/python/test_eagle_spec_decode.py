# SPDX-License-Identifier: Apache-2.0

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
"""
Basic test for EAGLE speculative decoding.

This test verifies that the EAGLE implementation can be loaded and initialized
correctly.
"""

import pytest


class TestEAGLESpecDecode:
    """Test cases for EAGLE speculative decoding."""

    def test_eagle_import(self):
        """Test that EAGLE components can be imported."""
        try:
            from vllm_mindspore.v1.spec_decode import (EAGLEModelRunner,
                                                       EAGLEWorker,
                                                       get_eagle_model_runner)
            
            assert EAGLEModelRunner is not None
            assert EAGLEWorker is not None
            assert get_eagle_model_runner is not None
        except ImportError as e:
            pytest.fail(f"Failed to import EAGLE components: {e}")

    def test_eagle_model_runner_class(self):
        """Test that EAGLEModelRunner class is properly defined."""
        from vllm_mindspore.v1.spec_decode import EAGLEModelRunner
        
        # Check that the class has the expected methods
        assert hasattr(EAGLEModelRunner, '__init__')
        assert hasattr(EAGLEModelRunner, '_prepare_common_attention_metadata')

    def test_eagle_worker_class(self):
        """Test that EAGLEWorker class is properly defined."""
        from vllm_mindspore.v1.spec_decode import EAGLEWorker
        
        # Check that the class has the expected methods
        assert hasattr(EAGLEWorker, '__init__')
        assert hasattr(EAGLEWorker, 'get_model_runner_cls')

    def test_get_eagle_model_runner_factory(self):
        """Test the get_eagle_model_runner factory function."""
        from vllm_mindspore.v1.spec_decode import get_eagle_model_runner
        
        # Test with None speculative_config
        mock_config = type('MockConfig', (), {'speculative_config': None})()
        result = get_eagle_model_runner(mock_config, None)
        assert result is None
        
        # Note: Full integration test would require a real model,
        # which is beyond the scope of this basic test


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
