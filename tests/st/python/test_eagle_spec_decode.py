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

Note: These tests verify code structure without requiring full vllm-mindspore
dependencies (msadapter, MindSpore, etc.). Full integration tests require
a complete environment and EAGLE draft model.
"""

import importlib.util
import sys
from pathlib import Path

import pytest


def test_eagle_worker_file_exists():
    """Test that the EAGLE worker file exists."""
    eagle_file = Path(__file__).parent.parent.parent.parent / \
        "vllm_mindspore" / "spec_decode" / "eagle_worker.py"
    assert eagle_file.exists(), f"EAGLE worker file not found: {eagle_file}"


def test_eagle_worker_has_required_classes():
    """Test that eagle_worker.py defines required classes."""
    eagle_file = Path(__file__).parent.parent.parent.parent / \
        "vllm_mindspore" / "spec_decode" / "eagle_worker.py"
    
    content = eagle_file.read_text()
    assert "class EAGLEProposer" in content
    assert "def create_eagle_worker" in content
    assert "ProposerWorkerBase" in content


def test_eagle_worker_structure():
    """Test that EAGLEProposer has expected methods."""
    eagle_file = Path(__file__).parent.parent.parent.parent / \
        "vllm_mindspore" / "spec_decode" / "eagle_worker.py"
    
    content = eagle_file.read_text()
    
    # Check for expected methods
    assert "def __init__" in content
    assert "def init_device" in content
    assert "def load_model" in content
    assert "def execute_model" in content
    assert "def get_spec_proposals" in content


def test_spec_decode_init_exists():
    """Test that spec_decode __init__.py exists and exports correctly."""
    init_file = Path(__file__).parent.parent.parent.parent / \
        "vllm_mindspore" / "spec_decode" / "__init__.py"
    
    assert init_file.exists()
    content = init_file.read_text()
    assert "EAGLEProposer" in content
    assert "create_eagle_worker" in content


@pytest.mark.skipif(
    not importlib.util.find_spec("msadapter"),
    reason="Requires full vllm-mindspore environment with msadapter"
)
def test_eagle_import_with_dependencies():
    """Test EAGLE import when full dependencies are available."""
    try:
        from vllm_mindspore.spec_decode import (EAGLEProposer,
                                                create_eagle_worker)
        assert EAGLEProposer is not None
        assert create_eagle_worker is not None
    except ImportError as e:
        pytest.fail(f"Failed to import EAGLE components: {e}")


# Note: No __main__ entry needed - pytest discovers and runs tests automatically