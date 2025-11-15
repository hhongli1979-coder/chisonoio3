# SPDX-License-Identifier: Apache-2.0
import pytest

import os
from tests.st.python.utils.cases_parallel import self_marks, Generator


def pytest_configure(config):
    """注册自定义标记"""
    for self_mark in self_marks:
        config.addinivalue_line("markers", self_mark)

# def pytest_collection_modifyitems(items):
#     generator = Generator()
#     for item in items:
#         if "test_cases_parallel_generator.py" in item.nodeid:
#             remaining_items = []
#             tests_info = generator.find_test_files(os.path.realpath("tests/st/python/"))
#             generator.generate_parallel_cases(tests_info)
#             functions_obj = generator.find_and_instantiate_test_functions()
#             for name, obj in functions_obj.items():
#                 new_item = pytest.Function.from_parent(parent=item.parent,
#                                                        name=name,
#                                                        callobj=obj)
#                 remaining_items.append(new_item)
#             items[:] = remaining_items
#             return






'''
def pytest_collection_modifyitems(items):
    """pytest hook to run cases according mark"""
    if len(items) < 2:
        # case num is less than 2, no need to run parallel
        return

    remaining_items = []
    processing_items = []
    new_test_object_parent = None
    for item in items:
        if "test_cases_parallel_generator.py" in item.nodeid:
            new_test_object_parent = item.parent
            continue
        if all([
                not item.get_closest_marker(self_mark)
                for self_mark in self_marks
        ]):
            remaining_items.append(item)
        else:
            processing_items.append(item)

    # generate parallel cases objects
    cases_generator = Generator()
    new_test_objects = cases_generator.generate_parallel_cases(processing_items)

    # add new cases object to pytest items
    for func_name, func_object in new_test_objects.items():
        if func_name.startswith("test_"):
            new_item = pytest.Function.from_parent(parent=new_test_object_parent,
                                                   name=func_name,
                                                   callobj=func_object)
            remaining_items.append(new_item)
    items[:] = remaining_items
'''
