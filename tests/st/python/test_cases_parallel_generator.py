import pytest
import os
from tests.st.python.utils.cases_parallel import Generator


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.allcards
def test_cases_parallel_level0_910b_generator():
    """generator cases_parallel"""
    # [[card_num: item.node_id],]
    cases_parallel_generator = Generator()
    tests_info = cases_parallel_generator.find_test_files(os.path.realpath("./"), level_filter="level0",
                                                          platform_filter="platform_arm_ascend910b_training")
    print(f"\ntests_info: {tests_info}")
    cases_parallel_generator.generate_parallel_cases(tests_info)
    result = cases_parallel_generator.run_generated_cases()
    assert result


@pytest.mark.level1
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.allcards
def test_cases_parallel_level1_910b_generator():
    """generator cases_parallel"""
    # [[card_num: item.node_id],]
    cases_parallel_generator = Generator()
    tests_info = cases_parallel_generator.find_test_files(os.path.realpath("./"), level_filter="level1",
                                                          platform_filter="platform_arm_ascend910b_training")
    print(f"\ntests_info: {tests_info}")
    cases_parallel_generator.generate_parallel_cases(tests_info)
    result = cases_parallel_generator.run_generated_cases()
    assert result


@pytest.mark.level0
@pytest.mark.platform_ascend310p
@pytest.mark.allcards
def test_cases_parallel_level0_310p_generator():
    """generator cases_parallel"""
    # [[card_num: item.node_id],]
    cases_parallel_generator = Generator()
    tests_info = cases_parallel_generator.find_test_files(os.path.realpath("./"), level_filter="level0",
                                                          platform_filter="platform_ascend310p")
    print(f"\ntests_info: {tests_info}")
    cases_parallel_generator.generate_parallel_cases(tests_info)
    result = cases_parallel_generator.run_generated_cases()
    assert result
