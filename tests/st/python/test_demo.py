import pytest

class TestDemo:
    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend910b_training
    @pytest.mark.env_single
    def test_aaa(self):
        import vllm_mindspore # Add this line on the top of script.
        from vllm import LLM, SamplingParams

        # Sample prompts.
        prompts = [
            "I am",
            "Today is",
            "Llama is"
        ]

        # Create a sampling params object.
        sampling_params = SamplingParams(temperature=0.0, top_p=0.95)

        # Create an LLM.
        llm = LLM(model="/home/workspace/mindspore_dataset/weight/Llama-2-7b-hf")
        # Generate texts from the prompts. The output is a list of RequestOutput objects
        # that contain the prompt, generated text, and other information.
        outputs = llm.generate(prompts, sampling_params)
        # Print the outputs.
        for output in outputs:
            prompt = output.prompt
            generated_text = output.outputs[0].text
            print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
        assert len(outputs) == 3