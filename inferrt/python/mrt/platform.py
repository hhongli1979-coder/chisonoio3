from vllm.platforms import Platform, PlatformEnum

class InferrtPlatform(Platform):
    platform_enum = PlatformEnum.INFERRT