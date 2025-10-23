import argparse
import os

import mindspore as ms
from vllm.logger import logger


def _get_host_and_ip(distributed_init_method):
    try:
        _, ip_str, port_str = distributed_init_method.split(":")
        ip = ip_str.split("/")[-1]
        port = int(port_str)
    except Exception as e:
        raise RuntimeError(
            "Cannot get host and port information from %s, error: %s!"
            % (distributed_init_method, str(e))
        )

    return ip, port


def _init_ms_distributed(rank_id, rank_size, distributed_init_method):
    comm_addr, comm_port = _get_host_and_ip(distributed_init_method)

    os.environ["MS_WORKER_NUM"] = str(rank_size)
    os.environ["MS_ROLE"] = "MS_SCHED"
    os.environ["MS_NODE_ID"] = str(rank_id)
    os.environ["MS_SCHED_HOST"] = str(comm_addr)
    os.environ["MS_SCHED_PORT"] = str(comm_port)
    os.environ["DEVICE_ID"] = str(rank_id)
    ms.communication.init()


if __name__ == "__main__":
    # TODO: 结束时，需要手工杀进程
    parser = argparse.ArgumentParser()

    parser.add_argument("--rank_id", type=int, default=None, help="")
    parser.add_argument("--rank_size", type=int, default=None, help="")
    parser.add_argument("--distributed_init_method", type=str, default=None, help="")

    args = parser.parse_args()
    logger.warning(f"Run ms_scheduler_init.py")
    _init_ms_distributed(args.rank_id, args.rank_size, args.distributed_init_method)
    logger.warning(f"Complete run_scheduler_init.py")
