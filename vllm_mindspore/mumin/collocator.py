import time
import os
from typing import Optional

import posix_ipc
import mmap

import logging
logger = logging.getLogger(__name__)

class CollocatorMaster:
  '''Class to collocate execution through IPC
  When a master process manage the synchronization the launch of prefill/decode for all the devices
  '''

  def __init__(self):
    logger.info("CollocatorMaster: __init__")
    if os.environ.get("MS_ENABLE_LCCL", False) not in ['on']:
      logger.warning("May need to export MS_ENABLE_LCCL=on")
    ms_dev_runtime_conf = os.environ.get("MS_DEV_RUNTIME_CONF", False)
    if ms_dev_runtime_conf is False or "comm_init_lccl_only:true" not in ms_dev_runtime_conf:
      logger.warning("May need to export MS_DEV_RUNTIME_CONF=\"comm_init_lccl_only:true\"")
    disable_custom_kernel = os.environ.get("MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST", False)
    if disable_custom_kernel is False or "MatMulAllReduce" not in disable_custom_kernel:
      logger.warning("May need to export MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST=MatMulAllReduce")

    rt_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)
    if rt_devices is not None:
      rt_devices = [int(i) for i in rt_devices.split(',')]
    else:
      nb_devices = int(os.environ.get('MS_WORKER_NUM'))
      rt_devices = list(range(nb_devices))
    assert rt_devices is not None

    self.lock_prefill_launch = posix_ipc.Semaphore(name="/lock_prefill_launch", flags=0)
    self.lock_prefill_launch_devices = []
    for i in rt_devices:
      self.lock_prefill_launch_devices.append(posix_ipc.Semaphore(name=f"/lock_prefill_launch{i}", flags=0))
    self.lock_decode_launch = posix_ipc.Semaphore(name="/lock_decode_launch", flags=0)
    self.lock_decode_launch_devices = []
    for i in rt_devices:
      self.lock_decode_launch_devices.append(posix_ipc.Semaphore(name=f"/lock_decode_launch{i}", flags=0))

  def __del__(self):
    self.lock_prefill_launch.close()
    for lock_prefill_launch_device in self.lock_prefill_launch_devices:
      lock_prefill_launch_device.close()
    self.lock_decode_launch.close()
    for lock_decode_launch_device in self.lock_decode_launch_devices:
      lock_decode_launch_device.close()

  def __exit__(self):
    self.lock_prefill_launch.close()
    for lock_prefill_launch_device in self.lock_prefill_launch_devices:
      lock_prefill_launch_device.close()
    self.lock_decode_launch.close()
    for lock_decode_launch_device in self.lock_decode_launch_devices:
      lock_decode_launch_device.close()

  def prefill_ready(self, timeout: Optional[float] = None):
    '''
    Check that the LLM is ready to launch prefill, if so return True else return False
    Can be call before launching the prefill instead of wait_prefill_ready

    Acquire the prefill locks

    Check that no other LLM (using this lib) is currently launching a prefill

    NB: (not implemented yet) can add a timeout, in this case return False

    @param timeout(None|float) Optional: time to wait to acquire the lock (not implemented yet)
    @return True if prefill can be launched, else retrn False

    @see wait_prefill_ready
    '''
    self.lock_prefill_launch.acquire() # Need if we considere that the device id are not order and consecutive
    for lock_prefill_launch_device in self.lock_prefill_launch_devices:
      lock_prefill_launch_device.acquire()
    self.lock_prefill_launch.release()
    return True

  def wait_prefill_ready(self, period:float=0.001, timeout: Optional[float] = None):
    '''
    Call before launching the prefill

    Wait until the prefill is ready to be launched

    @param period(float): sleep period between call prefill_ready
    @param timeout(None|float) Optional: time to wait to acquire the lock (not implemented yet)

    @see prefill_ready
    '''
    while (not self.prefill_ready()):
      time.sleep(period)

  def prefill_done(self):
    '''
    Call when the prefill is finish to run

    Release prefill lock
    '''
    # self.lock_prefill_launch.acquire()
    for lock_prefill_launch_device in self.lock_prefill_launch_devices:
      lock_prefill_launch_device.release()
    # self.lock_prefill_launch.release()


  def decode_ready(self, timeout: Optional[float] = None):
    '''
    Check that the LLM is ready to launch decode, if so return True else return False
    Can be call before launching the decode instead of wait_decode_ready

    @param timeout(None|float) Optional: time to wait to acquire the lock (not implemented yet)
    @return True if decode can be launched, else retrn False

    @see wait_decode_ready
    '''
    return True

  def wait_decode_ready(self, period:float=0.001, timeout: Optional[float] = None):
    '''
    Call before launching the decode

    Wait until the decode is ready to be launched

    @param period(float): sleep period between call decode_ready
    @param timeout(None|float) Optional: time to wait to acquire the lock (not implemented yet)

    @see decode_ready
    '''
    while (not self.decode_ready()):
      time.sleep(period)

  def decode_done(self):
    '''
    Call when the decode is finish to run
    '''
    pass
