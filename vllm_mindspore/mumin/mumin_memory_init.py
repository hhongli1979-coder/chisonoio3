import posix_ipc

def init_semaphore(name:str, initial_value:int):
    sem = posix_ipc.Semaphore(name=name, flags=posix_ipc.O_CREAT, initial_value=initial_value)
    while (sem.value > initial_value):
        sem.acquire()
    while (sem.value < initial_value):
        sem.release()
    print(f"Semapore {sem.name=} created with {sem.value=}")
    return sem

print("Init MuMIn global shared memory")
init_semaphore(name="/lock_prefill_launch", initial_value=1)
for i in range(8):
    init_semaphore(name=f"/lock_prefill_launch{i}", initial_value=1)
init_semaphore(name="/lock_decode_launch", initial_value=1)
for i in range(8):
    init_semaphore(name=f"/lock_decode_launch{i}", initial_value=1)
init_semaphore(name="/lock_logits_launch", initial_value=1)
for i in range(8):
    init_semaphore(name=f"/lock_logits_launch{i}", initial_value=1)
print()
