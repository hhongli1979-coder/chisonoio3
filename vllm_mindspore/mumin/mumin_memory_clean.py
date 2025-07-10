import posix_ipc

def clean_semaphore(name:str):
    try:
        posix_ipc.unlink_semaphore(name)
        print(f"Semaphore {name} unlink")
    except posix_ipc.ExistentialError:
        print(f"Semaphore {name} does not exist")

print("Clean MuMIn global shared memory")
clean_semaphore(name="/lock_prefill_launch")
for i in range(8):
    clean_semaphore(name=f"/lock_prefill_launch{i}")
clean_semaphore(name="/lock_decode_launch")
for i in range(8):
    clean_semaphore(name=f"/lock_decode_launch{i}")
clean_semaphore(name="/lock_logits_launch")
for i in range(8):
    clean_semaphore(name=f"/lock_logits_launch{i}")
print()
