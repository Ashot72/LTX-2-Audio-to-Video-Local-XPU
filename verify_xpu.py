import torch


def verify_xpu_setup():
    print("--- Intel XPU Environment Check ---")

    if not torch.xpu.is_available():
        print("Error: XPU (Intel GPU) not detected by PyTorch.")
        return

    # 1. Check the Visible Memory
    device = torch.device("xpu")
    props = torch.xpu.get_device_properties(device)
    total_gb = props.total_memory / (1024**3)
    
    print(f"Device Name: {torch.xpu.get_device_name(device)}")
    print(f"Total Shared Memory Visible to Python: {total_gb:.2f} GB")

    # 2. Large allocation test (12GB)
    print(f"\nAttempting a 12GB test allocation...")

    try:
        # 12GB Float32 tensor
        test_tensor = torch.empty((1024, 1024, 3072), dtype=torch.float32, device="xpu")
        print("✅ SUCCESS: The driver allowed a large allocation!")
        del test_tensor
    except Exception as e:
        print(f"❌ FAILED: The driver blocked the allocation. Error: {e}")

verify_xpu_setup()