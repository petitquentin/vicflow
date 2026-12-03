def pytest_report_header(config):
    """Say which device and advection path the torch tests run on: a broken GPU
    install would otherwise silently test the CPU only."""
    try:
        import torch
    except ImportError:
        return "vicflow: torch not installed, torch tests skipped"
    from vicflow import Grid
    from vicflow.backends.torch_backend import TorchBackend, default_device

    backend = TorchBackend(Grid.square(16), "fd2", None, default_device())
    kernel = backend.fused_kernel_name or "none (plain PyTorch)"
    return f"vicflow: torch {torch.__version__}, device {backend.device}, fused kernel {kernel}"
