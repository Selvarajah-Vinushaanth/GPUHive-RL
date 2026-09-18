"""
GPUHive Tensor Adapter Layer.
Provides transparent zero-copy and conversion interoperability between
PyTorch tensors (torch.Tensor) and NumPy arrays (np.ndarray).
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


@dataclass
class TensorContext:
    """Carries metadata about the original tensor framework and device placement."""
    is_torch: bool = False
    device: Optional[Any] = None
    dtype: Optional[Any] = None
    original_type: Optional[type] = None


def is_torch_tensor(val: Any) -> bool:
    """Checks whether an object is a PyTorch tensor safely without requiring torch at import."""
    if TORCH_AVAILABLE and torch is not None:
        try:
            if isinstance(val, torch.Tensor):
                return True
        except Exception:
            pass
    # Duck-typing check for environments where mock, wrapped, or alternative torch tensors are used
    return hasattr(val, "detach") and hasattr(val, "numpy") and hasattr(val, "device")


class TensorAdapter:
    """Adapts user inputs and outputs between PyTorch and GPUHive's native runtime."""

    @staticmethod
    def is_available() -> bool:
        """Returns True if PyTorch is available in the current environment."""
        return TORCH_AVAILABLE

    @classmethod
    def prepare_inputs(cls, inputs: Dict[str, Any]) -> Tuple[Dict[str, Any], TensorContext]:
        """
        Inspects input dictionary. If any PyTorch tensors are present, records their device
        and converts them to NumPy memory views for execution. If inputs are NumPy arrays,
        passes them through untouched with zero overhead.
        """
        ctx = TensorContext(is_torch=False)
        converted: Dict[str, Any] = {}

        for key, val in inputs.items():
            if is_torch_tensor(val):
                if not ctx.is_torch:
                    ctx.is_torch = True
                    ctx.device = getattr(val, "device", None)
                    ctx.dtype = getattr(val, "dtype", None)
                    ctx.original_type = type(val)

                # If the tensor is on CUDA, copy to CPU for memory view
                if getattr(val, "is_cuda", False):
                    converted[key] = val.detach().cpu().numpy()
                else:
                    # CPU tensor: zero-copy memory sharing with numpy
                    converted[key] = val.detach().numpy()
            else:
                converted[key] = val

        return converted, ctx

    @classmethod
    def wrap_output(cls, output: Any, ctx: TensorContext) -> Any:
        """
        Wraps the execution result back into a PyTorch tensor on the original device
        if the input was a PyTorch tensor. Otherwise returns output as-is.
        """
        if not ctx.is_torch:
            return output

        if TORCH_AVAILABLE and torch is not None:
            if isinstance(output, np.ndarray):
                tensor = torch.from_numpy(output)
                if ctx.device is not None and getattr(ctx.device, "type", "") == "cuda":
                    try:
                        tensor = tensor.to(ctx.device)
                    except Exception:
                        pass
                return tensor
            elif isinstance(output, (int, float, np.number)):
                return torch.tensor(output, device=ctx.device if ctx.device else "cpu")
            elif isinstance(output, (list, tuple)):
                return tuple(
                    torch.from_numpy(item).to(ctx.device) if isinstance(item, np.ndarray) and ctx.device else
                    torch.from_numpy(item) if isinstance(item, np.ndarray) else item
                    for item in output
                )

        return output

