import pytest
from gpuhive_runtime.codegen.templates import generate_cuda_orchestrator
from gpuhive_runtime.security.codegate import CodeGateValidator

def test_template_generation():
    params = {
        "kernel_name": "matmul",
        "config_hash": "f4874d93917a450e",
        "selected_gpus": [0, 1],
        "chunk_size": 256,
        "devices": [
            {"device_id": 0, "work_share": 0.5, "row_offset": 0, "num_rows": 512},
            {"device_id": 1, "work_share": 0.5, "row_offset": 512, "num_rows": 512},
        ]
    }
    code = generate_cuda_orchestrator(params)
    assert "gpuhive_orchestrated_matmul" in code
    assert "kNumDevices = 2" in code

    # Gate 2 must approve the generated code
    is_valid, violations = CodeGateValidator.validate_code(code)
    assert is_valid, f"Template generated code failed Gate 2: {violations}"
