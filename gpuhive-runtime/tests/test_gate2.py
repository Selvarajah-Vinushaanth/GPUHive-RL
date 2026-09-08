import pytest
import tempfile
from pathlib import Path
from gpuhive_runtime.security.codegate import CodeGateValidator, CodeGateSecurityError

def test_gate2_accepts_clean_code():
    safe_code = """
    #include <cuda_runtime.h>
    #include <stdint.h>

    __global__ void my_kernel(float* d_out) {
        int idx = threadIdx.x;
        d_out[idx] = 1.0f;
    }

    extern "C" void launch(float* d_out) {
        my_kernel<<<1, 256>>>(d_out);
    }
    """
    is_valid, violations = CodeGateValidator.validate_code(safe_code)
    assert is_valid
    assert len(violations) == 0

def test_gate2_rejects_forbidden_headers():
    malicious_code = """
    #include <sys/socket.h>
    #include <unistd.h>
    """
    is_valid, violations = CodeGateValidator.validate_code(malicious_code)
    assert not is_valid
    assert any("sys/socket.h" in v for v in violations)

def test_gate2_rejects_dangerous_syscalls():
    malicious_code = """
    extern "C" void launch() {
        system("rm -rf /tmp/data");
    }
    """
    is_valid, violations = CodeGateValidator.validate_code(malicious_code)
    assert not is_valid
    assert any("system" in v for v in violations)

def test_gate2_rejects_excessive_block_threads():
    invalid_code = """
    extern "C" void launch() {
        my_kernel<<<1, 2048>>>();
    }
    """
    is_valid, violations = CodeGateValidator.validate_code(invalid_code)
    assert not is_valid
    assert any("1024" in v for v in violations)

def test_gate2_binary_integrity_and_tampering():
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(b"gpuhive_legitimate_binary_content_12345")
        bin_path = Path(f.name)

    try:
        # Check clean hash
        digest = CodeGateValidator.verify_binary_integrity(bin_path)
        assert len(digest) == 64

        # Verification passes with expected
        verified = CodeGateValidator.verify_binary_integrity(bin_path, digest)
        assert verified == digest

        # Tampering detection
        with pytest.raises(CodeGateSecurityError):
            CodeGateValidator.verify_binary_integrity(bin_path, "00000000000000000000000000000000")
    finally:
        if bin_path.exists():
            bin_path.unlink()
