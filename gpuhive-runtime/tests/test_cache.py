import pytest
import tempfile
from pathlib import Path
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.security.codegate import CodeGateValidator

def test_binary_cache_put_and_get():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = BinaryCache(cache_dir=Path(tmpdir))

        # Create dummy so file
        dummy_so = Path(tmpdir) / "test.so"
        dummy_so.write_bytes(b"\x7fELF_DUMMY_SO_CONTENT")
        sha256 = CodeGateValidator.verify_binary_integrity(dummy_so)

        config_hash = "abc123456789deadbeef"
        assert cache.get(config_hash) is None

        cache.put(config_hash, dummy_so, sha256)
        retrieved = cache.get(config_hash)
        assert retrieved is not None
        assert retrieved.exists()

def test_binary_cache_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        cache1 = BinaryCache(cache_dir=cache_dir)

        dummy_so = cache_dir / "test_module.so"
        dummy_so.write_bytes(b"\x7fELF_DATA_PERSISTENCE")
        sha256 = CodeGateValidator.verify_binary_integrity(dummy_so)

        cfg_hash = "persist_test_hash"
        cache1.put(cfg_hash, dummy_so, sha256)

        # Re-instantiate cache to test disk reload
        cache2 = BinaryCache(cache_dir=cache_dir)
        retrieved = cache2.get(cfg_hash)
        assert retrieved is not None


def test_binary_cache_get_stats_and_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = BinaryCache(cache_dir=Path(tmpdir))
        dummy = Path(tmpdir) / "dummy.so"
        dummy.write_bytes(b"\x7fELF_DATA_TEST")
        sha = CodeGateValidator.verify_binary_integrity(dummy)
        cache.put("stat_test_hash", dummy, sha)

        stats = cache.get_stats()
        assert stats["total_binaries"] == 1
        assert stats["total_size_bytes"] > 0
        assert len(stats["entries"]) == 1

        freed = cache.clear()
        assert freed > 0
        post_stats = cache.get_stats()
        assert post_stats["total_binaries"] == 0
        assert post_stats["total_size_bytes"] == 0

