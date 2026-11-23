"""
GPUHive Code Synthesizer.

Synthesizes orchestration code via LLM (Gemini / Ollama) or deterministic template fallback,
validates through Gate 2, compiles, and registers in the binary cache.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional

from gpuhive_runtime.codegen.templates import generate_cuda_orchestrator
from gpuhive_runtime.codegen.compiler import JITCompiler
from gpuhive_runtime.cache.binary_cache import BinaryCache
from gpuhive_runtime.security.codegate import CodeGateValidator


class CodeSynthesizer:
    """Manages synthesis, compilation, and caching of multi-GPU execution code."""

    def __init__(self, cache: Optional[BinaryCache] = None, compiler: Optional[JITCompiler] = None):
        self.cache = cache or BinaryCache()
        self.compiler = compiler or JITCompiler()
        self.last_cache_hit: bool = False
        self.last_synthesis_source: str = "template"

    def get_or_synthesize(self, decision_dict: Dict[str, Any], task_info: Dict[str, Any]) -> Path:
        """
        Retrieves compiled execution module from cache, or synthesizes, validates,
        compiles, and caches it on a miss.
        """
        config_hash = decision_dict.get("config_hash", "000000")

        # 1. Query Binary Cache
        cached_so = self.cache.get(config_hash)
        if cached_so is not None:
            self.last_cache_hit = True
            return cached_so

        self.last_cache_hit = False

        # 2. Synthesize Source Code (Optional LLM when explicitly enabled, or deterministic template)
        source_code = self._synthesize(decision_dict, task_info)

        # 3. Security Gate 2 Static Validation
        is_valid, violations = CodeGateValidator.validate_code(source_code)
        if not is_valid:
            # Fallback to deterministic template if LLM generated unsafe code
            self.last_synthesis_source = "template_fallback"
            source_code = self._render_deterministic_template(decision_dict, task_info)

        # 4. JIT Compile to Shared Library (.so)
        module_name = f"orch_{config_hash[:16]}"
        so_path, sha256 = self.compiler.compile_source(source_code, module_name)

        # 5. Store in Binary Cache
        self.cache.put(config_hash, so_path, sha256)

        return so_path

    def _render_deterministic_template(self, decision: Dict[str, Any], task_info: Dict[str, Any]) -> str:
        devices_list = []
        work_dist = decision.get("work_distribution", {}) or {}
        total_rows = int(task_info.get("M", task_info.get("dim_0", 1024)))
        cur_offset = 0

        for gpu_key, share in work_dist.items():
            cleaned_key = str(gpu_key).lower().replace("gpu_", "").replace("gpu", "").strip()
            try:
                gpu_id = int(cleaned_key)
            except ValueError:
                gpu_id = len(devices_list)
            num_rows = int(total_rows * float(share))
            devices_list.append({
                "device_id": gpu_id,
                "work_share": float(share),
                "row_offset": cur_offset,
                "num_rows": num_rows,
            })
            cur_offset += num_rows

        return generate_cuda_orchestrator({
            "kernel_name": task_info.get("kernel_name", "matmul"),
            "config_hash": decision.get("config_hash", "000000"),
            "selected_gpus": decision.get("selected_gpus", [0]),
            "chunk_size": decision.get("chunk_size", 1),
            "execution_mode": decision.get("execution_mode", "single_device"),
            "comm_path": decision.get("comm_path", "none"),
            "devices": devices_list,
        })

    def _synthesize(self, decision: Dict[str, Any], task_info: Dict[str, Any]) -> str:
        """
        Synthesizes orchestration code. Uses deterministic template by default for
        air-gapped/reproducible execution, or invokes configured LLM provider when
        GPUHIVE_ENABLE_LLM_CODEGEN=1 is explicitly set.
        """
        self.last_synthesis_source = "template"
        if os.environ.get("GPUHIVE_ENABLE_LLM_CODEGEN", "").lower() in ("1", "true", "yes"):
            provider_name = os.environ.get("GPUHIVE_LLM_PROVIDER", "gemini")
            try:
                from gpuhive.codegen.providers import open_provider, extract_code

                llm = open_provider(provider_name)
                kernel_name = task_info.get("kernel_name", "matmul")
                safe_hash = str(decision.get("config_hash", "000000"))[:16]
                prompt = {
                    "system": (
                        "You are an expert CUDA/C++ engineer. Emit ONLY clean C++/CUDA code with "
                        "no markdown fences, no prose, and no system/IO/network headers or syscalls."
                    ),
                    "user": (
                        f"Generate an extern \"C\" function int gpuhive_orchestrated_{kernel_name}_{safe_hash}"
                        f"(const float* in_0, const float* in_1, float* out_0, int64_t dim_0, int64_t dim_1, int64_t dim_2) "
                        f"that validates pointers/dims and encodes the RL scheduling plan: "
                        f"selected_gpus={decision.get('selected_gpus')}, "
                        f"work_distribution={decision.get('work_distribution')}, "
                        f"chunk_size={decision.get('chunk_size')}, "
                        f"execution_mode={decision.get('execution_mode')}, "
                        f"comm_path={decision.get('comm_path')}. Return 0 on valid args, -1 otherwise."
                    ),
                }
                completion = llm.complete(prompt)
                candidate = extract_code(completion.text)
                if candidate and f"gpuhive_orchestrated_{kernel_name}_{safe_hash}" in candidate:
                    self.last_synthesis_source = f"llm:{provider_name}"
                    return candidate
            except Exception:
                self.last_synthesis_source = "template_fallback"

        return self._render_deterministic_template(decision, task_info)
