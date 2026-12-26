"""The vLLM engine options are built by pure functions, checked here without vllm."""

import json

import pytest

from presafe.backends.base import BackendConfig, make_backend
from presafe.backends.vllm_backend import engine_kwargs, lmcache_env, read_snapshot


def cfg(**extra):
    return BackendConfig(name="vllm", model="Qwen/Qwen2.5-7B-Instruct", extra=extra)


def test_default_engine_kwargs():
    kw = engine_kwargs(cfg())
    assert kw == {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "gpu_memory_utilization": 0.9,
        "tensor_parallel_size": 1,
        "dtype": "auto",
        "enable_prefix_caching": True,
    }
    assert lmcache_env(cfg()) == {}


def test_engine_kwargs_cast_cli_strings():
    kw = engine_kwargs(
        cfg(
            gpu_memory_utilization="0.45",
            max_model_len="4096",
            tensor_parallel_size="2",
            enable_prefix_caching="false",
            max_num_seqs="64",
            download_dir="/nvme/hf",
            load_format="runai_streamer",
        )
    )
    assert kw["gpu_memory_utilization"] == 0.45 and kw["max_model_len"] == 4096
    assert kw["tensor_parallel_size"] == 2 and kw["enable_prefix_caching"] is False
    assert kw["max_num_seqs"] == 64 and kw["download_dir"] == "/nvme/hf"
    assert kw["load_format"] == "runai_streamer"


def test_snapshot_option_sets_tensorizer_loader(tmp_path):
    (tmp_path / "snapshot.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "tensorizer_uri": "/snap/model.tensors",
                "dtype": "bfloat16",
            }
        )
    )
    kw = engine_kwargs(BackendConfig(name="vllm", extra={"snapshot": str(tmp_path)}))
    assert kw["model"] == "Qwen/Qwen2.5-7B-Instruct" and kw["load_format"] == "tensorizer"
    assert kw["model_loader_extra_config"] == {"tensorizer_uri": "/snap/model.tensors"}
    assert kw["dtype"] == "bfloat16"
    # an explicit dtype or model on the command line wins over the snapshot's
    kw2 = engine_kwargs(cfg(snapshot=str(tmp_path), dtype="float16"))
    assert kw2["dtype"] == "float16" and kw2["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert read_snapshot(tmp_path)["dtype"] == "bfloat16"
    with pytest.raises(FileNotFoundError):
        engine_kwargs(cfg(snapshot=str(tmp_path / "missing")))
    # a snapshot is enough to name the model; without either the backend refuses
    assert make_backend(BackendConfig(name="vllm", extra={"snapshot": str(tmp_path)})) is not None
    with pytest.raises(ValueError):
        engine_kwargs(BackendConfig(name="vllm"))


def test_lmcache_tiers(tmp_path):
    c = cfg(
        kv_cache="lmcache",
        kv_cpu_gb="20",
        kv_disk=str(tmp_path / "kv"),
        kv_disk_gb="200",
        kv_chunk="512",
    )
    kw = engine_kwargs(c)
    assert kw["kv_transfer_config"] == {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}
    env = lmcache_env(c)
    assert env["LMCACHE_CHUNK_SIZE"] == "512" and env["LMCACHE_LOCAL_CPU"] == "True"
    assert env["LMCACHE_MAX_LOCAL_CPU_SIZE"] == "20.0"
    assert env["LMCACHE_LOCAL_DISK"].startswith("file:///") and env["LMCACHE_LOCAL_DISK"].endswith(
        "/kv/"
    )
    assert env["LMCACHE_MAX_LOCAL_DISK_SIZE"] == "200.0"
    cpu_only = lmcache_env(cfg(kv_cache="lmcache"))
    assert "LMCACHE_LOCAL_DISK" not in cpu_only and cpu_only["LMCACHE_MAX_LOCAL_CPU_SIZE"] == "5.0"
    assert "kv_transfer_config" not in engine_kwargs(cfg(kv_cache="none"))
