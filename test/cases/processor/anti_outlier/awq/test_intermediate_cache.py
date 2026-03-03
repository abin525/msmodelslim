"""Tests for IntermediateCache."""

from dataclasses import dataclass

import torch

from msmodelslim.processor.anti_outlier.awq.intermediate_cache import IntermediateCache


# ---------------------------------------------------------------------------
# TestInitAndLen
# ---------------------------------------------------------------------------

class TestInitAndLen:

    def test_empty_cache(self):
        cache = IntermediateCache()
        assert len(cache) == 0

    def test_init_with_offload_device(self):
        dev = torch.device("cpu")
        cache = IntermediateCache(offload_device=dev)
        assert cache.offload_device == dev


# ---------------------------------------------------------------------------
# TestAppendAndFetch
# ---------------------------------------------------------------------------

class TestAppendAndFetch:

    def test_append_increments_len(self):
        cache = IntermediateCache()
        for i in range(3):
            cache.append({"x": torch.randn(2, 2)})
            assert len(cache) == i + 1

    def test_fetch_returns_stored_tensor(self):
        cache = IntermediateCache()
        t = torch.randn(3, 4)
        cache.append({"x": t})
        result = cache.fetch(0)
        assert torch.equal(result["x"], t)

    def test_fetch_with_input_names_filters(self):
        cache = IntermediateCache()
        t1 = torch.randn(2)
        t2 = torch.randn(3)
        cache.append({"a": t1, "b": t2})

        result = cache.fetch(0, input_names=["a"])
        assert "a" in result
        assert "b" not in result
        assert torch.equal(result["a"], t1)

    def test_fetch_non_tensor_values(self):
        cache = IntermediateCache()
        cache.append({"flag": 42, "name": "test"})
        result = cache.fetch(0)
        assert result["flag"] == 42
        assert result["name"] == "test"


# ---------------------------------------------------------------------------
# TestUpdate
# ---------------------------------------------------------------------------

class TestUpdate:

    def test_update_overwrites_existing_key(self):
        cache = IntermediateCache()
        t1 = torch.ones(2)
        t2 = torch.zeros(2)
        cache.append({"x": t1})
        cache.update(0, {"x": t2})
        result = cache.fetch(0)
        assert torch.equal(result["x"], t2)

    def test_update_adds_new_key(self):
        cache = IntermediateCache()
        t1 = torch.ones(2)
        t2 = torch.zeros(3)
        cache.append({"x": t1})
        cache.update(0, {"y": t2})
        result = cache.fetch(0)
        assert torch.equal(result["x"], t1)
        assert torch.equal(result["y"], t2)


# ---------------------------------------------------------------------------
# TestIteration
# ---------------------------------------------------------------------------

class TestIteration:

    def test_iter_yields_all_batches(self):
        cache = IntermediateCache()
        for i in range(3):
            cache.append({"x": torch.tensor(float(i))})
        batches = list(cache)
        assert len(batches) == 3
        for i, batch in enumerate(batches):
            assert torch.equal(batch["x"], torch.tensor(float(i)))

    def test_iter_with_input_names(self):
        cache = IntermediateCache()
        cache.append({"a": torch.tensor(1.0), "b": torch.tensor(2.0)})
        cache.append({"a": torch.tensor(3.0), "b": torch.tensor(4.0)})

        batches = list(cache.iter(input_names=["a"]))
        assert len(batches) == 2
        for batch in batches:
            assert "a" in batch
            assert "b" not in batch

    def test_iter_empty_cache(self):
        cache = IntermediateCache()
        assert list(cache) == []


# ---------------------------------------------------------------------------
# TestNestedTypes
# ---------------------------------------------------------------------------

class TestNestedTypes:

    def test_list_of_tensors(self):
        cache = IntermediateCache()
        t1, t2 = torch.randn(2), torch.randn(3)
        cache.append({"x": [t1, t2]})
        result = cache.fetch(0)["x"]
        assert isinstance(result, list)
        assert len(result) == 2
        assert torch.equal(result[0], t1)
        assert torch.equal(result[1], t2)

    def test_tuple_of_tensors(self):
        cache = IntermediateCache()
        t1, t2 = torch.randn(2), torch.randn(3)
        cache.append({"x": (t1, t2)})
        result = cache.fetch(0)["x"]
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert torch.equal(result[0], t1)
        assert torch.equal(result[1], t2)

    def test_dict_of_tensors(self):
        cache = IntermediateCache()
        t1, t2 = torch.randn(2), torch.randn(3)
        cache.append({"x": {"a": t1, "b": t2}})
        result = cache.fetch(0)["x"]
        assert isinstance(result, dict)
        assert torch.equal(result["a"], t1)
        assert torch.equal(result["b"], t2)

    def test_dataclass_with_tensor(self):
        @dataclass
        class MyDC:
            field: torch.Tensor

        cache = IntermediateCache()
        t = torch.randn(4)
        cache.append({"x": MyDC(field=t)})
        result = cache.fetch(0)["x"]
        assert isinstance(result, MyDC)
        assert torch.equal(result.field, t)


# ---------------------------------------------------------------------------
# TestOffloadOnload
# ---------------------------------------------------------------------------

class TestOffloadOnload:

    def test_offload_to_cpu(self):
        """With offload_device=cpu, tensors are stored on CPU and fetched back to original device."""
        cache = IntermediateCache(offload_device=torch.device("cpu"))
        t = torch.randn(3, device="cpu")
        cache.append({"x": t})

        # Internal storage should be on CPU
        internal = cache.batch_intermediates[0]["x"]
        assert internal.value.device == torch.device("cpu")

        # Fetch should return on original device (cpu in this case)
        result = cache.fetch(0)
        assert torch.equal(result["x"], t)

    def test_no_offload_by_default(self):
        """Without offload_device, tensor device is preserved as-is."""
        cache = IntermediateCache()
        t = torch.randn(3, device="cpu")
        cache.append({"x": t})

        internal = cache.batch_intermediates[0]["x"]
        assert internal.value.device == torch.device("cpu")
        result = cache.fetch(0)
        assert torch.equal(result["x"], t)
