#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import pytest

from msmodelslim.pytorch.qat.paretoq.config import (
    ParetoQRuntimeConfig,
    clear_paretoq_runtime_config,
    is_paretoq_qat_active,
    resolve_paretoq_quant_params,
    set_paretoq_runtime_config,
)


@pytest.fixture(autouse=True)
def _clear_runtime_config():
    clear_paretoq_runtime_config()
    yield
    clear_paretoq_runtime_config()


class TestResolveParetoQQuantParams:
    def test_prefers_runtime_config_when_qat_scheme_stripped_from_megatron(self, monkeypatch):
        """Launcher strips --qat-scheme; runtime config must still drive w_bits."""
        set_paretoq_runtime_config(
            ParetoQRuntimeConfig(
                qat_scheme="paretoq-w4",
                qat_paretoq_w_bits=4,
                qat_paretoq_weight_layerwise=False,
                qat_paretoq_weight_clip_init="amax",
            )
        )

        megatron_args = SimpleNamespace(qat_scheme=None)

        def fake_get_args():
            return megatron_args

        monkeypatch.setitem(
            __import__("sys").modules,
            "megatron.training",
            SimpleNamespace(get_args=fake_get_args),
        )

        assert resolve_paretoq_quant_params() == (4, False, "amax")
        assert is_paretoq_qat_active() is True

    def test_falls_back_to_megatron_args_when_no_runtime_config(self, monkeypatch):
        megatron_args = SimpleNamespace(
            qat_scheme="paretoq-w8",
            qat_paretoq_w_bits=8,
            qat_paretoq_weight_layerwise=True,
            qat_paretoq_weight_clip_init="mean2_sqrt_qp",
        )

        def fake_get_args():
            return megatron_args

        monkeypatch.setitem(
            __import__("sys").modules,
            "megatron.training",
            SimpleNamespace(get_args=fake_get_args),
        )

        assert resolve_paretoq_quant_params() == (8, True, "mean2_sqrt_qp")
        assert is_paretoq_qat_active() is True

    def test_explicit_args_override_runtime_and_megatron(self, monkeypatch):
        set_paretoq_runtime_config(ParetoQRuntimeConfig(qat_scheme="paretoq-w4"))

        def fake_get_args():
            return SimpleNamespace(qat_scheme="paretoq-w8")

        monkeypatch.setitem(
            __import__("sys").modules,
            "megatron.training",
            SimpleNamespace(get_args=fake_get_args),
        )

        explicit = SimpleNamespace(qat_scheme="paretoq-w2")
        assert resolve_paretoq_quant_params(explicit) == (2, False, "amax")

    def test_returns_fp16_bits_when_paretoq_disabled(self, monkeypatch):
        megatron_args = SimpleNamespace(qat_scheme=None)

        def fake_get_args():
            return megatron_args

        monkeypatch.setitem(
            __import__("sys").modules,
            "megatron.training",
            SimpleNamespace(get_args=fake_get_args),
        )

        assert resolve_paretoq_quant_params() == (16, False, "amax")
        assert is_paretoq_qat_active() is False
