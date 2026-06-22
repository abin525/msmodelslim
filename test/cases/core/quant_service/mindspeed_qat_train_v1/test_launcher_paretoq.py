#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest

from msmodelslim.pytorch.qat.paretoq.config import (
    ParetoQRuntimeConfig,
    format_paretoq_config,
    print_paretoq_config,
)


class TestParetoQConfigLogging:
    def test_format_paretoq_config_includes_effective_w_bits(self):
        cfg = ParetoQRuntimeConfig(
            qat_scheme="paretoq-w4",
            qat_paretoq_w_bits=4,
            qat_paretoq_weight_layerwise=False,
            qat_paretoq_weight_clip_init="amax",
        )
        text = format_paretoq_config(cfg)
        assert "qat_scheme" in text
        assert "paretoq-w4" in text
        assert "effective_w_bits" in text
        assert " 4" in text or ".... 4" in text
        assert "weight_layerwise" in text
        assert "weight_clip_init" in text
        assert "amax" in text

    def test_print_paretoq_config_rank0_only(self, capsys, monkeypatch):
        cfg = ParetoQRuntimeConfig(qat_scheme="paretoq-w4")
        monkeypatch.setenv("RANK", "1")
        print_paretoq_config(cfg)
        assert capsys.readouterr().out == ""

        monkeypatch.setenv("RANK", "0")
        print_paretoq_config(cfg)
        out = capsys.readouterr().out
        assert "ParetoQ QAT" in out
        assert "paretoq-w4" in out

    def test_print_paretoq_config_all_ranks_when_disabled(self, capsys, monkeypatch):
        cfg = ParetoQRuntimeConfig(qat_scheme="paretoq-w4")
        monkeypatch.setenv("RANK", "3")
        print_paretoq_config(cfg, rank0_only=False)
        out = capsys.readouterr().out
        assert "ParetoQ QAT" in out
