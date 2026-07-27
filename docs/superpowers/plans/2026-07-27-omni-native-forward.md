# Omni Native Forward Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Migrate Qwen2.5-Omni and Qwen3-Omni adapters to native `generated_forward_from`, prove bit-exact vs pre-change adapters, enable VL hetero smoke, download Qwen3-Omni for E2E.

**Architecture:** Adapter Bridge only — `ForwardInvocation` + `TargetPlan` → `PausableForward`. Hetero remains optional via interface; native visual may pause twice.

**Tech Stack:** msmodelslim runner (`generated_run.py`), transformers Omni thinker, pytest UTs, remote msdev E2E.

### Task 1: Baseline quant (hand-written Omni) before code change

Capture SHA256 of Qwen2.5-Omni w8a8 (and VL non-hetero if needed) on tip with current adapters.

### Task 2: Rewrite Omni `generate_model_forward` + UTs

Both adapters; remove dual-visual helpers; update unit tests that assumed hand-written generator steps.

### Task 3: VL hetero optional interface

Add `HeterogeneousScheduleOptionalInterface` with phase_order for visual + text layers.

### Task 4: Download Qwen3-Omni + lossless E2E

Path `/home/hongchuan/models/Qwen3-Omni-30B-A3B-Instruct`; reduced layers OK if both sides match.

### Task 5: Hetero smoke VL + Omni

Run hetero calib configs; require no crash.

### Task 6: Commit + push

After MATCH + smoke green.
