"""Tests for exec_trace module: TensorInfo, OperatorRecord, ExecutionTrace, _ExecutionTracer, trace_module."""
# pylint: disable=protected-access
import pytest
import torch

from test.cases.core.graph.fast_ops_grapher.conftest import _make_operator_record
from msmodelslim.core.graph.fast_ops_grapher.exec_observer.exec_trace import (
    TensorInfo,
    OperatorRecord,
    ExecutionTrace,
    _ExecutionTracer,
    trace_module,
)


class TestTensorInfo:
    def test_creation(self):
        info = TensorInfo(id=42, varname="args[0]", dtype=torch.float32, shape=torch.Size([1, 10]))
        assert info.id == 42
        assert info.varname == "args[0]"
        assert info.dtype == torch.float32
        assert info.shape == torch.Size([1, 10])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64, torch.bool])
    def test_various_dtypes(self, dtype):
        info = TensorInfo(id=0, varname="x", dtype=dtype, shape=torch.Size([2, 3]))
        assert info.dtype == dtype

    @pytest.mark.parametrize("shape", [torch.Size([]), torch.Size([1]), torch.Size([2, 3, 4])])
    def test_various_shapes(self, shape):
        info = TensorInfo(id=0, varname="x", dtype=torch.float32, shape=shape)
        assert info.shape == shape


class TestOperatorRecord:
    def test_default_init(self):
        record = _make_operator_record()
        assert record.op_name == ""
        assert not record.inputs
        assert not record.outputs
        assert isinstance(record.traceback, list)

    def test_init_with_op_name(self):
        record = _make_operator_record(op_name="addmm.default")
        assert record.op_name == "addmm.default"

    def test_init_with_inputs_outputs(self, sample_tensor_info):
        output_info = TensorInfo(id=2, varname="output", dtype=torch.float32, shape=torch.Size([1, 20]))
        record = _make_operator_record(
            op_name="addmm.default",
            inputs=[sample_tensor_info],
            outputs=[output_info],
        )
        assert len(record.inputs) == 1
        assert len(record.outputs) == 1
        assert record.inputs[0].id == 1
        assert record.outputs[0].id == 2

    def test_traceback_is_list(self):
        record = _make_operator_record(op_name="test_op")
        assert isinstance(record.traceback, list)

    def test_multiple_inputs(self):
        inputs = [
            TensorInfo(id=i, varname=f"args[{i}]", dtype=torch.float32, shape=torch.Size([1]))
            for i in range(5)
        ]
        record = _make_operator_record(op_name="cat.default", inputs=inputs)
        assert len(record.inputs) == 5


class TestExecutionTrace:
    def test_default_init(self):
        trace = ExecutionTrace()
        assert not trace.operators

    def test_init_with_operators(self, sample_operator_record):
        trace = ExecutionTrace(operators=[sample_operator_record])
        assert len(trace.operators) == 1

    def test_append_operators(self, sample_operator_record):
        trace = ExecutionTrace()
        trace.operators.append(sample_operator_record)
        assert len(trace.operators) == 1


class TestExecutionTracer:
    def test_execution_trace_raises_before_trace(self):
        tracer = _ExecutionTracer()
        with pytest.raises(RuntimeError, match="Execution trace is not available"):
            _ = tracer.execution_trace

    def test_trace_creates_execution_trace(self):
        tracer = _ExecutionTracer()
        _ = tracer.trace()
        assert tracer.execution_trace is not None
        assert isinstance(tracer.execution_trace, ExecutionTrace)
        assert not tracer.execution_trace.operators

    def test_record_operator(self, sample_operator_record):
        tracer = _ExecutionTracer()
        _ = tracer.trace()
        tracer.record_operator(sample_operator_record)
        assert len(tracer.execution_trace.operators) == 1
        assert tracer.execution_trace.operators[0].op_name == "addmm.default"

    def test_record_multiple_operators(self):
        tracer = _ExecutionTracer()
        _ = tracer.trace()
        for i in range(3):
            op = _make_operator_record(op_name=f"op_{i}")
            tracer.record_operator(op)
        assert len(tracer.execution_trace.operators) == 3


class TestTraceModule:
    def test_simple_model(self, simple_model, sample_input):
        trace = trace_module(simple_model, args=(sample_input,))
        assert isinstance(trace, ExecutionTrace)
        assert len(trace.operators) > 0
        op_names = [op.op_name for op in trace.operators]
        assert any("addmm" in name for name in op_names)

    def test_single_op_model(self, single_op_model, small_input):
        trace = trace_module(single_op_model, args=(small_input,))
        assert len(trace.operators) > 0

    def test_trace_with_kwargs(self, simple_model, sample_input):
        trace = trace_module(simple_model, args=(sample_input,), kwargs={})
        assert isinstance(trace, ExecutionTrace)
        assert len(trace.operators) > 0

    def test_operator_records_have_tensor_info(self, simple_model, sample_input):
        trace = trace_module(simple_model, args=(sample_input,))
        for op in trace.operators:
            assert isinstance(op, OperatorRecord)
            assert isinstance(op.op_name, str)
            for t in op.inputs:
                assert isinstance(t, TensorInfo)
            for t in op.outputs:
                assert isinstance(t, TensorInfo)

    def test_operator_record_contains_traceback(self, simple_model, sample_input):
        trace = trace_module(simple_model, args=(sample_input,))
        for op in trace.operators:
            assert isinstance(op.traceback, list)

    def test_default_kwargs_none(self, simple_model, sample_input):
        trace = trace_module(simple_model, args=(sample_input,), kwargs=None)
        assert isinstance(trace, ExecutionTrace)
