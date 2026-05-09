"""Tests for extractor modules: BaseExtractor, NativeModuleExtractor, TransformerExtractor, TransformerAutoExtractor."""
# pylint: disable=duplicate-code,protected-access,import-outside-toplevel,abstract-class-instantiated,arguments-differ
import pytest
import torch
import networkx as nx

from test.cases.core.graph.fast_ops_grapher.conftest import _make_operator_record
from msmodelslim.core.graph.fast_ops_grapher.extractors.base_extractor import BaseExtractor, OPERATIONS_TO_REMOVE, _remove_simple_node
from msmodelslim.core.graph.fast_ops_grapher.extractors.native_module_extractor import NativeModuleExtractor
from msmodelslim.core.graph.fast_ops_grapher.extractors.transformer_extractor import TransformerExtractor, TransformerAutoExtractor
from msmodelslim.core.graph.fast_ops_grapher.exec_observer.exec_dag import ComputationGraph, GraphNode, GraphEdge
from msmodelslim.core.graph.fast_ops_grapher.exec_observer.exec_trace import TensorInfo


class TestBaseExtractorAbstract:
    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            BaseExtractor()

    def test_subclass_must_implement_create(self):
        class IncompleteExtractor(BaseExtractor):
            @property
            def target_module(self):
                return None

            @property
            def dummy_inputs(self):
                return ((), {})

        with pytest.raises(TypeError):
            IncompleteExtractor()

    def test_subclass_must_implement_target_module(self):
        class IncompleteExtractor(BaseExtractor):
            @staticmethod
            def create():
                pass

            @property
            def dummy_inputs(self):
                return ((), {})

        with pytest.raises(TypeError):
            IncompleteExtractor()

    def test_subclass_must_implement_dummy_inputs(self):
        class IncompleteExtractor(BaseExtractor):
            @staticmethod
            def create():
                pass

            @property
            def target_module(self):
                return None

        with pytest.raises(TypeError):
            IncompleteExtractor()

    def test_concrete_subclass_works(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        assert isinstance(extractor, BaseExtractor)


class TestOperationsToRemove:
    def test_contains_common_decorative_ops(self):
        assert 'detach' in OPERATIONS_TO_REMOVE
        assert 'view' in OPERATIONS_TO_REMOVE
        assert 'unsqueeze' in OPERATIONS_TO_REMOVE
        assert 'transpose' in OPERATIONS_TO_REMOVE
        assert 'clone' in OPERATIONS_TO_REMOVE
        assert 'expand' in OPERATIONS_TO_REMOVE

    def test_is_a_list(self):
        assert isinstance(OPERATIONS_TO_REMOVE, list)


class TestRemoveSimpleNode:
    def test_remove_middle_node_bridges_neighbors(self):
        graph = ComputationGraph()
        t0 = TensorInfo(id=0, varname="x", dtype=torch.float32, shape=torch.Size([1]))
        t1 = TensorInfo(id=1, varname="y", dtype=torch.float32, shape=torch.Size([1]))
        t2 = TensorInfo(id=2, varname="z", dtype=torch.float32, shape=torch.Size([1]))

        op_a = _make_operator_record(op_name="addmm.default", inputs=[t0], outputs=[t1])
        op_view = _make_operator_record(op_name="view.default", inputs=[t1], outputs=[t2])
        op_b = _make_operator_record(op_name="addmm.default", inputs=[t2], outputs=[])

        node_a = GraphNode(id_=0, operator=op_a)
        node_view = GraphNode(id_=1, operator=op_view)
        node_b = GraphNode(id_=2, operator=op_b)

        graph.add_node(node_a)
        graph.add_node(node_view)
        graph.add_node(node_b)

        edge0 = GraphEdge(id_=1, source_node_id=0, target_node_id=1, tensor=t1)
        edge1 = GraphEdge(id_=2, source_node_id=1, target_node_id=2, tensor=t2)
        graph.add_edge(edge0)
        graph.add_edge(edge1)

        _remove_simple_node(node_view)

        assert graph.get_node(1) is None
        assert graph.get_node(0) is not None
        assert graph.get_node(2) is not None

    def test_remove_node_with_no_successors(self):
        graph = ComputationGraph()
        t0 = TensorInfo(id=0, varname="x", dtype=torch.float32, shape=torch.Size([1]))
        t1 = TensorInfo(id=1, varname="y", dtype=torch.float32, shape=torch.Size([1]))

        op_a = _make_operator_record(op_name="addmm.default", inputs=[t0], outputs=[t1])
        op_view = _make_operator_record(op_name="view.default", inputs=[t1], outputs=[])

        node_a = GraphNode(id_=0, operator=op_a)
        node_view = GraphNode(id_=1, operator=op_view)

        graph.add_node(node_a)
        graph.add_node(node_view)

        edge = GraphEdge(id_=1, source_node_id=0, target_node_id=1, tensor=t1)
        graph.add_edge(edge)

        _remove_simple_node(node_view)

        assert graph.get_node(1) is None
        assert graph.get_node(0) is not None


class TestNativeModuleExtractor:
    def test_create(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        assert isinstance(extractor, NativeModuleExtractor)

    def test_target_module(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        assert extractor.target_module is simple_model

    def test_dummy_inputs(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        args, kwargs = extractor.dummy_inputs
        assert args == (sample_input,)
        assert kwargs == {}

    def test_extract_dag_returns_computation_graph(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        assert isinstance(graph, ComputationGraph)

    def test_extract_dag_has_nodes(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        assert graph.node_count > 0

    def test_extract_dag_has_edges(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        assert graph.edge_count > 0

    def test_extract_dag_is_dag(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        assert nx.is_directed_acyclic_graph(graph)

    def test_extract_dag_no_decorative_ops(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        for node in graph.iter_nodes():
            base_op = node.operator.op_name.split('.')[0]
            assert base_op not in OPERATIONS_TO_REMOVE

    def test_extract_dag_with_kwargs(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        assert isinstance(graph, ComputationGraph)

    def test_extract_dag_single_op_model(self, single_op_model, small_input):
        extractor = NativeModuleExtractor.create(single_op_model, args=(small_input,), kwargs={})
        graph = extractor.extract_dag()
        assert graph.node_count >= 1

    def test_extract_dag_format_dot(self, simple_model, sample_input):
        extractor = NativeModuleExtractor.create(simple_model, args=(sample_input,), kwargs={})
        graph = extractor.extract_dag()
        dot_str = graph.format("dot")
        assert "digraph fx_graph {" in dot_str


class TestTransformerExtractor:
    MODEL_PATH = "Qwen/Qwen3-0.6B"

    @pytest.mark.skip(reason="local model weights needed")
    def test_create(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH)
        extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
        assert isinstance(extractor, TransformerExtractor)

    @pytest.mark.skip(reason="local model weights needed")
    def test_target_module(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH)
        extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
        assert extractor.target_module is model

    @pytest.mark.skip(reason="local model weights needed")
    def test_dummy_inputs(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH)
        extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
        args, kwargs = extractor.dummy_inputs
        assert not args
        assert "input_ids" in kwargs
        assert "use_cache" in kwargs
        assert kwargs["use_cache"] is False

    @pytest.mark.skip(reason="local model weights needed")
    def test_extract_dag(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH)
        extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
        graph = extractor.extract_dag()
        assert isinstance(graph, ComputationGraph)
        assert graph.node_count > 0
        assert graph.edge_count > 0
        assert nx.is_directed_acyclic_graph(graph)

    @pytest.mark.skip(reason="local model weights needed")
    def test_extract_dag_format_dot(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH)
        extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
        graph = extractor.extract_dag()
        dot_str = graph.format("dot")
        assert "digraph fx_graph {" in dot_str


class TestTransformerAutoExtractor:
    MODEL_PATH = "Qwen/Qwen3-0.6B"

    @pytest.mark.skip(reason="local model weights needed")
    def test_create(self):
        extractor = TransformerAutoExtractor.create(model_path=self.MODEL_PATH)
        assert isinstance(extractor, TransformerExtractor)

    @pytest.mark.skip(reason="local model weights needed")
    def test_extract_dag(self):
        extractor = TransformerAutoExtractor.create(model_path=self.MODEL_PATH)
        graph = extractor.extract_dag()
        assert isinstance(graph, ComputationGraph)
        assert graph.node_count > 0
        assert nx.is_directed_acyclic_graph(graph)

    @pytest.mark.skip(reason="local model weights needed")
    def test_create_with_trust_remote_code(self):
        extractor = TransformerAutoExtractor.create(model_path=self.MODEL_PATH, trust_remote_code=True)
        assert isinstance(extractor, TransformerExtractor)
